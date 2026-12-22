"""Propose face masks and render only explicitly reviewed video frames."""

import argparse
import hashlib
import json
import math
import re
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from cryptid.pose import add_pose_masks
from cryptid.registration import extend_boundaries, register_masks
from cryptid.tracking import add_whole_head_masks, detection_anchors, track_masks


@contextmanager
def video(source):
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {source}")
        yield capture
    finally:
        capture.release()


def frames(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame


def frame_digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def read_review(path):
    def unique_fields(items):
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError("Review contains a duplicate JSON field")
        return fields

    return json.loads(path.read_text(), object_pairs_hook=unique_fields)


def suggest_frames(capture, anchors, shape, *, gap=15, chunk_size=32):
    if not 0 <= gap <= chunk_size or chunk_size <= 0:
        raise ValueError("Tracking lookahead must fit in a positive chunk size")

    def decoded():
        for frame, boxes in zip(frames(capture), anchors, strict=True):
            if frame.shape != shape:
                raise ValueError("Changing frame dimensions are unsupported")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), boxes, frame_digest(frame)

    stream = decoded()
    earlier, batch = [], list(islice(stream, chunk_size))
    while batch:
        later = list(islice(stream, gap))
        images, boxes, _ = zip(*(earlier + batch + later))
        masks = track_masks(images, boxes, max_gap=gap)
        offset = len(earlier)
        for (_, _, digest), regions in zip(batch, masks[offset:offset + len(batch)], strict=True):
            yield {"sha256": digest, "reviewed": False, "boxes": regions}
        earlier = (earlier + batch)[-gap:] if gap else []
        batch = later + list(islice(stream, chunk_size - len(later)))


def clip_proposals(source, predictions):
    secondary = {}
    if predictions is not None:
        datasets = set()
        for line in predictions.read_text().splitlines():
            row = json.loads(line)
            if row.get("clip") == source.stem:
                datasets.add(row["dataset"])
                secondary[row["frame"]] = row["boxes"]
        if len(datasets) != 1:
            raise ValueError(f"{predictions} must identify the source stem in exactly one dataset")
    return secondary


def verified_source_frames(source, entries):
    with video(source) as capture:
        for frame, entry in zip(frames(capture), entries, strict=True):
            if frame_digest(frame) != entry["sha256"]:
                raise ValueError("Source changed during mask propagation")
            yield frame


def propose(source, detections, output, dsfd=None, heads=None, *, whole_head=False, pose=None,
            registration=False, boundaries=False):
    saved = json.loads(detections.read_text())
    head_boxes = clip_proposals(source, heads)
    if whole_head and not head_boxes:
        raise ValueError("--whole-head requires head predictions for this source")
    anchors = detection_anchors(saved, clip_proposals(source, dsfd), head_boxes)
    with video(source) as capture:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not anchors or (count > 0 and len(anchors) != count) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Expected an anchor record for every source frame and a positive frame rate")
        entries = list(suggest_frames(capture, anchors, (height, width, 3)))
    if whole_head or pose is not None or registration or boundaries:
        masks = [entry["boxes"] for entry in entries]
        if whole_head:
            masks = add_whole_head_masks(masks, head_boxes, (height, width))
        if pose is not None:
            masks = add_pose_masks(masks, clip_proposals(source, pose), (height, width))
        if registration:
            masks = register_masks(verified_source_frames(source, entries), anchors, masks, (height, width))
        if boundaries:
            masks = extend_boundaries(verified_source_frames(source, entries), anchors, masks, (height, width))
        for entry, boxes in zip(entries, masks, strict=True):
            entry["boxes"] = boxes
    review = {"version": 1, "width": width, "height": height, "fps": fps, "frames": entries}
    with output.open("x") as file:
        json.dump(review, file, indent=2)
        file.write("\n")
    print(f"Proposed masks for {len(entries)} frames; none are approved.")


def validate_review(review):
    if type(review.get("version")) is not int or review["version"] != 1:
        raise ValueError("Expected version 1 review")
    width, height, fps = review["width"], review["height"], review["fps"]
    if any(type(size) is not int or size <= 0 or size % 2 for size in (width, height)):
        raise ValueError("Export requires positive, even frame dimensions")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid review frame rate")
    entries = review["frames"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Review has no frame records")
    for i, entry in enumerate(entries):
        if entry.get("reviewed") is not True:
            raise ValueError(f"Frame {i} is not reviewed; export blocked")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Frame {i} has an invalid source fingerprint")
        if not isinstance(entry["boxes"], list):
            raise ValueError(f"Frame {i} has invalid boxes")
        for box in entry["boxes"]:
            if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
                raise ValueError(f"Frame {i} needs integer XYXY boxes")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Frame {i} has a box outside the image or with zero area")
    return width, height, fps, entries


def render(source, review_file, output):
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Output must be a new .mp4 file")
    width, height, fps, entries = validate_review(read_review(review_file))
    with TemporaryDirectory(dir=output.parent, prefix=".redaction-") as temp:
        staged = Path(temp) / "redacted.mp4"
        with video(source) as capture:
            if not math.isclose(capture.get(cv2.CAP_PROP_FPS), fps, rel_tol=1e-6):
                raise ValueError("Review frame rate does not match the source")
            count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if count > 0 and count != len(entries):
                raise ValueError("Review frame count does not match the source")
            writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            try:
                if not writer.isOpened():
                    raise ValueError("Could not open the MP4 encoder")
                for i, (frame, entry) in enumerate(zip(frames(capture), entries, strict=True)):
                    if frame.shape != (height, width, 3) or frame_digest(frame) != entry["sha256"]:
                        raise ValueError(f"Frame {i} does not match the reviewed source")
                    for x1, y1, x2, y2 in entry["boxes"]:
                        frame[y1:y2, x1:x2] = 0
                    writer.write(frame)
            finally:
                writer.release()
        with video(staged) as capture:
            correct_rate = math.isclose(capture.get(cv2.CAP_PROP_FPS), fps, rel_tol=1e-5)
            sizes = [frame.shape for frame in frames(capture)]
            if not correct_rate or len(sizes) != len(entries) or any(
                size != (height, width, 3) for size in sizes
            ):
                raise ValueError("Encoded frame size, rate, or count does not match the review")
        output.hardlink_to(staged)
    print(f"Exported {len(entries)} reviewed frames with opaque masks to {output}")


def inspect(source, review_file, index, output):
    if index < 0 or output.suffix.lower() != ".png":
        raise ValueError("Expected a nonnegative frame index and a new .png file")
    review = read_review(review_file)
    if index >= len(review["frames"]):
        raise ValueError("Frame index outside the review")
    entry = review["frames"][index]
    with video(source) as capture:
        frame = next(islice(frames(capture), index, None), None)
    if frame is None or frame_digest(frame) != entry["sha256"]:
        raise ValueError("Frame does not match the review")
    overlays = frame.copy()
    for x1, y1, x2, y2 in entry["boxes"]:
        cv2.rectangle(overlays, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 1)
    ok, image = cv2.imencode(".png", overlays)
    if not ok:
        raise ValueError("Could not encode the review frame")
    with output.open("xb") as file:
        file.write(image.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    suggest = commands.add_parser("propose", help="write an unapproved mask review JSON")
    suggest.add_argument("source", type=Path)
    suggest.add_argument("detections", type=Path)
    suggest.add_argument("output", type=Path)
    suggest.add_argument("--dsfd", type=Path, help="optional DSFD JSONL proposals keyed by source stem")
    suggest.add_argument("--heads", type=Path, help="optional head JSONL proposals keyed by source stem")
    suggest.add_argument("--pose", type=Path, help="optional pose-derived XYXY rectangles by source stem")
    suggest.add_argument("--whole-head", action="store_true",
                         help="retain padded head boxes even when a tight face mask exists")
    suggest.add_argument("--register-background", action="store_true",
                         help="propose masks where background-aligned detections agree across a gap")
    suggest.add_argument("--extend-boundaries", action="store_true",
                         help="propose up to three frames of one-sided extrapolation at visual shot edges")
    release = commands.add_parser("render", help="export opaque masks from a completed review")
    release.add_argument("source", type=Path)
    release.add_argument("review", type=Path)
    release.add_argument("output", type=Path)
    view = commands.add_parser("inspect", help="write a private annotated review frame as PNG")
    view.add_argument("source", type=Path)
    view.add_argument("review", type=Path)
    view.add_argument("frame", type=int)
    view.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "propose":
            propose(args.source, args.detections, args.output, args.dsfd, args.heads,
                    whole_head=args.whole_head, pose=args.pose, registration=args.register_background,
                    boundaries=args.extend_boundaries)
        elif args.command == "render":
            render(args.source, args.review, args.output)
        else:
            inspect(args.source, args.review, args.frame, args.output)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
