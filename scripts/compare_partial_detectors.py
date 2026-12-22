"""Run face detectors against the same sampled benchmark clips, or against negative stills."""

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms


def cafac(args):
    sys.path.insert(0, str(args.implementation.resolve()))
    from data import cfg_BV4, cfg_CAFACLite
    from layers.functions.prior_box import PriorBox
    from models.cafaclite import CAFACLite
    from utils.box_utils import decode

    # Upstream opens the backbone checkpoint relative to its checkout.
    previous = Path.cwd()
    try:
        os.chdir(args.implementation)
        model = CAFACLite(cfg_net=cfg_BV4, cfg=cfg_CAFACLite, phase="test")
    finally:
        os.chdir(previous)
    state = torch.load(args.weights, weights_only=True, map_location="cpu")
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.get("state_dict", state).items()})
    model.eval().cuda()
    mean = torch.tensor([104, 117, 123], device="cuda")[None, :, None, None]

    @lru_cache(maxsize=16)
    def priors(h, w):
        return PriorBox(cfg_CAFACLite, image_size=(h, w)).forward().cuda()

    def predict(image):
        h, w = image.shape[:2]
        factor = min(800 / min(h, w), 1200 / max(h, w))
        resized = cv2.resize(image, None, fx=factor, fy=factor)
        rh, rw = resized.shape[:2]
        tensor = torch.from_numpy(resized).cuda().permute(2, 0, 1)[None].float() - mean
        offsets, *heads, _ = model(tensor)
        boxes = decode(offsets[0], priors(rh, rw), cfg_CAFACLite["variance"])
        scores = torch.stack([head[0, :, 1] for head in heads]).amax(dim=0)
        keep = scores > args.floor
        boxes, scores = boxes[keep], scores[keep]
        keep = nms(boxes, scores, 0.4)[:750]
        scale = boxes.new_tensor([w, h, w, h])
        return torch.column_stack((boxes[keep].clamp(0, 1) * scale, scores[keep])).tolist()

    return predict


def dsfd(args):
    sys.path.insert(0, str(args.implementation.resolve()))
    from face_detection import build_detector
    from face_detection.dsfd import detect

    def load_local(*unused, **ignored):
        return torch.load(args.weights, map_location="cpu", weights_only=True)

    # The upstream weight URL no longer resolves; use the same format from a mirror.
    detect.load_state_dict_from_url = load_local
    model = build_detector("DSFDDetector", confidence_threshold=args.floor,
                           nms_iou_threshold=0.4, max_resolution=1200, clip_boxes=True)
    if args.tiled:
        from cryptid.tiles import tiled_detections

        return lambda frame: tiled_detections(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), model.batched_detect)
    return lambda frame: model.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).tolist()


def egoblur(args):
    from gen2.script.constants import RESIZE_MAX_GEN2, RESIZE_MIN_GEN2
    from gen2.script.detectron2.export.torchscript_patch import patch_instances
    from gen2.script.predictor import ClassID, EgoblurDetector, PATCH_INSTANCES_FIELDS

    model = EgoblurDetector(model_path=str(args.weights), device="cuda:0", detection_class=ClassID.FACE,
                            score_threshold=args.floor, nms_iou_threshold=0.5,
                            resize_aug={"min_size_test": RESIZE_MIN_GEN2, "max_size_test": RESIZE_MAX_GEN2})

    def predict_batch(frames, _zoom=None):
        tensor = torch.from_numpy(frames).cuda().permute(0, 3, 1, 2)
        with patch_instances(fields=PATCH_INSTANCES_FIELDS):
            batch, original, resized = model.pre_process(tensor)
            boxes, scores = model._post_process(model.inference(batch), resized, original)
        return [np.column_stack((b, s)).tolist() for b, s in zip(boxes, scores, strict=True)]

    if args.tiled:
        from cryptid.tiles import tiled_detections

        return lambda frame: tiled_detections(frame, predict_batch)
    return lambda frame: predict_batch(frame[None])[0]


def head(args):
    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="detect")

    def predict_batch(frames, _zoom=None):
        results = model.predict(list(frames), device=0, imgsz=640, conf=args.floor, verbose=False)
        return [torch.column_stack((r.boxes.xyxy, r.boxes.conf)).tolist() for r in results]

    if args.tiled:
        from cryptid.tiles import tiled_detections

        return lambda frame: tiled_detections(frame, predict_batch)
    return lambda frame: predict_batch([frame])[0]


def pose(args):
    from ultralytics import YOLO

    from cryptid.pose import head_from_pose

    model = YOLO(str(args.weights), task="pose")

    def predict(frame):
        result = model.predict(frame, device=0, imgsz=640, conf=0.35, verbose=False)[0]
        if result.keypoints is None:
            return []
        boxes = []
        for points, score in zip(result.keypoints.data.tolist(), result.boxes.conf.tolist(), strict=True):
            box = head_from_pose(points, score, frame.shape[:2])
            if box is not None:
                boxes.append(box)
        return boxes

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("cafac", "dsfd", "egoblur", "face", "head", "pose"))
    parser.add_argument("--implementation", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, nargs="*", default=[])
    parser.add_argument("--negatives", type=Path)
    parser.add_argument("--images", type=Path, help="directory of annotated holdout JPEGs")
    parser.add_argument("--include-slit", action="store_true", help="include moving-slit stress clips")
    parser.add_argument("--tiled", action="store_true", help="DSFD, EgoBlur or YOLO face over overlapping crops")
    parser.add_argument("--frames", type=Path,
                        help="only run source indices named in a dataset → clip → frame list JSON")
    parser.add_argument("--frame-context", type=int, default=0, help="also run this many neighbors on either side")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--floor", type=float, default=0.05)
    args = parser.parse_args()
    if args.stride < 1 or not torch.cuda.is_available():
        parser.error("positive stride and CUDA are required")
    if args.tiled and args.model not in ("dsfd", "egoblur", "face"):
        parser.error("--tiled requires DSFD, EgoBlur or YOLO face")
    if args.frame_context < 0:
        parser.error("--frame-context must be nonnegative")
    selected = json.loads(args.frames.read_text()) if args.frames else None
    predict = {"cafac": cafac, "dsfd": dsfd, "egoblur": egoblur, "face": head, "head": head, "pose": pose}[args.model](args)
    with args.out.open("w") as out, torch.no_grad():
        if args.negatives:
            for path in sorted(args.negatives.glob("*.jpg")):
                frame = cv2.imread(str(path))
                out.write(json.dumps({"negative": path.name, "boxes": predict(frame)}) + "\n")
            out.flush()
            print("Negative stills done", flush=True)
        if args.images:
            for path in sorted(args.images.glob("*.jpg")):
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError(f"Could not read {path}")
                out.write(json.dumps({"image": path.name, "boxes": predict(frame)}) + "\n")
            out.flush()
            print("Holdout stills done", flush=True)
        for data in args.datasets:
            manifest = json.loads((data / "manifest.json").read_text())
            for clip in manifest["videos"]:
                if clip["kind"] == "slit" and not args.include_slit:
                    continue
                name = Path(clip["file"]).stem
                indices = set(selected.get(data.name, {}).get(name, ())) if selected is not None else None
                if indices is not None and not indices:
                    continue
                if indices is not None:
                    if not all(type(i) is int and 0 <= i < clip["frames"] for i in indices):
                        raise ValueError(f"Invalid selected frame in {data.name}/{name}")
                    indices = {i for center in indices
                               for i in range(max(0, center - args.frame_context),
                                              min(clip["frames"], center + args.frame_context + 1))}
                cap = cv2.VideoCapture(str(data / clip["file"]))
                try:
                    for i in range(clip["frames"]):
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError(f"Could not read frame {i}: {clip['file']}")
                        if i % args.stride == 0 and (indices is None or i in indices):
                            out.write(json.dumps({"dataset": data.name, "clip": name,
                                                  "frame": i, "boxes": predict(frame)}) + "\n")
                finally:
                    cap.release()
                out.flush()
                print(data.name, clip["file"], flush=True)


if __name__ == "__main__":
    main()
