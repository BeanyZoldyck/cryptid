"""Measure short EgoBlur padding and DSFD-restricted low-score detection."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import beta

from benchmark_video_gate import BIN_SECONDS, matches
from cryptid.egoblur import egoblur_blur, egoblur_mask, read_frames
from cryptid.geometry import visible_mask_frame
from cryptid.temporal import pad_boxes, select_boxes
from render_egoblur import write_video
from render_occlusion_recovery import EGO_LOW_THRESHOLD, GEMINI_THRESHOLD
from score_partial_detectors import DATASETS

BASE = Path("benchmarks/egoblur-gen2")
PAN_THRESHOLDS = (0.30, 0.25, 0.20, 0.10, 0.05)
DSFD_ROI_THRESHOLD = 0.30
EGO_DEFAULT = 0.67416


def predictions(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def spatial_stats(ego, dsfd):
    ego_neg = {row["negative"]: row["boxes"] for row in ego if "negative" in row}
    dsfd_neg = {row["negative"]: row["boxes"] for row in dsfd if "negative" in row}
    if not ego_neg or ego_neg.keys() != dsfd_neg.keys():
        raise ValueError("Negative samples must match between detectors")
    counts = Counter()
    for name, proposals in ego_neg.items():
        for threshold in PAN_THRESHOLDS:
            counts[f"dsfd {threshold:.2f}"] += any(b[4] > threshold for b in dsfd_neg[name])
        counts["ego default"] += any(b[4] > EGO_DEFAULT for b in proposals)
        counts["ego global 0.25"] += bool(select_boxes(proposals, EGO_DEFAULT, EGO_LOW_THRESHOLD))
        for threshold in (DSFD_ROI_THRESHOLD, 0.10):
            regions = [b for b in dsfd_neg[name] if b[4] > threshold]
            selected = select_boxes(proposals, EGO_DEFAULT, EGO_LOW_THRESHOLD, regions)
            counts[f"ego 0.25 in dsfd {threshold:.2f} ROI"] += bool(selected)
    n = len(ego_neg)
    return {method: {"positive": count, "samples": n,
                     "upper_95": float(beta.ppf(0.95, count + 1, n - count)) if count < n else 1.0}
            for method, count in counts.items()}


def score_miss(stats, boxes, target, visible, mask):
    covered = float(np.count_nonzero(mask & visible) / np.count_nonzero(visible))
    stats.update({"misses": 1, "recovered": any(matches(box, target) for box in boxes),
                  "covered_half": covered >= 0.5, "exposed_sum": 1 - covered})


def render_demo(source, methods, output, fps, *, show_holds):
    titles = {"default": "EgoBlur default", "bridge": "EgoBlur + 3-frame bridge",
              "one-sided pad": "EgoBlur + one-sided holds"}
    if not show_holds:
        del titles["one-sided pad"]
    panels = []
    for i, frame in enumerate(read_frames(source)):
        images = []
        for method, title in titles.items():
            boxes = methods[method][i]
            image, _ = egoblur_blur(frame, boxes)
            bar = np.full((34, image.shape[1], 3), 25, dtype=np.uint8)
            cv2.putText(bar, f"{title} | source {i / fps:.2f}s | {len(boxes)} masks", (8, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            images.append(np.vstack((bar, image)))
        panels.append(np.hstack(images))
    write_video(output, panels, fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/temporal-review"))
    parser.add_argument("--demo", nargs="*", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dsfd = predictions(args.data / "partial-detectors/dsfd.jsonl")
    negatives = spatial_stats(predictions(args.data / "partial-detectors/egoblur.jsonl"), dsfd)
    partial = {(row["dataset"], row["clip"], row["frame"]): row["boxes"] for row in dsfd if "clip" in row}
    decisions = {(row["dataset"], row["clip"]): row["gemini_probabilities"]
                 for row in json.loads((BASE / "occlusion-recovery.json").read_text())
                 if row["gemini_probabilities"]}
    totals = defaultdict(lambda: defaultdict(Counter))
    extras = defaultdict(lambda: defaultdict(Counter))
    pan, clips = defaultdict(Counter), defaultdict(Counter)
    for dataset in DATASETS:
        data = args.data / dataset
        for clip in json.loads((data / "manifest.json").read_text())["videos"]:
            source = data / clip["file"]
            name, fps = source.stem, clip["fps"]
            info = json.loads((BASE / dataset / "detections" / f"{name}.json").read_text())
            annotation = json.loads((data / clip["annotations"]).read_text())["frames"]
            proposals = info["frames"]
            if len(proposals) != len(annotation):
                raise ValueError(f"Frame count mismatch for {name}")
            default = info["default_threshold"]
            probabilities = decisions.get((dataset, name))
            normal, global_low, roi, gated, gated_roi = [], [], [], [], []
            for i, boxes in enumerate(proposals):
                # DSFD was sampled every third frame. Use regions at most one frame away.
                nearby = [b for j in range(max(0, i - 1), min(len(proposals), i + 2))
                          for b in partial.get((dataset, name, j), []) if b[4] > DSFD_ROI_THRESHOLD]
                normal.append([tuple(b[:4]) for b in boxes if b[4] > default])
                global_low.append(select_boxes(boxes, default, EGO_LOW_THRESHOLD))
                roi.append(select_boxes(boxes, default, EGO_LOW_THRESHOLD, nearby))
                if probabilities is not None:
                    gate = probabilities[int(i / fps / BIN_SECONDS)] >= GEMINI_THRESHOLD
                    gated.append(global_low[-1] if gate else normal[-1])
                    gated_roi.append(roi[-1] if gate else normal[-1])
            methods = {"default": normal, "bridge": pad_boxes(normal), "one-sided pad": pad_boxes(normal, extend=True),
                       "global 0.25": global_low, "DSFD ROI": roi, "DSFD ROI + bridge": pad_boxes(roi)}
            gemini_methods = {}
            if gated:
                gemini_methods = {
                    "default": normal, "global 0.25": global_low, "DSFD ROI": roi,
                    "Gemini time gate": gated, "Gemini + DSFD ROI": gated_roi,
                    "Gemini + DSFD ROI + bridge": pad_boxes(gated_roi),
                }
            if name in args.demo:
                render_demo(source, methods, args.out / f"ego_temporal_{name}.mp4", fps,
                            show_holds=clip["kind"] == "pan")
            shape = clip["height"], clip["width"]
            for i, a in enumerate(annotation):
                faces = [f for f in a["faces"] if not f["invalid"] and f["visible_fraction"] > 0]
                target, visible = None, None
                any_face = np.zeros(shape, dtype=bool)
                for face in faces:
                    region = visible_mask_frame(face["box"], a["occluders"], shape[1], shape[0])
                    any_face |= region
                    if face["target"]:
                        target, visible = face, region
                category = None
                if target and 0.02 <= target["visible_fraction"] < 0.95 and visible.any() and not any(
                    matches(b, target) for b in normal[i]
                ):
                    category = ("pan" if clip["kind"] == "pan" else
                                "major-object" if target["visible_fraction"] < 0.5 else "minor")
                    clips[name].update({"misses": 1, "recovered": any(matches(b, target)
                                         for b in methods["bridge"][i])})
                masks = {}
                for subset, variants in (("all clips", methods), ("Gemini clips", gemini_methods)):
                    for method, frames in variants.items():
                        boxes = tuple(frames[i])
                        if boxes not in masks:
                            masks[boxes] = egoblur_mask(shape, boxes)
                        mask = masks[boxes]
                        extras[subset][method].update({
                            "frames": 1, "frame_pixels": any_face.size,
                            "outside_face_pixels": int(np.count_nonzero(mask & ~any_face)),
                            "unmatched_boxes": sum(not any(matches(b, f) for f in faces) for b in boxes),
                        })
                        if category is not None:
                            score_miss(totals[subset, category][method], boxes, target, visible, mask)
                if category == "pan" and (dataset, name, i) in partial:
                    boxes = partial[dataset, name, i]
                    for threshold in PAN_THRESHOLDS:
                        kept = [b[:4] for b in boxes if b[4] > threshold]
                        mask = egoblur_mask(shape, kept)
                        stats = pan[f"{threshold:.2f}"]
                        score_miss(stats, kept, target, visible, mask)
                        stats.update({"outside_face_pixels": int(np.count_nonzero(mask & ~any_face)),
                                      "frame_pixels": any_face.size})
    for stats in chain(pan.values(), *(rows.values() for rows in totals.values())):
        stats["mean_exposed"] = stats.pop("exposed_sum") / stats["misses"]
    result = {"negative_images": negatives, "dsfd_pan_sweep": pan,
              "ego_miss_recovery": {f"{subset}: {category}": rows for (subset, category), rows in totals.items()},
              "padding_by_clip": clips, "mask_spill_on_clips": extras}
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
