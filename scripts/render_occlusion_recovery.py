"""Show which original EgoBlur misses DSFD or a Gemini-gated threshold recovers."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark_video_gate import BIN_SECONDS, PROXY, matches, video_decisions
from cryptid.egoblur import egoblur_blur, read_frames
from cryptid.geometry import visible_mask_frame
from render_egoblur import write_video

MAJOR_DEMOS = {"peek_03", "pass_03", "pan_07", "pan_02", "pan_06"}
DSFD_THRESHOLD = 0.30
GEMINI_THRESHOLD = 0.85
EGO_LOW_THRESHOLD = 0.25
BENCHMARK = Path("benchmarks/egoblur-gen2")


def result(frame, boxes, threshold, target, occluders):
    active = [b[:4] for b in boxes if b[4] > threshold]
    score = max((b[4] for b in boxes if matches(b, target)), default=0.0)
    rendered, mask = egoblur_blur(frame, active)
    h, w = frame.shape[:2]
    visible = visible_mask_frame(target["box"], occluders, w, h)
    covered = np.count_nonzero(visible & mask) / max(np.count_nonzero(visible), 1)
    return rendered, score > threshold, score, covered


def panel(output, target, title, caption):
    image, hit, score, covered = output
    image = image.copy()
    x, y, w, h = (round(v) for v in target["box"])
    color = (50, 220, 90) if hit else (65, 85, 255)
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    bar = np.full((64, image.shape[1], 3), 25, np.uint8)
    lines = (title, f"{'DETECTED' if hit else 'NO TARGET BOX'} | score {score:.2f} | {covered:.0%} covered", caption)
    for i, text in enumerate(lines):
        cv2.putText(bar, text, (8, 17 + i * 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, color if i == 1 else (230, 230, 230), 1, cv2.LINE_AA)
    return np.vstack((bar, image))


def run_clip(data, name, misses, dsfd, output, assets, saved_decisions):
    source = data / "video" / f"{name}.mp4"
    annotations = json.loads(source.with_suffix(".json").read_text())["frames"]
    frames = read_frames(source)
    ego = json.loads((BENCHMARK / data.name / "detections" / f"{name}.json").read_text())
    baseline = ego["default_threshold"]
    if len(frames) != len(annotations) or len(frames) != len(ego["frames"]):
        raise ValueError(f"Frame count mismatch for {source}")
    fps = 30  # Original faces-v0, peek4-v0 and minor-v0 dataset rate.
    minor = any(row["category"] == "minor" for row in misses)
    probabilities = []
    if minor:
        bins = int(np.ceil(len(frames) / fps / BIN_SECONDS))
        if saved_decisions is None:
            _, probabilities = video_decisions(source, assets / f"{name}-proxy.mp4", bins, PROXY)
        else:
            probabilities = saved_decisions[(data.name, name)]
            if len(probabilities) != bins:
                raise ValueError(f"Decision window count mismatch for {source}")

    by_frame = {(int(row["frame"]), row["category"]) for row in misses}
    dsfd_frames = dsfd.get((data.name, name), {})
    major_demo = name in MAJOR_DEMOS and bool(dsfd_frames)
    results, major_panels, minor_panels = [], [], []
    for i, frame in enumerate(frames):
        annotation = annotations[i]
        target = next((face for face in annotation["faces"] if face["target"]), None)
        if target is None:
            continue
        ego_boxes = ego["frames"][i]
        occluders = annotation["occluders"]
        caption = f"{name} | source {i / fps:.2f}s | face {target['visible_fraction']:.0%} visible"
        if i in dsfd_frames and (major_demo or (i, "major") in by_frame):
            alternate = result(frame, dsfd_frames[i], DSFD_THRESHOLD, target, occluders)
            if (i, "major") in by_frame:
                results.append({"category": "major", "frame": i, "visible": target["visible_fraction"],
                                "dsfd_score": alternate[2], "dsfd_detected": alternate[1],
                                "dsfd_coverage": alternate[3]})
            if major_demo:
                major_panels.append(np.hstack((
                    panel(result(frame, ego_boxes, baseline, target, occluders), target,
                          "EgoBlur default 0.674", caption),
                    panel(alternate, target, f"DSFD {DSFD_THRESHOLD:.2f} | sampled L4 inference", caption),
                )))
        if minor:
            probability = probabilities[int(i / fps / BIN_SECONDS)]
            effective = EGO_LOW_THRESHOLD if probability >= GEMINI_THRESHOLD else baseline
            original = result(frame, ego_boxes, baseline, target, occluders)
            gated = result(frame, ego_boxes, effective, target, occluders)
            globally_lowered = result(frame, ego_boxes, EGO_LOW_THRESHOLD, target, occluders)
            if (i, "minor") in by_frame:
                results.append({"category": "minor", "frame": i, "visible": target["visible_fraction"],
                                "ego_score": globally_lowered[2], "gemini_probability": probability,
                                "effective_threshold": effective, "gated_detected": gated[1],
                                "global_detected": globally_lowered[1], "gated_coverage": gated[3],
                                "global_coverage": globally_lowered[3]})
            minor_panels.append(np.hstack((
                panel(original, target, "EgoBlur default 0.674", caption),
                panel(gated, target, f"Gemini {probability:.2f} | EgoBlur {effective:.3f}", caption),
                panel(globally_lowered, target, f"EgoBlur global {EGO_LOW_THRESHOLD:.2f}", caption),
            )))

    if major_panels:
        every = sorted(dsfd_frames)
        stride = every[1] - every[0] if len(every) > 1 else 1
        write_video(output / f"major_dsfd_{name}.mp4", major_panels, fps / stride)
    if minor_panels:
        write_video(output / f"minor_gemini_{name}.mp4", minor_panels, fps)
    return {"dataset": data.name, "clip": name, "gemini_probabilities": probabilities,
            "original_major_misses": sum(r["category"] == "major" for r in misses), "frames": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsfd", type=Path, default=Path("data/partial-detectors/dsfd.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/occlusion-recovery"))
    parser.add_argument("--decisions", type=Path, help="Reuse native-video probabilities from an earlier results.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assets = args.out / "proxies"
    assets.mkdir(exist_ok=True)
    saved_decisions = None
    if args.decisions is not None:
        saved_decisions = {(clip["dataset"], clip["clip"]): clip["gemini_probabilities"]
                           for clip in json.loads(args.decisions.read_text())
                           if clip["gemini_probabilities"]}
    dsfd = {}
    with args.dsfd.open() as file:
        for line in file:
            row = json.loads(line)
            if "clip" in row:
                dsfd.setdefault((row["dataset"], row["clip"]), {})[row["frame"]] = row["boxes"]
    misses = {}
    with (BENCHMARK / "frames.csv").open() as file:
        for row in csv.DictReader(file):
            if row["dataset"] in ("faces-v0", "peek4-v0", "minor-v0") and row["undetected"] == "1":
                if row["category"] in ("major", "minor"):
                    # Frame-edge truncation from a pan is a major case even if half the face remains.
                    if row["kind"] == "pan":
                        row["category"] = "major"
                    misses.setdefault((row["dataset"], row["clip"]), []).append(row)
    results = []
    for (dataset, name), rows in sorted(misses.items()):
        results.append(run_clip(Path("data") / dataset, name, rows, dsfd, args.out, assets, saved_decisions))
        print(dataset, name, flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
