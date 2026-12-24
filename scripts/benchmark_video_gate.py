"""Benchmark native-video face-presence gating on clips with minor-occlusion failures."""

import argparse
import base64
import csv
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from cryptid.egoblur import egoblur_blur, read_frames
from cryptid.geometry import visible_mask_frame
from render_egoblur import write_video

MODEL = {"providerID": "openrouter", "id": "google/gemini-decision-2"}
LEGACY_MODEL = {"providerID": "google", "id": "gemini-decision-2"}
OPENROUTER_DECISIONS = "https://openrouter.ai/api/v1/decisions"
BIN_SECONDS = 0.5
GATE = 0.90
THRESHOLDS = (0.50, 0.30, 0.10, 0.05)
PROXY = Path.home() / ".claude/skills/ffmpeg-skill/scripts/proxy.py"


def require_openrouter_key():
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        auth = data_home / "opencode" / "auth.json"
        if auth.is_file():
            credentials = json.loads(auth.read_text(encoding="utf-8"))
            key = credentials.get("openrouter", {}).get("key")
    if not isinstance(key, str) or not key.startswith("sk-or-"):
        raise RuntimeError("No valid OpenRouter key found in OPENROUTER_API_KEY or OpenCode's saved credentials.")
    return key


def video_decisions(source, proxy, bins, proxy_script, *, questions=None):
    require_openrouter_key()
    subprocess.run(
        ["python3", str(proxy_script), str(source), "--width", "320", "--quality", "29",
         "-o", str(proxy), "--overwrite"],
        check=True, stdout=subprocess.DEVNULL,
    )
    questions = questions if questions is not None else [
        {"type": "predicate", "name": f"bin_{i}",
         "instructions": f"Between {i * BIN_SECONDS:.1f} and {(i + 1) * BIN_SECONDS:.1f} seconds "
         "of this video, is at least part of the main subject's face visibly present? "
         "Ignore background faces. Use visual evidence from that interval."}
        for i in range(bins)
    ]
    return proxy_decisions(proxy, questions)


def proxy_decisions(proxy, questions):
    key = require_openrouter_key()
    payload = {
        "model": MODEL["id"],
        "provider": {"only": ["google-vertex/global"], "allow_fallbacks": False},
        "state": [{"type": "video_url", "video_url": {
            "url": "data:video/mp4;base64," + base64.b64encode(proxy.read_bytes()).decode("ascii"),
        }}],
        "questions": {q["name"]: {"type": "noul", "instructions": q["instructions"]} for q in questions},
    }
    request = Request(OPENROUTER_DECISIONS, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    try:
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"OpenRouter rejected {proxy.name} (HTTP {exc.code}).") from None
    except (URLError, TimeoutError):
        raise RuntimeError(f"Could not reach OpenRouter for {proxy.name}.") from None
    if result.get("usage", {}).get("is_byok") is not False:
        raise RuntimeError("OpenRouter did not confirm shared billing. Check the workspace's Google BYOK settings.")
    try:
        probabilities = [result["answers"][q["name"]]["noul"] for q in questions]
    except (KeyError, TypeError):
        raise RuntimeError("OpenRouter did not return a probability for each interval.") from None
    if not all(type(p) in (int, float) and 0 <= p <= 1 for p in probabilities):
        raise RuntimeError("OpenRouter returned an invalid interval probability.")
    return result, probabilities


def matches(box, face):
    x, y, w, h = face["box"]
    left, top, right, bottom = box[:4]
    return x <= (left + right) / 2 <= x + w and y <= (top + bottom) / 2 <= y + h


def score_clip(clip, frames, annotations, detection, probabilities, demo):
    fps = clip["fps"]
    default = detection["default_threshold"]
    if len(frames) != len(annotations) or len(frames) != len(detection["frames"]):
        raise ValueError(f"Frame count mismatch for {clip['file']}")
    if detection["keep_threshold"] > min(THRESHOLDS):
        raise ValueError(f"Saved proposals do not reach the requested thresholds: {clip['file']}")

    metrics = defaultdict(lambda: defaultdict(float))
    panels = []
    for i, (frame, annotation, boxes) in enumerate(zip(frames, annotations, detection["frames"])):
        probability = probabilities[int(i / fps / BIN_SECONDS)]
        target = next((f for f in annotation["faces"] if f["target"]), None)
        minor = target is not None and 0.5 <= target["visible_fraction"] < 0.95
        faces = [f for f in annotation["faces"] if not f["invalid"] and f["visible_fraction"] > 0]
        settings = [("default", default)]
        for threshold in THRESHOLDS:
            settings.extend([
                (f"global {threshold:.2f}", threshold),
                (f"gated {threshold:.2f}", threshold if probability >= GATE else default),
            ])
        height, width = frame.shape[:2]
        visible = visible_mask_frame(target["box"], annotation["occluders"], width, height) if minor else None
        for name, threshold in settings:
            kept = [b for b in boxes if b[4] > threshold]
            stats = metrics[name]
            stats["unmatched_boxes"] += sum(not any(matches(box, f) for f in faces) for box in kept)
            if minor:
                stats["minor_frames"] += 1
                stats["detected"] += any(matches(box, target) for box in kept)
            if minor or (demo and name in ("default", "gated 0.30")):
                output, mask = egoblur_blur(frame, [b[:4] for b in kept])
                if minor and visible.any():
                    exposed = float(np.count_nonzero(visible & ~mask) / np.count_nonzero(visible))
                    stats["exposed_sum"] += exposed
                    stats["mostly_exposed"] += exposed > 0.5
                if demo and name == "default":
                    baseline = output
                if demo and name == "gated 0.30":
                    bar = np.full((40, width * 2, 3), 25, np.uint8)
                    for x, label in [(10, f"Default {default:.3f} | frame {i + 1}"),
                                     (width + 10, f"Gate {probability:.2f} | EgoBlur {threshold:.3f}")]:
                        cv2.putText(bar, label, (x, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
                    panels.append(np.vstack((bar, np.hstack((baseline, output)))))
    return metrics, panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Directory for local proxies and demo videos")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/egoblur-gen2/video-gate.json"))
    parser.add_argument("--proxy-script", type=Path, default=PROXY, help="Path to ffmpeg-skill's proxy.py")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    baseline_dir = Path("benchmarks/egoblur-gen2")
    with (baseline_dir / "frames.csv").open() as file:
        selected = {(r["dataset"], r["clip"]) for r in csv.DictReader(file)
                    if r["category"] == "minor" and (r["undetected"] == "1" or r["missed"] == "1")
                    and r["dataset"] in ("minor-v0", "faces-v0")}
    results = []
    for dataset in sorted({dataset for dataset, _ in selected}):
        data = Path("data") / dataset
        for clip in json.loads((data / "manifest.json").read_text())["videos"]:
            source = data / clip["file"]
            name = source.stem
            if (dataset, name) not in selected:
                continue
            bins = int(np.ceil(clip["frames"] / clip["fps"] / BIN_SECONDS))
            decision, probabilities = video_decisions(source, args.work / f"{name}-proxy.mp4", bins,
                                                       args.proxy_script)
            detection = json.loads((baseline_dir / dataset / "detections" / f"{name}.json").read_text())
            annotation = json.loads((data / clip["annotations"]).read_text())["frames"]
            metrics, panels = score_clip(clip, read_frames(source), annotation, detection, probabilities,
                                         name in ("arm_07", "pass_06", "hand_04"))
            if panels:
                write_video(args.work / f"video_gate_{name}.mp4", panels, clip["fps"])
            results.append({"dataset": dataset, "clip": name, "probabilities": probabilities,
                             "usage": decision.get("usage"), "metrics": metrics})
            print(dataset, name, [round(p, 2) for p in probabilities], flush=True)
    args.out.write_text(json.dumps({"model": MODEL, "bin_seconds": BIN_SECONDS, "gate": GATE,
                                    "clips": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
