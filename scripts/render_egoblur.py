"""Render EgoBlur Gen2's output on the faces-v0 clips, slowed down, with leaks marked.

Reads the raw detections written by run_egoblur.py and reproduces EgoBlur's own
blur exactly (box blur inside an ellipse inscribed in each detection above the
threshold). Left panel: what EgoBlur outputs. Right panel: the same frame with every
visible face pixel that EgoBlur left unblurred tinted red.

  green box   ground-truth face extent (target face thick)
  yellow box  EgoBlur detection above threshold (score shown)
  grey box    EgoBlur detection below threshold, i.e. seen but not blurred

Also writes egoblur/report.md: exposure of the target face bucketed by how much of
it is visible.
"""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cryptid import geometry as geo

SLOWDOWN = 4
BAR_H = 64
FONT = cv2.FONT_HERSHEY_SIMPLEX
BUCKETS = ((0.02, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))


def egoblur_blur(image: np.ndarray, boxes) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of gen2.script.utils.visualize with scale_factor_detections=1."""
    fg = image.copy()
    mask = np.zeros(image.shape[:2], np.uint8)
    h_img, w_img = image.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        x1, y1 = max(0, min(x1, w_img - 1)), max(0, min(y1, h_img - 1))
        x2, y2 = max(0, min(x2, w_img)), max(0, min(y2, h_img))
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        fg[y1:y2, x1:x2] = cv2.blur(fg[y1:y2, x1:x2], (h_img // 2, w_img // 2))
        cv2.ellipse(mask, (((x1 + x2) // 2, (y1 + y2) // 2), (w, h), 0), 255, -1)
    out = np.where(mask[..., None] > 0, fg, image)
    return out, mask > 0


def label(img, text, org, color, scale=0.5, thickness=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def read_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            return frames
        frames.append(frame)


def render_clip(name, frames, ann, dets, threshold, stats):
    out = []
    for t, (frame, a, d) in enumerate(zip(frames, ann, dets)):
        H, W = frame.shape[:2]
        kept = [b[:4] for b in d if b[4] > threshold]
        blurred, blur_mask = egoblur_blur(frame, kept)

        overlay = blurred.copy()
        target_vis = 0.0
        target_exposed = None
        for face in a["faces"]:
            if face["invalid"]:
                continue
            visible = geo.visible_mask_frame(face["box"], a["occluders"], W, H)
            leaked = visible & ~blur_mask
            overlay[leaked] = (0.45 * overlay[leaked] + 0.55 * np.array((0, 0, 255))).astype(np.uint8)
            x, y, w, h = face["box"]
            cv2.rectangle(overlay, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2 if face["target"] else 1)
            if face["target"]:
                target_vis = face["visible_fraction"]
                if visible.any():
                    target_exposed = leaked.sum() / visible.sum()
        for x1, y1, x2, y2, s in d:
            color = (0, 230, 255) if s > threshold else (160, 160, 160)
            cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
            label(overlay, f"{s:.2f}", (int(x1), max(int(y1) - 4, 12)), color, 0.45)

        bar = np.full((BAR_H, 2 * W, 3), 24, np.uint8)
        label(bar, f"{name}  frame {t + 1}/{len(frames)}  ({SLOWDOWN}x slow)", (10, 22), (220, 220, 220), 0.55)
        label(bar, f"target face visible: {target_vis:.0%}", (10, 50), (220, 220, 220), 0.55)
        if target_exposed is None:
            status, color = "target face fully hidden", (180, 180, 180)
        elif target_exposed > 0.5:
            status, color = f"MISSED: {target_exposed:.0%} of the visible face exposed", (60, 60, 255)
        else:
            status, color = f"blurred: {target_exposed:.0%} of the visible face exposed", (80, 220, 80)
        label(bar, status, (W - 40, 50), color, 0.65, 2)
        top = np.hstack([blurred, overlay])
        label(top, "EgoBlur Gen2 output", (8, 20), (255, 255, 255), 0.55)
        label(top, "leaked face pixels in red", (W + 8, 20), (255, 255, 255), 0.55)
        out.append(np.vstack([top, bar]))

        if target_exposed is not None and target_vis >= BUCKETS[0][0]:
            stats.append({"clip": name, "kind": name.split("_")[0], "visible": target_vis, "exposed": float(target_exposed)})
    return out


def write_video(path: Path, frames, fps):
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-framerate", str(fps / SLOWDOWN), "-i", "-",
        "-r", str(fps), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def report(stats, threshold) -> str:
    lines = [
        f"# EgoBlur Gen2 on faces-v0 clips (threshold {threshold})",
        "",
        "Frames where part of the target face is visible. *Exposed* = share of the visible",
        "face pixels left unblurred; a frame counts as missed when more than half is exposed.",
        "",
        "| kind | visible | frames | missed | mean exposed |",
        "|---|---|---|---|---|",
    ]
    by = defaultdict(list)
    for s in stats:
        for lo, hi in BUCKETS:
            if lo <= s["visible"] < hi:
                by[(s["kind"], lo, hi)].append(s["exposed"])
                by[("all", lo, hi)].append(s["exposed"])
    for kind in ("peek", "pass", "pan", "all"):
        for lo, hi in BUCKETS:
            v = by.get((kind, lo, hi))
            if not v:
                continue
            missed = sum(e > 0.5 for e in v)
            lines.append(
                f"| {kind} | {lo:.0%}-{min(hi, 1):.0%} | {len(v)} | {missed} ({missed / len(v):.0%}) | {np.mean(v):.0%} |"
            )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--threshold", type=float, default=None, help="default: EgoBlur's camera-rgb threshold")
    args = ap.parse_args()

    manifest = json.loads((args.data / "manifest.json").read_text())
    det_dir = args.data / "egoblur"
    out_dir = det_dir / "render"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    reel = []
    for clip in manifest["videos"]:
        name = Path(clip["file"]).stem
        det = json.loads((det_dir / f"{name}.json").read_text())
        threshold = args.threshold if args.threshold is not None else det["default_threshold"]
        ann = json.loads((args.data / clip["annotations"]).read_text())["frames"]
        frames = render_clip(name, read_frames(args.data / clip["file"]), ann, det["frames"], threshold, stats)
        write_video(out_dir / f"egoblur_{name}.mp4", frames, clip["fps"])
        reel.extend(frames)
        print(f"rendered {name}")
    write_video(out_dir / "egoblur_all_clips.mp4", reel, manifest["videos"][0]["fps"])
    text = report(stats, threshold)
    (det_dir / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
