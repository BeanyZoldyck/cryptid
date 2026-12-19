"""Build speed-v0: 10 frames of a fast camera whip across a fully visible face.

EgoBlur looks at each frame on its own, so speeding footage up can only hurt it through
what speed does to a single frame: motion blur. Each frame here averages sub-frame renders
over a horizontal sweep of growing length (a real shutter), with the face always fully
inside the frame and never occluded. Same layout as faces-v0, so run_egoblur.py and
render_egoblur.py work on it with --data data/speed-v0.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from cryptid import geometry as geo
from cryptid.wider import ImageReader, read_annotations, target_face

BLUR_PX = (0, 10, 20, 35, 50, 70, 90, 120, 150, 200)
OUT_W, OUT_H, FPS = 640, 360, 30


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--faces", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--clip", default="pan_01", help="faces-v0 clip whose face to use")
    ap.add_argument("--out", type=Path, default=Path("data/speed-v0"))
    args = ap.parse_args()

    source = next(v for v in json.loads((args.faces / "manifest.json").read_text())["videos"]
                  if Path(v["file"]).stem == args.clip)["source"]
    rec = next(r for r in read_annotations(args.raw / "wider_face_split.zip") if r.path == source)
    img = ImageReader(args.raw / "WIDER_val.zip").read(source).astype(np.float32)
    H, W = img.shape[:2]
    ti = target_face(rec, 80)
    x, y, w, h = rec.faces[ti].box
    # Window centred on the face so it is always fully in frame; anything outside the
    # photo is black (reflecting the border could mirror a second face into view).
    cx, cy = x + w / 2, y + h / 2

    frames, annotations = [], []
    for blur in BLUR_PX:
        steps = max(1, blur // 2)
        offsets = np.linspace(-blur / 2, blur / 2, steps) if blur else [0.0]
        acc = np.zeros((OUT_H, OUT_W, 3), np.float32)
        for dx in offsets:
            M = np.float32([[1, 0, OUT_W / 2 - cx + dx], [0, 1, OUT_H / 2 - cy]])
            acc += cv2.warpAffine(img, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)
        frames.append(np.clip(acc / len(offsets), 0, 255).astype(np.uint8))
        # Ground truth at mid-exposure; the face is fully visible in every frame.
        faces = []
        for i, f in enumerate(rec.faces):
            box = geo.transform_box(f.box, 1.0, OUT_W / 2 - cx, OUT_H / 2 - cy)
            if box[0] >= OUT_W or box[1] >= OUT_H or box[0] + box[2] <= 0 or box[1] + box[3] <= 0:
                continue
            faces.append({
                "box": [round(v, 2) for v in box],
                "visible_fraction": round(geo.visible_fraction(box, [], OUT_W, OUT_H), 4),
                "wider_occlusion": f.occlusion,
                "invalid": f.invalid,
                "target": i == ti,
            })
        annotations.append({"faces": faces, "occluders": [], "motion_blur_px": blur})

    (args.out / "video").mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(args.out / "video" / "whip_00.mp4"),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")
    (args.out / "video" / "whip_00.json").write_text(json.dumps({"frames": annotations}))
    (args.out / "manifest.json").write_text(json.dumps({
        "name": args.out.name,
        "source": f"WIDER FACE val: {source} (face of faces-v0 {args.clip})",
        "videos": [{
            "file": "video/whip_00.mp4", "annotations": "video/whip_00.json", "kind": "whip",
            "source": source, "fps": FPS, "width": OUT_W, "height": OUT_H,
            "frames": len(frames), "params": {"motion_blur_px": list(BLUR_PX)},
        }],
    }, indent=1))
    cv2.imwrite(str(args.out / "frames.jpg"), np.vstack([np.hstack(frames[i : i + 5]) for i in (0, 5)])[::2, ::2])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
