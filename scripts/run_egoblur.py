"""Run EgoBlur Gen2's face detector over the faces-v0 clips and save raw detections.

Runs wherever the `egoblur` package and a GPU are (Python 3.10-3.12):

    uv venv -p 3.12 .venv-egoblur && uv pip install -p .venv-egoblur egoblur
    .venv-egoblur/bin/python scripts/run_egoblur.py --model ego_blur_face_gen2.jit

Uses Meta's own EgoblurDetector (same resize, NMS and scripted model as the
`egoblur-gen2` CLI) but keeps every detection scoring at least --keep-threshold, with
its score, so the renderer can apply EgoBlur's default threshold (0.674 for
camera-rgb) or any other afterwards.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gen2.script.constants import FACE_THRESHOLDS_GEN2, RESIZE_MAX_GEN2, RESIZE_MIN_GEN2
from gen2.script.detectron2.export.torchscript_patch import patch_instances
from gen2.script.predictor import PATCH_INSTANCES_FIELDS, ClassID, EgoblurDetector


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--model", type=Path, required=True, help="ego_blur_face_gen2.jit")
    ap.add_argument("--keep-threshold", type=float, default=0.05)
    ap.add_argument("--nms", type=float, default=0.5, help="egoblur-gen2 CLI default")
    args = ap.parse_args()

    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    detector = EgoblurDetector(
        model_path=str(args.model),
        device=device,
        detection_class=ClassID.FACE,
        score_threshold=args.keep_threshold,
        nms_iou_threshold=args.nms,
        resize_aug={"min_size_test": RESIZE_MIN_GEN2, "max_size_test": RESIZE_MAX_GEN2},
    )
    manifest = json.loads((args.data / "manifest.json").read_text())
    out_dir = args.data / "egoblur"
    out_dir.mkdir(exist_ok=True)
    print(f"device={device} ({torch.cuda.get_device_name() if device != 'cpu' else 'cpu'})")

    for clip in manifest["videos"]:
        frames = read_frames(args.data / clip["file"])
        detections = []
        start = time.time()
        with patch_instances(fields=PATCH_INSTANCES_FIELDS):
            for frame in frames:
                tensor = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))).to(device)
                img, orig_hw, input_hw = detector.pre_process(tensor.unsqueeze(0))
                preds = detector.inference(img)
                boxes, scores = detector._post_process(preds, input_hw, orig_hw)
                detections.append([[*map(float, b), float(s)] for b, s in zip(boxes[0], scores[0])])
        name = Path(clip["file"]).stem
        (out_dir / f"{name}.json").write_text(json.dumps({
            "model": args.model.name,
            "device": device,
            "default_threshold": FACE_THRESHOLDS_GEN2["camera-rgb"],
            "keep_threshold": args.keep_threshold,
            "nms_iou_threshold": args.nms,
            "box_format": "x1, y1, x2, y2, score",
            "frames": detections,
        }))
        print(f"{name}: {len(frames)} frames in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
