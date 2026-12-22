"""Convert annotated OTB frame archives to the benchmark clip format."""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from cryptid.geometry import visible_fraction


def build_clip(root, archive):
    with ZipFile(archive) as images:
        labels_in_zip = [Path(path) for path in images.namelist()
                         if len(Path(path).parts) == 2 and Path(path).name == "groundtruth_rect.txt"]
        if len(labels_in_zip) != 1 or labels_in_zip[0].parts[0] in (".", "..", "/"):
            raise ValueError(f"{archive} must contain one OTB sequence directory")
        label_path = labels_in_zip[0]
        name = label_path.parent.name
        source = root / "video" / f"{name}.mp4"
        if source.exists():
            raise ValueError(f"{source} already exists")
        rows = images.read(label_path.as_posix()).decode().strip().splitlines()
        if not rows:
            raise ValueError(f"No annotations in {name}")
        annotations = []
        writer = None
        try:
            for index, line in enumerate(rows, 300 if name == "David" else 1):
                x, y, w, h = map(int, re.split(r"[\s,]+", line.strip()))
                box = [x - 1, y - 1, w, h]  # OTB MATLAB pixel coordinates are one-based.
                raw = images.read(f"{name}/img/{index:04d}.jpg")
                frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Invalid image {name}/{index}")
                if writer is None:
                    height, width = frame.shape[:2]
                    if width % 2 or height % 2:
                        raise ValueError(f"Cannot encode odd-sized frames in {name} without altering the labels")
                    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
                    if not writer.isOpened():
                        raise ValueError(f"Could not encode {source}")
                if frame.shape[:2] != (height, width):
                    raise ValueError(f"Changing image dimensions in {name}")
                writer.write(frame)
                face = {"box": box, "target": True, "invalid": w <= 0 or h <= 0,
                        "visible_fraction": visible_fraction(box, [], width, height) if w > 0 and h > 0 else 0}
                annotations.append({"faces": [face], "occluders": [], "original_frame": index})
        finally:
            if writer is not None:
                writer.release()
    labels = source.with_suffix(".json")
    labels.write_text(json.dumps({"frames": annotations}))
    return {"file": str(source.relative_to(root)), "annotations": str(labels.relative_to(root)),
            "kind": "real-tracking", "source": name, "fps": 30, "width": width,
            "height": height, "frames": len(annotations)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path, help="OTB archives (e.g. David.zip)")
    parser.add_argument("--out", type=Path, default=Path("data/otb-faces"))
    args = parser.parse_args()
    (args.out / "video").mkdir(parents=True, exist_ok=True)
    clips = [build_clip(args.out, path) for path in args.archives]
    (args.out / "manifest.json").write_text(json.dumps({"videos": clips}, indent=2) + "\n")
    for clip in clips:
        print(f"{clip['source']}: {clip['frames']} annotated frames")


if __name__ == "__main__":
    main()
