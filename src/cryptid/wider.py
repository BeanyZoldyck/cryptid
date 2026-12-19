"""Read WIDER FACE annotations and images straight from the release zips."""

import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

GT_MEMBER = "wider_face_split/wider_face_val_bbx_gt.txt"


@dataclass(frozen=True)
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h; for occluded faces, the annotator's estimate of the full face
    blur: int  # 0 clear, 1 normal, 2 heavy
    occlusion: int  # 0 none, 1 partial, 2 heavy
    pose: int  # 0 typical, 1 atypical
    invalid: bool


@dataclass(frozen=True)
class Record:
    path: str  # relative to WIDER_val/images/
    faces: tuple[Face, ...]

    @property
    def event(self) -> str:
        return self.path.split("/", 1)[0]


def is_clean(face: Face, min_side: int) -> bool:
    return (
        not face.invalid
        and face.occlusion == 0
        and face.blur < 2
        and face.pose == 0
        and min(face.box[2:]) >= min_side
    )


def target_face(rec: Record, min_side: int) -> int:
    """Index of the largest clean face: the face a synthetic occluder or clip is built around."""
    clean = [i for i, f in enumerate(rec.faces) if is_clean(f, min_side)]
    return max(clean, key=lambda i: rec.faces[i].box[2] * rec.faces[i].box[3])


def read_annotations(split_zip: Path) -> list[Record]:
    with zipfile.ZipFile(split_zip) as zf:
        lines = zf.read(GT_MEMBER).decode().splitlines()
    records = []
    i = 0
    while i < len(lines):
        path = lines[i].strip()
        n = int(lines[i + 1])
        rows = lines[i + 2 : i + 2 + max(n, 1)]
        i += 2 + max(n, 1)
        faces = []
        for row in rows[:n]:
            x, y, w, h, blur, _expr, _illum, invalid, occ, pose = map(int, row.split())
            faces.append(Face((x, y, w, h), blur, occ, pose, bool(invalid)))
        records.append(Record(path, tuple(faces)))
    return records


class ImageReader:
    def __init__(self, images_zip: Path):
        self._zf = zipfile.ZipFile(images_zip)

    def read(self, path: str) -> np.ndarray:
        data = np.frombuffer(self._zf.read(f"WIDER_val/images/{path}"), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
