"""Run tiled single-class YOLOv8 ONNX face models on AETHERFORGE."""

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REMOTE = Path("/home/oem/magichour/c2v/astra/codex/tools/gpu/remote.py")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
SIZE = 640


def submit(args):
    hub = Path("/content/hub")
    worker = json.loads((hub / "worker_seen").read_text())
    if time.time() - worker["t"] > 15 and not any((hub / "running").glob("*.json")):
        raise RuntimeError("AETHERFORGE has not polled the hub recently; start its worker before submitting.")

    root = Path("/content") / "codex"
    root.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="cryptid-", dir=root))
    here = Path(__file__).resolve()
    shutil.copyfile(here, job / here.name)
    package = job / "cryptid"
    package.mkdir()
    for name in ("tiles.py", "temporal.py"):
        shutil.copyfile(here.parents[1] / "src" / "cryptid" / name, package / name)

    command = [sys.executable, str(REMOTE), "python", "-u", here.name, "--worker", "--dataset", args.dataset]
    for folder, option, paths in (("models", "--model", args.model), ("inputs", "--input", args.input)):
        (job / folder).mkdir()
        for path in paths:
            staged = Path(folder) / path.name
            shutil.copyfile(path, job / staged)
            command.extend((option, staged.as_posix()))
    if args.frames:
        shutil.copyfile(args.frames, job / "frames.json")
        command.extend(("--frames", "frames.json"))
    if args.runtime:
        shutil.copytree(args.runtime, job / "runtime")
        command.extend(("--runtime", "runtime"))
    references = runpy.run_path(str(REMOTE))["refs"]
    for path in job.rglob("*"):
        if path.suffix in (".py", ".sh", ".json", ".txt", ".md") and path.is_file() and path.stat().st_size < 1_000_000:
            if any(not Path(ref).is_relative_to(job) for ref in references(path.read_text(errors="replace"))):
                raise ValueError(f"Staged file references a path outside the job directory: {path}")
    print(f"AETHERFORGE job directory: {job}", flush=True)
    subprocess.run(command, cwd=job, env={}, check=True)
    results = job / "results"
    receipt = json.loads((results / "checksums.json").read_text())
    for model in args.model:
        name = f"{model.stem}.jsonl"
        if receipt.get(name) != checksum(results / name):
            raise RuntimeError(f"Synced prediction checksum mismatch: {name}")
    print(f"Prediction JSONL: {job / 'results'}")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gpu_session(path, ort, np):
    provider = "DmlExecutionProvider"
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
    if provider not in session.get_providers():
        raise RuntimeError(f"{path}: DirectML session creation failed")
    session.disable_fallback()
    session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, SIZE, SIZE), np.float32)})
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text(encoding="utf-8"))
    profile.unlink()
    gpu_nodes = sum(event.get("args", {}).get("provider") == provider for event in events)
    if not gpu_nodes:
        raise RuntimeError(f"{path}: no inference nodes ran on DirectML")
    print(f"{path.name}: {gpu_nodes} profiled nodes on DirectML", flush=True)
    return session


def predictor(session, cv2, np):
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 3, SIZE, SIZE]:
        raise ValueError("expected a static [1, 3, 640, 640] YOLOv8 input")
    name = inputs[0].name
    output = session.run(None, {name: np.zeros((1, 3, SIZE, SIZE), np.float32)})[0]
    if output.ndim != 3 or output.shape[:2] != (1, 5):
        raise ValueError(f"expected raw YOLOv8 face output [1, 5, N], got {output.shape}")

    def predict(frame):
        height, width = frame.shape[:2]
        scale = SIZE / max(height, width)
        resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        rh, rw = resized.shape[:2]
        top, left = (SIZE - rh) // 2, (SIZE - rw) // 2
        padded = cv2.copyMakeBorder(resized, top, SIZE - rh - top, left, SIZE - rw - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True)
        output = session.run(None, {name: blob})[0][0].T
        selected = output[output[:, 4] > 0.05]
        centers, sizes = selected[:, :2], selected[:, 2:4]
        corners = np.column_stack((centers - sizes / 2, centers + sizes / 2))
        scores = selected[:, 4].tolist()
        keep = cv2.dnn.NMSBoxes(np.column_stack((corners[:, :2], sizes)).tolist(), scores, 0.05, 0.7, top_k=0)
        if len(keep) == 0:
            return []
        keep = np.asarray(keep).reshape(-1)[:300]
        boxes = (corners[keep] - (left, top, left, top)) / scale
        boxes = np.clip(boxes, 0, (width, height, width, height))
        return np.column_stack((boxes, selected[keep, 4])).tolist()

    return predict


def prediction_rows(path, predict, dataset, selected, cv2):
    if path.suffix.lower() in IMAGE_SUFFIXES:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not read {path}")
        yield {"image": path.name, "boxes": predict(frame)}
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {path}")
    seen = 0
    last = None if selected is None else max(selected)
    expected = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if selected is None or seen in selected:
                yield {"dataset": dataset, "clip": path.stem, "frame": seen, "boxes": predict(frame)}
            seen += 1
            if last is not None and seen > last:
                break
    finally:
        cap.release()
    if seen == 0 or (last is not None and last >= seen) or (last is None and expected > 0 and expected != seen):
        raise ValueError(f"{path}: could not decode all requested frames")


def worker(args):
    import cv2
    import numpy as np

    from cryptid.tiles import tiled_detections

    if args.runtime:
        sys.path.insert(0, str(args.runtime.resolve()))
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError("Stage an approved Windows ONNX Runtime DirectML bundle using --runtime.") from e
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime does not expose DirectML. CPU inference is disabled for this runner.")
    plan = json.loads(args.frames.read_text())[args.dataset] if args.frames else None
    results = Path("results")
    results.mkdir()
    receipt = {}
    for model in args.model:
        inference = predictor(gpu_session(model, ort, np), cv2, np)

        def predict(frame):
            return tiled_detections(frame, lambda batch, _zoom: [inference(tile) for tile in batch])

        output = results / f"{model.stem}.jsonl"
        temporary = output.with_suffix(".part")
        with temporary.open("x", encoding="utf-8") as dest:
            for source in args.input:
                selected = None if plan is None else set(plan[source.stem])
                if selected is not None and (not selected or any(type(i) is not int or i < 0 for i in selected)):
                    raise ValueError(f"{source}: expected nonnegative frame indices")
                count = 0
                for row in prediction_rows(source, predict, args.dataset, selected, cv2):
                    dest.write(json.dumps(row, allow_nan=False) + "\n")
                    count += 1
                print(f"{model.stem}: {source.name}, {count} records", flush=True)
        temporary.rename(output)
        receipt[output.name] = checksum(output)
    (results / "checksums.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, action="append", required=True, help="static 640px face ONNX; repeatable")
    parser.add_argument("--input", type=Path, action="append", required=True, help="image or video; repeatable")
    parser.add_argument("--dataset", default="aetherforge", help="dataset name for benchmark JSONL")
    parser.add_argument("--frames", type=Path, help="optional dataset → clip → frame indices JSON for videos")
    parser.add_argument("--runtime", type=Path, help="approved Windows DirectML runtime bundle directory")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for paths in (args.model, args.input):
        if len({path.stem.casefold() for path in paths}) != len(paths):
            parser.error("models and inputs must have distinct stems within each group")
        if not all(path.is_file() for path in paths):
            parser.error("all models and inputs must be existing files")
    if args.frames and any(path.suffix.lower() in IMAGE_SUFFIXES for path in args.input):
        parser.error("--frames is for video inputs")
    if args.frames and not args.frames.is_file():
        parser.error("--frames must be an existing JSON file")
    if not all(path.suffix.lower() == ".onnx" for path in args.model):
        parser.error("the DirectML runner expects ONNX weights")
    if args.runtime and not args.runtime.is_dir():
        parser.error("--runtime must be a directory")
    if not args.worker:
        staged = args.model + args.input + ([args.frames] if args.frames else [])
        if args.runtime:
            staged += [path for path in args.runtime.rglob("*") if path.is_file()]
        if len(staged) > 5_900 or sum(path.stat().st_size for path in staged) > 7_500_000_000:
            parser.error("submission is too large for a single hub transfer; split the inputs")
    try:
        if args.worker:
            worker(args)
        else:
            submit(args)
    except subprocess.CalledProcessError as e:
        parser.exit(e.returncode, f"AETHERFORGE job exited with status {e.returncode}.\n")
    except (OSError, RuntimeError, ValueError) as e:
        parser.exit(1, f"{e}\n")


if __name__ == "__main__":
    main()
