"""Create a Cryptid review plan using AETHERFORGE and Gemini Decision 2 via OpenRouter."""

import argparse
import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile
from pathlib import Path

REMOTE = Path("/home/oem/magichour/c2v/astra/codex/tools/gpu/remote.py")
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

    command = [sys.executable, str(REMOTE), "python", "-B", "-u", here.name, "--worker"]
    for option, path in (("--model", args.model), ("--input", args.input)):
        staged = Path(option.removeprefix("--")) / path.name
        (job / staged.parent).mkdir()
        shutil.copyfile(path, job / staged)
        command.extend((option, staged.as_posix()))
    if args.runtime and args.runtime.is_dir():
        shutil.copytree(args.runtime, job / "runtime")
        command.extend(("--runtime", "runtime"))
    elif args.runtime:
        shutil.copyfile(args.runtime, job / "runtime.zip")
        command.extend(("--runtime", "runtime.zip"))
    references = runpy.run_path(str(REMOTE))["refs"]
    for path in job.rglob("*"):
        if path.suffix in (".py", ".sh", ".json", ".txt", ".md") and path.is_file() and path.stat().st_size < 1_000_000:
            if any(not Path(ref).is_relative_to(job) for ref in references(path.read_text(errors="replace"))):
                raise ValueError(f"Staged file references a path outside the job directory: {path}")
    print(f"AETHERFORGE job directory: {job}", flush=True)
    subprocess.run(command, cwd=job, env={}, check=True)
    finish_review(args, job)


def finish_review(args, job):
    results = job / "results"
    review_output = results / "review.json"
    if review_output.exists():
        raise ValueError(f"The job already has a review plan: {review_output}")
    staged_source = job / "input" / args.input.name
    if checksum(staged_source) != checksum(args.input):
        raise ValueError("The input video does not match the video used for the saved GPU predictions.")
    receipt = json.loads((results / "checksums.json").read_text(encoding="utf-8"))
    predictions = results / "faces.jsonl"
    if receipt.get(predictions.name) != checksum(predictions):
        raise RuntimeError("Synced prediction checksum mismatch")
    if args.gd2 and not any((results / name).is_file() for name in ("slit-decisions.json", "gd2-proxy.mp4")):
        remote = [sys.executable, str(REMOTE)]
        subprocess.run([
            *remote, "ffmpeg", "-nostdin", "-n", "-v", "error",
            "-i", (Path("input") / args.input.name).as_posix(), "-vf", "scale=320:-2",
            "-an", "-c:v", "libx264", "-crf", "29", "-movflags", "+faststart", "results/gd2-proxy.mp4",
        ], cwd=job, env={}, check=True)
    try:
        refine_review(args, staged_source, predictions, review_output)
    except RuntimeError:
        print(f"Resume without GPU inference by adding --resume {job}", file=sys.stderr)
        raise
    print(f"Unreviewed plan: {review_output}")


def slit_scores(args, plan, output_dir):
    from benchmark_video_gate import BIN_SECONDS, LEGACY_MODEL, MODEL, proxy_decisions
    from scan_slits import questions_for

    count = len(plan["frames"])
    fps = plan["fps"]
    bins = math.ceil(count / fps / BIN_SECONDS)
    decision_path = output_dir / "slit-decisions.json"
    if args.gd2 and not decision_path.is_file():
        result, probabilities = proxy_decisions(output_dir / "gd2-proxy.mp4", questions_for(bins))
        decision = {"model": MODEL, "bin_seconds": BIN_SECONDS,
                    "provider": result.get("provider"), "usage": result["usage"],
                    "clips": [{"clip": args.input.stem, "probabilities": probabilities}]}
        with decision_path.open("x", encoding="utf-8") as file:
            json.dump(decision, file, indent=2)
            file.write("\n")
    else:
        decision = json.loads((args.slit_decisions or decision_path).read_text(encoding="utf-8"))
        if decision["model"] not in (MODEL, LEGACY_MODEL) or decision["bin_seconds"] != BIN_SECONDS:
            raise ValueError("Expected Gemini Decision 2 decisions in half-second intervals")
        matches = [row["probabilities"] for row in decision["clips"] if row["clip"] == args.input.stem]
        if len(matches) != 1:
            raise ValueError("Slit decisions must contain exactly one matching source clip")
        probabilities = matches[0]
    if len(probabilities) != bins or not all(
        type(p) in (int, float) and 0 <= p <= 1 for p in probabilities
    ):
        raise ValueError("Expected one slit probability per half-second interval")
    return [probabilities[int(i / fps / BIN_SECONDS)] for i in range(count)]


def refine_review(args, source, predictions, output):
    from cv2 import CAP_PROP_FPS, COLOR_BGR2GRAY, cvtColor

    from cryptid.pose import add_pose_masks
    from cryptid.registration import extend_boundaries, register_masks
    from cryptid.slit_padding import slit_padding
    from cryptid.tile_gaps import bracketed_partial_masks, direct_gap_masks
    from cryptid.tracking import add_whole_head_masks, detection_anchors, track_masks
    from redact_reviewed import clip_proposals, frame_digest, frames, video

    rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    entries, images = [], []
    with video(source) as capture:
        fps = capture.get(CAP_PROP_FPS)
        for frame in frames(capture):
            entries.append({"sha256": frame_digest(frame), "reviewed": False})
            images.append(cvtColor(frame, COLOR_BGR2GRAY))
    if not images or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a nonempty source video with a positive frame rate")
    if [row["frame"] for row in rows] != list(range(len(entries))):
        raise ValueError("Detector output must describe the same complete video")
    shape = images[0].shape
    if any(image.shape != shape for image in images):
        raise ValueError("Changing frame dimensions are unsupported")
    plan = {"version": 1, "height": shape[0], "width": shape[1], "fps": fps, "frames": entries}

    boxes = {row["frame"]: row["boxes"] for row in rows}
    primary = {"default_threshold": 0.25, "frames": list(boxes.values())}
    if args.ego_anchors:
        primary = json.loads(args.ego_anchors.read_text(encoding="utf-8"))
        if len(primary["frames"]) != len(entries):
            raise ValueError("EgoBlur anchor file does not match the source frame count")
    heads = clip_proposals(source, args.head_anchors)
    anchors = detection_anchors(primary, clip_proposals(source, args.dsfd_anchors), heads)
    masks = add_whole_head_masks(track_masks(images, anchors), heads, shape)
    if args.pose_anchors:
        masks = add_pose_masks(masks, clip_proposals(source, args.pose_anchors), shape)
    masks = register_masks(images, anchors, masks, shape)
    masks = extend_boundaries(images, anchors, masks, shape)
    direct = direct_gap_masks(masks, boxes, shape, threshold=0.25)
    refined = bracketed_partial_masks(images, direct, boxes, shape)
    if args.gd2 or args.slit_decisions:
        scores = slit_scores(args, plan, output.parent)
        padded = slit_padding(images, anchors, refined, scores, shape, fps=fps)
        added = sum(before != after for before, after in zip(refined, padded, strict=True))
        print(f"GD2 proportional slit padding added masks on {added} frames.", flush=True)
        refined = padded
    for entry, mask in zip(entries, refined, strict=True):
        entry["boxes"] = mask
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".review-") as temp:
        staged = Path(temp) / output.name
        staged.write_text(json.dumps(plan, allow_nan=False) + "\n", encoding="utf-8")
        output.hardlink_to(staged)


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


def prediction_rows(path, predict, cv2):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {path}")
    seen = 0
    expected = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield {"frame": seen, "boxes": predict(frame)}
            seen += 1
    finally:
        cap.release()
    if seen == 0 or (expected > 0 and expected != seen):
        raise ValueError(f"{path}: could not decode the complete video")


def worker(args):
    import cv2
    import numpy as np

    from cryptid.tiles import tiled_detections

    if args.runtime:
        runtime = args.runtime
        if runtime.is_file():
            runtime = Path("directml-runtime")
            runtime.mkdir()
            with ZipFile(args.runtime) as bundle:
                bundle.extractall(runtime)
            # The hub should sync inference results, rather than re-upload the extracted dependencies.
            for file in runtime.rglob("*"):
                if file.is_file():
                    os.utime(file, (946684800, 946684800))
        sys.path.insert(0, str(runtime.resolve()))
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError("Stage an approved Windows ONNX Runtime DirectML bundle using --runtime.") from e
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime does not expose DirectML. CPU inference is disabled for this runner.")
    results = Path("results")
    results.mkdir()
    inference = predictor(gpu_session(args.model, ort, np), cv2, np)

    def predict(frame):
        return tiled_detections(frame, lambda batch, _zoom: [inference(tile) for tile in batch])

    output = results / "faces.jsonl"
    temporary = output.with_suffix(".part")
    with temporary.open("x", encoding="utf-8") as dest:
        for row in prediction_rows(args.input, predict, cv2):
            dest.write(json.dumps(row, allow_nan=False) + "\n")
            if (row["frame"] + 1) % 30 == 0:
                print(f"{row['frame'] + 1} frames processed", flush=True)
    temporary.rename(output)
    receipt = {output.name: checksum(output)}
    (results / "checksums.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        help="latest occlusion-trained static 640px face ONNX")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="source video")
    source.add_argument("--demo", action="store_true", help="run slit_00 with saved GD2 decisions; no cloud call")
    parser.add_argument("--runtime", type=Path, help="approved Windows DirectML bundle directory or ZIP")
    parser.add_argument("--resume", type=Path, help="reuse a job directory with verified GPU predictions")
    decisions = parser.add_mutually_exclusive_group()
    decisions.add_argument("--gd2", action="store_true", help=argparse.SUPPRESS)
    decisions.add_argument("--offline", dest="gd2", action="store_false", help="skip OpenRouter and use local detections")
    decisions.add_argument("--slit-decisions", type=Path, help="existing Gemini Decision 2 slit decisions JSON")
    parser.set_defaults(gd2=None)
    parser.add_argument("--ego-anchors", type=Path, help="saved full-frame EgoBlur detections")
    parser.add_argument("--dsfd-anchors", type=Path, help="saved full-frame DSFD detections JSONL")
    parser.add_argument("--head-anchors", type=Path, help="saved full-frame head detections JSONL")
    parser.add_argument("--pose-anchors", type=Path, help="saved pose-derived mask proposals JSONL")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    here = Path(__file__).resolve().parents[1]
    if args.demo:
        if args.gd2 or args.worker:
            parser.error("--demo uses saved decisions and cannot be combined with --gd2 or --worker")
        data = here / "data"
        artifacts = data / "partial-face" / "aetherforge"
        detection = here / "benchmarks" / "egoblur-gen2" / "slit-v0" / "detections"
        args.input = data / "slit-v0" / "video" / "slit_00.mp4"
        args.slit_decisions = artifacts / "slit_00-gd2.json"
        args.ego_anchors = detection / "slit_00.json"
        args.dsfd_anchors = data / "reviewed-redaction" / "dsfd-tracking.jsonl"
        args.head_anchors = data / "reviewed-redaction" / "head-tracking.jsonl"
        args.pose_anchors = data / "reviewed-redaction" / "pose-all.jsonl"
    if args.gd2 is None:
        args.gd2 = not (args.worker or args.slit_decisions)
    if not args.worker and not args.resume and not args.runtime:
        runtime = Path("/content") / "codex" / "cryptid-directml-1.24.4" / "directml-win-cp313.zip"
        if runtime.is_file():
            args.runtime = runtime
    if not args.model:
        args.model = here / "data" / "partial-face" / "occlusion-trained.onnx"
    if not args.input.is_file():
        parser.error(f"source video not found: {args.input}")
    if not args.resume and (not args.model.is_file() or args.model.suffix.lower() != ".onnx"):
        parser.error(f"occlusion-trained ONNX model not found: {args.model}")
    if args.runtime and not (args.runtime.is_dir() or (args.runtime.is_file() and args.runtime.suffix == ".zip")):
        parser.error("--runtime must be a directory or ZIP")
    if not args.worker:
        if args.resume and not args.resume.is_dir():
            parser.error(f"job directory not found: {args.resume}")
        auxiliary = (args.ego_anchors, args.dsfd_anchors, args.head_anchors, args.pose_anchors, args.slit_decisions)
        if any(path and not path.is_file() for path in auxiliary):
            parser.error("all supplied decision and anchor files must exist")
        if not args.resume:
            staged = [args.model, args.input]
            if args.runtime and args.runtime.is_dir():
                staged += [path for path in args.runtime.rglob("*") if path.is_file()]
            elif args.runtime:
                staged.append(args.runtime)
            if len(staged) > 5_900 or sum(path.stat().st_size for path in staged) > 7_500_000_000:
                parser.error("submission is too large for a single hub transfer; split the inputs")
    try:
        if args.gd2 and not (args.resume and (args.resume / "results/slit-decisions.json").is_file()):
            from benchmark_video_gate import require_openrouter_key

            require_openrouter_key()
        if args.worker:
            worker(args)
        elif args.resume:
            finish_review(args, args.resume.resolve())
        else:
            submit(args)
    except subprocess.CalledProcessError as e:
        parser.exit(e.returncode, f"AETHERFORGE job exited with status {e.returncode}.\n")
    except (OSError, RuntimeError, ValueError) as e:
        parser.exit(1, f"{e}\n")


if __name__ == "__main__":
    main()
