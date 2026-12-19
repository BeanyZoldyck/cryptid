"""Search for minor occlusions that fool EgoBlur Gen2.

  prepare  (local)  pick faces from faces-v0's clean images, crop a 640x360 frame around each,
                    and find eye/nose/mouth landmarks with YuNet
  run      (GPU)    for each face, score the clean crop and N random minor occlusions
                    (cryptid.occluders: 50-95% of the face visible) with EgoBlur
  report   (local)  tabulate which occlusions fool it, rebuild those frames from their seeds,
                    and save the results under benchmarks/

A frame fools EgoBlur when no detection above its threshold is centred on the face.
"""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cryptid import occluders

OUT_W, OUT_H = 640, 360
YUNET = Path("data/models/face_detection_yunet_2023mar.onnx")


def prepare(args):
    manifest = json.loads((args.faces / "manifest.json").read_text())
    rng = random.Random(0)
    clean = [im for im in manifest["images"] if im["split"] == "clean" and im["width"] >= OUT_W and im["height"] >= OUT_H]
    rng.shuffle(clean)
    out_dir = args.data / "faces"
    out_dir.mkdir(parents=True, exist_ok=True)
    faces = []
    for im in clean:
        target = next(f for f in im["faces"] if f["target"])
        x, y, w, h = target["box"]
        if not 70 <= w <= 220:
            continue
        img = cv2.imread(str(args.faces / im["file"]))
        H, W = img.shape[:2]
        cx = min(max(x + w / 2 + rng.uniform(-0.15, 0.15) * OUT_W, OUT_W / 2), W - OUT_W / 2)
        cy = min(max(y + h / 2 + rng.uniform(-0.1, 0.1) * OUT_H, OUT_H / 2), H - OUT_H / 2)
        x0, y0 = int(round(cx - OUT_W / 2)), int(round(cy - OUT_H / 2))
        crop = img[y0 : y0 + OUT_H, x0 : x0 + OUT_W]
        box = [x - x0, y - y0, w, h]
        if box[0] < 0 or box[1] < 0 or box[0] + w > OUT_W or box[1] + h > OUT_H:
            continue
        detector = cv2.FaceDetectorYN.create(str(YUNET), "", (OUT_W, OUT_H), 0.5)
        found = detector.detect(crop)[1]
        landmarks, source = occluders.default_landmarks(box), "default"
        for row in [] if found is None else found:
            fx, fy, fw, fh = row[:4]
            if box[0] <= fx + fw / 2 <= box[0] + w and box[1] <= fy + fh / 2 <= box[1] + h:
                landmarks, source = [(float(row[4 + 2 * k]), float(row[5 + 2 * k])) for k in range(5)], "yunet"
                break
        name = f"face_{len(faces):02d}"
        cv2.imwrite(str(out_dir / f"{name}.png"), crop)
        faces.append({"name": name, "file": f"faces/{name}.png", "source": im["source"], "box": box,
                      "landmarks": [[round(a, 1), round(b, 1)] for a, b in landmarks], "landmarks_from": source})
        if len(faces) == args.n_faces:
            break
    (args.data / "faces.json").write_text(json.dumps(faces, indent=1))
    print(f"prepared {len(faces)} faces ({sum(f['landmarks_from'] == 'yunet' for f in faces)} with YuNet landmarks)")


def make_detector(args):
    """EgoBlur Gen2 scoring function: image -> best score of a detection centred on `box`."""
    import torch
    from gen2.script.constants import FACE_THRESHOLDS_GEN2, RESIZE_MAX_GEN2, RESIZE_MIN_GEN2
    from gen2.script.detectron2.export.torchscript_patch import patch_instances
    from gen2.script.predictor import PATCH_INSTANCES_FIELDS, ClassID, EgoblurDetector

    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    detector = EgoblurDetector(model_path=str(args.model), device=device, detection_class=ClassID.FACE,
                               score_threshold=0.05, nms_iou_threshold=0.5,
                               resize_aug={"min_size_test": RESIZE_MIN_GEN2, "max_size_test": RESIZE_MAX_GEN2})
    threshold = FACE_THRESHOLDS_GEN2["camera-rgb"]

    def detect(img):
        tensor = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).to(device)
        batch, orig_hw, input_hw = detector.pre_process(tensor.unsqueeze(0))
        boxes, scores = detector._post_process(detector.inference(batch), input_hw, orig_hw)
        return [[*map(float, b), float(s)] for b, s in zip(boxes[0], scores[0])]

    def face_score(img, box):
        with patch_instances(fields=PATCH_INSTANCES_FIELDS):
            dets = detect(img)
        x, y, w, h = box
        return max((d[4] for d in dets if x <= (d[0] + d[2]) / 2 <= x + w and y <= (d[1] + d[3]) / 2 <= y + h), default=0.0)

    return face_score, threshold


def run(args):
    face_score, threshold = make_detector(args)
    faces = json.loads((args.data / "faces.json").read_text())
    out = open(args.data / "results.jsonl", "w")
    start = time.time()
    for fi, face in enumerate(faces):
        img = cv2.imread(str(args.data / face["file"]))
        landmarks = [tuple(p) for p in face["landmarks"]]
        out.write(json.dumps({"face": face["name"], "seed": None, "family": "clean", "visible": 1.0,
                              "score": face_score(img, face["box"]), "threshold": threshold}) + "\n")
        for i in range(args.n):
            cand = occluders.candidate(img, face["box"], landmarks, seed=fi * 100000 + i)
            if cand is None:
                continue
            occluded, rec = cand
            rec.pop("polys")
            rec.update(face=face["name"], score=face_score(occluded, face["box"]), threshold=threshold)
            out.write(json.dumps(rec) + "\n")
        out.flush()
        print(f"{face['name']}: done [{time.time() - start:.0f}s]", flush=True)
    out.close()


def control(args):
    """Score each motion-blurred candidate's twin: the same blur on the face with no occluder."""
    face_score, threshold = make_detector(args)
    faces = {f["name"]: f for f in json.loads((args.data / "faces.json").read_text())}
    rows = [json.loads(line) for line in open(args.data / "results.jsonl")]
    out = open(args.data / "control.jsonl", "w")
    start = time.time()
    for k, r in enumerate(r for r in rows if r.get("motion_blur_px", 0) > 0):
        face = faces[r["face"]]
        img = cv2.imread(str(args.data / face["file"]))
        _, rec = occluders.candidate(img, face["box"], [tuple(p) for p in face["landmarks"]], seed=r["seed"])
        blurred = occluders.motion_blur(img, rec["motion_blur_px"], rec["motion_blur_deg"])
        out.write(json.dumps({"seed": r["seed"], "face": r["face"], "motion_blur_px": rec["motion_blur_px"],
                              "motion_blur_deg": rec["motion_blur_deg"], "score_blur_only": face_score(blurred, face["box"]),
                              "threshold": threshold}) + "\n")
        if k % 100 == 99:
            out.flush()
            print(f"{k + 1} done [{time.time() - start:.0f}s]", flush=True)
    out.close()


def table(rows, key, thr):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    lines = ["| group | frames | fooled | fooled rate | median score |", "|---|---|---|---|---|"]
    for k in sorted(groups):
        g = groups[k]
        fooled = sum(r["score"] <= thr for r in g)
        lines.append(f"| {k} | {len(g)} | {fooled} | {fooled / len(g):.1%} | {np.median([r['score'] for r in g]):.2f} |")
    return "\n".join(lines)


def report(args):
    faces = {f["name"]: f for f in json.loads((args.data / "faces.json").read_text())}
    rows = [json.loads(line) for line in open(args.data / "results.jsonl")]
    thr = rows[0]["threshold"]
    clean = [r for r in rows if r["family"] == "clean"]
    occl = [r for r in rows if r["family"] != "clean"]
    still = [r for r in occl if r["motion_blur_px"] == 0]
    blurred = [r for r in occl if r["motion_blur_px"] > 0]

    def vis_bucket(r):
        return f"{int(r['visible'] * 10) * 10}-{int(r['visible'] * 10) * 10 + 10}% visible"

    fooled = sorted((r for r in occl if r["score"] <= thr), key=lambda r: r["score"])
    sections = [
        "# EgoBlur Gen2 vs minor occlusions (random search on stills)",
        "",
        "Generated by `scripts/search_minor.py report`. Each frame is one face with one random occluder",
        "(`cryptid/occluders.py`) leaving 50-95% of it visible. *Fooled* = no detection above EgoBlur's",
        f"threshold ({thr}) centred on the face. Seeds in `results.jsonl` rebuild every frame exactly.",
        "",
        f"Clean crops: {len(clean)} faces, {sum(r['score'] <= thr for r in clean)} missed, "
        f"min score {min(r['score'] for r in clean):.2f}.",
        f"Occluded: {len(occl)} frames, {len(fooled)} fooled ({len(fooled) / len(occl):.1%}); "
        f"without motion blur {sum(r['score'] <= thr for r in still)}/{len(still)}, "
        f"with 10-35 px motion blur {sum(r['score'] <= thr for r in blurred)}/{len(blurred)}.",
        "",
        "## No motion blur, by occluder family and colour",
        "",
        table(still, lambda r: f"{r['family']} / {r['color']}", thr),
        "",
        "## No motion blur, by visible share",
        "",
        table(still, vis_bucket, thr),
        "",
        "## With motion blur (10-35 px), by occluder family",
        "",
        table(blurred, lambda r: r["family"], thr),
        "",
        "## By face (no motion blur)",
        "",
        table(still, lambda r: r["face"], thr),
        "",
    ]
    control_file = args.data / "control.jsonl"
    if control_file.exists():
        ctrl = {c["seed"]: c for c in map(json.loads, open(control_file))}
        paired = [(r, ctrl[r["seed"]]) for r in blurred if r["seed"] in ctrl]
        cells = defaultdict(int)
        for r, c in paired:
            cells[(r["score"] <= thr, c["score_blur_only"] <= thr)] += 1
        by_blur = defaultdict(lambda: [0, 0, 0])
        for r, c in paired:
            b = f"{(r['motion_blur_px'] - 10) // 7 * 7 + 10}-{(r['motion_blur_px'] - 10) // 7 * 7 + 16} px"
            by_blur[b][0] += 1
            by_blur[b][1] += c["score_blur_only"] <= thr
            by_blur[b][2] += r["score"] <= thr
        sections += [
            "## Motion blur control (same blur, no occluder)",
            "",
            "Each blurred frame paired with the same face under the identical blur and no occluder.",
            "",
            "| | blur alone detected | blur alone fooled |",
            "|---|---|---|",
            f"| occluded + blur detected | {cells[(False, False)]} | {cells[(False, True)]} |",
            f"| occluded + blur fooled | {cells[(True, False)]} | {cells[(True, True)]} |",
            "",
            f"Fooled only because of the occluder: {cells[(True, False)]} of {len(paired)} "
            f"({cells[(True, False)] / len(paired):.1%}).",
            "",
            "| blur length | frames | blur alone fooled | blur + occluder fooled |",
            "|---|---|---|---|",
            *[f"| {k} | {v[0]} | {v[1]} ({v[1] / v[0]:.0%}) | {v[2]} ({v[2] / v[0]:.0%}) |" for k, v in sorted(by_blur.items(), key=lambda kv: int(kv[0].split('-')[0]))],
            "",
        ]
        (args.bench / "control.jsonl").parent.mkdir(parents=True, exist_ok=True)
        (args.bench / "control.jsonl").write_text(control_file.read_text())
    out_dir = args.bench
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "README.md").write_text("\n".join(sections))
    (out_dir / "results.jsonl").write_text((args.data / "results.jsonl").read_text())
    (out_dir / "faces.json").write_text((args.data / "faces.json").read_text())
    print("\n".join(sections[6:]))

    # Rebuild the fooling frames (still ones first, lowest score first) as contact sheets.
    for label, pool in (("still", [r for r in fooled if r["motion_blur_px"] == 0]),
                        ("motion", [r for r in fooled if r["motion_blur_px"] > 0])):
        tiles = []
        for r in pool[: args.examples]:
            face = faces[r["face"]]
            img = cv2.imread(str(args.data / face["file"]))
            occluded, _ = occluders.candidate(img, face["box"], [tuple(p) for p in face["landmarks"]], seed=r["seed"])
            x, y, w, h = face["box"]
            pad = int(0.6 * max(w, h))
            x0, y0 = max(int(x) - pad, 0), max(int(y) - pad, 0)
            crop = occluded[y0 : int(y + h) + pad, x0 : int(x + w) + pad]
            tile = cv2.resize(crop, (260, int(260 * crop.shape[0] / crop.shape[1])))
            tile = cv2.copyMakeBorder(tile[:300], 0, max(0, 300 - tile[:300].shape[0]) + 40, 0, 0, cv2.BORDER_CONSTANT)
            text = f"{r['family']}/{r['color']} vis {r['visible']:.0%}"
            cv2.putText(tile, text, (4, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            extra = f"  blur {r['motion_blur_px']}px" if r["motion_blur_px"] else ""
            cv2.putText(tile, f"score {r['score']:.2f}{extra}", (4, 334), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 200, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        if tiles:
            while len(tiles) % 6:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)])
            cv2.imwrite(str(args.data / f"fooled_{label}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("prepare", "run", "control", "report"))
    ap.add_argument("--faces", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--data", type=Path, default=Path("data/minor-search"))
    ap.add_argument("--bench", type=Path, default=Path("benchmarks/egoblur-gen2/minor-search"))
    ap.add_argument("--model", type=Path, default=Path("ego_blur_face_gen2.jit"))
    ap.add_argument("--n-faces", type=int, default=16)
    ap.add_argument("-n", type=int, default=200, help="occlusions per face")
    ap.add_argument("--examples", type=int, default=24)
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "control": control, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
