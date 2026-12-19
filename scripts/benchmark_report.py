"""Score a method's saved detections on every dataset and write a committed benchmark.

Each frame's target face is put in a category by how much of it is visible:
  major       2-50% visible (barely any of the face shows)
  minor       50-95% visible (most of it shows, but part is covered)
  unoccluded  95% or more visible
Frames where the face is fully hidden (under 2%) are skipped. A frame is *undetected* when no
detection above threshold is centred on the face, and *mostly exposed* when more than half of
the visible face is left unblurred (which can also happen when the face is detected, because
EgoBlur blurs only an ellipse inside a box that may be tighter than the face).

Writes benchmarks/<method>/: frames.csv (one row per scored frame), detections/ (the raw
detections, so the scores can be recomputed), attack/ (reconstruction-attack summaries)
and README.md (the tables). Only numbers are written, no images, so this can be committed
even though the WIDER-derived clips themselves cannot.
"""

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from cryptid import geometry as geo
from cryptid.egoblur import egoblur_blur, read_frames

CATEGORIES = (("major", 0.02, 0.5), ("minor", 0.5, 0.95), ("unoccluded", 0.95, 1.01))


def category(visible):
    return next((name for name, lo, hi in CATEGORIES if lo <= visible < hi), None)


def score_dataset(data: Path, method: str):
    manifest = json.loads((data / "manifest.json").read_text())
    rows = []
    for clip in manifest["videos"]:
        name = Path(clip["file"]).stem
        det = json.loads((data / method / f"{name}.json").read_text())
        ann = json.loads((data / clip["annotations"]).read_text())["frames"]
        for t, (frame, a, d) in enumerate(zip(read_frames(data / clip["file"]), ann, det["frames"])):
            target = next((f for f in a["faces"] if f["target"]), None)
            if target is None or category(target["visible_fraction"]) is None:
                continue
            H, W = frame.shape[:2]
            _, blurred = egoblur_blur(frame, [b[:4] for b in d if b[4] > det["default_threshold"]])
            visible = geo.visible_mask_frame(target["box"], a["occluders"], W, H)
            if not visible.any():
                continue
            x, y, w, h = target["box"]
            overlapping = [b[4] for b in d if b[0] < x + w and b[2] > x and b[1] < y + h and b[3] > y]
            # Detected: a detection above threshold whose centre falls on the face.
            detected = any(b[4] > det["default_threshold"] and x <= (b[0] + b[2]) / 2 <= x + w
                           and y <= (b[1] + b[3]) / 2 <= y + h for b in d)
            exposed = float((visible & ~blurred).sum() / visible.sum())
            rows.append({
                "dataset": data.name, "kind": clip["kind"], "clip": name, "frame": t,
                "visible": round(target["visible_fraction"], 4),
                "category": category(target["visible_fraction"]),
                "best_score": round(max(overlapping, default=0.0), 4),
                "exposed": round(exposed, 4),
                "undetected": int(not detected),
                "missed": int(exposed > 0.5),
            })
        print(f"scored {data.name}/{name}", flush=True)
    return rows


def table(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    order = {name: i for i, (name, _, _) in enumerate(CATEGORIES)}
    lines = [f"| {' | '.join(keys)} | frames | undetected | mostly exposed | mean exposed | mean best score |",
             "|" + "---|" * (len(keys) + 5)]
    for key in sorted(groups, key=lambda k: tuple(order.get(v, v) for v in k)):
        g = groups[key]
        undetected = sum(r["undetected"] for r in g)
        missed = sum(r["missed"] for r in g)
        lines.append(f"| {' | '.join(map(str, key))} | {len(g)} | {undetected} ({undetected / len(g):.0%}) | "
                     f"{missed} ({missed / len(g):.0%}) | {np.mean([r['exposed'] for r in g]):.0%} | "
                     f"{np.mean([r['best_score'] for r in g]):.2f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", type=Path, help="e.g. data/faces-v0 data/peek4-v0")
    ap.add_argument("--method", default="egoblur", help="detections folder inside each dataset")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/egoblur-gen2"))
    args = ap.parse_args()

    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    attack_lines = ["| dataset | clip | best single frame | stitched | before first blur |", "|---|---|---|---|---|"]
    for data in args.datasets:
        rows.extend(score_dataset(data, args.method))
        dest = args.out / data.name
        shutil.copytree(data / args.method, dest / "detections", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("render", "report.md", "*.log"))
        summary = data / "attack" / "summary.json"
        if summary.exists():
            (dest / "attack").mkdir(parents=True, exist_ok=True)
            shutil.copy(summary, dest / "attack" / "summary.json")
            for s in json.loads(summary.read_text()):
                attack_lines.append(f"| {data.name} | {s['clip']} | {s['best_single_frame']:.0%} | "
                                    f"{s['all_frames']:.0%} | {s['before_first_blur']:.0%} |")

    with open(args.out / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    readme = [
        f"# Benchmark: {args.out.name}",
        "",
        "Generated by `scripts/benchmark_report.py`. Categories by visible share of the target face:",
        "major 2-50%, minor 50-95%, unoccluded 95% or more. *Undetected* = no detection above threshold",
        "centred on the face. *Mostly exposed* = more than half of the visible face left unblurred.",
        "*Exposed* = share of the visible face left unblurred. *Best score* = highest detection score on",
        "the face, threshold or not.",
        "",
        "## By category",
        "",
        table(rows, ["category"]),
        "",
        "## By dataset and category",
        "",
        table(rows, ["dataset", "category"]),
        "",
        "## By clip kind and category",
        "",
        table(rows, ["dataset", "kind", "category"]),
        "",
        "## Reconstruction attack (stitching leaked pixels across frames)",
        "",
        "Share of the face box recovered.",
        "",
        *attack_lines,
        "",
    ]
    (args.out / "README.md").write_text("\n".join(readme))
    print("\n".join(readme[7:12]))


if __name__ == "__main__":
    main()
