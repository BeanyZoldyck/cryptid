"""Get Gemini Decision 2 slit intervals from native video, without reading labels."""

import argparse
import json
import math
from pathlib import Path

from benchmark_video_gate import BIN_SECONDS, MODEL, PROXY, video_decisions


def questions_for(bins, *, geometry_only=False):
    criterion = (
        "is there a narrow opening bounded by two foreground edges, with background imagery "
        "visible through the opening? Count a strip between two occluding panels even if the "
        "background contents cannot be identified. A single edge or the crop at the video boundary "
        "does not count. Use the rest of the clip to understand the moving foreground."
        if geometry_only else
        "does a narrow gap between two foreground edges reveal part of a human face, "
        "or sweep directly across the place where the video shows that face? "
        "Consider the rest of the clip to recognize the slit and the obscured face. "
        "A single occluding edge, a crop at the frame boundary, or motion blur alone is not a slit."
    )
    return [
        {
            "type": "predicate",
            "name": f"slit_{i}",
            "instructions": (
                f"Between {i * BIN_SECONDS:.1f} and {(i + 1) * BIN_SECONDS:.1f} seconds, "
                f"{criterion}"
            ),
        }
        for i in range(bins)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--proxy-script", default=PROXY, type=Path)
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--geometry-only", action="store_true", help="ask about the slit without requiring a visible face")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    results = []
    for dataset in args.datasets:
        for clip in json.loads((dataset / "manifest.json").read_text())["videos"]:
            source = dataset / clip["file"]
            if args.clips and source.stem not in args.clips:
                continue
            bins = math.ceil(clip["frames"] / clip["fps"] / BIN_SECONDS)
            proxy = args.work / f"{dataset.name}-{source.stem}.mp4"
            questions = questions_for(bins, geometry_only=args.geometry_only)
            _, probabilities = video_decisions(source, proxy, bins, args.proxy_script, questions=questions)
            results.append({"dataset": dataset.name, "clip": source.stem, "probabilities": probabilities})
            print(dataset.name, source.stem, probabilities, flush=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump({"model": MODEL, "bin_seconds": BIN_SECONDS, "geometry_only": args.geometry_only, "clips": results},
                  output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
