"""Score complete face masking on stress clips and held-out real occlusion stills."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmark_video_gate import BIN_SECONDS, matches
from cryptid.egoblur import egoblur_mask, read_frames
from cryptid.geometry import visible_mask_frame
from cryptid.pose import add_pose_masks
from cryptid.registration import extend_boundaries, register_masks, registration_miss_reason, shot_coordinates
from cryptid.slit_padding import slit_padding
from cryptid.temporal import overlap, pad_boxes, select_boxes
from cryptid.tile_gaps import bracketed_partial_masks, direct_gap_masks, gap_tile_masks, probe_frames
from cryptid.tiles import add_tiled_anchors, confirmed_tile_anchors
from cryptid.tracking import add_whole_head_masks, detection_anchors, track_masks
from render_occlusion_recovery import DSFD_THRESHOLD, EGO_LOW_THRESHOLD

EGO_DEFAULT = 0.67416
TRAINED_FACE = "occlusion-trained face detector"
REFINED_FACE = "occlusion-trained with tight brackets"


def box_mask(shape, boxes, margin):
    """Rasterize boxes with an optional per-side margin relative to box size."""
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for left, top, right, bottom in boxes:
        dx, dy = (right - left) * margin, (bottom - top) * margin
        x1, y1 = max(0, int(np.floor(left - dx))), max(0, int(np.floor(top - dy)))
        x2, y2 = min(width, int(np.ceil(right + dx))), min(height, int(np.ceil(bottom + dy)))
        if x1 < x2 and y1 < y2:
            mask[y1:y2, x1:x2] = True
    return mask


def score_face(stats, hit, visible, mask):
    pixels = int(np.count_nonzero(visible))
    leaked = int(np.count_nonzero(visible & ~mask))
    stats.update({
        "targets": 1,
        "box_hits": int(hit),
        "fully_masked": int(leaked == 0),
        "zero_coverage": int(leaked == pixels),
        "visible_pixels": pixels,
        "exposed_pixels": leaked,
    })


def score_spill(stats, mask, any_face):
    stats.update({
        "outside_face_pixels": int(np.count_nonzero(mask & ~any_face)),
        "frame_pixels": mask.size,
    })


def _union_boxes(first, second):
    return [list(dict.fromkeys([*map(tuple, old), *map(tuple, new)]))
            for old, new in zip(first, second, strict=True)]


def tiled_variants(images, anchors, baseline, coordinates, proposals, shape):
    added = add_tiled_anchors(anchors, proposals)
    extra = [new[len(old):] for old, new in zip(anchors, added, strict=True)]
    if any(extra):
        direct = _union_boxes(baseline, track_masks(images, extra, max_gap=0))
        propagated = _union_boxes(baseline, track_masks(images, added))
        propagated = register_masks(images, added, propagated, shape, coordinates=coordinates)
        propagated = extend_boundaries(images, added, propagated, shape)
        stable = confirmed_tile_anchors(extra, anchors)
        limited = _union_boxes(baseline, track_masks(images, stable, max_gap=3)) if any(stable) else baseline
    else:
        direct = propagated = limited = baseline
    return {
        "boundary extension plus direct tiles": direct,
        "tiles with propagation rerun": propagated,
        "confirmed tiles with 3-frame flow": limited,
    }


def score_dataset(data, detections, *, tracking=False, dsfd=None, heads=None, poses=None, clips=None,
                  registration=False, boundaries=False, tiles=None, missing_plan=None,
                  tile_zero_plan=None, gap_dsfd=None, gap_ego=None, gap_probe_plan=None, partial_faces=None,
                  partial_context=None, slit_decisions=None):
    stats = defaultdict(Counter)
    manifest = json.loads((data / "manifest.json").read_text())
    for clip in manifest["videos"]:
        name = Path(clip["file"]).stem
        if clips and name not in clips:
            continue
        shape = clip["height"], clip["width"]
        annotations = json.loads((data / clip["annotations"]).read_text())["frames"]
        detection = json.loads((detections / f"{name}.json").read_text())
        default = [[b[:4] for b in boxes if b[4] > detection["default_threshold"]]
                   for boxes in detection["frames"]]
        low = [[b[:4] for b in boxes if b[4] > EGO_LOW_THRESHOLD] for boxes in detection["frames"]]
        bridge = pad_boxes(default)
        long_bridge = pad_boxes(default, radius=15)
        holds = pad_boxes(default, extend=True)
        candidates = {}
        if tracking:
            images = read_frames(data / clip["file"])
            candidates["flow with EgoBlur"] = track_masks(images, default)
            secondary = (dsfd or {}).get((data.name, name))
            if secondary is not None:
                candidates["flow with EgoBlur and DSFD"] = track_masks(images, detection_anchors(detection, secondary))
            head_boxes = (heads or {}).get((data.name, name))
            pose_boxes = None
            if poses is not None:
                pose_boxes = poses.get((data.name, name))
                if head_boxes is None or pose_boxes is None:
                    raise ValueError(f"Pose comparison needs both head and pose records for {name}")
            if head_boxes is not None:
                anchors = detection_anchors(detection, secondary, head_boxes)
                fused = track_masks(images, anchors)
                candidates["flow with EgoBlur, DSFD and heads"] = fused
                whole = add_whole_head_masks(fused, head_boxes, shape)
                candidates["flow plus whole-head envelopes"] = whole
                if pose_boxes is not None:
                    if set(pose_boxes) != set(range(len(whole))):
                        raise ValueError(f"Pose comparison needs one inference record per frame of {name}")
                    candidates["flow plus whole-head and pose"] = add_pose_masks(whole, pose_boxes, shape,
                                                                                 distinct=True)
                    pose_masks = add_pose_masks(whole, pose_boxes, shape)
                    candidates["flow plus all pose candidates"] = pose_masks
                    if registration:
                        coordinates = shot_coordinates(images, pose_masks)
                        registered = register_masks(images, anchors, pose_masks, shape, coordinates=coordinates)
                        candidates["flow, pose and background registration"] = registered
                        if boundaries:
                            candidates["registration plus permissive boundary extension"] = extend_boundaries(
                                images, anchors, registered, shape, allow_uncertain=True
                            )
                            candidates["registration plus boundary extension"] = extend_boundaries(
                                images, anchors, registered, shape
                            )
                            target_anchors = [
                                [b for b in frame_boxes if any(
                                    face["target"] and not face["invalid"] and face["visible_fraction"] > 0
                                    and matches(b, face) for face in frame["faces"]
                                )] for frame, frame_boxes in zip(annotations, anchors, strict=True)
                            ]
                            if tiles is not None:
                                baseline = candidates["registration plus boundary extension"]
                                tiled = tiles.get((data.name, name), {})
                                candidates.update(tiled_variants(
                                    images, anchors, baseline, coordinates, tiled, shape,
                                ))
                                primary = tiled if gap_dsfd is None else gap_dsfd.get((data.name, name), {})
                                if gap_probe_plan is not None:
                                    chosen = probe_frames(primary, baseline, shape)
                                    if chosen:
                                        gap_probe_plan.setdefault(data.name, {})[name] = chosen
                                if gap_ego is not None:
                                    support = gap_ego.get((data.name, name), {})
                                    candidates["capped single-model propagation"] = gap_tile_masks(
                                        images, baseline, primary, primary, shape,
                                    )
                                    candidates["corroborated direct gap tiles"] = gap_tile_masks(
                                        images, baseline, primary, support, shape, propagate=False,
                                    )
                                    candidates["capped gap propagation"] = gap_tile_masks(
                                        images, baseline, primary, support, shape,
                                    )
        partial_baseline = ("tiles with propagation rerun" if tiles is not None
                            else "registration plus boundary extension")
        partial_proposals = {}
        if partial_faces:
            baseline = candidates[partial_baseline]
            clip_key = (data.name, name)
            frame_sets = [set(predictions.get(clip_key, {})) for predictions in partial_faces.values()]
            if any(frames != frame_sets[0] for frames in frame_sets[1:]):
                raise ValueError(f"Partial-face checkpoints must score the same source frames in {name}")
            for method, predictions in partial_faces.items():
                proposals = predictions.get(clip_key, {})
                partial_proposals[method] = proposals
                candidates[method] = direct_gap_masks(baseline, proposals, shape, threshold=0.25)
            if partial_context is not None:
                context = partial_context.get(clip_key, {})
                candidates[REFINED_FACE] = bracketed_partial_masks(
                    images, candidates[TRAINED_FACE], context, shape,
                )
        if slit_decisions is not None:
            probabilities = slit_decisions[(data.name, name)]
            fps = clip["fps"]
            try:
                frame_scores = [probabilities[int(i / fps / BIN_SECONDS)] for i in range(len(annotations))]
            except IndexError as exc:
                raise ValueError(f"Missing Gemini slit interval in {name}") from exc
            baseline = candidates.get(REFINED_FACE, candidates[partial_baseline])
            for label, scores, proportional in (
                ("GD2 slit with fixed padding", frame_scores, False),
                ("GD2 slit with proportional padding", frame_scores, True),
                ("proportional padding without GD2", [1.0] * len(images), True),
            ):
                candidates[label] = slit_padding(images, anchors, baseline, scores, shape,
                                                 fps=fps, proportional=proportional)
        for index, (annotation, raw, clean, filled, long_filled, extended, lowered) in enumerate(zip(
            annotations, detection["frames"], default, bridge, long_bridge, holds, low, strict=True
        )):
            any_face = np.zeros(shape, dtype=bool)
            visible = None
            for face in annotation["faces"]:
                if face["invalid"]:
                    continue
                region = visible_mask_frame(face["box"], annotation["occluders"], shape[1], shape[0])
                any_face |= region
                if face["target"]:
                    target, visible = face, region
            if visible is None or not visible.any():
                continue
            oracle = [b[:4] for b in raw if matches(b, target)]
            variants = (
                ("default ellipse", clean, egoblur_mask(shape, clean)),
                ("3-frame bridge ellipse", filled, egoblur_mask(shape, filled)),
                ("3-frame bridge box", filled, box_mask(shape, filled, 0)),
                ("3-frame bridge padded box", filled, box_mask(shape, filled, 0.10)),
                ("15-frame bridge padded box", long_filled, box_mask(shape, long_filled, 0.10)),
                ("3-frame hold padded box", extended, box_mask(shape, extended, 0.10)),
                ("global 0.25 padded box", lowered, box_mask(shape, lowered, 0.10)),
                # An oracle that may use all stored proposals centered in the target.
                # This measures whether the proposal set contains useful candidates.
                ("oracle proposal padded box", oracle, box_mask(shape, oracle, 0.10)),
            )
            for method, boxes, mask in variants:
                score_face(stats[method], any(matches(box, target) for box in boxes), visible, mask)
                score_spill(stats[method], mask, any_face)
            whole_head_mask = None
            pose_mask = None
            registration_mask = None
            boundary_mask = None
            full_tiles_miss = False
            missing_anchor_miss = False
            partial_baseline_mask = None
            trained_mask = None
            for method, by_frame in candidates.items():
                boxes = by_frame[index]
                mask = box_mask(shape, boxes, 0)
                score_face(stats[method], any(matches(box, target) for box in boxes), visible, mask)
                score_spill(stats[method], mask, any_face)
                if partial_faces and method == partial_baseline:
                    partial_baseline_mask = mask
                    if not (mask & visible).any():
                        subset = stats["partial-face baseline on zero-coverage frames"]
                        score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                        score_spill(subset, mask, any_face)
                if method in partial_proposals:
                    raw_hit = any(b[4] > 0.25 and matches(b, target)
                                  for b in partial_proposals[method].get(index, ()))
                    stats[method]["raw_target_box_hits"] += int(raw_hit)
                    if not (partial_baseline_mask & visible).any():
                        subset = stats[f"{method} on baseline misses"]
                        score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                        score_spill(subset, mask, any_face)
                        subset["raw_target_box_hits"] += int(raw_hit)
                if partial_context is not None and method == TRAINED_FACE:
                    trained_mask = mask
                if trained_mask is not None and method in (TRAINED_FACE, REFINED_FACE) and not (
                    trained_mask & visible
                ).any():
                    subset = stats[f"{method} on trained misses"]
                    score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                    score_spill(subset, mask, any_face)
                if method == "flow plus whole-head envelopes":
                    whole_head_mask = mask
                if method == "flow plus all pose candidates":
                    pose_mask = mask
                if method in ("flow plus whole-head and pose", "flow plus all pose candidates") and not (
                    whole_head_mask & visible
                ).any():
                    label = ("pose on previously zero-coverage frames" if method == "flow plus whole-head and pose"
                             else "all pose on previously zero-coverage frames")
                    subset = stats[label]
                    score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                    score_spill(subset, mask, any_face)
                    subset["baseline_outside_face_pixels"] += int(np.count_nonzero(whole_head_mask & ~any_face))
                if method == "flow, pose and background registration" and not (pose_mask & visible).any():
                    subset = stats["registration on previously zero-coverage frames"]
                    score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                    score_spill(subset, mask, any_face)
                    subset["baseline_outside_face_pixels"] += int(np.count_nonzero(pose_mask & ~any_face))
                if method == "flow, pose and background registration":
                    registration_mask = mask
                if method == "registration plus boundary extension" and not (registration_mask & visible).any():
                    reason = registration_miss_reason(index, target_anchors, coordinates)
                    stats["registration zero-coverage causes"][reason] += 1
                    covered = int(np.count_nonzero(mask & visible))
                    if covered:
                        stats["boundary recoveries by registration miss cause"][reason] += 1
                    subset = stats["boundary on previously zero-coverage frames"]
                    score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                    score_spill(subset, mask, any_face)
                    subset["baseline_outside_face_pixels"] += int(np.count_nonzero(registration_mask & ~any_face))
                    missing_anchor_miss = reason == "missing target anchor" and covered == 0
                    if missing_anchor_miss and missing_plan is not None:
                        missing_plan.setdefault(data.name, {}).setdefault(name, []).append(index)
                if method == "registration plus boundary extension":
                    boundary_mask = mask
                if method == "tiles with propagation rerun":
                    full_tiles_miss = not (mask & visible).any()
                    if full_tiles_miss and tile_zero_plan is not None:
                        tile_zero_plan.setdefault(data.name, {}).setdefault(name, []).append(index)
                if full_tiles_miss and method in (
                    "capped single-model propagation", "corroborated direct gap tiles", "capped gap propagation"
                ):
                    subset = stats[f"{method} on full-rerun misses"]
                    score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                    score_spill(subset, mask, any_face)
                    subset["baseline_outside_face_pixels"] += int(np.count_nonzero(boundary_mask & ~any_face))
                if missing_anchor_miss and method in (
                    "boundary extension plus direct tiles", "tiles with propagation rerun",
                    "confirmed tiles with 3-frame flow",
                ):
                    subset = stats[f"{method} on missing-anchor misses"]
                    score_face(subset, any(matches(box, target) for box in boxes), visible, mask)
                    score_spill(subset, mask, any_face)
                    subset["baseline_outside_face_pixels"] += int(np.count_nonzero(boundary_mask & ~any_face))
    return stats


def still_predictions(path):
    return {row["image"]: row["boxes"] for row in map(json.loads, path.read_text().splitlines())}


def matched_faces(boxes, faces):
    """Match a detection to at most one annotation in crowded images."""
    pairs = []
    for i, box in enumerate(boxes):
        for j, face in enumerate(faces):
            x, y, w, h = face["box"]
            iou = overlap(box, (x, y, x + w, y + h))
            if iou >= 0.30:
                pairs.append((iou, i, j))
    used_boxes, detected_faces = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_boxes and j not in detected_faces:
            used_boxes.add(i)
            detected_faces.add(j)
    return detected_faces


def score_real_stills(data, ego_path, dsfd_path):
    root = data / "faces-v0"
    ego, dsfd = still_predictions(ego_path), still_predictions(dsfd_path)
    video_sources = {clip["source"] for dataset in data.iterdir() if (dataset / "manifest.json").is_file()
                     for clip in json.loads((dataset / "manifest.json").read_text()).get("videos", [])}
    categories = {name: defaultdict(Counter) for name in ("partial", "heavy", "edge")}
    spill = defaultdict(Counter)
    image_count = 0
    for image in json.loads((root / "manifest.json").read_text())["images"]:
        if image["split"] != "real_occluded" or image["source"] in video_sources:
            continue
        image_count += 1
        key = Path(image["file"]).name
        shape = image["height"], image["width"]
        faces = [f for f in image["faces"] if not f["invalid"]]
        any_face = np.zeros(shape, dtype=bool)
        targets = []
        for i, face in enumerate(faces):
            region = visible_mask_frame(face["box"], [], shape[1], shape[0])
            any_face |= region
            if face["wider_occlusion"] in (1, 2) and region.any():
                category = "partial" if face["wider_occlusion"] == 1 else "heavy"
                x, y, w, h = face["box"]
                edge = x <= 0 or y <= 0 or x + w >= shape[1] or y + h >= shape[0]
                targets.append((i, category, edge, region))
        normal = select_boxes(ego[key], EGO_DEFAULT, EGO_DEFAULT)
        low = select_boxes(ego[key], EGO_DEFAULT, EGO_LOW_THRESHOLD)
        dsfd_low = [b[:4] for b in dsfd[key] if b[4] > 0.25]
        regions = [b[:4] for b in dsfd[key] if b[4] > DSFD_THRESHOLD]
        roi = select_boxes(ego[key], EGO_DEFAULT, EGO_LOW_THRESHOLD, regions)
        for method, boxes, mask in (
            ("default ellipse", normal, egoblur_mask(shape, normal)),
            ("global 0.25 ellipse", low, egoblur_mask(shape, low)),
            ("DSFD ROI ellipse", roi, egoblur_mask(shape, roi)),
            ("DSFD 0.30 ellipse", regions, egoblur_mask(shape, regions)),
            ("DSFD 0.25 ellipse", dsfd_low, egoblur_mask(shape, dsfd_low)),
            ("DSFD ROI padded box", roi, box_mask(shape, roi, 0.10)),
        ):
            score_spill(spill[method], mask, any_face)
            hits = matched_faces(boxes, faces)
            for i, category, edge, region in targets:
                score_face(categories[category][method], i in hits, region, mask)
                if edge:
                    score_face(categories["edge"][method], i in hits, region, mask)
    return {"images": image_count, **categories, "spill": spill}


def video_predictions(path):
    predictions = defaultdict(dict)
    if path:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "clip" in row:
                predictions[row["dataset"], row["clip"]][row["frame"]] = row["boxes"]
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--detections", type=Path, default=Path("benchmarks/egoblur-gen2"))
    parser.add_argument("--real-stills", nargs=2, type=Path, metavar=("EGO_JSONL", "DSFD_JSONL"))
    parser.add_argument("--tracking", action="store_true", help="score motion-tracked opaque box proposals")
    parser.add_argument("--dsfd", type=Path, help="add a tracked comparison using DSFD proposals")
    parser.add_argument("--heads", type=Path, help="add a tracked comparison using head proposals")
    parser.add_argument("--pose", type=Path, help="compare whole-head masks with independent pose candidates")
    parser.add_argument("--register-background", action="store_true",
                        help="compare pose-assisted masks with two-sided background registration")
    parser.add_argument("--extend-boundaries", action="store_true",
                        help="test three-frame one-sided extrapolation and audit registration misses")
    parser.add_argument("--tiles", type=Path, help="compare tiled detections with and without propagation")
    parser.add_argument("--missing-anchor-frames", type=Path,
                        help="save the indices of remaining zero-coverage missing-anchor cases")
    parser.add_argument("--tile-zero-frames", type=Path,
                        help="save the indices still at zero coverage after the full tiled rerun")
    parser.add_argument("--gap-dsfd", type=Path, help="alternate DSFD tiles for independently confirmed gaps")
    parser.add_argument("--gap-ego", type=Path, help="tiled EgoBlur corroboration for capped gap propagation")
    parser.add_argument("--gap-probe-frames", type=Path, help="save annotation-free corroboration probe indices")
    parser.add_argument("--partial-face", type=Path, nargs=2, metavar=("START_JSONL", "TUNED_JSONL"),
                        help="compare capped gap proposals from a face model before and after occlusion training")
    parser.add_argument("--partial-context", type=Path,
                        help="score tight temporal brackets from additional tuned-model frames")
    parser.add_argument("--slit-decisions", type=Path, help="test Gemini slit intervals with fixed and proportional padding")
    parser.add_argument("--clips", nargs="+", help="score only the given source stems")
    parser.add_argument("datasets", nargs="*", default=["slit-v0", "speed-v0"])
    args = parser.parse_args()
    if args.pose and not args.heads:
        parser.error("--pose requires --heads for the whole-head comparison")
    if args.register_background and not args.pose:
        parser.error("--register-background requires --pose for the comparison")
    if args.extend_boundaries and not args.register_background:
        parser.error("--extend-boundaries requires --register-background for the comparison")
    if (args.tiles or args.missing_anchor_frames) and not args.extend_boundaries:
        parser.error("--tiles and --missing-anchor-frames require --extend-boundaries")
    if (args.tile_zero_frames or args.gap_dsfd or args.gap_ego or args.gap_probe_frames) and not args.tiles:
        parser.error("gap comparisons and frame plans require --tiles")
    if args.partial_face and not args.extend_boundaries:
        parser.error("--partial-face requires --extend-boundaries")
    if args.partial_context and not args.partial_face:
        parser.error("--partial-context requires --partial-face")
    if args.slit_decisions and not args.extend_boundaries:
        parser.error("--slit-decisions requires --extend-boundaries")
    dsfd, heads = video_predictions(args.dsfd), video_predictions(args.heads)
    poses = video_predictions(args.pose) if args.pose else None
    tiles = video_predictions(args.tiles) if args.tiles else None
    missing_plan = {} if args.missing_anchor_frames else None
    tile_zero_plan = {} if args.tile_zero_frames else None
    gap_probe_plan = {} if args.gap_probe_frames else None
    gap_dsfd = video_predictions(args.gap_dsfd) if args.gap_dsfd else None
    gap_ego = video_predictions(args.gap_ego) if args.gap_ego else None
    partial_faces = None
    if args.partial_face:
        partial_faces = {f"{name} face detector": video_predictions(path)
                         for name, path in zip(("initial", "occlusion-trained"), args.partial_face, strict=True)}
    partial_context = video_predictions(args.partial_context) if args.partial_context else None
    slit_decisions = None
    if args.slit_decisions:
        scan = json.loads(args.slit_decisions.read_text())
        if scan["bin_seconds"] != BIN_SECONDS:
            parser.error("unexpected Gemini decision interval length")
        slit_decisions = {(row["dataset"], row["clip"]): row["probabilities"] for row in scan["clips"]}
    result = {dataset: score_dataset(args.data / dataset, args.detections / dataset / "detections",
                                     tracking=args.tracking or bool(dsfd or heads), dsfd=dsfd,
                                     heads=heads, poses=poses, clips=args.clips,
                                     registration=args.register_background, boundaries=args.extend_boundaries,
                                     tiles=tiles, missing_plan=missing_plan, tile_zero_plan=tile_zero_plan,
                                     gap_dsfd=gap_dsfd, gap_ego=gap_ego, gap_probe_plan=gap_probe_plan,
                                     partial_faces=partial_faces,
                                     partial_context=partial_context, slit_decisions=slit_decisions)
              for dataset in args.datasets}
    for path, plan in ((args.missing_anchor_frames, missing_plan), (args.tile_zero_frames, tile_zero_plan),
                       (args.gap_probe_frames, gap_probe_plan)):
        if path:
            with path.open("x") as file:
                json.dump(plan, file, indent=2)
                file.write("\n")
    if args.real_stills:
        result["real_occluded"] = score_real_stills(args.data, *args.real_stills)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
