import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cryptid.pose import add_pose_masks, head_from_pose
from cryptid.registration import extend_boundaries, register_masks, registration_miss_reason
from cryptid.tile_gaps import direct_gap_masks, gap_tile_masks
from cryptid.tracking import add_whole_head_masks, detection_anchors, track_masks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from redact_reviewed import frames, propose, render, suggest_frames, video


class TrackingTests(unittest.TestCase):
    def test_one_sided_boundary_extrapolation_tracks_motion_without_chaining(self):
        image = np.zeros((120, 160), np.uint8)
        left, right = (30, 30, 60, 60), (35, 30, 65, 60)
        anchors = [[left], [right], [], [], []]
        result = extend_boundaries([image] * 5, anchors, anchors, image.shape)
        self.assertAlmostEqual((result[4][0][0] + result[4][0][2]) / 2, 65, delta=1)
        six = [*anchors, []]
        self.assertEqual(extend_boundaries([image] * 6, six, six, image.shape)[5], [])
        start = [[], [], [], [left], [right]]
        result = extend_boundaries([image] * 5, start, start, image.shape)
        self.assertAlmostEqual((result[0][0][0] + result[0][0][2]) / 2, 30, delta=1)

    def test_boundary_extrapolation_does_not_cross_low_contrast_cuts(self):
        rng = np.random.default_rng(94)
        left = rng.integers(115, 141, (120, 160), dtype=np.uint8)
        right = rng.integers(115, 141, (120, 160), dtype=np.uint8)
        left = cv2.resize(left[::4, ::4], (160, 120), interpolation=cv2.INTER_NEAREST)
        right = cv2.resize(right[::4, ::4], (160, 120), interpolation=cv2.INTER_NEAREST)
        anchors = [[(30, 30, 60, 60)], [(35, 30, 65, 60)], []]
        self.assertEqual(extend_boundaries([left, left, right], anchors, anchors, left.shape)[2], [])

    def test_luma_only_break_blocks_crossing_without_authorizing_extension(self):
        low = np.tile(np.arange(160, dtype=np.uint8) // 2, (120, 1))
        high = low + 60
        frames = [low] * 4 + [high] * 6
        anchors = [[] for _ in frames]
        anchors[5] = [(50, 30, 80, 60)]
        anchors[6] = [(55, 30, 85, 60)]
        self.assertEqual(extend_boundaries(frames, anchors, anchors, low.shape)[4], [])
        self.assertTrue(extend_boundaries(frames, anchors, anchors, low.shape, allow_uncertain=True)[4])

    def test_registration_miss_audit_distinguishes_the_failed_requirements(self):
        left, right = (10, 20, 35, 60), (100, 20, 125, 60)
        transforms = [np.eye(3)] * 3
        stable = ([0, 0, 0], transforms)
        broken = ([0, 1, 1], transforms)
        self.assertEqual(registration_miss_reason(1, [[left], [], []], stable), "missing target anchor")
        self.assertEqual(registration_miss_reason(1, [[left], [], [left]], broken),
                         "registration disconnected anchors")
        self.assertEqual(registration_miss_reason(1, [[left], [], [right]], stable),
                         "registered anchors disagree")
        self.assertEqual(registration_miss_reason(1, [[left], [], [left]], stable),
                         "agreement without target coverage")

    def test_registration_uses_translated_background_and_both_anchors(self):
        rng = np.random.default_rng(71)
        background = rng.integers(0, 255, (360, 640), dtype=np.uint8)
        background = cv2.GaussianBlur(background, (3, 3), 0)
        clip = [cv2.warpAffine(background, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 360))
                for dx, dy in ((0, 0), (17, 7), (33, 14))]
        left, right = (150, 100, 200, 160), (183, 114, 233, 174)
        anchors = [[left], [], [right]]
        masks = register_masks(iter(clip), anchors, anchors, (360, 640))
        self.assertEqual(len(masks[1]), 1)
        x1, y1, x2, y2 = masks[1][0]
        self.assertAlmostEqual((x1 + x2) / 2, 192, delta=2)
        self.assertAlmostEqual((y1 + y2) / 2, 137, delta=2)
        self.assertEqual(masks[0], [left])
        one_side = [[left], [], []]
        self.assertEqual(register_masks(clip, one_side, one_side, (360, 640))[1], [])

    def test_registration_rejects_a_cut_and_disagreeing_anchors(self):
        rng = np.random.default_rng(72)
        image = rng.integers(0, 180, (160, 256), dtype=np.uint8)
        opposite = np.full_like(image, 255)
        same = [[(30, 25, 65, 65)], [], [(30, 25, 65, 65)]]
        different = [same[0], [], [(170, 100, 200, 130)]]
        self.assertEqual(register_masks([image, opposite, image], same, same, image.shape)[1], [])
        self.assertEqual(register_masks([image] * 3, different, different, image.shape)[1], [])

    def test_pose_localizes_from_shoulders_with_no_face_landmarks(self):
        points = np.zeros((17, 3))
        points[5] = (20, 68, 0.9)
        points[6] = (60, 68, 0.9)
        self.assertEqual(head_from_pose(points, 0.8, (100, 100)), (24, 29, 56, 68))
        self.assertIsNone(head_from_pose(points, 0.2, (100, 100)))
        points[6, 2] = 0
        self.assertIsNone(head_from_pose(points, 0.8, (100, 100)))

    def test_pose_keeps_existing_masks_and_only_adds_distinct_rectangles(self):
        boxes = [[(1, 1, 10, 10)], []]
        poses = {0: [[1, 1, 11, 11], [20, 20, 50, 50]], 1: [[30, 10, 40, 20]]}
        self.assertEqual(add_pose_masks(boxes, poses, (60, 60), distinct=True),
                         [[(1, 1, 10, 10), (20, 20, 50, 50)], [(30, 10, 40, 20)]])
        self.assertIn((1, 1, 11, 11), add_pose_masks(boxes, poses, (60, 60))[0])
        self.assertEqual(boxes, [[(1, 1, 10, 10)], []])
        with self.assertRaisesRegex(ValueError, "in-frame"):
            add_pose_masks(boxes, {0: [[0, 11, 61, 30]]}, (60, 60))

    def test_head_fallback_leaves_an_existing_face_anchor_tight(self):
        detection = {"default_threshold": 0.67416, "frames": [[[10, 10, 30, 30, 0.9]], []]}
        head = [8, 8, 32, 35, 0.8]
        self.assertEqual(detection_anchors(detection, heads={0: [head], 1: [head]}),
                         [[(10, 10, 30, 30)], [(8, 8, 32, 35)]])
        tight = [[(10, 10, 30, 30)]]
        self.assertEqual(add_whole_head_masks(tight, {0: [head]}, (40, 40)),
                         [[(10, 10, 30, 30), (5, 4, 35, 39)]])
        self.assertEqual(tight, [[(10, 10, 30, 30)]])

    def test_moves_a_box_with_the_image_in_both_directions(self):
        rng = np.random.default_rng(9)
        patch = rng.integers(30, 220, (40, 40, 3), dtype=np.uint8)
        clip = []
        for x in (10, 15, 20):
            image = np.full((96, 128, 3), 30, np.uint8)
            image[20:60, x:x + 40] = patch
            clip.append(image)
        proposals = track_masks(clip, [[], [(15, 20, 55, 60)], []], max_gap=1)
        for index, expected_x in ((0, 10), (2, 20)):
            self.assertEqual(len(proposals[index]), 1)
            left, _, right, _ = proposals[index][0]
            self.assertAlmostEqual((left + right) / 2, expected_x + 20, delta=1)

    def test_cut_and_no_anchor_produce_no_proposals(self):
        rng = np.random.default_rng(12)
        clip = [rng.integers(0, 255, (96, 128, 3), dtype=np.uint8),
                np.zeros((96, 128, 3), np.uint8)]
        self.assertEqual(track_masks(clip, [[], []]), [[], []])
        self.assertEqual(track_masks(clip, [[(14, 15, 80, 82)], []])[1], [])

    def test_chunking_preserves_proposals_near_the_boundary(self):
        class Capture:
            def __init__(self, images):
                self.images = iter(images)

            def read(self):
                image = next(self.images, None)
                return image is not None, image

        rng = np.random.default_rng(18)
        patch = rng.integers(30, 220, (40, 40, 3), dtype=np.uint8)
        clip = []
        for x in range(10, 20):
            frame = np.full((96, 128, 3), 30, np.uint8)
            frame[20:60, x:x + 40] = patch
            clip.append(frame)
        anchors = [[] for _ in clip]
        anchors[4] = [(14, 20, 54, 60)]
        result = list(suggest_frames(Capture(clip), anchors, clip[0].shape, gap=3, chunk_size=4))
        self.assertEqual([entry["boxes"] for entry in result], track_masks(clip, anchors, max_gap=3))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.mp4"
        self.output = self.root / "release.mp4"
        self.review = self.root / "review.json"
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        try:
            self.assertTrue(writer.isOpened())
            for shade in (110, 150, 190):
                writer.write(np.full((48, 64, 3), shade, np.uint8))
        finally:
            writer.release()
        detections = self.root / "ego.json"
        detections.write_text(json.dumps({
            "default_threshold": 0.67416, "frames": [[[14, 10, 50, 38, 0.9]]] * 3,
        }))
        propose(self.source, detections, self.review)
        self.approval = json.loads(self.review.read_text())

    def approved(self):
        for entry in self.approval["frames"]:
            entry["reviewed"] = True
        return self.approval

    def test_unreviewed_and_nonboolean_approval_do_not_publish(self):
        self.approval["frames"][0]["reviewed"] = 1
        self.review.write_text(json.dumps(self.approval))
        with self.assertRaisesRegex(ValueError, "not reviewed"):
            render(self.source, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_truncated_review_does_not_publish(self):
        self.approved()["frames"].pop()
        self.review.write_text(json.dumps(self.approval))
        with self.assertRaises(ValueError):
            render(self.source, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_stale_frame_does_not_publish(self):
        self.approved()["frames"][-1]["sha256"] = "0" * 64
        self.review.write_text(json.dumps(self.approval))
        with self.assertRaisesRegex(ValueError, "does not match"):
            render(self.source, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_out_of_bounds_approval_does_not_publish(self):
        self.approved()["frames"][-1]["boxes"] = [[-1, 0, 50, 38]]
        self.review.write_text(json.dumps(self.approval))
        with self.assertRaisesRegex(ValueError, "outside the image"):
            render(self.source, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_duplicate_approval_field_does_not_publish(self):
        ambiguous = json.dumps(self.approved()).replace('"reviewed": true', '"reviewed": false, "reviewed": true', 1)
        self.review.write_text(ambiguous)
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            render(self.source, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_pose_proposals_cannot_approve_a_frame(self):
        ego = self.root / "ego.json"
        ego.write_text(json.dumps({"default_threshold": 0.67416, "frames": [[], [], []]}))
        path = self.root / "pose.jsonl"
        path.write_text(json.dumps({
            "dataset": "test", "clip": self.source.stem, "frame": 1, "boxes": [[10, 12, 25, 35]],
        }) + "\n")
        review = self.root / "pose-review.json"
        propose(self.source, ego, review, pose=path)
        entry = json.loads(review.read_text())["frames"][1]
        self.assertEqual(entry["boxes"], [[10, 12, 25, 35]])
        self.assertIs(entry["reviewed"], False)
        with self.assertRaisesRegex(ValueError, "not reviewed"):
            render(self.source, review, self.output)
        self.assertFalse(self.output.exists())

    def test_registration_proposals_cannot_approve_a_frame(self):
        review = self.root / "registration-review.json"
        propose(self.source, self.root / "ego.json", review, registration=True)
        self.assertTrue(all(row["reviewed"] is False for row in json.loads(review.read_text())["frames"]))
        with self.assertRaisesRegex(ValueError, "not reviewed"):
            render(self.source, review, self.output)
        self.assertFalse(self.output.exists())

    def test_corroborated_gap_masks_cannot_approve_a_frame(self):
        approvals = json.loads(self.review.read_text())
        baseline = [entry["boxes"] for entry in approvals["frames"]]
        with video(self.source) as capture:
            clip = list(frames(capture))
        corroborated = {1: [(1, 18, 7, 26, 0.9)]}
        masks = gap_tile_masks(clip, baseline, corroborated, corroborated, clip[0].shape[:2])
        self.assertGreater(len(masks[1]), len(baseline[1]))
        for entry, boxes in zip(approvals["frames"], masks, strict=True):
            entry["boxes"] = boxes
        self.review.write_text(json.dumps(approvals))
        with self.assertRaisesRegex(ValueError, "not reviewed"):
            render(self.source, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_partial_face_gap_masks_cannot_approve_a_frame(self):
        plan = json.loads(self.review.read_text())
        baseline = [entry["boxes"] for entry in plan["frames"]]
        proposals = {1: [(1, 18, 7, 26, 0.9)]}
        masks = direct_gap_masks(baseline, proposals, (plan["height"], plan["width"]), threshold=0.25)
        self.assertGreater(len(masks[1]), len(baseline[1]))
        for entry, boxes in zip(plan["frames"], masks, strict=True):
            entry["boxes"] = boxes
        self.review.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "not reviewed"):
            render(self.source, self.review, self.output)
        self.assertFalse(self.output.exists())

    def test_reviewed_masks_are_opaque_and_output_cannot_be_overwritten(self):
        self.review.write_text(json.dumps(self.approved()))
        render(self.source, self.review, self.output)
        with video(self.output) as capture:
            published = list(frames(capture))
        self.assertEqual(len(published), 3)
        for frame in published:
            self.assertLess(frame[16:32, 20:44].max(), 12)
            self.assertGreater(frame[:5, :5].min(), 85)
        with self.assertRaisesRegex(ValueError, "new .mp4"):
            render(self.source, self.review, self.output)


if __name__ == "__main__":
    unittest.main()
