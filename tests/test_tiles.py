import unittest

import numpy as np

from cryptid.tile_gaps import bracketed_partial_masks, gap_tile_masks, probe_frames
from cryptid.slit_padding import slit_padding
from cryptid.tiles import add_tiled_anchors, confirmed_tile_anchors, map_box, tiled_detections


class TileTests(unittest.TestCase):
    def test_slit_padding_scales_to_interval_but_stays_in_shot(self):
        shape = (100, 100)
        frame = np.zeros(shape, np.uint8)
        images = [frame] * 18 + [frame + 220] * 6
        anchors = [[] for _ in images]
        baseline = [[] for _ in images]
        for i in (12, 13, 14):
            anchors[i] = [(10, 20, 26, 36)]
        scores = [0.9] * len(images)
        fixed = slit_padding(images, anchors, baseline, scores, shape, fps=30, proportional=False)
        adaptive = slit_padding(images, anchors, baseline, scores, shape, fps=30)
        self.assertEqual(fixed[2], [])
        self.assertEqual(adaptive[2], [(7, 16, 29, 42)])
        self.assertEqual(adaptive[18:], baseline[18:])
        self.assertEqual(slit_padding(images, baseline, baseline, scores, shape, fps=30), baseline)
        self.assertEqual(slit_padding(images, anchors, baseline, [0.84] * len(images), shape, fps=30), baseline)

    def test_tight_brackets_require_two_sides_in_one_shot(self):
        shape = (100, 100)
        image = np.zeros(shape, np.uint8)
        first = (10, 20, 26, 36, .7)
        last = (14, 20, 30, 36, .8)
        detections = {0: [first], 2: [last]}
        baseline = [[], [], []]
        self.assertEqual(bracketed_partial_masks([image] * 3, baseline, detections, shape),
                         [[], [(12, 20, 28, 36)], []])
        self.assertEqual(bracketed_partial_masks([image] * 3, baseline, {0: [first]}, shape), baseline)
        self.assertEqual(bracketed_partial_masks([image, image + 220, image + 220], baseline,
                                               detections, shape), baseline)

    def test_tight_brackets_skip_known_masks_and_oversize_boxes(self):
        shape = (100, 100)
        images = [np.zeros(shape, np.uint8)] * 3
        baseline = [[], [(5, 5, 23, 23)], []]
        boxes = [(5, 5, 23, 23, .9), (40, 40, 70, 70, .8)]
        self.assertEqual(bracketed_partial_masks(images, baseline, {0: boxes, 2: boxes}, shape), baseline)

    def test_gap_prop_requires_two_detectors_and_two_sides(self):
        shape = (100, 100)
        images = [np.zeros(shape, np.uint8)] * 3
        dsfd = {0: [(10, 10, 30, 30, .15)], 2: [(14, 10, 34, 30, .15)]}
        ego = {0: [(10, 10, 30, 30, .7)], 2: [(14, 10, 34, 30, .7)]}
        empty = [[], [], []]
        self.assertEqual(gap_tile_masks(images, empty, dsfd, ego, shape)[1], [(9, 7, 35, 33)])
        self.assertEqual(gap_tile_masks(images, empty, dsfd, ego, shape, propagate=False)[1], [])
        self.assertEqual(gap_tile_masks(images, empty, dsfd, {0: ego[0]}, shape)[1], [])
        self.assertEqual(gap_tile_masks(images, empty, dsfd, {}, shape), empty)

    def test_no_growth_over_known_masks_or_beyond_frame_budget(self):
        shape = (100, 100)
        images = [np.zeros(shape, np.uint8)]
        baseline = [[(8, 8, 36, 36)]]
        dsfd = {0: [(10, 10, 30, 30, .9), (40, 40, 95, 95, .9)]}
        self.assertEqual(probe_frames(dsfd, baseline, shape), [0])
        self.assertEqual(gap_tile_masks(images, baseline, dsfd, dsfd, shape), baseline)

    def test_gap_budget_is_shared_between_candidates(self):
        shape = (100, 100)
        detections = {0: [(10, 10, 30, 30, .9), (50, 50, 70, 70, .8)]}
        after = gap_tile_masks([np.zeros(shape, np.uint8)], [[]], detections, detections, shape)
        self.assertEqual(after, [[(7, 7, 33, 33)]])

    def test_gap_propagation_does_not_bridge_a_cut(self):
        shape = (100, 100)
        dark, light = np.zeros(shape, np.uint8), np.full(shape, 220, np.uint8)
        boxes = {0: [(10, 10, 30, 30, .9)], 2: [(10, 10, 30, 30, .9)]}
        result = gap_tile_masks([dark, light, light], [[], [], []], boxes, boxes, shape)
        self.assertEqual(result[1], [])

    def test_discards_internal_seams_but_retains_native_frame_edges(self):
        shape = (100, 120)
        self.assertIsNone(map_box((0, 9, 22, 31, 0.9), (30, 0, 100, 60), shape))
        self.assertEqual(map_box((0, 9, 22, 31, 0.9), (0, 0, 70, 60), shape),
                         (0, 9, 22, 31, 0.9))
        self.assertEqual(map_box((40, 9, 70, 31, 0.9), (50, 0, 120, 60), shape),
                         (90, 9, 120, 31, 0.9))

    def test_remaps_and_deduplicates_the_same_detection_across_both_scales(self):
        frame = np.zeros((100, 120, 3), np.uint8)
        frame[..., 0] = np.arange(120)
        frame[..., 1] = np.arange(100)[:, None]
        scales = set()

        def predict(images, zoom):
            scales.add(zoom)
            detections = []
            for frame in images:
                x, y = frame[0, 0, :2].astype(int)
                h, w = frame.shape[:2]
                box = (54 - x, 46 - y, 66 - x, 60 - y, 0.9)
                detections.append([box] if 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h else [])
            return detections

        self.assertEqual(tiled_detections(frame, predict), [(54, 46, 66, 60, 0.9)])
        self.assertEqual(len(scales), 2)

    def test_tiles_add_only_distinct_detections_above_cutoff(self):
        existing = [[(10, 10, 80, 80)]]
        tiles = {0: [(15, 15, 30, 30, 0.9), (90, 15, 120, 40, 0.7), (95, 50, 115, 68, 0.25)]}
        self.assertEqual(add_tiled_anchors(existing, tiles), [[(10, 10, 80, 80), (90, 15, 120, 40)]])
        self.assertEqual(existing, [[(10, 10, 80, 80)]])

    def test_single_tile_detection_needs_an_adjacent_anchor(self):
        face = (10, 10, 30, 30)
        nearby = (12, 12, 32, 32)
        distant = (80, 10, 100, 30)
        self.assertEqual(confirmed_tile_anchors([[face], [nearby], [distant]], [[], [], []]),
                         [[face], [nearby], []])
        self.assertEqual(confirmed_tile_anchors([[face], []], [[], [nearby]]), [[face], []])


if __name__ == "__main__":
    unittest.main()
