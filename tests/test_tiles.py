import unittest

import numpy as np

from cryptid.tiles import add_tiled_anchors, confirmed_tile_anchors, map_box, tiled_detections


class TileTests(unittest.TestCase):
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
