"""Run from the repository root with python -m unittest discover -s YOLO26_nearfield_dataset/training."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from evaluate_baseline import CLASSES, diagnose, fp_type, iou, load_parent, match, project_tile, suppress
from train_yolo26_baseline import DATA, audit_data, prepare_v4_data


def ring(x, score=1.0):
    return {"class": CLASSES[0], "box": [x, 0, x+10, 10], "score": score}


class MatchingTest(unittest.TestCase):
    def test_confidence_order_and_unique_assignments(self):
        hits, extras = match([ring(0), ring(3)], [ring(0, .3), ring(1, .9), ring(0, .1), ring(3, .8)])
        self.assertEqual([hits[i][0]["score"] for i in (0, 1)], [.9, .8])
        self.assertEqual(extras, [ring(0, .3)])
        self.assertEqual(fp_type(extras[0], [ring(0), ring(3)]), "duplicate")
        self.assertEqual(len(match([ring(0), ring(3)], [ring(1)])[0]), 1)

    def test_overlap_and_class_specific_suppression(self):
        spot = {**ring(0), "class": CLASSES[1]}
        self.assertEqual(suppress([ring(0), ring(0, .4), ring(3, .8), spot]), [ring(0), spot, ring(3, .8)])
        self.assertEqual(match([ring(0)], [spot]), ({}, [spot]))
        self.assertEqual(fp_type(spot, [ring(0)]), "other_class")
        self.assertEqual(iou(ring(0)["box"], ring(10)["box"]), 0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [1, 1, 5, 5]), .16)

    def test_blank_parent(self):
        report = diagnose({"blank": ("background_only", [])}, {"blank": [ring(1)]}, "test", [])
        self.assertEqual(report["parents"]["blank"], {"tp": 0, "fp": 1, "fn": 0})
        self.assertEqual(report["fp_types"]["unmatched"], 1)

    def test_internal_seams_only(self):
        self.assertIsNone(project_tile([1, 100, 24, 120], 640, 0))
        self.assertIsNone(project_tile([100, 700, 124, 766], 0, 640))
        self.assertEqual(project_tile([0, 700, 24, 768], 0, 1280), [0, 1980, 24, 2048])
        self.assertEqual(project_tile([100, 20, 120, 80], 640, 1280), [740, 1300, 760, 1360])


class ExportTest(unittest.TestCase):
    def test_frozen_split_and_source_alignment(self):
        with TemporaryDirectory() as work:
            data = prepare_v4_data(Path(work) / "路径 with spaces")
            self.assertNotIn("test", yaml.safe_load(data.read_text(encoding="utf-8")))
            audit = audit_data(data)
            self.assertTrue(audit["train_val_parent_disjoint"])
            for split, n, parents, empty, counts in (
                ("train", 603, 75, 80, {0: 2221, 1: 819}), ("val", 9, 9, 1, {0: 130, 1: 55})
            ):
                stats = audit[split]
                self.assertEqual((stats["images"], stats["independent_parents"], stats["empty_images"]),
                                 (n, parents, empty))
                self.assertEqual(stats["label_counts_in_exported_images"], counts)
            listing = data.parent / "val.txt"
            paths = [Path(line) for line in listing.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(p.parent == DATA.parent / "images" / "val" for p in paths))
            objects = [obj for image in paths for obj in load_parent(image)[1]]
            self.assertEqual(len(objects), 185)
            self.assertEqual(sum(obj.get("overlap", False) for obj in objects), 61)
            paths[1] = paths[0]
            listing.write_text("\n".join(map(str, paths)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate val"):
                audit_data(data)


class OpticalTest(unittest.TestCase):
    def test_subpixel_vertex_and_duplicate_identity(self):
        import numpy as np
        from ring_center_study import group_proposals, peak
        y, x = np.mgrid[:64, :64] + .5
        score = (10 - (x-21.1)**2 - (y-23.3)**2).astype("float32")
        key, xy = peak(score, [20., 22.], 12, nearest=True)
        self.assertEqual(key, (21, 23))
        np.testing.assert_allclose(xy, [21.1, 23.3], atol=1e-5)
        a = {"class": CLASSES[0], "box": [10., 12., 30., 32.], "score": .8}
        groups = group_proposals([{**a, "score": .4}, a], score)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][0], a)

    def test_multi_peak_does_not_assume_two_sources(self):
        import numpy as np
        from multi_peak_study import propose, score_centers
        score = np.zeros((64, 64), dtype="float32")
        proposals = [[5, 5, 52, 50]] * 2
        self.assertEqual(propose(score, proposals), [])
        score[20, 12] = 1
        self.assertEqual(len(propose(score, proposals)), 1)
        score[20, 30] = .6
        points = propose(score, proposals)
        self.assertEqual(len(points), 2)
        truth = np.array([[12.5, 20.5], [30.5, 20.5]])
        self.assertEqual(score_centers(truth, points)["exact_1px"], 1)
        stats = score_centers(truth, points + points[:1])
        self.assertEqual((stats["all_1px"], stats["exact_1px"], stats["fp_1px"]), (1, 0, 1))
        self.assertEqual(score_centers(truth, [])["all_1px"], 0)

    def test_paired_scene_geometry(self):
        import numpy as np
        from pair_distance_study import scene
        image, pair, radii = scene(26121200, 18, "CW", 80, samples=1)
        other, p, a = scene(26121200, 18, "CW", 120, samples=1)
        _, single, b = scene(26121200, 18, "CW", 80, samples=1, single=1)
        self.assertFalse(np.array_equal(image, other))
        np.testing.assert_equal(pair, p)
        np.testing.assert_equal(radii, a)
        np.testing.assert_equal(single[0], pair[1])
        self.assertEqual(b[0], radii[1])
        self.assertAlmostEqual(np.linalg.norm(pair[0] - pair[1]), 18)

    def test_cross_term_control(self):
        import numpy as np
        from pair_distance_study import scene
        args = (26121300, 18, "CW", 80)
        for single in (0, 1, None):
            x, p, a = scene(*args, samples=2, single=single)
            y, q, b = scene(*args, samples=2, single=single, omit_cross=True)
            np.testing.assert_equal(p, q)
            np.testing.assert_equal(a, b)
            self.assertEqual(np.array_equal(x, y), single is not None)
