import tempfile
import unittest
from pathlib import Path

import numpy as np

from image.feature_grid import load_scene, make_grid


class FeatureGridTests(unittest.TestCase):
    def test_grid_preserves_each_scene_and_feature(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            arrays = []
            for index in range(2):
                path = Path(directory) / f"scene_{index}.npz"
                planes = [
                    np.full((4, 4), 20 + index, dtype=np.uint8),
                    np.full((4, 6, 1), 60 + index, dtype=np.uint8),
                    np.full((4, 6, 1), 100 + index, dtype=np.uint8),
                ]
                np.savez(path, im_gray=planes[0], cap_loc_im=planes[1], cap_glb_im=planes[2])
                paths.append(path)
                arrays.append(planes)

            grid = np.asarray(make_grid(paths))
            for row, planes in enumerate(arrays):
                y = 70 + row * (40 + 35 + 4 + 20) + 40 + 35
                for column, plane in enumerate(planes):
                    plane = np.squeeze(plane)
                    x = 20 + column * (6 + 20) + (6 - plane.shape[1]) // 2
                    np.testing.assert_array_equal(grid[y:y + plane.shape[0], x:x + plane.shape[1]], plane)

    def test_missing_feature_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.npz"
            np.savez(path, im_gray=np.zeros((4, 4), dtype=np.uint8))
            with self.assertRaisesRegex(KeyError, "cap_loc_im"):
                load_scene(path)


if __name__ == "__main__":
    unittest.main()
