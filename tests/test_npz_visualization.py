import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from inference_data import run_inference
from npz_visualization import convert_archive


class VisualizationTests(unittest.TestCase):
    def test_image_objects_scalars_and_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            np.savez(
                path,
                im_rgb=np.zeros((8, 8, 3), dtype=np.uint8),
                im_gray=np.arange(64, dtype=np.uint8).reshape(8, 8),
                bbox_person=np.array([], dtype=float),
                bbox_car=np.array([{"x1": 1, "y1": 2, "x2": 5, "y2": 6}], dtype=object),
                name=np.array("scene"),
                depth_raw=np.arange(64, dtype=np.float32).reshape(8, 8),
            )
            result = convert_archive(path, "image")
            manifest = json.loads((result / "manifest.json").read_text())
            self.assertEqual(set(manifest), {"im_rgb", "im_gray", "bbox_person", "bbox_car", "name", "depth_raw"})
            self.assertEqual(manifest["bbox_car"]["value"][0]["x2"], 5)
            self.assertEqual(manifest["bbox_person"]["value"], [])
            self.assertEqual(manifest["name"]["value"], "scene")
            self.assertEqual(manifest["depth_raw"]["max"], 63)
            np.testing.assert_array_equal(np.array(Image.open(result / "im_gray.png")), np.arange(64).reshape(8, 8))
            for entry in manifest.values():
                for filename in entry["files"]:
                    with Image.open(result / filename) as image:
                        image.verify()

    def test_video_frames_color_and_scalar(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            color = np.zeros((2, 2, 3), dtype=np.uint8)
            color[:] = [10, 20, 200]
            frames = np.arange(20, dtype=np.uint8).reshape(2, 2, 5)
            np.savez(path, im_color=color, clslabel=np.array(82), loc_5=frames)
            result = convert_archive(path, "video")
            manifest = json.loads((result / "manifest.json").read_text())
            self.assertEqual(len(manifest["loc_5"]["files"]), 5)
            np.testing.assert_array_equal(np.array(Image.open(result / "loc_5_frame_05.png")), frames[:, :, 4])
            self.assertEqual(tuple(np.array(Image.open(result / "im_color.png"))[0, 0]), (200, 20, 10))
            self.assertTrue((result / "im_gray_derived.png").is_file())
            self.assertEqual(manifest["clslabel"]["value"], 82)

    def test_inference_stages_only_archives_and_restores_path(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "sample.npz").write_bytes(b"sample")
            (data / "npz_to_png.py").write_text("")
            (data / "sample").mkdir()

            class Model:
                data_folder = str(data)

                def model_inference(self):
                    self.staged = Path(self.data_folder)
                    self.assertions = sorted(p.name for p in self.staged.iterdir())
                    self.content = (self.staged / "sample.npz").read_bytes()

            model = Model()
            run_inference(model)
            self.assertEqual(model.assertions, ["sample.npz"])
            self.assertEqual(model.content, b"sample")
            self.assertEqual(model.data_folder, str(data))
            self.assertFalse(model.staged.exists())


if __name__ == "__main__":
    unittest.main()
