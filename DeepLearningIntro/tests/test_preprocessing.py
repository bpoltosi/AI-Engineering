import tempfile
import unittest
from pathlib import Path

from src.preprocessing import collect_image_paths


class PreprocessingTests(unittest.TestCase):
    def test_finds_supported_images_recursively(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "mixed").mkdir()
            (root / "known" / "nested").mkdir(parents=True)
            (root / "mixed" / "cat.jpg").touch()
            (root / "known" / "nested" / "dog.PNG").touch()
            (root / "ignored.txt").touch()

            images = collect_image_paths(root)
            self.assertCountEqual([path.name for path in images], ["cat.jpg", "dog.PNG"])

    def test_accepts_single_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "cat.webp"
            image.touch()
            self.assertEqual(collect_image_paths(image), [image.resolve()])

    def test_rejects_missing_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                collect_image_paths(Path(temporary) / "missing")

    def test_rejects_directory_without_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "notes.txt").touch()
            with self.assertRaises(ValueError):
                collect_image_paths(temporary)

    def test_rejects_unsupported_single_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            file_path = Path(temporary) / "notes.txt"
            file_path.touch()
            with self.assertRaises(ValueError):
                collect_image_paths(file_path)


if __name__ == "__main__":
    unittest.main()
