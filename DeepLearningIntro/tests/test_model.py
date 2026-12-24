import tempfile
import unittest
from pathlib import Path

from src.model import load_model


class ModelLoadingTests(unittest.TestCase):
    def test_missing_model_explains_explicit_training_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing_model = Path(temporary) / "missing.pkl"
            with self.assertRaises(FileNotFoundError) as context:
                load_model(missing_model)

        self.assertIn("python -m src.train", str(context.exception))
        self.assertIn("Modelo não encontrado", str(context.exception))


if __name__ == "__main__":
    unittest.main()
