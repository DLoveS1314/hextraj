import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixtraj.datasets import TrajectoryTokenDataset
from mixtraj.evaluate import frechet_distance, haversine_distance
from mixtraj.h3_tokenizer import H3Tokenizer
from mixtraj.models import build_model


class MixTRAJSmokeTest(unittest.TestCase):
    def test_paper_pseudo_octal_roundtrip(self):
        tokenizer = H3Tokenizer(resolution=10)
        h3_cell = "8a39690b4747fff"
        pseudo = tokenizer.h3_to_pseudo_octal(h3_cell)
        self.assertEqual(pseudo, "1c551026435077777")
        self.assertEqual(tokenizer.pseudo_octal_to_h3(pseudo), h3_cell)

    def test_coordinate_token_roundtrip_shape(self):
        tokenizer = H3Tokenizer(resolution=10)
        token_ids = tokenizer.encode_cell_tokens(50.5, 0.0)
        self.assertEqual(len(token_ids), tokenizer.cell_token_length)
        decoded = tokenizer.decode_cell_token_ids(token_ids)
        self.assertTrue(decoded.h3_cell.startswith("8a"))
        self.assertIsInstance(decoded.lat, float)
        self.assertIsInstance(decoded.lon, float)

    def test_metrics_identical_trajectory(self):
        trajectory = [(50.0, 0.0), (50.01, 0.02), (50.02, 0.04)]
        self.assertAlmostEqual(frechet_distance(trajectory, trajectory), 0.0, places=6)
        self.assertAlmostEqual(haversine_distance(50.0, 0.0, 50.0, 0.0), 0.0, places=6)

    def test_token_dataset_slices_on_cell_boundaries(self):
        token_ids = [list(range(64))]
        dataset = TrajectoryTokenDataset(token_ids, context_length=16, prediction_length=16, cell_token_length=16)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset[0]["input_ids"].shape[0], 32)
        self.assertEqual(int(dataset[1]["start_token_idx"]), 16)

    def test_model_factory_forward_returns_eval_loss(self):
        model = build_model(
            {
                "name": "mixtraj",
                "hidden_size": 32,
                "n_layers": 1,
                "n_heads": 4,
                "n_kv_heads": 2,
                "n_experts": 2,
                "experts_per_token": 1,
                "sliding_window": 16,
                "max_seq_len": 32,
            },
            vocab_size=270,
        )
        model.eval()
        outputs = model(torch.randint(0, 270, (2, 16)))
        self.assertEqual(outputs["logits"].shape, (2, 16, 270))
        self.assertIsNotNone(outputs["loss"])


if __name__ == "__main__":
    unittest.main()
