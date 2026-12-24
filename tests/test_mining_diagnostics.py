import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from parser import parse_args
from training import train
from utils import contrastive_loss


class MiningDiagnosticsTests(unittest.TestCase):
    def test_counts_selection_and_loss_without_changing_gradients(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        initial = torch.tensor([
            [1.0, 0.0], [1.0, 0.0],
            [0.8, 0.6], [0.8, 0.6],
            [0.6, 0.8], [0.6, 0.8],
        ])
        coordinates = torch.tensor([
            [500000.0, 6100000.0], [500000.0, 6100000.0],
            [500010.0, 6100000.0], [500010.0, 6100000.0],
            [500100.0, 6100000.0], [500100.0, 6100000.0],
        ], dtype=torch.float64)
        expected = {
            "none": (0, 24, 24, 8),
            "hard": (0, 24, 6, 4),
            "distance": (8, 16, 16, 8),
            "topk": (8, 16, 6, 4),
        }
        selected_weights = {
            "none": (8, 8, 8),
            "hard": (2, 0, 4),
            "distance": (0, 8, 8),
            "topk": (0, 2, 4),
        }
        for objective in ("cosine", "euclidean"):
            for mode, counts in expected.items():
                with self.subTest(objective=objective, mode=mode):
                    baseline = initial.clone().requires_grad_()
                    measured = initial.clone().requires_grad_()
                    options = {
                        "loss": objective, "negative_mining": mode,
                        "hard_negatives": 1, "coordinates": coordinates,
                        "margin": 0.9 if objective == "cosine" else 0.3,
                    }
                    loss = contrastive_loss(baseline, labels, **options)
                    measured_loss, stats = contrastive_loss(
                        measured, labels, return_pair_stats=True,
                        return_mining_stats=True, **options,
                    )
                    loss.backward()
                    measured_loss.backward()
                    torch.testing.assert_close(loss, measured_loss)
                    torch.testing.assert_close(baseline.grad, measured.grad)
                    self.assertEqual(stats["candidate_negative_count"].item(), 24)
                    self.assertEqual(stats["within_exclusion_distance_count"].item(), 8)
                    for key, value in zip(
                        ("excluded_negative_count", "eligible_negative_count",
                         "selected_negative_count", "active_negative_count"), counts,
                    ):
                        self.assertEqual(stats[key].item(), value)
                    weights = selected_weights[mode]
                    expected_similarity = sum(
                        weight * similarity
                        for weight, similarity in zip(weights, (0.8, 0.6, 0.96))
                    )
                    expected_distance = sum(
                        weight * math.sqrt(2 - 2 * similarity)
                        for weight, similarity in zip(weights, (0.8, 0.6, 0.96))
                    )
                    self.assertAlmostEqual(
                        stats["selected_negative_similarity_sum"].item(),
                        expected_similarity, places=5,
                    )
                    self.assertAlmostEqual(
                        stats["selected_negative_distance_sum"].item(),
                        expected_distance, places=5,
                    )
                    self.assertAlmostEqual(
                        (stats["positive_loss_sum"] + stats["negative_loss_sum"]).item(),
                        loss.item(), places=6,
                    )

    def test_history_diagnostics_and_resume_preserve_earlier_entries(self):
        class FakeModel(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2, bias=False)
                self.aggregation = "avg"
                self.aggregation_config = {}

            def forward(self, images):
                return self.linear(images)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            places = {}
            for i in range(6):
                paths = []
                for j in range(2):
                    path = root / f"@{500000 + i * 1000}@6100000@1@N@0@{i * 0.01}@image{j}@{i}@.jpg"
                    Image.new("RGB", (2, 2), (i * 30, j * 30, 0)).save(path)
                    paths.append(path)
                places[str(i)] = paths
            args = parse_args([
                "--mode", "train", "--aggregation", "avg", "--output-dir", str(root),
                "--loss", "euclidean", "--epochs", "1", "--batch-size", "2",
                "--images-per-place", "2", "--min-images-per-place", "2",
                "--val-fraction", "0.2", "--steps-per-epoch", "2", "--num-workers", "0",
                "--negative-mining", "none", "--mining-diagnostics",
            ])
            with (
                patch("training.group_gsv_images", return_value=places),
                patch("training.ResNetDescriptor", FakeModel),
                patch("training.make_transform", return_value=lambda image: torch.tensor([
                    1.0, float(image.getpixel((0, 0))[0]) / 255,
                ])),
                patch("training.validation_recall", return_value=[50.0] * 4),
            ):
                train(args, torch.device("cpu"))
                history_path = root / "training_history.json"
                history = json.loads(history_path.read_text())
                entry = history["history"][0]
                stats = entry["negative_mining_diagnostics"]
                self.assertEqual(stats["candidate_negative_count"], 16)
                self.assertEqual(stats["selected_negative_count"], 16)
                self.assertEqual(stats["excluded_negative_count"], 0)
                self.assertEqual(stats["selected_negative_fraction"], 1.0)
                self.assertAlmostEqual(
                    stats["mean_positive_loss"] + stats["mean_negative_loss"],
                    entry["mean_train_loss"], places=6,
                )
                del entry["negative_mining_diagnostics"]
                history_path.write_text(json.dumps(history))
                args.resume = root / "last.pt"
                args.epochs = 2
                train(args, torch.device("cpu"))
                resumed = json.loads(history_path.read_text())["history"]
                self.assertNotIn("negative_mining_diagnostics", resumed[0])
                self.assertIn("negative_mining_diagnostics", resumed[1])


if __name__ == "__main__":
    unittest.main()
