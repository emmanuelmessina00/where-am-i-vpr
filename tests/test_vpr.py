"""Focused tests for the required VPR components."""

from pathlib import Path
import tempfile
import unittest

import torch

from main import _write_markdown_results
from models.aggregators import GeM, NetVLAD, SALAD
from models.resnet import ResNetDescriptor
from parser import parse_args
from utils import contrastive_loss, save_checkpoint


class AggregatorTests(unittest.TestCase):
    def test_resnet_stops_after_conv4(self):
        model = ResNetDescriptor("avg", backbone_training="frozen")
        features = model.extract_features(torch.rand(1, 3, 224, 224))
        self.assertEqual(features.shape, (1, 256, 14, 14))

    def test_gem_has_expected_shape_and_gradient(self):
        features = torch.rand(2, 8, 4, 4, requires_grad=True)
        output = GeM()(features)
        self.assertEqual(output.shape, (2, 8, 1, 1))
        output.sum().backward()
        self.assertIsNotNone(features.grad)

    def test_netvlad_initialization_and_forward(self):
        layer = NetVLAD(256, num_clusters=4)
        layer.initialize_clusters(torch.randn(32, 256), seed=1)
        output = layer(torch.randn(2, 256, 4, 4))
        self.assertEqual(output.shape, (2, 1024))
        self.assertTrue(torch.allclose(output.norm(dim=1), torch.ones(2), atol=1e-5))

    def test_salad_outputs_expected_dimension(self):
        layer = SALAD(
            256,
            num_clusters=4,
            cluster_dim=8,
            token_dim=16,
            dropout=0.0,
        )
        output = layer(torch.randn(2, 256, 4, 4))
        self.assertEqual(output.shape, (2, 48))
        self.assertTrue(torch.isfinite(output).all())

    def test_backbone_training_modes_only_enable_expected_layers(self):
        full = ResNetDescriptor("gem", backbone_training="full")
        partial = ResNetDescriptor("gem", backbone_training="conv4")
        frozen = ResNetDescriptor("gem", backbone_training="frozen")
        self.assertTrue(all(parameter.requires_grad for parameter in full.backbone.parameters()))
        self.assertTrue(
            all(parameter.requires_grad for parameter in partial.backbone.conv4.parameters())
        )
        self.assertTrue(
            not any(
                parameter.requires_grad
                for name, parameter in partial.backbone.named_parameters()
                if not name.startswith("conv4.")
            )
        )
        self.assertTrue(
            not any(parameter.requires_grad for parameter in frozen.backbone.parameters())
        )


class LossTests(unittest.TestCase):
    def test_easy_batch_has_zero_loss(self):
        descriptors = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        loss = contrastive_loss(descriptors, torch.tensor([0, 0, 1, 1]), margin=0.0)
        self.assertEqual(loss.item(), 0.0)

    def test_loss_is_differentiable(self):
        descriptors = torch.randn(8, 16, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        loss = contrastive_loss(descriptors, labels)
        loss.backward()
        self.assertIsNotNone(descriptors.grad)
        self.assertTrue(torch.isfinite(loss))

    def test_rejects_batch_without_negative_pairs(self):
        with self.assertRaises(ValueError):
            contrastive_loss(torch.randn(2, 4), torch.tensor([0, 0]))


class InterfaceTests(unittest.TestCase):
    def test_parser_exposes_required_aggregations(self):
        args = parse_args(["--mode", "train", "--aggregation", "salad"])
        self.assertEqual(args.backbone, "resnet18")
        self.assertEqual(args.salad_clusters, 64)

    def test_markdown_report_contains_all_recall_columns(self):
        results = {
            "model": {
                "metadata": {
                    "aggregation": "gem",
                    "output_dimensionality": 256,
                },
                "benchmarks": {
                    "SF-XS": {
                        "test": {"R@1": 1.0, "R@5": 2.0, "R@10": 3.0}
                    }
                },
            }
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "results.md"
            _write_markdown_results(path, results)
            text = path.read_text()
        self.assertIn("| Model | Aggregation | Dim. | Dataset |", text)
        self.assertIn("| model | GEM | 256 | SF-XS | test | 1.00 | 2.00 | 3.00 |", text)

    def test_checkpoint_round_trip_preserves_model_and_aggregation_config(self):
        args = parse_args(["--mode", "train", "--aggregation", "gem"])
        args.gem_p = 2.5
        args.training_split_hash = "test-split"
        args.training_place_ids = ["a"]
        args.validation_place_ids = ["b"]
        model = ResNetDescriptor(
            "gem",
            backbone_training="conv4",
            gem_p=2.5,
        )
        optimizer = torch.optim.SGD(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=args.learning_rate,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "last.pt"
            save_checkpoint(
                checkpoint_path, model, optimizer, scaler, 1, 12.5, args
            )
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
        self.assertEqual(checkpoint["aggregation"], "gem")
        self.assertEqual(checkpoint["aggregation_config"]["gem_p"], 2.5)
        self.assertEqual(checkpoint["training_split_hash"], "test-split")
        self.assertIn("model_state_dict", checkpoint)
        self.assertIn("optimizer_state_dict", checkpoint)


if __name__ == "__main__":
    unittest.main()
