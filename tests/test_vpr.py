"""Focused tests for the required VPR components."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from main import _write_markdown_results, main
from models.aggregators import GeM, NetVLAD, SALAD
from models.resnet import ResNetDescriptor
from parser import parse_args
from training import train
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
    def test_cosine_loss_matches_original_linear_hinge(self):
        descriptors = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.8, -0.6], [0.8, -0.6]],
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = contrastive_loss(descriptors, torch.tensor([0, 0, 1, 1]), loss="cosine")
        self.assertAlmostEqual(loss.item(), 0.5 + 0.5 * (0.8 - 0.5))
        loss.backward()
        self.assertTrue(torch.isfinite(descriptors.grad).all())

    def test_cosine_margin_rejects_euclidean_only_value(self):
        with self.assertRaisesRegex(ValueError, "--similarity-margin.*between -1 and 1"):
            main(["--mode", "train", "--loss", "cosine", "--similarity-margin", "1.5"])

    def test_separately_averages_positive_and_all_negative_pairs(self):
        descriptors = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.8, -0.6], [0.8, -0.6]],
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = contrastive_loss(descriptors, torch.tensor([0, 0, 1, 1]))
        expected = 0.5 + 0.25 * (1 - math.sqrt(0.4)) ** 2
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertTrue(torch.isfinite(descriptors.grad).all())
        self.assertGreater(descriptors.grad.norm().item(), 0)

    def test_negative_pairs_at_margin_have_zero_loss_and_gradient(self):
        descriptors = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = contrastive_loss(
            descriptors, torch.tensor([0, 0, 1, 1]), margin=math.sqrt(2)
        )
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(descriptors.grad, torch.zeros_like(descriptors))

    def test_coincident_negatives_have_finite_gradients_with_half_precision_input(self):
        descriptors = torch.tensor(
            [[1.0, 0.0]] * 3, dtype=torch.float16, requires_grad=True
        )
        loss = contrastive_loss(descriptors, torch.tensor([0, 0, 1]))
        self.assertEqual(loss.item(), 0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(descriptors.grad).all())

    def test_rejects_batch_without_either_pair_type(self):
        for labels, missing in [([0, 0], "negative"), ([0, 1], "positive")]:
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(ValueError, f"at least one {missing} pair"):
                    contrastive_loss(torch.randn(2, 4), torch.tensor(labels))


class InterfaceTests(unittest.TestCase):
    def test_validate_frozen_reuses_saved_ids_and_seed_without_benchmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "split.json"
            split.write_text(json.dumps({"seed": 19, "validation_place_ids": ["c", "a"]}))
            images = root / "images"
            images.mkdir()
            for place_id in ("a", "b", "c"):
                for index in range(2):
                    (images / f"{index}@{place_id}@.jpg").touch()
            output = root / "output"
            with (
                patch("main.ResNetDescriptor") as descriptor,
                patch("main.validation_recall", return_value=[50.0, 100.0, 100.0, 100.0]) as recall,
                patch("main.evaluate_benchmarks") as benchmarks,
                patch("main.train") as train_run,
            ):
                main([
                    "--mode", "validate-frozen", "--train-dir", str(images),
                    "--split", str(split), "--output-dir", str(output),
                ])
                descriptor.assert_called_once_with(
                    "avg", pretrained=True, backbone_training="frozen", backbone_name="resnet18"
                )
                recall.assert_called_once()
                _, places, validation_ids, _, args = recall.call_args.args
                self.assertEqual(validation_ids, ["c", "a"])
                self.assertEqual(args.seed, 19)
                self.assertEqual(places["c"], sorted(images.glob("*@c@.jpg")))
                benchmarks.assert_not_called()
                train_run.assert_not_called()
            report = json.loads((output / "frozen_validation.json").read_text())
            self.assertEqual(report["metrics"], {"R@1": 50, "R@5": 100, "R@10": 100, "R@20": 100})
            self.assertEqual(report["validation_places"], 2)

    def test_validate_frozen_does_not_drop_places_with_insufficient_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "split.json"
            split.write_text(json.dumps({"seed": 19, "validation_place_ids": ["a"]}))
            (root / "0@a@.jpg").touch()
            with self.assertRaisesRegex(ValueError, "missing or have fewer than two images.*a"):
                main([
                    "--mode", "validate-frozen", "--train-dir", str(root), "--split", str(split),
                ])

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
        args = parse_args(["--mode", "train", "--aggregation", "gem", "--euclidean-margin", "0.8"])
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
        self.assertEqual(checkpoint["loss"]["name"], "euclidean_contrastive")
        self.assertEqual(checkpoint["loss"]["margin"], 0.8)

    def test_resume_rejects_mismatched_checkpoint_margin(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            torch.save({"loss": {"name": "euclidean_contrastive", "margin": 0.8}}, path)
            args = parse_args(["--mode", "train", "--resume", str(path), "--output-dir", directory])
            with self.assertRaisesRegex(ValueError, r"Resume checkpoint.*margin 0\.8"):
                train(args, torch.device("cpu"))

    def test_resume_rejects_mismatched_history_margin(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            torch.save({"loss": {"name": "euclidean_contrastive", "margin": 1.0}}, path)
            history = Path(directory) / "training_history.json"
            saved_history = {"loss": {"name": "euclidean_contrastive", "margin": 0.8}}
            history.write_text(json.dumps(saved_history))
            args = parse_args(["--mode", "train", "--resume", str(path), "--output-dir", directory])
            with self.assertRaisesRegex(ValueError, r"Existing training history.*margin 0\.8"):
                train(args, torch.device("cpu"))
            self.assertEqual(json.loads(history.read_text()), saved_history)

    def test_resume_rejects_other_loss_even_when_numeric_margins_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            for saved, active in (("cosine", "euclidean"), ("euclidean", "cosine")):
                with self.subTest(saved=saved, active=active):
                    torch.save({"loss": {"name": f"{saved}_contrastive", "margin": 0.8}}, path)
                    args = parse_args([
                        "--mode", "train", "--resume", str(path), "--output-dir", directory,
                        "--loss", active, "--euclidean-margin", "0.8", "--similarity-margin", "0.8",
                    ])
                    with self.assertRaisesRegex(ValueError, f"Resume checkpoint.*{saved}_contrastive.*--loss={active}"):
                        train(args, torch.device("cpu"))

    def test_resume_does_not_append_to_history_from_other_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            torch.save({"loss": {"name": "cosine_contrastive", "margin": 0.5}}, path)
            history = Path(directory) / "training_history.json"
            history.write_text(json.dumps({"loss": {"name": "euclidean_contrastive", "margin": 0.5}}))
            args = parse_args([
                "--mode", "train", "--resume", str(path), "--output-dir", directory,
                "--loss", "cosine",
            ])
            with self.assertRaisesRegex(ValueError, "Existing training history.*euclidean_contrastive.*--loss=cosine"):
                train(args, torch.device("cpu"))

    def test_evaluation_loads_legacy_cosine_checkpoint(self):
        def offline_model(*args, **kwargs):
            return ResNetDescriptor(*args, **{**kwargs, "pretrained": False})

        model = ResNetDescriptor("avg", backbone_training="frozen")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save(
                {
                    "backbone_training": "frozen",
                    "aggregation": "avg",
                    "model_state_dict": model.state_dict(),
                    "similarity_margin": 0.5,
                    "loss": {"name": "cosine_contrastive"},
                },
                path,
            )
            with (
                patch("main.ResNetDescriptor", side_effect=offline_model),
                patch("main.evaluate_benchmarks", return_value={}),
            ):
                main(["--mode", "evaluate", "--checkpoint", str(path), "--output-dir", directory])
            results = json.loads((Path(directory) / "results.json").read_text())
        self.assertTrue(any(name.endswith("/best.pt)") for name in results))


if __name__ == "__main__":
    unittest.main()
