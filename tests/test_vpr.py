"""Focused tests for the required VPR components."""

import json
import hashlib
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from main import _write_markdown_results, main
from models.aggregators import GeM, NetVLAD, SALAD
from models.resnet import ResNetDescriptor
from parser import parse_args
from training import train
from utils import contrastive_loss, save_checkpoint
from datasets.train_dataset import coordinates_from_gsv_path
from experiments.generalization import main as generalization_main, measure_descriptors, sample_places
from experiments.hard_negatives import diagnose, validate_samples
from experiments.pair_similarities import measure_pairs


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
    def test_topk_uses_per_image_hard_negatives_and_geographic_filter(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        initial = torch.tensor([
            [1.0, 0.0], [1.0, 0.0],
            [0.8, 0.6], [0.8, 0.6],
            [0.6, 0.8], [0.6, 0.8],
        ])
        coordinates = torch.tensor([
            [0.0, 0.0], [0.0, 0.0],
            [0.0, 0.0001], [0.0, 0.0001],
            [0.0, 0.001], [0.0, 0.001],
        ], dtype=torch.float64)
        for objective in ("cosine", "euclidean"):
            with self.subTest(objective=objective):
                descriptors = initial.clone().requires_grad_()
                value = contrastive_loss(
                    descriptors, labels, loss=objective, negative_mining="topk",
                    hard_negatives=1, coordinates=coordinates, negative_exclusion_meters=25,
                )
                if objective == "cosine":
                    expected = ((0.6 - 0.5) * 2 + (0.96 - 0.5) * 4) / 6
                else:
                    d06 = math.sqrt(2 - 2 * 0.6)
                    d096 = math.sqrt(2 - 2 * 0.96)
                    expected = 0.5 * (2 * (1 - d06) ** 2 + 4 * (1 - d096) ** 2) / 6
                self.assertAlmostEqual(value.item(), expected, places=5)
                value.backward()
                self.assertTrue(torch.isfinite(descriptors.grad).all())

    def test_topk_with_fewer_candidates_and_no_candidates(self):
        labels = torch.tensor([0, 0, 1, 1])
        descriptors = torch.tensor([[1.0, 0.0]] * 4, requires_grad=True)
        coordinates = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.001], [0.0, 0.001]])
        value = contrastive_loss(
            descriptors, labels, loss="euclidean", negative_mining="topk",
            hard_negatives=5, coordinates=coordinates,
        )
        self.assertAlmostEqual(value.item(), 0.5)
        value.backward()
        self.assertTrue(torch.isfinite(descriptors.grad).all())
        with self.assertRaisesRegex(ValueError, "no eligible negatives"):
            contrastive_loss(
                descriptors, labels, negative_mining="topk",
                coordinates=torch.zeros_like(coordinates),
            )

    def test_mining_modes_isolate_hard_selection_and_distance_filtering(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        descriptors = torch.tensor([
            [1.0, 0.0], [1.0, 0.0],
            [0.8, 0.6], [0.8, 0.6],
            [0.6, 0.8], [0.6, 0.8],
        ])
        coordinates = torch.tensor([
            [0.0, 0.0], [0.0, 0.0],
            [0.0, 0.0001], [0.0, 0.0001],
            [0.0, 0.001], [0.0, 0.001],
        ], dtype=torch.float64)

        hard_only = contrastive_loss(
            descriptors,
            labels,
            loss="cosine",
            negative_mining="hard",
            hard_negatives=1,
        )
        distance_only = contrastive_loss(
            descriptors,
            labels,
            loss="cosine",
            negative_mining="distance",
            coordinates=coordinates,
            negative_exclusion_meters=25,
        )

        self.assertAlmostEqual(hard_only.item(), 61 / 150, places=6)
        self.assertAlmostEqual(distance_only.item(), 0.28, places=6)

    def test_gsv_coordinates_validate_and_preserve_hemisphere(self):
        name = "@0369415.05@6172669.77@21@H@-34.57946@-058.42374@foo@.jpg"
        self.assertEqual(coordinates_from_gsv_path(name), (-34.57946, -58.42374))
        with self.assertRaisesRegex(ValueError, "latitude"):
            coordinates_from_gsv_path("@1@2@3@4@nan@10@foo@.jpg")

    def test_pair_statistics_preserve_loss_and_gradients(self):
        labels = torch.tensor([0, 0, 1, 1])
        initial = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.6, 0.8]])
        for objective in ("cosine", "euclidean"):
            with self.subTest(objective=objective):
                baseline = initial.clone().requires_grad_()
                measured = initial.clone().requires_grad_()
                loss = contrastive_loss(baseline, labels, loss=objective)
                measured_loss, stats = contrastive_loss(
                    measured, labels, loss=objective, return_pair_stats=True
                )
                loss.backward()
                measured_loss.backward()
                torch.testing.assert_close(loss, measured_loss)
                torch.testing.assert_close(baseline.grad, measured.grad)
                self.assertEqual(stats["positive_pair_count"].item(), 2)
                self.assertEqual(stats["negative_pair_count"].item(), 4)
                self.assertAlmostEqual(stats["positive_similarity_sum"].item(), 2.0)
                self.assertAlmostEqual(stats["negative_similarity_sum"].item(), 2.4, places=6)
                self.assertTrue(all(not value.requires_grad for value in stats.values()))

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
    def test_training_and_resume_settings_for_mining_and_augmentation(self):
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
                    path = root / f"@1@2@1@N@0@{i * 0.01}@image{j}@{i}@.jpg"
                    Image.new("RGB", (2, 2), (i * 30, j * 30, 0)).save(path)
                    paths.append(path)
                places[str(i)] = paths
            args = parse_args([
                "--mode", "train", "--aggregation", "avg", "--output-dir", str(root),
                "--loss", "cosine", "--epochs", "1", "--batch-size", "2",
                "--images-per-place", "2", "--min-images-per-place", "2",
                "--val-fraction", "0.2", "--steps-per-epoch", "2", "--num-workers", "0",
                "--negative-mining", "topk", "--hard-negatives", "1",
                "--no-data-augmentation",
            ])
            with (
                patch("training.group_gsv_images", return_value=places),
                patch("training.ResNetDescriptor", FakeModel),
                patch("training.make_transform", return_value=lambda image: torch.tensor([1.0, float(image.getpixel((0, 0))[0]) / 255])) as make_transform,
                patch("training.validation_recall", return_value=[50.0] * 4),
            ):
                train(args, torch.device("cpu"))
                make_transform.assert_called_once_with(training=False)
                metadata = {"mode": "topk", "hard_negatives": 1, "negative_exclusion_meters": 25.0}
                checkpoint = torch.load(root / "last.pt", weights_only=False)
                history = json.loads((root / "training_history.json").read_text())
                self.assertEqual(checkpoint["negative_mining"], metadata)
                self.assertEqual(history["negative_mining"], metadata)
                self.assertIs(checkpoint["data_augmentation"], False)
                self.assertIs(history["data_augmentation"], False)
                args.resume = root / "last.pt"
                args.epochs = 2
                args.hard_negatives = 2
                with self.assertRaisesRegex(ValueError, "negative mining settings"):
                    train(args, torch.device("cpu"))
                args.hard_negatives = 1
                args.data_augmentation = True
                with self.assertRaisesRegex(ValueError, "Resume checkpoint data augmentation"):
                    train(args, torch.device("cpu"))
                args.data_augmentation = False
                history_path = root / "training_history.json"
                history_path.write_text(json.dumps({**history, "data_augmentation": True}))
                with self.assertRaisesRegex(ValueError, "Existing training history data augmentation"):
                    train(args, torch.device("cpu"))
                history_path.write_text(json.dumps(history))
                train(args, torch.device("cpu"))
                self.assertEqual(torch.load(root / "last.pt", weights_only=False)["epoch"], 2)

    def test_data_augmentation_defaults_to_enabled_for_legacy_resume(self):
        for flags in ([], ["--data-augmentation"]):
            with self.subTest(flags=flags):
                self.assertIs(parse_args(["--mode", "train", *flags]).data_augmentation, True)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            torch.save({"loss": {"name": "euclidean_contrastive", "margin": 1.0}}, path)
            args = parse_args([
                "--mode", "train", "--resume", str(path), "--output-dir", directory,
                "--no-data-augmentation",
            ])
            with self.assertRaisesRegex(ValueError, "Resume checkpoint data augmentation"):
                train(args, torch.device("cpu"))

    def test_train_history_saves_pair_totals_and_resumes_legacy_history(self):
        class FakeDataset(torch.utils.data.Dataset):
            def __init__(self, places, transform, images_per_place):
                self.count = len(places)

            def __len__(self):
                return self.count

            def __getitem__(self, index):
                return torch.tensor([[1.0, float(index + 1)], [1.0, float(index + 2)]]), torch.tensor([index, index])

        class FakeModel(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2, bias=False)
                self.aggregation = "avg"
                self.aggregation_config = {}

            def forward(self, images):
                return self.linear(images)

        places = {str(i): [f"{i}_1", f"{i}_2"] for i in range(6)}
        with tempfile.TemporaryDirectory() as directory:
            args = parse_args([
                "--mode", "train", "--aggregation", "avg", "--output-dir", directory,
                "--loss", "cosine", "--epochs", "1", "--batch-size", "2",
                "--images-per-place", "2", "--min-images-per-place", "2",
                "--val-fraction", "0.2", "--steps-per-epoch", "2", "--num-workers", "0",
            ])
            with (
                patch("training.group_gsv_images", return_value=places),
                patch("training.PlaceDataset", FakeDataset),
                patch("training.ResNetDescriptor", FakeModel),
                patch("training.validation_recall", return_value=[50.0] * 4),
            ):
                train(args, torch.device("cpu"))
                history_path = Path(directory) / "training_history.json"
                history = json.loads(history_path.read_text())
                metrics = history["history"][0]["train_pair_similarity"]
                self.assertEqual(metrics["positive_pair_count"], 4)
                self.assertEqual(metrics["negative_pair_count"], 8)
                for pair_type in ("positive", "negative"):
                    self.assertAlmostEqual(
                        metrics[f"mean_{pair_type}_similarity"],
                        metrics[f"{pair_type}_similarity_sum"] / metrics[f"{pair_type}_pair_count"],
                    )
                del history["history"][0]["train_pair_similarity"]
                history_path.write_text(json.dumps(history))
                args.resume = Path(directory) / "last.pt"
                args.epochs = 2
                train(args, torch.device("cpu"))
                resumed = json.loads(history_path.read_text())["history"]
                self.assertNotIn("train_pair_similarity", resumed[0])
                self.assertEqual(resumed[1]["train_pair_similarity"]["positive_pair_count"], 4)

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


class GeneralizationExperimentTests(unittest.TestCase):
    def test_samples_reproduce_validation_pairs_and_are_fixed(self):
        places = {str(i): [Path(f"{i}_{j}.jpg") for j in range(5)] for i in range(3)}
        ids = list(places)
        samples = sample_places(places, ids, 42, 44)
        rng = random.Random(42)
        self.assertEqual([sample[:2] for sample in samples], [rng.sample(places[i], 2) for i in ids])
        self.assertEqual(samples, sample_places(places, ids, 42, 44))
        self.assertTrue(all(len(set(sample)) == 4 for sample in samples))

    def test_metrics_include_final_single_place_in_loss(self):
        descriptors = torch.eye(3).unsqueeze(1).expand(-1, 4, -1).clone()
        metrics = measure_descriptors(descriptors, 2, "cosine", 0.5, torch.device("cpu"))
        self.assertEqual(metrics["R@1"], 100.0)
        self.assertEqual(metrics["places"], 3)
        self.assertAlmostEqual(metrics["contrastive_loss"], 0.0)

    def test_experiment_compares_same_samples_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_ids, validation_ids = ["t0", "t1", "t2"], ["v0", "v1", "v2"]
            payload = json.dumps(
                {"train": train_ids, "validation": validation_ids}, separators=(",", ":")
            )
            split = {
                "training_place_ids": train_ids,
                "validation_place_ids": validation_ids,
                "hash": hashlib.sha256(payload.encode()).hexdigest(),
                "seed": 42,
            }
            (root / "split.json").write_text(json.dumps(split))
            places = {
                place: [root / f"{place}_{i}.jpg" for i in range(4)]
                for place in train_ids + validation_ids
            }

            class DummyModel:
                output_dim = 3

                def to(self, device):
                    return self

            seen_paths = []

            def fake_extract(model, paths, device, batch_size, num_workers):
                seen_paths.append(paths)
                return torch.eye(3).repeat_interleave(4, dim=0).numpy()

            with (
                patch("experiments.generalization.group_gsv_images", return_value=places),
                patch("experiments.generalization.ResNetDescriptor", return_value=DummyModel()),
                patch("experiments.generalization.load_checkpoint", return_value=(DummyModel(), 1)),
                patch("experiments.generalization.extract_descriptors", side_effect=fake_extract),
            ):
                output = root / "results.json"
                args = ["--run-dir", str(root), "--output", str(output), "--num-workers", "0"]
                generalization_main(args)
                result = json.loads(output.read_text())
                self.assertEqual(set(result["models"]), {"frozen", "best", "last"})
                self.assertEqual(result["models"]["best"]["validation"]["R@1"], 100.0)
                self.assertEqual(seen_paths[0], seen_paths[2])
                self.assertEqual(seen_paths[1], seen_paths[3])
                self.assertEqual(seen_paths[0], seen_paths[4])
                self.assertEqual(seen_paths[1], seen_paths[5])
                with self.assertRaises(FileExistsError):
                    generalization_main(args)


class PairSimilaritiesExperimentTests(unittest.TestCase):
    def test_loss_terms_for_both_objectives(self):
        descriptors = torch.tensor([[1.0, 0.0], [0.6, 0.8]]).unsqueeze(1).expand(-1, 4, -1)
        cosine = measure_pairs(descriptors, 32, "cosine", 0.5, torch.device("cpu"))
        self.assertAlmostEqual(cosine["positive_similarity"], 1.0)
        self.assertAlmostEqual(cosine["negative_similarity"], 0.6, places=6)
        self.assertAlmostEqual(cosine["positive_loss"], 0.0)
        self.assertAlmostEqual(cosine["negative_loss"], 0.1, places=6)
        self.assertEqual(cosine["active_negative_fraction"], 1.0)
        euclidean = measure_pairs(descriptors, 32, "euclidean", 1.0, torch.device("cpu"))
        self.assertAlmostEqual(euclidean["negative_loss"], 0.5 * (1 - math.sqrt(0.8)) ** 2, places=6)
        self.assertEqual(euclidean["positive_pairs"], 12)
        self.assertEqual(euclidean["negative_pairs"], 16)

    def test_matches_generalization_weighting_with_remainder(self):
        torch.manual_seed(42)
        descriptors = torch.nn.functional.normalize(torch.rand(5, 4, 8), dim=2)
        for loss, margin in (("cosine", 0.5), ("euclidean", 1.0)):
            with self.subTest(loss=loss):
                result = measure_pairs(descriptors, 2, loss, margin, torch.device("cpu"))
                reference = measure_descriptors(descriptors, 2, loss, margin, torch.device("cpu"))
                self.assertAlmostEqual(result["contrastive_loss"], reference["contrastive_loss"], places=6)
                self.assertEqual((result["batches"], result["positive_pairs"], result["negative_pairs"]), (2, 30, 64))


class HardNegativesExperimentTests(unittest.TestCase):
    def test_ranking_ties_and_hardest_negative_identity(self):
        samples = [
            {"place_id": name, "images": [f"{name}_gallery", f"{name}_query"]}
            for name in ("a", "b", "c")
        ]
        gallery = torch.eye(3)
        queries = torch.tensor([[0.8, 0.9, 0.1], [0.2, 0.5, 0.5], [0.1, 0.2, 0.9]])
        result = diagnose(gallery, queries, samples, torch.device("cpu"))
        first, second, third = result["per_query"]
        self.assertEqual((first["positive_rank"], first["hardest_negative_place_id"]), (2, "b"))
        self.assertEqual(first["hardest_negative_image"], "b_gallery")
        self.assertAlmostEqual(first["positive_minus_negative"], -0.1, places=5)
        self.assertEqual((second["positive_rank"], second["tied_negatives"]), (1, 1))
        self.assertEqual(third["positive_rank"], 1)
        self.assertEqual(result["queries_with_ties"], 1)
        self.assertAlmostEqual(result["negative_strictly_ahead_pct"], 100 / 3)
        self.assertAlmostEqual(result["tied_at_top_pct"], 100 / 3)
        self.assertAlmostEqual(result["positive_strictly_first_pct"], 100 / 3)

    def test_rejects_duplicate_or_wrong_split_places(self):
        split = {
            "hash": "abc", "seed": 42,
            "training_place_ids": ["a", "b"],
            "validation_place_ids": ["c", "d"],
        }
        report = {
            "split_hash": "abc", "seed": 42,
            "samples": {
                "train": [{"place_id": x, "images": ["gallery", "query"]} for x in ("a", "b")],
                "validation": [{"place_id": x, "images": ["gallery", "query"]} for x in ("c", "d")],
            },
        }
        self.assertEqual(validate_samples(report, split), report["samples"])
        report["samples"]["validation"][0]["place_id"] = "a"
        with self.assertRaisesRegex(ValueError, "validation samples"):
            validate_samples(report, split)


if __name__ == "__main__":
    unittest.main()
