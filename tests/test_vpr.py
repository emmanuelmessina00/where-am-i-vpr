"""Unit tests for aggregators, loss/mining math, checkpointing, and frozen validation."""

import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from datasets.train_dataset import PlaceDataset, latlon_from_gsv_path
from evaluation import evaluate_benchmarks, validation_recall
from main import main
from models.aggregators import GeM, NetVLAD, SALAD, _log_sinkhorn
from models.resnet import ResNetDescriptor
from parser import parse_args
from training import train
from utils import contrastive_loss, save_checkpoint, seed_everything, split_places, write_markdown_results


class AggregatorTests(unittest.TestCase):
    # Verify conv4 truncation, aggregation shapes/gradients, and backbone freezing.
    def test_gap_is_the_cli_aggregation_name(self):
        args = parse_args(["--mode", "train", "--aggregation", "gap"])
        self.assertEqual(args.aggregation, "gap")
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            parse_args(["--mode", "train", "--aggregation", "avg"])

    def test_resnet_stops_after_conv4(self):
        model = ResNetDescriptor("gap", backbone_training="frozen")
        features = model.extract_features(torch.rand(1, 3, 224, 224))
        self.assertEqual(features.shape, (1, 256, 14, 14))

    def test_resnet_conv5_cut_returns_512_dimensions(self):
        model = ResNetDescriptor("gap", backbone_training="frozen", backbone_cut="conv5")
        images = torch.rand(1, 3, 224, 224)
        self.assertEqual(model.extract_features(images).shape, (1, 512, 7, 7))
        self.assertEqual(model(images).shape, (1, 512))
        self.assertEqual(model.output_dim, 512)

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
        layer = SALAD(256, num_clusters=4, cluster_dim=8, token_dim=16, dropout=0.0)
        output = layer(torch.randn(2, 256, 4, 4))
        self.assertEqual(output.shape, (2, 48))
        self.assertTrue(torch.isfinite(output).all())

    def test_salad_sinkhorn_matches_reference_after_three_iterations(self):
        scores = torch.tensor(
            [[[4., 0.], [3., 1.], [0., 3.], [-2., 0.], [0., -2.]]],
            dtype=torch.float64,
        )
        # Official get_matching_probs output, transposed to feature-major order.
        expected = scores.new_tensor(
            [[
                [0.612330804148, 0.037692085423, 0.349977110429],
                [0.332395358425, 0.151184745576, 0.516419895999],
                [0.010029196078, 0.677004498457, 0.312966305465],
                [0.003899966510, 0.096848261233, 0.899251772257],
                [0.030618159110, 0.013926183016, 0.955455657874],
            ]]
        )
        assignments = _log_sinkhorn(
            scores, scores.new_tensor(1.0), num_iterations=3
        ).exp()
        # The reference constructs its log-marginals in float32.
        torch.testing.assert_close(assignments, expected, rtol=0, atol=2e-8)

    def test_backbone_training_modes_only_enable_expected_layers(self):
        full = ResNetDescriptor("gem", backbone_training="full")
        partial = ResNetDescriptor("gem", backbone_training="conv4")
        frozen = ResNetDescriptor("gem", backbone_training="frozen")
        self.assertTrue(all(p.requires_grad for p in full.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in partial.backbone.conv4.parameters()))
        self.assertFalse(
            any(
                p.requires_grad
                for name, p in partial.backbone.named_parameters()
                if not name.startswith("conv4.")
            )
        )
        self.assertFalse(any(p.requires_grad for p in frozen.backbone.parameters()))


class LossTests(unittest.TestCase):
    def test_topk_uses_per_image_hard_negatives_and_geographic_filter(self):
        initial = torch.tensor([
            [1.0, 0.0], [1.0, 0.0],
            [0.8, 0.6], [0.8, 0.6],
            [0.6, 0.8], [0.6, 0.8],
        ])
        coordinates = torch.tensor([
            [0.0, 0.0], [0.0, 0.0],
            [0.0, 0.00036], [0.0, 0.00036],
            [0.0, 0.00090], [0.0, 0.00090],
        ], dtype=torch.float64)
        for objective in ("cosine", "euclidean"):
            with self.subTest(objective=objective):
                descriptors = initial.clone().requires_grad_()
                margin = 0.5 if objective == "cosine" else 1.0
                value = contrastive_loss(
                    descriptors,
                    coordinates,
                    margin=margin,
                    loss=objective,
                    negative_mining="topk",
                    hard_negatives=1,
                    negative_exclusion_meters=50,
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

    def test_mining_modes_isolate_hard_selection_and_distance_filtering(self):
        descriptors = torch.tensor([
            [1.0, 0.0], [1.0, 0.0],
            [0.8, 0.6], [0.8, 0.6],
            [0.6, 0.8], [0.6, 0.8],
        ])
        coordinates = torch.tensor([
            [0.0, 0.0], [0.0, 0.0],
            [0.0, 0.00036], [0.0, 0.00036],
            [0.0, 0.00090], [0.0, 0.00090],
        ], dtype=torch.float64)
        hard_only = contrastive_loss(
            descriptors,
            coordinates,
            margin=0.5,
            loss="cosine",
            negative_mining="hard",
            hard_negatives=1,
        )
        distance_only = contrastive_loss(
            descriptors,
            coordinates,
            margin=0.5,
            loss="cosine",
            negative_mining="distance",
            negative_exclusion_meters=50,
        )
        self.assertAlmostEqual(hard_only.item(), 61 / 150, places=6)
        self.assertAlmostEqual(distance_only.item(), 0.28, places=6)

    def test_haversine_pairs_at_antimeridian_use_meter_thresholds(self):
        descriptors = torch.tensor([
            [1.0, 0.0], [1.0, 0.0],
            [0.8, 0.6], [0.8, 0.6],
            [0.6, 0.8], [0.6, 0.8],
        ])
        coordinates = torch.tensor([
            [0.0, -179.99989], [0.0, -179.99989],
            [0.0, 179.99989], [0.0, 179.99989],
            [0.0, 179.99966], [0.0, 179.99966],
        ], dtype=torch.float64)
        _, stats = contrastive_loss(
            descriptors,
            coordinates,
            loss="cosine",
            negative_mining="distance",
            negative_exclusion_meters=25,
            return_pair_stats=True,
            return_mining_stats=True,
        )
        self.assertEqual(stats["positive_pair_count"].item(), 7)
        self.assertEqual(stats["negative_pair_count"].item(), 8)
        self.assertEqual(stats["within_exclusion_distance_count"].item(), 0)
        self.assertEqual(stats["excluded_negative_count"].item(), 0)
        self.assertEqual(stats["eligible_negative_count"].item(), 16)

    def test_training_requires_coordinates(self):
        with self.assertRaisesRegex(ValueError, "Latitude/longitude coordinates are required"):
            contrastive_loss(
                torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                None,
                negative_mining="distance",
            )

    def test_training_rejects_projected_coordinates(self):
        with self.assertRaisesRegex(ValueError, "Latitude/longitude coordinates must be finite and in range"):
            contrastive_loss(torch.eye(2), torch.tensor([[500000., 6100000.]] * 2))

    def test_batch_without_positive_or_negative_pairs_fails(self):
        descriptors = torch.tensor([[1., 0.], [0., 1.]])
        for coordinates in (
            torch.tensor([[0., 0.], [1., 0.]]),
            torch.tensor([[0., 0.], [0.00020, 0.]]),
        ):
            with self.subTest(coordinates=coordinates):
                with self.assertRaisesRegex(ValueError, "at least one positive and one negative"):
                    contrastive_loss(descriptors, coordinates)

    def test_gsv_coordinates_read_and_validate_latitude_longitude(self):
        name = "@0369415.05@6172669.77@21@H@-34.57946@-058.42374@foo@.jpg"
        self.assertEqual(latlon_from_gsv_path(name), (-34.57946, -58.42374))
        for invalid in ("@1@2@3@X@91@10@foo@.jpg", "@1@2@3@X@0@nan@foo@.jpg", "@1@2@.jpg"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "latitude"):
                latlon_from_gsv_path(invalid)

    def test_place_dataset_emits_latitude_longitude_in_degrees(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "@500000@6100000@32@T@-34@-58@pano@place@.jpg"
            Image.new("RGB", (2, 2)).save(path)
            dataset = PlaceDataset(
                {"place": [path]},
                lambda image: torch.zeros(3, 2, 2),
                1,
                include_coordinates=True,
            )
            _, _, coordinates = dataset[0]
            torch.testing.assert_close(
                coordinates,
                torch.tensor([[-34.0, -58.0]], dtype=torch.float64),
            )

    def test_cosine_loss_matches_linear_hinge(self):
        descriptors = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.8, -0.6], [0.8, -0.6]],
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = contrastive_loss(
            descriptors, torch.tensor([[0., 0.], [0., 0.], [1., 0.], [1., 0.]]),
            margin=0.5, loss="cosine"
        )
        self.assertAlmostEqual(loss.item(), 0.5 + 0.5 * (0.8 - 0.5))
        loss.backward()
        self.assertTrue(torch.isfinite(descriptors.grad).all())

    def test_separately_averages_positive_and_all_negative_pairs(self):
        descriptors = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.8, -0.6], [0.8, -0.6]],
            dtype=torch.float64,
            requires_grad=True,
        )
        coordinates = torch.tensor([[0., 0.], [0., 0.], [1., 0.], [1., 0.]])
        loss = contrastive_loss(descriptors, coordinates, margin=1.0)
        expected = 0.5 + 0.25 * (1 - math.sqrt(0.4)) ** 2
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertGreater(descriptors.grad.norm().item(), 0)

    def test_coincident_negatives_have_finite_gradients_with_half_precision_input(self):
        descriptors = torch.tensor([[1.0, 0.0]] * 3, dtype=torch.float16, requires_grad=True)
        coordinates = torch.tensor([[0., 0.], [0., 0.], [1., 0.]])
        loss = contrastive_loss(descriptors, coordinates, margin=1.0)
        self.assertEqual(loss.item(), 0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(descriptors.grad).all())


class SplitTests(unittest.TestCase):
    # Verify that validation places near a training place move to training.
    def test_split_moves_near_places_across_utm_zone_boundary(self):
        # With seed 42 and val_fraction 2/3, "a" is in training and "b", "c" are in validation.
        places = {
            "a": ["@833967@0@31@N@0@5.9999@pano0@a@.jpg"],
            "b": ["@166033@0@32@N@0@6.0001@pano1@b@.jpg"],
            "c": ["@833967@0@32@N@0@11.9999@pano2@c@.jpg"],
        }
        self.assertEqual(split_places(places, 2 / 3, 42, 0), (["a"], ["b", "c"], 0))
        self.assertEqual(split_places(places, 2 / 3, 42, 25), (["a", "b"], ["c"], 1))

    def test_split_moves_transitively_near_places(self):
        places = {
            "a": ["@500000@6100000@32@T@0@0@pano0@a@.jpg"],
            "b": ["@500020@6100000@32@T@0@0.00018@pano1@b@.jpg"],
            "c": ["@500040@6100000@32@T@0@0.00036@pano2@c@.jpg"],
        }
        self.assertEqual(split_places(places, 2 / 3, 42, 25), (["a", "b", "c"], [], 2))


class InterfaceTests(unittest.TestCase):
    def test_validation_uses_haversine_positives_not_place_ids(self):
        places = {
            "a": ["@500000@6100000@32@T@0@0@ref@a@.jpg",
                  "@500000@6100000@32@T@0@0.01000@query@a@.jpg"],
            "b": ["@500000@6100000@32@T@0@0.01020@ref@b@.jpg",
                  "@500000@6100000@32@T@0@0@query@b@.jpg"],
            "c": ["@500000@6100000@32@T@0@0.03@ref@c@.jpg",
                  "@500000@6100000@32@T@0@0.05@query@c@.jpg"],
        }
        args = SimpleNamespace(seed=42, eval_batch_size=3, num_workers=0,
                               positive_dist_threshold=25.0)
        gallery = np.eye(3, dtype=np.float32)
        queries = gallery[[1, 0, 2]]
        with (
            patch("evaluation.random.Random") as rng,
            patch("evaluation.extract_descriptors", side_effect=[gallery, queries]),
        ):
            rng.return_value.sample.side_effect = lambda paths, count: paths[:count]
            recalls = validation_recall(None, places, ["a", "b", "c"], torch.device("cpu"), args)
        self.assertEqual(recalls, [66.67] * 4)

    def test_external_benchmarks_still_accept_utm_only_filenames(self):
        args = SimpleNamespace(eval_batch_size=3, num_workers=0, positive_dist_threshold=25.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gallery, queries = root / "gallery", root / "queries"
            gallery.mkdir()
            queries.mkdir()
            (gallery / "@500000@6100000@201207@pano1@F@.jpg").touch()
            (gallery / "@500051@6100000@201207@pano2@F@.jpg").touch()
            (queries / "@500025@6100000@20141216_185047@.jpg").touch()
            descriptors = [np.eye(2, dtype=np.float32), np.array([[0., 1.]], dtype=np.float32)]
            with (
                patch("evaluation.benchmark_sets", return_value=[("SVOX", gallery, [("snow", queries)])]),
                patch("evaluation.extract_descriptors", side_effect=descriptors),
            ):
                metrics = evaluate_benchmarks(None, root, torch.device("cpu"), args)["SVOX"]["snow"]
        self.assertEqual(metrics["queries_without_positives"], 0)
        self.assertEqual(metrics["R@1"], 0.0)
        self.assertEqual(metrics["R@5"], 100.0)

    # Verify training resume, frozen validation, markdown reporting, and checkpoint round-trip.
    def test_training_and_resume_increments_epoch(self):
        class FakeModel(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2, bias=False)
                self.aggregation = "gap"
                self.aggregation_config = {}

            def forward(self, images):
                return self.linear(images)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            places = {
                str(i): [root / f"@{500000 + i * 1000}@6100000@1@N@0@{i * 0.01}@image{j}@{i}@.jpg" for j in range(2)]
                for i in range(6)
            }
            for paths in places.values():
                for path in paths:
                    Image.new("RGB", (2, 2), (10, 20, 30)).save(path)

            args = parse_args([
                "--mode", "train", "--aggregation", "gap", "--output-dir", str(root),
                "--loss", "cosine", "--epochs", "1", "--batch-size", "2",
                "--images-per-place", "2", "--min-images-per-place", "2",
                "--val-fraction", "0.2", "--steps-per-epoch", "2", "--num-workers", "0",
            ])
            with (
                patch("training.group_gsv_images", return_value=places),
                patch("training.ResNetDescriptor", FakeModel),
                # Random inputs make the weights depend on the RNG state at every step.
                patch("training.make_transform", return_value=lambda _: torch.rand(2)),
                patch("training.validation_recall", return_value=[50.0] * 4),
            ):
                seed_everything(args.seed)
                train(args, torch.device("cpu"))
                args.resume = root / "last.pt"
                args.epochs = 2
                seed_everything(args.seed)  # main.py seeds again before resuming
                train(args, torch.device("cpu"))
                resumed = torch.load(root / "last.pt", weights_only=False)
                self.assertEqual(resumed["epoch"], 2)

                # An uninterrupted two-epoch run must end with exactly the same weights.
                args.resume = None
                args.output_dir = root / "uninterrupted"
                seed_everything(args.seed)
                train(args, torch.device("cpu"))
                uninterrupted = torch.load(args.output_dir / "last.pt", weights_only=False)
                self.assertTrue(torch.equal(
                    resumed["model_state_dict"]["linear.weight"],
                    uninterrupted["model_state_dict"]["linear.weight"],
                ))

                args.resume = root / "last.pt"
                args.positive_dist_threshold = 30
                with self.assertRaisesRegex(ValueError, "different positive distance threshold"):
                    train(args, torch.device("cpu"))

                args.positive_dist_threshold = 25
                utm_checkpoint = dict(resumed)
                del utm_checkpoint["geographic_distance_metric"]
                args.resume = root / "utm.pt"
                torch.save(utm_checkpoint, args.resume)
                with self.assertRaisesRegex(ValueError, "does not use Haversine"):
                    train(args, torch.device("cpu"))

                del resumed["positive_distance_threshold_m"]
                args.resume = root / "old.pt"
                torch.save(resumed, args.resume)
                with self.assertRaisesRegex(ValueError, "predates geographic positive selection"):
                    train(args, torch.device("cpu"))

                args.resume = root / "last.pt"
                args.weight_decay = 0
                with self.assertRaisesRegex(ValueError, "checkpoint weight decay.*--weight-decay 0"):
                    train(args, torch.device("cpu"))

                args.weight_decay = 1e-4
                args.optimizer = "adamw"
                with self.assertRaisesRegex(ValueError, "optimizer 'adam'.*--optimizer 'adamw'"):
                    train(args, torch.device("cpu"))

                args.resume = None
                args.output_dir = root / "adamw"
                args.epochs = 1
                train(args, torch.device("cpu"))
                adamw = torch.load(args.output_dir / "last.pt", weights_only=False)
                self.assertEqual(adamw["optimizer"], "adamw")
                history = json.loads((args.output_dir / "training_history.json").read_text())
                self.assertEqual(history["training_args"]["optimizer"], "adamw")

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
            for cut, dimension in (("conv4", 256), ("conv5", 512)):
                output = root / cut
                with (
                    self.subTest(cut=cut),
                    patch("utils.ResNetDescriptor") as descriptor,
                    patch("evaluation.validation_recall", return_value=[50.0, 100.0, 100.0, 100.0]) as recall,
                    patch("main.evaluate_benchmarks") as benchmarks,
                    patch("main.train") as train_run,
                ):
                    descriptor.return_value.to.return_value.output_dim = dimension
                    main([
                        "--mode", "validate-frozen", "--train-dir", str(images),
                        "--split", str(split), "--output-dir", str(output),
                        "--backbone-cut", cut,
                    ])
                    descriptor.assert_called_once_with(
                        "gap", pretrained=True, backbone_training="frozen",
                        backbone_name="resnet18", backbone_cut=cut,
                    )
                    recall.assert_called_once()
                    self.assertEqual(recall.call_args.args[2], ["c", "a"])
                    self.assertEqual(recall.call_args.args[4].seed, 19)
                    benchmarks.assert_not_called()
                    train_run.assert_not_called()
                    report = json.loads((output / "frozen_validation.json").read_text())
                    self.assertEqual(report["metrics"], {"R@1": 50, "R@5": 100, "R@10": 100, "R@20": 100})
                    self.assertEqual(report["backbone_cut"], cut)
                    self.assertEqual(report["output_dimensionality"], dimension)

    def test_evaluate_lists_both_frozen_baselines(self):
        def random_baseline(device, backbone_cut="conv4"):
            return ResNetDescriptor("gap", backbone_training="frozen", backbone_cut=backbone_cut)

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("main.frozen_baseline", side_effect=random_baseline),
                patch("main.evaluate_benchmarks", return_value={}),
            ):
                main(["--mode", "evaluate", "--output-dir", directory])
            results = json.loads((Path(directory) / "results.json").read_text())
        dimensions = {name: result["metadata"]["output_dimensionality"] for name, result in results.items()}
        self.assertEqual(dimensions, {
            "ImageNet ResNet18 + GAP (conv4)": 256,
            "ImageNet ResNet18 + GAP (conv5)": 512,
        })

    def test_evaluate_legacy_avg_checkpoint_as_gap(self):
        model = ResNetDescriptor("gap", backbone_training="frozen")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy.pt"
            torch.save({
                "backbone_training": "frozen",
                "aggregation": "avg",
                "model_state_dict": model.state_dict(),
            }, checkpoint)
            output = Path(directory) / "output"
            with (
                patch("main.frozen_baseline", return_value=model),
                patch("main.evaluate_benchmarks", return_value={}),
            ):
                main(["--mode", "evaluate", "--checkpoint", str(checkpoint),
                      "--output-dir", str(output)])
            results = json.loads((output / "results.json").read_text())
            trained = [value for name, value in results.items() if name.startswith("GSV-XS")]
            self.assertEqual(len(trained), 1)
            self.assertEqual(trained[0]["metadata"]["aggregation"], "gap")

    def test_markdown_report_contains_all_recall_columns(self):
        results = {
            "model": {
                "metadata": {"aggregation": "gem", "output_dimensionality": 256},
                "benchmarks": {"SF-XS": {"test": {"R@1": 1.0, "R@5": 2.0, "R@10": 3.0}}},
            }
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "results.md"
            write_markdown_results(path, results)
            text = path.read_text()
        self.assertIn("| Model | Aggregation | Dim. | Dataset |", text)
        self.assertIn("| model | GEM | 256 | SF-XS | test | 1.00 | 2.00 | 3.00 |", text)

    def test_checkpoint_round_trip_preserves_model_and_metadata(self):
        args = parse_args(["--mode", "train", "--aggregation", "gem", "--euclidean-margin", "0.8"])
        args.gem_p = 2.5
        model = ResNetDescriptor("gem", backbone_training="conv4", gem_p=2.5)
        optimizer = torch.optim.SGD(
            (p for p in model.parameters() if p.requires_grad), lr=args.learning_rate
        )
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir) / "last.pt"
            save_checkpoint(checkpoint_path, model, optimizer, scaler, 1, 12.5, args)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["aggregation"], "gem")
        self.assertEqual(checkpoint["aggregation_config"]["gem_p"], 2.5)
        self.assertEqual(checkpoint["loss"]["name"], "euclidean_contrastive")
        self.assertEqual(checkpoint["loss"]["margin"], 0.8)


if __name__ == "__main__":
    unittest.main()