import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parser import parse_args
from tune import AGGREGATION_SEARCH_SPACE, _run_trial, main


class TuningTests(unittest.TestCase):
    def test_runs_sequential_search_and_reports_both_winners(self):
        configs = []

        def fake_training(command, **kwargs):
            self.assertTrue(kwargs["check"])
            args = parse_args(command[3:])
            self.assertEqual((args.mode, args.aggregation, args.loss), ("train", "avg", "euclidean"))
            self.assertEqual((args.epochs, args.steps_per_epoch, args.seed), (6, 1000, 42))
            self.assertEqual((args.negative_mining, args.negative_exclusion_meters), ("topk", 25))
            self.assertIsNone(args.resume)
            config = (args.learning_rate, args.hard_negatives, args.euclidean_margin, args.data_augmentation)
            configs.append((args.backbone_training, config))
            if args.backbone_training == "conv4":
                score = 10 * (config[0] == 3e-3) + 2 * (config[1] == 3) + (config[2] == 0.75)
            else:
                score = 10 * (config[0] == 1e-3) + 2 * (config[1] == 10) + (config[2] == 1.25) + (not config[3])
            args.output_dir.mkdir()
            (args.output_dir / "training_history.json").write_text(
                json.dumps({"best_validation_R@1": score, "best_epoch": 3}),
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            with patch("tune.subprocess.run", side_effect=fake_training), contextlib.redirect_stdout(io.StringIO()):
                main(["--train-dir", directory, "--output-dir", str(output)])
            report = (output / "report.md").read_text(encoding="utf-8")

        for offset, strategy, lr, k, margin in (
            (0, "conv4", 3e-3, 3, 0.75),
            (13, "full", 1e-3, 10, 1.25),
        ):
            expected = [
                *((rate, 5, 1.0, True) for rate in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)),
                *((lr, count, 1.0, True) for count in (1, 3, 10)),
                *((lr, k, distance, True) for distance in (0.5, 0.75, 1.25)),
                (lr, k, margin, False),
            ]
            self.assertEqual(configs[offset:offset + 13], [(strategy, config) for config in expected])
        self.assertEqual(len(configs), 26)
        self.assertEqual(report.count("/training_history.json)"), 26)
        self.assertIn("| conv4 | euclidean-margin | 0.003 | 3 | 0.75 | yes | 13.0000 | 3 |", report)
        self.assertIn("| full | data-augmentation | 0.001 | 10 | 1.25 | no | 14.0000 | 3 |", report)
        self.assertIn("11-conv4-euclidean-margin/best.pt", report)
        self.assertIn("26-full-data-augmentation/best.pt", report)

    def test_failed_training_stops_search_without_a_winner_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            failure = subprocess.CalledProcessError(1, ["main.py"])
            with patch("tune.subprocess.run", side_effect=failure) as run, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.CalledProcessError):
                    main(["--train-dir", directory, "--output-dir", str(output)])
            run.assert_called_once()
            self.assertFalse((output / "report.md").exists())

    def test_searches_each_aggregation_and_reuses_matching_trials(self):
        for aggregation, expected_count in (("gem", 32), ("netvlad", 34), ("salad", 50)):
            with self.subTest(aggregation=aggregation), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "search"
                configs = []

                def fake_training(command, **kwargs):
                    args = parse_args(command[3:])
                    self.assertEqual(args.aggregation, aggregation)
                    config = {
                        name: getattr(args, name.replace("-", "_"))
                        for name in AGGREGATION_SEARCH_SPACE[aggregation]
                    }
                    configs.append((args.backbone_training, config))
                    score = sum(
                        config[name] == values[-1]
                        for name, values in AGGREGATION_SEARCH_SPACE[aggregation].items()
                    )
                    args.output_dir.mkdir()
                    (args.output_dir / "training_history.json").write_text(json.dumps({
                        "backbone_training": args.backbone_training,
                        "aggregation": args.aggregation,
                        "aggregation_config": {
                            name.replace("-", "_"): value for name, value in config.items()
                            if name != "netvlad-init-images"
                        },
                        "training_args": {
                            "learning_rate": args.learning_rate,
                            "netvlad_init_images": args.netvlad_init_images,
                        },
                        "negative_mining": {"hard_negatives": args.hard_negatives},
                        "loss": {"margin": args.euclidean_margin},
                        "data_augmentation": args.data_augmentation,
                        "history": [{"epoch": epoch} for epoch in range(1, 7)],
                        "best_validation_R@1": score,
                        "best_epoch": 3,
                    }), encoding="utf-8")

                arguments = [
                    "--train-dir", directory, "--output-dir", str(output),
                    "--aggregation", aggregation,
                ]
                with patch("tune.subprocess.run", side_effect=fake_training), contextlib.redirect_stdout(io.StringIO()):
                    main(arguments)
                    main(arguments)
                self.assertEqual(len(configs), expected_count)
                for strategy in ("conv4", "full"):
                    strategy_configs = [config for mode, config in configs if mode == strategy]
                    for name, values in AGGREGATION_SEARCH_SPACE[aggregation].items():
                        self.assertEqual({config[name] for config in strategy_configs}, set(values))
                    self.assertEqual(
                        strategy_configs[-1],
                        {name: values[-1] for name, values in AGGREGATION_SEARCH_SPACE[aggregation].items()},
                    )
                report = (output / "report.md").read_text(encoding="utf-8")
                self.assertIn(f"ResNet18 + {aggregation.upper()}", report)
                for name, values in AGGREGATION_SEARCH_SPACE[aggregation].items():
                    self.assertIn(f"{name}={values[-1]}", report)

    def test_rejects_reuse_of_trial_with_different_aggregation_settings(self):
        config = {
            "learning-rate": 1e-4, "hard-negatives": 5,
            "euclidean-margin": 1.0, "data-augmentation": True,
            "netvlad-clusters": 64, "netvlad-init-images": 256,
        }
        with tempfile.TemporaryDirectory() as directory:
            trial = Path(directory)
            history = {
                "backbone_training": "conv4",
                "aggregation": "netvlad",
                "aggregation_config": {"netvlad_clusters": 64},
                "training_args": {"learning_rate": 1e-4, "netvlad_init_images": 128},
                "negative_mining": {"hard_negatives": 5},
                "loss": {"margin": 1.0},
                "data_augmentation": True,
            }
            (trial / "training_history.json").write_text(json.dumps(history), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different trial"):
                _run_trial(trial, "conv4", "baseline", config, trial, "netvlad")
            history["aggregation"] = "gem"
            history["training_args"]["netvlad_init_images"] = 256
            (trial / "training_history.json").write_text(json.dumps(history), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different trial"):
                _run_trial(trial, "conv4", "baseline", config, trial, "netvlad")

    def test_resumes_interrupted_trial_with_configured_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            trial_dir = output / "01-conv4-baseline"
            trial_dir.mkdir(parents=True)
            (trial_dir / "last.pt").write_bytes(b"checkpoint")
            (trial_dir / "training_history.json").write_text(json.dumps({
                "backbone_training": "conv4",
                "training_args": {"learning_rate": 1e-4},
                "negative_mining": {"hard_negatives": 5},
                "loss": {"margin": 1.0},
                "data_augmentation": True,
                "history": [{"epoch": 4}],
            }), encoding="utf-8")

            def complete_trial(command, **kwargs):
                args = parse_args(command[3:])
                self.assertEqual(args.num_workers, 2)
                self.assertEqual(args.resume.resolve(), (trial_dir / "last.pt").resolve())
                (trial_dir / "training_history.json").write_text(json.dumps({
                    "backbone_training": "conv4",
                    "training_args": {"learning_rate": 1e-4},
                    "negative_mining": {"hard_negatives": 5},
                    "loss": {"margin": 1.0},
                    "data_augmentation": True,
                    "history": [{"epoch": epoch} for epoch in range(1, 7)],
                    "best_validation_R@1": 12.5,
                    "best_epoch": 6,
                }), encoding="utf-8")

                failure = RuntimeError("stop after resume")
                raise failure

            with patch("tune.subprocess.run", side_effect=complete_trial), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "stop after resume"):
                    main([
                        "--train-dir", directory,
                        "--output-dir", str(output),
                        "--num-workers", "2",
                    ])
