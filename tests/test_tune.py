import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parser import parse_args
from tune import AGGREGATION_SEARCH_SPACE, SEARCH_SPACE, _run_trial, main
from tune_optuna import main as optuna_main


class TuningTests(unittest.TestCase):
    def test_optuna_batch_retry_only_completes_the_remaining_trials(self):
        trial_numbers = []

        def fake_trial(trial, args, study):
            trial_numbers.append(trial.number)
            if trial.number == 2:
                raise RuntimeError("training failed")
            trial.set_user_attr("best_epoch", 1)
            trial.set_user_attr("checkpoint", "best.pt")
            return float(trial.number)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "study"
            args = ["--train-dir", directory, "--output-dir", str(output)]
            batch = ["--batch-id", "retry-batch", "--n-trials", "2"]
            with patch("tune_optuna.run_trial", side_effect=fake_trial), contextlib.redirect_stdout(io.StringIO()):
                optuna_main([*args, "--n-trials", "1"])
                with self.assertRaisesRegex(RuntimeError, "training failed"):
                    optuna_main([*args, *batch])
                optuna_main([*args, *batch])
                (output / "best.json").unlink()
                optuna_main([*args, *batch])
                self.assertEqual(trial_numbers, [0, 1, 2, 3])
                self.assertEqual(json.loads((output / "best.json").read_text())["trial"], 3)
                optuna_main([*args, "--batch-id", "new-batch", "--n-trials", "2"])
            self.assertEqual(trial_numbers, [0, 1, 2, 3, 4, 5])

    def test_reuses_legacy_avg_history_for_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            trial_dir = Path(directory) / "trial"
            trial_dir.mkdir()
            config = {name: values[0] for name, values in SEARCH_SPACE.items()}
            (trial_dir / "training_history.json").write_text(json.dumps({
                "backbone_training": "full",
                "aggregation": "avg",
                "training_args": {
                    "learning_rate": config["learning-rate"],
                    "split_exclusion_meters": 25.0,
                },
                "negative_mining": {"hard_negatives": config["hard-negatives"]},
                "loss": {"margin": config["euclidean-margin"]},
                "data_augmentation": config["data-augmentation"],
                "history": [{"epoch": epoch} for epoch in range(1, 7)],
                "best_validation_R@1": 71.0,
                "best_epoch": 6,
            }), encoding="utf-8")
            with patch("tune.subprocess.run") as run:
                trial = _run_trial(trial_dir, "full", "baseline", config, Path(directory), "gap")
            run.assert_not_called()
            self.assertEqual(trial.recall, 71.0)

    def test_strategies_option_searches_only_the_chosen_strategy(self):
        strategies = []

        def fake_training(command, **kwargs):
            args = parse_args(command[3:])
            strategies.append(args.backbone_training)
            args.output_dir.mkdir()
            (args.output_dir / "training_history.json").write_text(
                json.dumps({"best_validation_R@1": 1.0, "best_epoch": 1}), encoding="utf-8"
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            with patch("tune.subprocess.run", side_effect=fake_training), contextlib.redirect_stdout(io.StringIO()):
                main(["--train-dir", directory, "--output-dir", str(output), "--strategies", "full"])
            self.assertTrue((output / "01-full-baseline").is_dir())
        self.assertEqual(strategies, ["full"] * 12)

    def test_winner_manifest_records_checkpoint_selected_on_validation(self):
        def fake_training(command, **kwargs):
            args = parse_args(command[3:])
            args.output_dir.mkdir()
            score = 10.0 if args.learning_rate == 3e-4 else 1.0
            (args.output_dir / "training_history.json").write_text(
                json.dumps({"best_validation_R@1": score, "best_epoch": 2}),
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            with patch("tune.subprocess.run", side_effect=fake_training), contextlib.redirect_stdout(io.StringIO()):
                main(["--train-dir", directory, "--output-dir", str(output), "--strategies", "full"])
            winners = json.loads((output / "winners.json").read_text(encoding="utf-8"))
            self.assertEqual(winners, {
                "full": {
                    "checkpoint": str(Path("04-full-learning-rate") / "best.pt"),
                    "validation_recall_at_1": 10.0,
                    "best_epoch": 2,
                }
            })

    def test_refuses_trial_made_with_the_old_split(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            trial_dir = output / "01-conv4-baseline"
            trial_dir.mkdir(parents=True)
            (trial_dir / "training_history.json").write_text(json.dumps({
                "backbone_training": "conv4",
                "training_args": {"learning_rate": 1e-4},
                "negative_mining": {"hard_negatives": 5},
                "loss": {"margin": 1.0},
                "data_augmentation": True,
                "history": [{"epoch": epoch} for epoch in range(1, 7)],
            }), encoding="utf-8")
            with patch("tune.subprocess.run") as run, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "belongs to a different trial"):
                    main(["--train-dir", directory, "--output-dir", str(output)])
            run.assert_not_called()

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
        for aggregation, expected_count in (("gem", 30), ("netvlad", 32), ("salad", 48)):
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
                            "split_exclusion_meters": args.split_exclusion_meters,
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


    def test_resumes_interrupted_trial_with_configured_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            trial_dir = output / "01-conv4-baseline"
            trial_dir.mkdir(parents=True)
            (trial_dir / "last.pt").write_bytes(b"checkpoint")
            (trial_dir / "training_history.json").write_text(json.dumps({
                "backbone_training": "conv4",
                "training_args": {"learning_rate": 1e-4, "split_exclusion_meters": 25.0},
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
                    "training_args": {"learning_rate": 1e-4, "split_exclusion_meters": 25.0},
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