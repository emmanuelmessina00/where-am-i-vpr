import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parser import parse_args
from tune import main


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
            (12, "full", 1e-3, 10, 1.25),
        ):
            expected = [
                *((rate, 5, 1.0, True) for rate in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)),
                *((lr, count, 1.0, True) for count in (1, 3, 10)),
                *((lr, k, distance, True) for distance in (0.5, 0.75, 1.25)),
                (lr, k, margin, False),
            ]
            self.assertEqual(configs[offset:offset + 12], [(strategy, config) for config in expected])
        self.assertEqual(len(configs), 24)
        self.assertEqual(report.count("/training_history.json)"), 24)
        self.assertIn("| conv4 | euclidean-margin | 0.003 | 3 | 0.75 | yes | 13.0000 | 3 |", report)
        self.assertIn("| full | data-augmentation | 0.001 | 10 | 1.25 | no | 14.0000 | 3 |", report)
        self.assertIn("10-conv4-euclidean-margin/best.pt", report)
        self.assertIn("24-full-data-augmentation/best.pt", report)

    def test_failed_training_stops_search_without_a_winner_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            failure = subprocess.CalledProcessError(1, ["main.py"])
            with patch("tune.subprocess.run", side_effect=failure) as run, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.CalledProcessError):
                    main(["--train-dir", directory, "--output-dir", str(output)])
            run.assert_called_once()
            self.assertFalse((output / "report.md").exists())
