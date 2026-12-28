"""Random hyperparameter search using Optuna and GSV-XS validation Recall@1."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import optuna

from tune import AGGREGATION_SEARCH_SPACE, SEARCH_SPACE


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_SEED = 42
STUDY_NAME = "random-search"
SPACE_VERSION = 3


def suggest_config(trial, aggregation):
    config = {
        "learning-rate": trial.suggest_categorical(
            "learning-rate", [*SEARCH_SPACE["learning-rate"], 6e-5]
        ),
        "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw"]),
        "weight-decay": trial.suggest_categorical(
            "weight-decay", [0.0, 9.5e-9, 1e-6, 1e-4]
        ),
        "batch-size": trial.suggest_categorical("batch-size", [32, 60]),
    }
    for name in ("hard-negatives", "euclidean-margin", "data-augmentation"):
        config[name] = trial.suggest_categorical(name, list(SEARCH_SPACE[name]))
    for name, values in AGGREGATION_SEARCH_SPACE[aggregation].items():
        config[name] = trial.suggest_categorical(name, list(values))
    return config


def run_trial(trial, args, study):
    config = suggest_config(trial, args.aggregation)
    trial_dir = args.output_dir / f"trial-{trial.number:04d}"
    trial_dir.mkdir()
    options = {
        "mode": "train",
        "train-dir": args.train_dir,
        "output-dir": trial_dir,
        "backbone": "resnet18",
        "backbone-training": args.backbone_training,
        "aggregation": args.aggregation,
        "loss": "euclidean",
        "negative-mining": "topk",
        "negative-exclusion-meters": 25,
        "positive-dist-threshold": 25,
        "split-exclusion-meters": 25,
        "epochs": args.epochs,
        "steps-per-epoch": args.steps_per_epoch,
        "images-per-place": 4,
        "min-images-per-place": 4,
        "val-fraction": 0.1,
        "eval-batch-size": 64,
        "num-workers": args.num_workers,
        "seed": TRAIN_SEED,
        **config,
    }
    command = [sys.executable, "-u", str(PROJECT_DIR / "main.py")]
    for name, value in options.items():
        if isinstance(value, bool):
            command.append(f"--{name}" if value else f"--no-{name}")
        else:
            command.extend((f"--{name}", str(value)))

    log_path = trial_dir / "train.log"
    print(f"Trial {trial.number}: training log {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            command, cwd=PROJECT_DIR, stdout=log, stderr=subprocess.STDOUT, check=True
        )

    history = json.loads((trial_dir / "training_history.json").read_text(encoding="utf-8"))
    split = json.loads((trial_dir / "split.json").read_text(encoding="utf-8"))
    checkpoint = trial_dir / "best.pt"
    entries = history["history"]
    if [entry["epoch"] for entry in entries] != list(range(1, args.epochs + 1)):
        raise ValueError(f"{trial_dir}: expected {args.epochs} completed epochs")
    recall = history["best_validation_R@1"]
    best_epoch = history["best_epoch"]
    if (type(recall) not in (int, float) or not math.isfinite(recall)
            or not 0 <= recall <= 100):
        raise ValueError(f"{trial_dir}: invalid best validation Recall@1: {recall!r}")
    if (type(best_epoch) is not int or not 1 <= best_epoch <= args.epochs
            or entries[best_epoch - 1]["validation_R@1"] != recall):
        raise ValueError(f"{trial_dir}: invalid best epoch or Recall@1")
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError(f"{trial_dir}: missing or empty best checkpoint")
    split_hash = split["hash"]
    if not isinstance(split_hash, str) or not split_hash:
        raise ValueError(f"{trial_dir}: missing split hash")
    previous_split = study.user_attrs.get("split_hash")
    if previous_split is not None and previous_split != split_hash:
        raise ValueError(f"{trial_dir}: training/validation split differs from this study")
    if previous_split is None:
        study.set_user_attr("split_hash", split_hash)
    trial.set_user_attr("best_epoch", best_epoch)
    trial.set_user_attr("checkpoint", str(checkpoint.relative_to(args.output_dir)))
    return float(recall)


def write_best(study, trial, output_dir):
    if trial.state != optuna.trial.TrialState.COMPLETE:
        return
    best = study.best_trial
    result = {
        "trial": best.number,
        "validation_recall_at_1": best.value,
        "best_epoch": best.user_attrs["best_epoch"],
        "checkpoint": best.user_attrs["checkpoint"],
        "parameters": best.params,
    }
    path = output_dir / "best.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--aggregation", choices=tuple(AGGREGATION_SEARCH_SPACE), default="salad")
    parser.add_argument("--backbone-training", choices=("full", "conv4"), default="full")
    parser.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/optuna_random_discrete"))
    parser.add_argument("--n-trials", type=int, default=20, help="additional trials to run")
    parser.add_argument("--batch-id", help="reuse the same completed-trial budget on retries")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--search-seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.train_dir = args.train_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.train_dir.is_dir():
        parser.error(f"training directory does not exist: {args.train_dir}")
    if args.n_trials < 1 or args.epochs < 1 or args.steps_per_epoch < 1:
        parser.error("--n-trials, --epochs and --steps-per-epoch must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if not 0 <= args.search_seed <= 2**32 - 1:
        parser.error("--search-seed must be between 0 and 4294967295")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{args.output_dir / 'study.db'}"
    study = optuna.create_study(
        study_name=STUDY_NAME, storage=storage, direction="maximize", load_if_exists=True
    )
    settings = {
        "space_version": SPACE_VERSION,
        "aggregation": args.aggregation,
        "backbone_training": args.backbone_training,
        "train_dir": str(args.train_dir),
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "search_seed": args.search_seed,
        "train_seed": TRAIN_SEED,
    }
    saved_settings = study.user_attrs.get("settings")
    if saved_settings is None:
        if study.trials:
            raise ValueError("Existing study has trials but no settings; use a new output directory")
        study.set_user_attr("settings", settings)
    elif saved_settings != settings:
        raise ValueError("Study settings differ from this invocation; use a new output directory")

    remaining_trials = args.n_trials
    if args.batch_id is not None:
        completed_trials = len(study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
        ))
        batch = study.user_attrs.get("trial_batch")
        if batch is None or batch["id"] != args.batch_id:
            batch = {"id": args.batch_id, "target": completed_trials + args.n_trials}
            study.set_user_attr("trial_batch", batch)
        remaining_trials = max(0, batch["target"] - completed_trials)
        if remaining_trials == 0:
            write_best(study, study.best_trial, args.output_dir)

    for _ in range(remaining_trials):
        sampler_seed = (args.search_seed + len(study.trials)) % (2**32)
        study.sampler = optuna.samplers.RandomSampler(seed=sampler_seed)
        study.optimize(
            lambda trial: run_trial(trial, args, study),
            n_trials=1,
            callbacks=[lambda study, trial: write_best(study, trial, args.output_dir)],
        )
    print(f"Best trial: {study.best_trial.number}; validation R@1: {study.best_value:.2f}%")
    print(f"Saved best configuration to {args.output_dir / 'best.json'}")


if __name__ == "__main__":
    main()
