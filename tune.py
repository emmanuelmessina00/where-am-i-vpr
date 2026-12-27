"""Run a sequential hyperparameter search for ResNet18 aggregation layers."""

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


STRATEGIES = ("conv4", "full")
# Each stage lists its starting value first.
SEARCH_SPACE = {
    "learning-rate": (1e-4, 1e-5, 3e-5, 3e-4, 1e-3),
    "hard-negatives": (5, 1, 3, 10),
    "euclidean-margin": (1.0, 0.5, 0.75, 1.25),
    "data-augmentation": (True, False),
}
AGGREGATION_SEARCH_SPACE = {
    "gap": {},
    "gem": {
        "gem-p": (3.0, 1.0, 2.0, 4.0),
    },
    "netvlad": {
        "netvlad-clusters": (64, 32, 128),
        "netvlad-init-images": (256, 128, 64),
    },
    "salad": {
        "salad-clusters": (64, 32, 15, 128),
        "salad-cluster-dim": (128, 64, 32, 256),
        "salad-token-dim": (256, 64, 32, 128, 512),
        "salad-dropout": (0.3, 0.0, 0.5),
    },
}
FIXED_OPTIONS = {
    "mode": "train",
    "backbone": "resnet18",
    "loss": "euclidean",
    "negative-mining": "topk",
    "negative-exclusion-meters": 25,
    "split-exclusion-meters": 25,
    "epochs": 6,
    "steps-per-epoch": 1000,
    "batch-size": 32,
    "images-per-place": 4,
    "min-images-per-place": 4,
    "val-fraction": 0.1,
    "eval-batch-size": 64,
    "num-workers": 8,
    "weight-decay": 1e-4,
    "seed": 42,
}
RUN_OPTIONS = {}


@dataclass(frozen=True)
class Trial:
    directory: Path
    strategy: str
    stage: str
    config: dict[str, float | int | bool]
    recall: float
    epoch: int


def _run_trial(directory, strategy, stage, config, train_dir, aggregation):
    project_dir = Path(__file__).resolve().parent
    history_path = directory / "training_history.json"
    checkpoint_path = directory / "last.pt"
    existing_history = None
    if history_path.is_file():
        existing_history = json.loads(history_path.read_text(encoding="utf-8"))
        expected = {
            "backbone": strategy,
            "aggregation": aggregation,
            "learning_rate": config["learning-rate"],
            "hard_negatives": config["hard-negatives"],
            "euclidean_margin": config["euclidean-margin"],
            "data_augmentation": config["data-augmentation"],
            "split_exclusion_meters": FIXED_OPTIONS["split-exclusion-meters"],
        }
        actual = {
            "backbone": existing_history.get("backbone_training"),
            "aggregation": existing_history.get("aggregation", "gap"),
            "learning_rate": existing_history.get("training_args", {}).get("learning_rate"),
            "hard_negatives": existing_history.get("negative_mining", {}).get("hard_negatives"),
            "euclidean_margin": existing_history.get("loss", {}).get("margin"),
            "data_augmentation": existing_history.get("data_augmentation", True),
            "split_exclusion_meters": existing_history.get("training_args", {}).get("split_exclusion_meters"),
        }
        if actual["aggregation"] == "avg":
            actual["aggregation"] = "gap"
        for name in AGGREGATION_SEARCH_SPACE[aggregation]:
            key = name.replace("-", "_")
            expected[key] = config[name]
            if name == "netvlad-init-images":
                actual[key] = existing_history.get("training_args", {}).get(key)
            else:
                actual[key] = existing_history.get("aggregation_config", {}).get(key)
        if actual != expected:
            raise ValueError(
                f"{directory} belongs to a different trial: expected {expected}, found {actual}"
            )

    if existing_history is not None and len(existing_history.get("history", ())) >= FIXED_OPTIONS["epochs"]:
        print(f"\n{directory.name}: reusing completed trial", flush=True)
    else:
        command = [
            sys.executable, "-u", str(project_dir / "main.py"),
            "--train-dir", str(train_dir),
            "--output-dir", str(directory),
            "--backbone-training", strategy,
            "--aggregation", aggregation,
        ]
        for name, value in {**FIXED_OPTIONS, **config, **RUN_OPTIONS}.items():
            if isinstance(value, bool):
                command.append(f"--{name}" if value else f"--no-{name}")
            else:
                command.extend((f"--{name}", str(value)))
        if checkpoint_path.is_file():
            command.extend(("--resume", str(checkpoint_path)))
            action = "resuming interrupted trial"
        else:
            action = "starting trial"

        print(f"\n{directory.name}: {action} with {config}", flush=True)
        subprocess.run(command, cwd=project_dir, check=True)

    history = json.loads(history_path.read_text(encoding="utf-8"))
    recall = history["best_validation_R@1"]
    epoch = history["best_epoch"]
    if type(recall) not in (int, float) or not 0 <= recall <= 100:
        raise ValueError(f"{history_path}: invalid best validation Recall@1: {recall!r}")
    if type(epoch) is not int or not 1 <= epoch <= FIXED_OPTIONS["epochs"]:
        raise ValueError(f"{history_path}: invalid best epoch: {epoch!r}")
    return Trial(directory, strategy, stage, config, recall, epoch)


def _write_report(path, trials, winners, aggregation):
    lines = [
        "# Sequential hyperparameter search",
        "",
        f"ResNet18 + {aggregation.upper()}, Euclidean loss, top-k mining. "
        "Trials are ranked by best validation Recall@1 (%).",
        "",
        "| Trial | Fine-tuning | Stage | LR | K | Euclidean margin | Augmentation | Best val R@1 (%) | Best epoch | Aggregation parameters |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for trial in trials:
        name = trial.directory.name
        config = trial.config
        augmentation = "yes" if config["data-augmentation"] else "no"
        aggregation_config = ", ".join(
            f"{name}={config[name]}" for name in AGGREGATION_SEARCH_SPACE[aggregation]
        ) or "-"
        lines.append(
            f"| {name} | {trial.strategy} | {trial.stage} "
            f"| {config['learning-rate']:g} | {config['hard-negatives']} "
            f"| {config['euclidean-margin']} | {augmentation} | {trial.recall:.4f} | {trial.epoch} | {aggregation_config} |"
        )
    lines.extend(("", "## Winning configurations", ""))
    for trial in winners:
        name = trial.directory.name
        lines.append(
            f"- **{trial.strategy}**: `{name}` ({trial.recall:.4f}% at epoch {trial.epoch}). "
            f"Best checkpoint: `{name}/best.pt`"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aggregation", choices=tuple(AGGREGATION_SEARCH_SPACE), default="gap",
        help="aggregation layer to tune (default: gap)",
    )
    parser.add_argument(
        "--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES,
        help="fine-tuning strategies to search (default: conv4 full)",
    )
    parser.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tuning"),
                        help="directory for trial artifacts and report.md; existing trials are reused or resumed")
    parser.add_argument(
        "--num-workers", type=int, default=FIXED_OPTIONS["num-workers"],
        help="DataLoader workers passed to every trial",
    )
    args = parser.parse_args(argv)
    train_dir = args.train_dir.resolve()
    if not train_dir.is_dir():
        parser.error(f"training directory does not exist: {train_dir}")
    output_dir = args.output_dir.resolve()
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    output_dir.mkdir(parents=True, exist_ok=True)
    global RUN_OPTIONS
    RUN_OPTIONS = {"num-workers": args.num_workers}

    search_space = {**SEARCH_SPACE, **AGGREGATION_SEARCH_SPACE[args.aggregation]}
    defaults = {name: values[0] for name, values in search_space.items()}
    trials = []
    winners = []

    def run(strategy, stage, config):
        directory = output_dir / f"{len(trials) + 1:02d}-{strategy}-{stage}"
        trial = _run_trial(directory, strategy, stage, config, train_dir, args.aggregation)
        trials.append(trial)
        return trial

    for strategy in args.strategies:
        winner = run(strategy, "baseline", defaults)
        for stage, values in search_space.items():
            incumbent = winner
            for value in values:
                if value == incumbent.config[stage]:
                    continue
                candidate = run(strategy, stage, {**incumbent.config, stage: value})
                if candidate.recall > winner.recall:
                    winner = candidate
        winners.append(winner)

    report_path = output_dir / "report.md"
    _write_report(report_path, trials, winners, args.aggregation)
    winners_path = output_dir / "winners.json"
    winners_path.write_text(json.dumps({
        trial.strategy: {
            "checkpoint": str(Path(trial.directory.name) / "best.pt"),
            "validation_recall_at_1": trial.recall,
            "best_epoch": trial.epoch,
        }
        for trial in winners
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved search report to {report_path}")
    print(f"Saved winning checkpoints to {winners_path}")


if __name__ == "__main__":
    main()