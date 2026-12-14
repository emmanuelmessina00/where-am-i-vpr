"""Run a sequential hyperparameter search for ResNet18 + GAP."""

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


STRATEGIES = ("conv4", "full")
# Each stage lists its starting value first.
SEARCH_SPACE = {
    "learning-rate": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
    "hard-negatives": (5, 1, 3, 10),
    "euclidean-margin": (1.0, 0.5, 0.75, 1.25),
    "data-augmentation": (True, False),
}
FIXED_OPTIONS = {
    "mode": "train",
    "backbone": "resnet18",
    "aggregation": "avg",
    "loss": "euclidean",
    "negative-mining": "topk",
    "negative-exclusion-meters": 25,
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


@dataclass(frozen=True)
class Trial:
    directory: Path
    strategy: str
    stage: str
    config: dict[str, float | int | bool]
    recall: float
    epoch: int


def _run_trial(directory, strategy, stage, config, train_dir):
    project_dir = Path(__file__).resolve().parent
    command = [
        sys.executable, "-u", str(project_dir / "main.py"),
        "--train-dir", str(train_dir),
        "--output-dir", str(directory),
        "--backbone-training", strategy,
    ]
    for name, value in {**FIXED_OPTIONS, **config}.items():
        if isinstance(value, bool):
            command.append(f"--{name}" if value else f"--no-{name}")
        else:
            command.extend((f"--{name}", str(value)))

    print(f"\n{directory.name}: {config}", flush=True)
    subprocess.run(command, cwd=project_dir, check=True)
    history_path = directory / "training_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    recall = history["best_validation_R@1"]
    epoch = history["best_epoch"]
    if type(recall) not in (int, float) or not 0 <= recall <= 100:
        raise ValueError(f"{history_path}: invalid best validation Recall@1: {recall!r}")
    if type(epoch) is not int or not 1 <= epoch <= FIXED_OPTIONS["epochs"]:
        raise ValueError(f"{history_path}: invalid best epoch: {epoch!r}")
    return Trial(directory, strategy, stage, config, recall, epoch)


def _write_report(path, trials, winners):
    lines = [
        "# Sequential hyperparameter search",
        "",
        "ResNet18 + GAP, Euclidean loss, top-k mining. "
        "Trials are ranked by best validation Recall@1 (%).",
        "",
        "| Trial | Fine-tuning | Stage | LR | K | Euclidean margin | Augmentation | Best val R@1 (%) | Best epoch |",
        "|---|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for trial in trials:
        name = trial.directory.name
        config = trial.config
        augmentation = "yes" if config["data-augmentation"] else "no"
        lines.append(
            f"| [{name}]({name}/training_history.json) | {trial.strategy} | {trial.stage} "
            f"| {config['learning-rate']:g} | {config['hard-negatives']} "
            f"| {config['euclidean-margin']} | {augmentation} | {trial.recall:.4f} | {trial.epoch} |"
        )
    lines.extend(("", "## Winning configurations", ""))
    for trial in winners:
        name = trial.directory.name
        lines.append(
            f"- **{trial.strategy}**: `{name}` ({trial.recall:.4f}% at epoch {trial.epoch}). "
            f"[Best checkpoint]({name}/best.pt)"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tuning"),
                        help="new directory for trial artifacts and report.md")
    args = parser.parse_args(argv)
    train_dir = args.train_dir.resolve()
    if not train_dir.is_dir():
        parser.error(f"training directory does not exist: {train_dir}")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"output directory already exists; choose a new one: {output_dir}")

    defaults = {name: values[0] for name, values in SEARCH_SPACE.items()}
    trials = []
    winners = []

    def run(strategy, stage, config):
        directory = output_dir / f"{len(trials) + 1:02d}-{strategy}-{stage}"
        trial = _run_trial(directory, strategy, stage, config, train_dir)
        trials.append(trial)
        return trial

    for strategy in STRATEGIES:
        winner = run(strategy, "baseline", defaults)
        for stage, values in SEARCH_SPACE.items():
            incumbent = winner
            for value in values:
                if value == incumbent.config[stage]:
                    continue
                candidate = run(strategy, stage, {**incumbent.config, stage: value})
                if candidate.recall > winner.recall:
                    winner = candidate
        winners.append(winner)

    report_path = output_dir / "report.md"
    _write_report(report_path, trials, winners)
    print(f"\nSaved search report to {report_path}")


if __name__ == "__main__":
    main()
