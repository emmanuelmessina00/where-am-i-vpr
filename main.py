"""Main command-line entry point for the VPR project experiments."""

import json


import torch

from evaluation import evaluate_benchmarks, validate_frozen
from models import ResNetDescriptor
from parser import parse_args
from training import train
from utils import seed_everything,write_json



def _frozen_baseline(device):
    return ResNetDescriptor(
        "avg",
        pretrained=True,
        backbone_training="frozen",
        backbone_name="resnet18",
    ).to(device)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; input resolution: 224x224")

    if args.mode == "validate-frozen":
        validate_frozen(args, device)
        return

    seed_everything(args.seed)
    if args.mode == "train":
        train(args, device)
        return

    models_to_evaluate = [("ImageNet ResNet18 + GAP", _frozen_baseline(device))]
    for checkpoint_path in args.checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "backbone_training" not in checkpoint or "model_state_dict" not in checkpoint:
            raise ValueError("The checkpoint is missing model or backbone metadata.")
        if checkpoint.get("backbone", "resnet18") != "resnet18":
            raise ValueError(
                f"{checkpoint_path} uses unsupported backbone "
                f"{checkpoint.get('backbone')}; ResNet18 is required."
            )
        aggregation = checkpoint.get("aggregation", "gem")
        saved_aggregation_config = checkpoint.get("aggregation_config", {})
        tuned = ResNetDescriptor(
            aggregation,
            backbone_training=checkpoint["backbone_training"],
            backbone_name="resnet18",
            gem_p=saved_aggregation_config.get("gem_p", 3.0),
            netvlad_clusters=saved_aggregation_config.get(
                "netvlad_clusters", 64
            ),
            salad_clusters=saved_aggregation_config.get("salad_clusters", 64),
            salad_cluster_dim=saved_aggregation_config.get(
                "salad_cluster_dim", 128
            ),
            salad_token_dim=saved_aggregation_config.get(
                "salad_token_dim", 256
            ),
            salad_dropout=saved_aggregation_config.get("salad_dropout", 0.3),
        ).to(device)
        tuned.load_state_dict(checkpoint["model_state_dict"])
        checkpoint_label = checkpoint_path.parent.name + "/" + checkpoint_path.name
        models_to_evaluate.append(
            (
                f"GSV-XS ResNet18 + {aggregation.upper()} "
                f"({checkpoint['backbone_training']} backbone, {checkpoint_label})",
                tuned,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for model_name, model in models_to_evaluate:
        print(f"\nEvaluating {model_name}")
        all_results[model_name] = {
            "metadata": {
                "backbone": model.backbone_name,
                "aggregation": model.aggregation,
                "backbone_training": model.backbone_training,
                "output_dimensionality": model.output_dim,
                "aggregation_config": model.aggregation_config,
                "positive_distance_threshold_m": args.positive_dist_threshold,
            },
            "benchmarks": evaluate_benchmarks(model, args.data_root, device, args),
        }
    result_path = args.output_dir / "results.json"
    write_json(result_path, all_results)
    markdown_path = args.output_dir / "results.md"
    _write_markdown_results(markdown_path, all_results)
    print(f"Saved metrics to {result_path}")
    print(f"Saved report table to {markdown_path}")


def _write_markdown_results(path, results):
    lines = [
        "# Visual Place Recognition results",
        "",
        "| Model | Aggregation | Dim. | Dataset | Subset | R@1 | R@5 | R@10 |",
        "|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for model_name, result in results.items():
        metadata = result["metadata"]
        for dataset_name, subsets in result["benchmarks"].items():
            for subset_name, metrics in subsets.items():
                lines.append(
                    f"| {model_name} | {metadata['aggregation'].upper()} | "
                    f"{metadata['output_dimensionality']} | {dataset_name} | "
                    f"{subset_name} | {metrics['R@1']:.2f} | "
                    f"{metrics['R@5']:.2f} | {metrics['R@10']:.2f} |"
                )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
