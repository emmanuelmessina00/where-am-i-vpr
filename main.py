"""Main command-line entry point for the VPR project experiments."""
import torch
from evaluation import evaluate_benchmarks, validate_frozen
from models import ResNetDescriptor
from parser import parse_args
from training import train
from utils import seed_everything, write_json, write_markdown_results, frozen_baseline, load_model_from_checkpoint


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

    models_to_evaluate = [("ImageNet ResNet18 + GAP", frozen_baseline(device))]
    for checkpoint_path in args.checkpoint:
        tuned = load_model_from_checkpoint(checkpoint_path, device)
        checkpoint_label = f"{checkpoint_path.parent.name}/{checkpoint_path.name}"
        models_to_evaluate.append(
            (
                f"GSV-XS ResNet18 + {tuned.aggregation.upper()} "
                f"({tuned.backbone_training} backbone, {checkpoint_label})",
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
    write_markdown_results(markdown_path, all_results)
    print(f"Saved metrics to {result_path}")
    print(f"Saved report table to {markdown_path}")

if __name__ == "__main__":
    main()
