"""Command-line arguments for training and evaluating VPR models."""

import argparse
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train or evaluate visual place recognition models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode", choices=("evaluate", "train", "validate-frozen", "pca"), required=True
    )
    parser.add_argument("--backbone", choices=("resnet18",), default="resnet18")
    parser.add_argument(
        "--backbone-cut",
        choices=("conv4", "conv5"),
        default="conv4",
        help="last ResNet18 block kept by --mode validate-frozen (not the trained layers)",
    )
    parser.add_argument(
        "--aggregation",
        choices=("gap", "gem", "netvlad", "salad"),
        default="gem",
        help="descriptor aggregation strategy",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    parser.add_argument(
        "--split",
        type=Path,
        help="training split.json to reuse with --mode validate-frozen or --mode pca",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="trained checkpoint to evaluate; may be supplied more than once",
    )
    parser.add_argument("--resume", type=Path, help="checkpoint to resume training from")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/resnet18_gem"),
    )
    parser.add_argument(
        "--positive-dist-threshold", type=float, default=25.0,
        help="maximum distance in metres for positive pairs (Haversine for GSV-XS, SF-XS and Tokyo-XS; UTM for SVOX)",
    )
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32, help="places per training batch")
    parser.add_argument("--images-per-place", type=int, default=4)
    parser.add_argument("--min-images-per-place", type=int, default=4)
    parser.add_argument(
        "--data-augmentation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply RandAugment to training images only",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--split-exclusion-meters", type=float, default=25.0,
        help="move validation places within this distance of a training place to training (0 keeps the ID-only split)",
    )
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--backbone-training",
        choices=("frozen", "full", "conv4"),
        default="full",
        help="freeze all layers, train all layers, or train only conv4",
    )
    parser.add_argument("--gem-p", type=float, default=3.0)
    parser.add_argument("--netvlad-clusters", type=int, default=64)
    parser.add_argument(
        "--netvlad-init-images",
        type=int,
        default=256,
        help="number of training images sampled for NetVLAD k-means initialization",
    )
    parser.add_argument("--salad-clusters", type=int, default=64)
    parser.add_argument("--salad-cluster-dim", type=int, default=128)
    parser.add_argument("--salad-token-dim", type=int, default=256)
    parser.add_argument("--salad-dropout", type=float, default=0.3)
    parser.add_argument(
        "--loss", choices=("euclidean", "cosine"), default="euclidean",
        help="contrastive loss used for training",
    )
    parser.add_argument(
        "--euclidean-margin",
        type=float,
        default=1.0,
        help="negative-pair distance margin for --loss euclidean (0 to 2)",
    )
    parser.add_argument(
        "--similarity-margin",
        type=float,
        default=0.5,
        help="negative-pair similarity margin for --loss cosine (-1 to 1)",
    )
    parser.add_argument(
        "--negative-mining",
        choices=("none", "hard", "distance", "topk"),
        default="none",
        help="negative strategy: all, hard selection, geographic filtering, or both",
    )
    parser.add_argument(
        "--hard-negatives", type=int, default=5,
        help="maximum number of eligible negatives per image for top-k mining",
    )
    parser.add_argument(
        "--negative-exclusion-meters", type=float, default=25.0,
        help="exclude negatives at or below this geographic distance in distance and top-k mining",
    )
    parser.add_argument(
        "--mining-diagnostics",
        action="store_true",
        help="record per-epoch negative selection and loss diagnostics",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pca-dims",
        type=int,
        nargs="+",
        default=[4096, 2048, 1024, 512, 256, 128, 64, 32],
        help="target descriptor dimensions for PCA/Whitening (filtered to < orig_dim)",
    )
    parser.add_argument(
        "--pca-eps",
        type=float,
        default=1e-6,
        help="epsilon for numerical stability in whitening",
    )
    parser.add_argument(
        "--pca-num-pairs",
        type=int,
        default=50000,
        help="number of positive and negative pairs sampled for LearnedWhitening",
    )
    parser.add_argument(
        "--pca-max-train-images",
        type=int,
        default=None,
        help="optional cap on GSV-XS training images used to fit PCA/Whitening (sampled by whole places)",
    )
    parser.add_argument(
        "--pca-eval",
        choices=("test", "validation"),
        default="test",
        help="score the test benchmarks, or only the validation places in split.json (test sets are not loaded)",
    )
    args = parser.parse_args(argv)
    if args.backbone_cut == "conv5" and args.mode != "validate-frozen":
        parser.error("--backbone-cut conv5 is only supported with --mode validate-frozen")
    return args
