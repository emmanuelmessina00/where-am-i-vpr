"""Training helpers, reproducibility, and checkpoint persistence."""

import random

import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed):
    """Set seed for reproducibility across common Python ML libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # Ensure deterministic behavior in cuDNN (at the cost of performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_loss_margin(loss, margin):
    if loss == "euclidean":
        if not 0.0 <= margin <= 2.0:
            raise ValueError("--euclidean-margin must be between 0 and 2.")
    elif loss == "cosine":
        if not -1.0 <= margin <= 1.0:
            raise ValueError("--similarity-margin must be between -1 and 1.")
    else:
        raise ValueError(f"Unsupported contrastive loss: {loss!r}.")


def loss_margin(args):
    return args.similarity_margin if args.loss == "cosine" else args.euclidean_margin


def contrastive_loss(descriptors, labels, margin=None, *, loss="euclidean"):
    """Average positive and negative terms separately over distinct image pairs."""
    if descriptors.ndim != 2 or labels.ndim != 1:
        raise ValueError("Descriptors must be 2-D and labels must be 1-D.")
    if descriptors.shape[0] != labels.shape[0]:
        raise ValueError("Descriptors and labels must have the same batch size.")
    if descriptors.shape[0] < 2:
        raise ValueError("Contrastive loss requires at least two descriptors.")
    if margin is None:
        margin = 0.5 if loss == "cosine" else 1.0
    validate_loss_margin(loss, margin)

    # pdist returns the strict upper triangle in the same order as triu_indices.
    row, col = torch.triu_indices(len(labels), len(labels), offset=1, device=labels.device)
    positive_mask = labels[row].eq(labels[col])
    negative_mask = ~positive_mask
    if not positive_mask.any():
        raise ValueError("The batch must contain at least one positive pair.")
    if not negative_mask.any():
        raise ValueError("The batch must contain at least one negative pair.")

    if descriptors.dtype in (torch.float16, torch.bfloat16):
        descriptors = descriptors.float()
    descriptors = F.normalize(descriptors, p=2, dim=1)
    if loss == "cosine":
        similarities = (descriptors @ descriptors.T)[row, col]
        positive_loss = (1.0 - similarities[positive_mask]).mean()
        negative_loss = F.relu(similarities[negative_mask] - margin).mean()
        return positive_loss + negative_loss

    distances = F.pdist(descriptors, p=2)
    positive_loss = distances[positive_mask].square().mean()
    negative_loss = F.relu(margin - distances[negative_mask]).square().mean()
    return 0.5 * (positive_loss + negative_loss)


def loss_metadata(loss, margin):
    if loss == "cosine":
        return {
            "name": "cosine_contrastive",
            "margin": margin,
            "positive": "mean(1 - cosine)",
            "negative": "mean(relu(cosine - margin))",
        }
    return {
        "name": "euclidean_contrastive",
        "margin": margin,
        "positive": "mean(0.5 * distance**2)",
        "negative": "mean(0.5 * relu(margin - distance)**2)",
    }


def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregation": args.aggregation,
        "aggregation_config": dict(model.aggregation_config),
        "loss": loss_metadata(args.loss, loss_margin(args)),
        "training_split_hash": getattr(args, "training_split_hash", None),
        "training_place_ids": getattr(args, "training_place_ids", None),
        "validation_place_ids": getattr(args, "validation_place_ids", None),
        "training_config": {
            "batch_size": args.batch_size,
            "images_per_place": args.images_per_place,
            "min_images_per_place": args.min_images_per_place,
            "aggregation": args.aggregation,
            "gem_p": args.gem_p,
            "netvlad_clusters": args.netvlad_clusters,
            "netvlad_init_images": args.netvlad_init_images,
            "salad_clusters": args.salad_clusters,
            "salad_cluster_dim": args.salad_cluster_dim,
            "salad_token_dim": args.salad_token_dim,
            "salad_dropout": args.salad_dropout,
            "val_fraction": args.val_fraction,
            "steps_per_epoch": args.steps_per_epoch,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
