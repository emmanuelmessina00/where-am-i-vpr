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

def contrastive_loss(descriptors, labels, margin=0.5):
    """Cosine contrastive loss over all positive and negative pairs in a batch.

    Positive descriptors are pulled to cosine similarity one. Negative pairs
    are pushed below ``margin``. Pairing the diagonal is excluded in both masks.
    """
    if descriptors.ndim != 2 or labels.ndim != 1:
        raise ValueError("Descriptors must be 2-D and labels must be 1-D.")
    if descriptors.shape[0] != labels.shape[0]:
        raise ValueError("Descriptors and labels must have the same batch size.")
    if descriptors.shape[0] < 2:
        raise ValueError("Contrastive loss requires at least two descriptors.")
    if not -1.0 <= margin <= 1.0:
        raise ValueError("The cosine-similarity margin must be between -1 and 1.")

    descriptors = F.normalize(descriptors, p=2, dim=1)
    similarities = descriptors @ descriptors.T
    same_place = labels[:, None].eq(labels[None, :])
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive_mask = same_place & ~diagonal
    negative_mask = ~same_place
    if not positive_mask.any():
        raise ValueError("The batch must contain at least one positive pair.")
    if not negative_mask.any():
        raise ValueError("The batch must contain at least one negative pair.")

    positive_loss = (1.0 - similarities[positive_mask]).mean()
    negative_loss = F.relu(similarities[negative_mask] - margin).mean()
    return positive_loss + negative_loss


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
        "similarity_margin": args.similarity_margin,
        "loss": {
            "name": "cosine_contrastive",
            "positive": "mean(1 - cosine)",
            "negative": "mean(relu(cosine - margin))",
        },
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
