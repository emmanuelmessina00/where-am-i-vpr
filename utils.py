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

def _haversine_meters(coordinates):
    radians = torch.deg2rad(coordinates.to(dtype=torch.float64))
    lat = radians[:, 0]
    dlat = lat[:, None] - lat[None, :]
    dlon = radians[:, 1, None] - radians[None, :, 1]
    h = (
        torch.sin(dlat / 2).square()
        + torch.cos(lat[:, None]) * torch.cos(lat[None, :]) * torch.sin(dlon / 2).square()
    ).clamp(0, 1)
    return 2.0 * 6371000.0 * torch.asin(torch.sqrt(h))

def contrastive_loss(
    descriptors, labels, margin=None, *, loss="euclidean", return_pair_stats=False,
    negative_mining="none", hard_negatives=5, coordinates=None, negative_exclusion_meters=25.0,
):
    """Average positive and negative terms; optionally return detached similarity totals."""

    # pdist returns the strict upper triangle in the same order as triu_indices.
    row, col = torch.triu_indices(len(labels), len(labels), offset=1, device=labels.device)
    positive_mask = labels[row].eq(labels[col])
    negative_mask = ~positive_mask

    descriptors = F.normalize(descriptors.float(), p=2, dim=1)
    sim_matrix = descriptors @ descriptors.T

    selected_negatives = None

    if negative_mining != "none":
        eligible = labels[:, None].ne(labels[None, :])
        if negative_mining in {"distance", "topk"}:
            eligible &= _haversine_meters(coordinates) > negative_exclusion_meters
        if negative_mining in {"hard", "topk"}:
            scores = sim_matrix.masked_fill(~eligible, -torch.inf)
            k = min(hard_negatives, len(labels) - 1)
            values, indices = scores.topk(k, dim=1)
            anchors = torch.arange(len(labels), device=descriptors.device)[:, None].expand_as(indices)
            valid = torch.isfinite(values)
            selected_negatives = (anchors[valid], indices[valid])
        else:
            selected_negatives = torch.where(eligible)

    if loss == "cosine":
        similarities = sim_matrix[row, col]
        pos_loss = (1.0 - similarities[positive_mask]).mean()
        neg_scores = (
            similarities[negative_mask]
            if selected_negatives is None
            else sim_matrix[selected_negatives]
        )
        return pos_loss + F.relu(neg_scores - margin).mean()

    distances = F.pdist(descriptors, p=2)
    pos_loss = distances[positive_mask].square().mean()
    neg_distances = (
        distances[negative_mask]
        if selected_negatives is None
        else torch.linalg.vector_norm(
            descriptors[selected_negatives[0]] - descriptors[selected_negatives[1]], dim=1
        )
    )
    return 0.5 * (pos_loss + F.relu(margin - neg_distances).square().mean())

def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "backbone": args.backbone,
        "backbone_training": args.backbone_training,
        "aggregation": args.aggregation,
        "aggregation_config": dict(model.aggregation_config),
        "loss": args.loss,
        "margin": loss_margin(args),
        "negative_mining": args.negative_mining,
    }
    torch.save(checkpoint, tmp)
    tmp.replace(path)
