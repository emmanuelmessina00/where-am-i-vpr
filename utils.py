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
    descriptors,
    labels,
    margin=None,
    *,
    loss="euclidean",
    return_pair_stats=False,
    negative_mining="none",
    hard_negatives=5,
    coordinates=None,
    negative_exclusion_meters=25.0,
    return_mining_stats=False,
):
    """Average positive and negative terms; optionally return detached similarity/mining stats."""
    if margin is None:
        margin = 0.5 if loss == "cosine" else 1.0

    row, col = torch.triu_indices(len(labels), len(labels), offset=1, device=labels.device)
    positive_mask = labels[row].eq(labels[col])
    negative_mask = ~positive_mask

    descriptors = F.normalize(descriptors.float(), p=2, dim=1)
    sim_matrix = descriptors @ descriptors.T

    selected_negatives = None
    eligible = None
    nearby_negatives = None

    if negative_mining != "none" or return_mining_stats:
        eligible = labels[:, None].ne(labels[None, :])
    if negative_mining in {"distance", "topk"} or return_mining_stats:
        distances_m = _haversine_meters(coordinates.to(device=descriptors.device))
        nearby_negatives = eligible & (distances_m <= negative_exclusion_meters)
        if negative_mining in {"distance", "topk"}:
            eligible &= ~nearby_negatives
    if negative_mining != "none":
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
        neg_loss = F.relu(neg_scores - margin).mean()
        value = pos_loss + neg_loss
    else:
        distances = F.pdist(descriptors, p=2)
        pos_loss = distances[positive_mask].square().mean()
        neg_distances = (
            distances[negative_mask]
            if selected_negatives is None
            else torch.linalg.vector_norm(
                descriptors[selected_negatives[0]] - descriptors[selected_negatives[1]], dim=1
            )
        )
        neg_loss = F.relu(margin - neg_distances).square().mean()
        value = 0.5 * (pos_loss + neg_loss)

    if not return_pair_stats:
        return value

    with torch.no_grad():
        similarities = sim_matrix[row, col].detach().to(torch.float64)
        stats = {
            "positive_similarity_sum": similarities[positive_mask].sum(),
            "positive_pair_count": positive_mask.sum(),
            "negative_similarity_sum": similarities[negative_mask].sum(),
            "negative_pair_count": negative_mask.sum(),
        }
        if return_mining_stats:
            diag_pairs = torch.where(eligible) if selected_negatives is None else selected_negatives
            left = descriptors.detach()[diag_pairs[0]]
            right = descriptors.detach()[diag_pairs[1]]
            sel_sim = (left * right).sum(dim=1)
            sel_dist = torch.linalg.vector_norm(left - right, dim=1)
            active = (
                (neg_distances.detach() < margin).sum()
                if loss == "euclidean"
                else (neg_scores.detach() > margin).sum()
            )
            if selected_negatives is None:
                active *= 2
            scale = 0.5 if loss == "euclidean" else 1.0
            stats.update({
                "candidate_negative_count": negative_mask.sum() * 2,
                "within_exclusion_distance_count": nearby_negatives.sum(),
                "excluded_negative_count": (
                    nearby_negatives.sum()
                    if negative_mining in {"distance", "topk"}
                    else torch.zeros((), dtype=torch.int64, device=labels.device)
                ),
                "eligible_negative_count": eligible.sum(),
                "selected_negative_count": torch.tensor(len(sel_sim), dtype=torch.int64, device=labels.device),
                "active_negative_count": active,
                "selected_negative_similarity_sum": sel_sim.to(torch.float64).sum(),
                "selected_negative_distance_sum": sel_dist.to(torch.float64).sum(),
                "positive_loss_sum": (pos_loss.detach() * scale).to(torch.float64),
                "negative_loss_sum": (neg_loss.detach() * scale).to(torch.float64),
            })
    return value, stats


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


def mining_metadata(args):
    if args.negative_mining == "none":
        return {"mode": "none"}
    if args.negative_mining == "hard":
        return {"mode": "hard", "hard_negatives": args.hard_negatives}
    if args.negative_mining == "distance":
        return {"mode": "distance", "negative_exclusion_meters": args.negative_exclusion_meters}
    return {
        "mode": "topk",
        "hard_negatives": args.hard_negatives,
        "negative_exclusion_meters": args.negative_exclusion_meters,
    }


def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer": optimizer.__class__.__name__.lower(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "backbone": args.backbone,
        "backbone_training": args.backbone_training,
        "aggregation": args.aggregation,
        "aggregation_config": dict(model.aggregation_config),
        "loss": loss_metadata(args.loss, loss_margin(args)),
        "negative_mining": mining_metadata(args),
        "data_augmentation": args.data_augmentation,
    }
    torch.save(checkpoint, tmp)
    tmp.replace(path)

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
