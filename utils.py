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


def contrastive_loss(
    descriptors, labels, margin=None, *, loss="euclidean", return_pair_stats=False,
    negative_mining="none", hard_negatives=5, coordinates=None, negative_exclusion_meters=25.0,
    return_mining_stats=False,
):
    """Average positive and negative terms; optionally return detached similarity totals."""
    if descriptors.ndim != 2 or labels.ndim != 1:
        raise ValueError("Descriptors must be 2-D and labels must be 1-D.")
    if descriptors.shape[0] != labels.shape[0]:
        raise ValueError("Descriptors and labels must have the same batch size.")
    if descriptors.shape[0] < 2:
        raise ValueError("Contrastive loss requires at least two descriptors.")
    if margin is None:
        margin = 0.5 if loss == "cosine" else 1.0
    validate_loss_margin(loss, margin)
    if negative_mining not in {"none", "hard", "distance", "topk"} or hard_negatives < 1:
        raise ValueError("Invalid negative mining mode or hard-negative count.")
    if return_mining_stats and not return_pair_stats:
        raise ValueError("Mining diagnostics require return_pair_stats=True.")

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
    selected_negatives = None
    if negative_mining in {"hard", "distance", "topk"} or return_mining_stats:
        eligible = labels[:, None].ne(labels[None, :])
    if negative_mining in {"distance", "topk"} or return_mining_stats:
        if coordinates is None or coordinates.shape != (len(labels), 2):
            raise ValueError(
                "Distance-based mining requires latitude and longitude for every image."
            )
        if not np.isfinite(negative_exclusion_meters) or negative_exclusion_meters < 0:
            raise ValueError("Negative exclusion distance must be finite and non-negative.")
        coordinates = coordinates.to(device=descriptors.device, dtype=torch.float64)
        if not torch.isfinite(coordinates).all() or (
            (coordinates[:, 0].abs() > 90) | (coordinates[:, 1].abs() > 180)
        ).any():
            raise ValueError("Invalid latitude or longitude for negative mining.")
        radians = torch.deg2rad(coordinates)
        latitude = radians[:, 0]
        delta_latitude = latitude[:, None] - latitude[None, :]
        delta_longitude = radians[:, 1, None] - radians[None, :, 1]
        haversine = (
            torch.sin(delta_latitude / 2).square()
            + torch.cos(latitude[:, None]) * torch.cos(latitude[None, :])
            * torch.sin(delta_longitude / 2).square()
        ).clamp(0, 1)
        distances_m = 2 * 6371000.0 * torch.asin(torch.sqrt(haversine))
        nearby_negatives = eligible & (distances_m <= negative_exclusion_meters)
        if negative_mining in {"distance", "topk"}:
            eligible &= ~nearby_negatives
    if negative_mining in {"hard", "distance", "topk"}:
        if not eligible.any(dim=1).all():
            raise ValueError("At least one image has no eligible negatives after filtering.")
        similarity_matrix = descriptors @ descriptors.T
        if negative_mining in {"hard", "topk"}:
            scores = similarity_matrix.masked_fill(~eligible, -torch.inf)
            count = min(hard_negatives, len(labels) - 1)
            values, indices = scores.topk(count, dim=1)
            anchors = torch.arange(len(labels), device=descriptors.device)[:, None].expand_as(indices)
            valid = torch.isfinite(values)
            selected_negatives = (anchors[valid], indices[valid])
        else:
            selected_negatives = torch.where(eligible)
    if loss == "cosine":
        similarities = (descriptors @ descriptors.T)[row, col]
        positive_loss = (1.0 - similarities[positive_mask]).mean()
        negative_scores = (
            similarities[negative_mask] if selected_negatives is None
            else similarity_matrix[selected_negatives]
        )
        negative_loss = F.relu(negative_scores - margin).mean()
        value = positive_loss + negative_loss
    else:
        distances = F.pdist(descriptors, p=2)
        positive_loss = distances[positive_mask].square().mean()
        negative_distances = (
            distances[negative_mask] if selected_negatives is None
            else torch.linalg.vector_norm(
                descriptors[selected_negatives[0]] - descriptors[selected_negatives[1]], dim=1
            )
        )
        negative_loss = F.relu(margin - negative_distances).square().mean()
        value = 0.5 * (positive_loss + negative_loss)

    if not return_pair_stats:
        return value

    with torch.no_grad():
        if loss != "cosine":
            similarities = (descriptors.detach() @ descriptors.detach().T)[row, col]
        similarities = similarities.detach().to(torch.float64)
        stats = {
            "positive_similarity_sum": similarities[positive_mask].sum(),
            "positive_pair_count": positive_mask.sum(),
            "negative_similarity_sum": similarities[negative_mask].sum(),
            "negative_pair_count": negative_mask.sum(),
        }
        if return_mining_stats:
            diagnostic_pairs = (
                torch.where(eligible) if selected_negatives is None else selected_negatives
            )
            selected_left = descriptors.detach()[diagnostic_pairs[0]]
            selected_right = descriptors.detach()[diagnostic_pairs[1]]
            selected_similarities = (selected_left * selected_right).sum(dim=1)
            selected_distances = torch.linalg.vector_norm(selected_left - selected_right, dim=1)
            active_count = (
                (negative_distances.detach() < margin).sum() if loss == "euclidean"
                else (negative_scores.detach() > margin).sum()
            )
            if selected_negatives is None:
                active_count *= 2
            scale = 0.5 if loss == "euclidean" else 1.0
            stats.update({
                "candidate_negative_count": negative_mask.sum() * 2,
                "within_exclusion_distance_count": nearby_negatives.sum(),
                "excluded_negative_count": (
                    nearby_negatives.sum() if negative_mining in {"distance", "topk"}
                    else torch.zeros((), dtype=torch.int64, device=labels.device)
                ),
                "eligible_negative_count": eligible.sum(),
                "selected_negative_count": torch.tensor(
                    len(selected_similarities), dtype=torch.int64, device=labels.device
                ),
                "active_negative_count": active_count,
                "selected_negative_similarity_sum": selected_similarities.to(torch.float64).sum(),
                "selected_negative_distance_sum": selected_distances.to(torch.float64).sum(),
                "positive_loss_sum": (positive_loss.detach() * scale).to(torch.float64),
                "negative_loss_sum": (negative_loss.detach() * scale).to(torch.float64),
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
        return {
            "mode": "hard",
            "hard_negatives": args.hard_negatives,
        }
    if args.negative_mining == "distance":
        return {
            "mode": "distance",
            "negative_exclusion_meters": args.negative_exclusion_meters,
        }
    return {
        "mode": "topk",
        "hard_negatives": args.hard_negatives,
        "negative_exclusion_meters": args.negative_exclusion_meters,
    }


def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer": optimizer.__class__.__name__.lower(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregation": args.aggregation,
        "aggregation_config": dict(model.aggregation_config),
        "loss": loss_metadata(args.loss, loss_margin(args)),
        "negative_mining": mining_metadata(args),
        "data_augmentation": args.data_augmentation,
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
