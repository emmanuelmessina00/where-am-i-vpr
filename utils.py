"""Training helpers, reproducibility, and checkpoint persistence."""
import hashlib
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import BallTree, NearestNeighbors
from torch.utils.data import DataLoader

from datasets.test_dataset import PathDataset, coordinates_from_paths
from datasets.train_dataset import coordinates_from_gsv_path
from datasets.transforms import make_transform
from models import ResNetDescriptor

import matplotlib.pyplot as plt

# --- General & I/O ---
# seed_everything, write_json, model_kwargs, frozen_baseline, write_markdown_results, load_model_from_checkpoint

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

def write_json(path, data):
    """Write JSON atomically via a temporary file to avoid partial writes."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)

def model_kwargs(args):
    """Extract ResNetDescriptor constructor arguments from parsed CLI args."""
    return {
        "aggregation": args.aggregation,
        "backbone_training": args.backbone_training,
        "backbone_name": "resnet18",
        "gem_p": args.gem_p,
        "netvlad_clusters": args.netvlad_clusters,
        "salad_clusters": args.salad_clusters,
        "salad_cluster_dim": args.salad_cluster_dim,
        "salad_token_dim": args.salad_token_dim,
        "salad_dropout": args.salad_dropout,
    }
def frozen_baseline(device):
    return ResNetDescriptor(
        "avg",
        pretrained=True,
        backbone_training="frozen",
        backbone_name="resnet18",
    ).to(device)

def write_markdown_results(path, results):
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

def split_hash(training_ids, validation_ids):
    """Return a deterministic SHA-256 hash of the train/validation place IDs."""
    payload = json.dumps(
        {"train": training_ids, "validation": validation_ids},
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()

def load_model_from_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "backbone_training" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError(f"{checkpoint_path} is missing model or backbone metadata.")
    if checkpoint.get("backbone", "resnet18") != "resnet18":
        raise ValueError(f"{checkpoint_path} uses unsupported backbone.")

    aggregation = checkpoint.get("aggregation", "gem")
    saved_cfg = checkpoint.get("aggregation_config", {})
    kwargs = dict(
        backbone_training=checkpoint["backbone_training"],
        backbone_name="resnet18",
        gem_p=saved_cfg.get("gem_p", 3.0),
        netvlad_clusters=saved_cfg.get("netvlad_clusters", 64),
        salad_clusters=saved_cfg.get("salad_clusters", 64),
        salad_cluster_dim=saved_cfg.get("salad_cluster_dim", 128),
        salad_token_dim=saved_cfg.get("salad_token_dim", 256),
        salad_dropout=saved_cfg.get("salad_dropout", 0.3),
    )
    try:
        model = ResNetDescriptor(aggregation, **kwargs)
    except ValueError:
        if aggregation in {"avg", "gap"}:
            alt = "gap" if aggregation == "avg" else "avg"
            model = ResNetDescriptor(alt, **kwargs)
        else:
            raise
    model = model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model

# --- Training, Split & Loss ---
# split_places, _places_near, initialize_netvlad, loss_margin, _haversine_meters, contrastive_loss
def split_places(places, val_fraction, seed, exclusion_meters=0.0):
    """Split places by ID, then move validation places near training places to training."""
    all_ids = sorted(places)
    shuffled_ids = np.random.default_rng(seed).permutation(all_ids)
    val_count = max(1, round(len(all_ids) * val_fraction))
    validation_ids = sorted(shuffled_ids[:val_count].tolist())
    training_ids = sorted(shuffled_ids[val_count:].tolist())
    moved_count = 0
    if exclusion_meters > 0:
        # BallTree's haversine metric expects (latitude, longitude) in radians.
        coordinates = {
            place_id: np.radians([coordinates_from_gsv_path(path) for path in places[place_id]])
            for place_id in all_ids
        }
        near_ids = _places_near(validation_ids, training_ids, coordinates, exclusion_meters)
        # A moved place can be near another validation place, so check again against the moved ones.
        while near_ids:
            moved_count += len(near_ids)
            training_ids = sorted(training_ids + near_ids)
            validation_ids = [place_id for place_id in validation_ids if place_id not in near_ids]
            near_ids = _places_near(validation_ids, near_ids, coordinates, exclusion_meters)
    return training_ids, validation_ids, moved_count

def _places_near(query_ids, reference_ids, coordinates, exclusion_meters):
    """Return the query places with an image within exclusion_meters of a reference image."""
    tree = BallTree(np.concatenate([coordinates[place_id] for place_id in reference_ids]), metric="haversine")
    radius = exclusion_meters / 6371000.0  # Earth radius in meters, as in _haversine_meters
    return [
        place_id
        for place_id in query_ids
        if tree.query_radius(coordinates[place_id], r=radius, count_only=True).any()
    ]

def initialize_netvlad(model, places, training_ids, device, args):
    """Initialize NetVLAD centroids via k-means on local features from train places."""
    if model.aggregation != "netvlad" or model.aggregation_initialized:
        return
    paths = [path for place_id in training_ids for path in places[place_id]]
    rng = random.Random(args.seed)
    rng.shuffle(paths)
    paths = paths[: min(args.netvlad_init_images, len(paths))]
    loader = DataLoader(
        PathDataset(paths, make_transform()),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    local_batches = []
    max_local_features = 50000
    collected = 0
    model.eval()
    with torch.inference_mode():
        for images, _ in loader:
            features = model.extract_features(
                images.to(device, non_blocking=True)
            )
            local = features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])
            remaining = max_local_features - collected
            if local.shape[0] > remaining:
                indices = torch.randperm(local.shape[0], device=local.device)[:remaining]
                local = local[indices]
            local_batches.append(local.cpu())
            collected += local.shape[0]
            if collected >= max_local_features:
                break

    model.initialize_aggregation(torch.cat(local_batches), seed=args.seed)
    print(
        f"Initialized {args.netvlad_clusters} NetVLAD clusters from "
        f"{collected} local training features."
    )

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

# --- Checkpointing & History ---
# loss_metadata, mining_metadata, build_epoch_entry, build_history_payload, save_checkpoint, restore_rng_state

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

def build_epoch_entry(epoch, mean_loss, steps, pair_totals, mining_totals, val_recalls, args):
    """Aggregate per-epoch training loss, pair similarities, validation recalls, and optional mining diagnostics."""
    similarity_stats = {name: total.item() for name, total in pair_totals.items()}
    for pair_type in ("positive", "negative"):
        similarity_stats[f"mean_{pair_type}_similarity"] = (
            similarity_stats[f"{pair_type}_similarity_sum"]
            / similarity_stats[f"{pair_type}_pair_count"]
        )

    entry = {
        "epoch": epoch,
        "mean_train_loss": mean_loss,
        "train_pair_similarity": similarity_stats,
        "validation_R@1": val_recalls[0],
        "validation_R@5": val_recalls[1],
        "validation_R@10": val_recalls[2],
        "validation_R@20": val_recalls[3],
    }

    if args.mining_diagnostics:
        # Normalize mining counts by candidate/selected pairs and losses by number of steps
        diag = {name: total.item() for name, total in mining_totals.items()}
        candidates = diag["candidate_negative_count"]
        selected = diag["selected_negative_count"]
        diag.update({
            "exclusion_threshold_m": args.negative_exclusion_meters,
            "within_exclusion_distance_fraction": diag["within_exclusion_distance_count"] / candidates,
            "excluded_negative_fraction": diag["excluded_negative_count"] / candidates,
            "eligible_negative_fraction": diag["eligible_negative_count"] / candidates,
            "selected_negative_fraction": selected / candidates,
            "active_negative_fraction": diag["active_negative_count"] / selected,
            "mean_selected_negative_similarity": diag["selected_negative_similarity_sum"] / selected,
            "mean_selected_negative_distance": diag["selected_negative_distance_sum"] / selected,
            "mean_positive_loss": diag["positive_loss_sum"] / steps,
            "mean_negative_loss": diag["negative_loss_sum"] / steps,
        })
        entry["negative_mining_diagnostics"] = diag

    return entry

def build_history_payload(model, current_loss, current_mining, history, best_epoch, best_recall, args):
    """Build the full training_history.json payload with run metadata, args, and epoch history."""
    return {
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregation": args.aggregation,
        "aggregation_config": model.aggregation_config,
        "loss": current_loss,
        "negative_mining": current_mining,
        "data_augmentation": args.data_augmentation,
        "training_args": {
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "batch_size_places": args.batch_size,
            "images_per_place": args.images_per_place,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "split_exclusion_meters": args.split_exclusion_meters,
            "backbone_training": args.backbone_training,
            "aggregation": args.aggregation,
            "netvlad_init_images": args.netvlad_init_images,
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_R@1": best_recall,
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
        "training_split_hash": getattr(args, "training_split_hash", None),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, tmp)
    tmp.replace(path)

def restore_rng_state(checkpoint):
    """Restore the RNG states saved by save_checkpoint, so a resumed run continues like an uninterrupted one."""
    # Checkpoints saved before the RNG states were added have none of these keys.
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])

# --- Evaluation ---
# RECALL_VALUES, extract_descriptors, recall_at_n

RECALL_VALUES = (1, 5, 10, 20)

def extract_descriptors(model, paths, device, batch_size, num_workers):
    """Extract L2-normalized descriptors in inference mode (FP16 on CUDA)"""
    loader = DataLoader(
        PathDataset(paths, make_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    descriptors = np.empty((len(paths), model.output_dim), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for images, indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                batch_descriptors = model(images)
            batch_descriptors = F.normalize(batch_descriptors.float(), dim=1)
            descriptors[indices.numpy()] = batch_descriptors.cpu().numpy()
    return descriptors


def recall_at_n(
    database_descriptors,
    query_descriptors,
    database_paths,
    query_paths,
    threshold,
):
    # Geographic positives within threshold; cosine similarity ranks candidates.
    neighbors = NearestNeighbors(n_jobs=-1)
    neighbors.fit(coordinates_from_paths(database_paths))
    positives = neighbors.radius_neighbors(
        coordinates_from_paths(query_paths),
        radius=threshold,
        return_distance=False,
    )
    no_positive_queries = sum(len(indices) == 0 for indices in positives)
    k = min(max(RECALL_VALUES), len(database_paths))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    database = torch.from_numpy(database_descriptors).to(device)
    queries = torch.from_numpy(query_descriptors)
    hits = np.zeros(len(RECALL_VALUES), dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(queries), 256):
            query_batch = queries[start : start + 256].to(device)
            predictions = (query_batch @ database.T).topk(k, dim=1).indices.cpu().numpy()
            for offset, ranked_indices in enumerate(predictions):
                positive_indices = positives[start + offset]
                for value_index, recall_value in enumerate(RECALL_VALUES):
                    if np.intersect1d(ranked_indices[:recall_value], positive_indices).size:
                        hits[value_index] += 1
    recalls = (hits / len(query_paths) * 100).round(2).tolist()
    return {
        **{
            f"R@{value}": recall
            for value, recall in zip(RECALL_VALUES, recalls)
        },
        "queries": len(query_paths),
        "queries_without_positives": int(no_positive_queries),
        "positive_distance_threshold_m": threshold,
    }

# --- Extension 6.4 PCA + Whitening---
# l2_normalization, compute_storage_stats, write_pca_markdown, plot_recall_curves

def l2_normalization(descriptors, eps=1e-12):

    x= np.asarray(descriptors,dtype=np.float32)
    norm = np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),eps)
    return x / norm

def compute_storage_stats(original_dim, target_dim, num_db_images, bytes_per_float=4):
    bytes_per_descriptor = target_dim * bytes_per_float
    db_memory_bytes = num_db_images * bytes_per_descriptor
    return {
        "bytes_per_descriptor": bytes_per_descriptor,
        "db_memory_bytes": db_memory_bytes,
        "db_memory_mb": db_memory_bytes / (1024 ** 2),
        "compression_ratio": original_dim / target_dim,
    }
def write_pca_markdown(path,results):
    lines = [
        "# Extension part PCA, Whitening results",
        "",
        "| Model | Method | Dim (d) | Dataset | Subset | Bytes/Desc | DB (MB) | Ratio | R@1 (%) |",
        "|---|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for model_name, model_data in results.items():
        for run in model_data["runs"]:
            lines.append(
                f"| {model_name} | {run['method']} | {run['dim']} | "
                f"{run['dataset']} | {run['subset']} | "
                f"{run['bytes_per_descriptor']} | {run['db_memory_mb']:.2f} | "
                f"{run['compression_ratio']:.2f}x | {run['R@1']:.2f} |"
            )
    path.write_text("\n".join(lines) + "\n")

def plot_recall_curves(runs, model_name, output_path):
    plt.figure()

    for method in ["pca", "pca_whitening", "learned_whitening"]:
        subset = sorted([r for r in runs if r["method"] == method], key=lambda r: r["dim"])
        if subset:
            plt.plot([r["dim"] for r in subset], [r["R@1"] for r in subset], marker="o", label=method)

    orig = [r for r in runs if r["method"] == "original"]
    if orig:
        plt.axhline(orig[0]["R@1"], color="black", linestyle="--", label="original")

    plt.xlabel("Dimension (d)")
    plt.ylabel("Recall@1 (%)")
    plt.title(model_name)
    plt.legend()
    plt.savefig(output_path)
    plt.close()