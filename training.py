"""GSV-XS training loop and resumable checkpoint handling."""

import hashlib
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.train_dataset import PlaceDataset, group_gsv_images
from datasets.transforms import make_transform
from datasets.test_dataset import PathDataset
from evaluation import validation_recall
from models import ResNetDescriptor
from utils import contrastive_loss, loss_margin, loss_metadata, mining_metadata, save_checkpoint


def _restore_rng_state(checkpoint):
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state"]]
        )


def _write_history(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(data, indent=2) + "\n")
    temporary_path.replace(path)


def _model_kwargs(args):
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


def _initialize_netvlad(model, places, training_ids, device, args):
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
    if not local_batches:
        raise RuntimeError("No features were produced for NetVLAD initialization.")
    model.initialize_aggregation(torch.cat(local_batches), seed=args.seed)
    print(
        f"Initialized {args.netvlad_clusters} NetVLAD clusters from "
        f"{collected} local training features."
    )


def _validate_resume_loss(saved, expected, loss, source, *, history=False):
    metadata = saved.get("loss")
    if metadata is None and history and "similarity_margin" in saved:
        # The original cosine history recorded only the top-level margin.
        metadata = {"name": "cosine_contrastive"}
    name = metadata.get("name") if isinstance(metadata, dict) else None
    if name != expected["name"]:
        raise ValueError(
            f"{source} has loss {name!r}, which does not match --loss={loss}. "
            "Use matching training settings or start a new run in a separate output directory."
        )
    saved_margin = metadata.get("margin")
    if "margin" not in metadata and name == "cosine_contrastive":
        saved_margin = saved.get("similarity_margin")
    if saved_margin != expected["margin"]:
        flag = "--similarity-margin" if loss == "cosine" else "--euclidean-margin"
        raise ValueError(
            f"{source} has {loss} margin {saved_margin!r}, which does not match "
            f"{flag}={expected['margin']}."
        )


def _validate_resume_optimizer(checkpoint):
    optimizer = checkpoint.get("optimizer")
    if optimizer is None:
        optimizer_groups = checkpoint.get("optimizer_state_dict", {}).get(
            "param_groups", []
        )
        if any("momentum" in group for group in optimizer_groups):
            optimizer = "sgd"
    if optimizer is not None and optimizer != "adam":
        raise ValueError(
            f"Resume checkpoint optimizer {optimizer!r} does not match Adam. "
            "Start a new run in a separate output directory."
        )


def train(args, device):
    margin = loss_margin(args)
    current_loss = loss_metadata(args.loss, margin)
    current_mining = mining_metadata(args)
    history_path = args.output_dir / "training_history.json"
    checkpoint = None
    previous_history = {}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        _validate_resume_optimizer(checkpoint)
        _validate_resume_loss(checkpoint, current_loss, args.loss, "Resume checkpoint")
        if checkpoint.get("negative_mining", {"mode": "none"}) != current_mining:
            raise ValueError("Resume checkpoint negative mining settings do not match.")
        if checkpoint.get("data_augmentation", True) != args.data_augmentation:
            raise ValueError(
                "Resume checkpoint data augmentation does not match "
                "--data-augmentation/--no-data-augmentation."
            )
        if history_path.is_file():
            previous_history = json.loads(history_path.read_text())
            _validate_resume_loss(
                previous_history, current_loss, args.loss, "Existing training history", history=True
            )
            if previous_history.get("negative_mining", {"mode": "none"}) != current_mining:
                raise ValueError("Existing training history negative mining settings do not match.")
            if previous_history.get("data_augmentation", True) != args.data_augmentation:
                raise ValueError(
                    "Existing training history data augmentation does not match the resume settings."
                )

    places = group_gsv_images(args.train_dir, args.min_images_per_place)
    all_ids = sorted(places)
    if len(all_ids) < 2:
        raise ValueError("GSV-XS must contain at least two eligible places.")
    rng = np.random.default_rng(args.seed)
    shuffled_ids = rng.permutation(all_ids)
    val_count = max(1, round(len(all_ids) * args.val_fraction))
    if val_count >= len(all_ids):
        raise ValueError("The validation split leaves no training places.")
    validation_ids = sorted(shuffled_ids[:val_count].tolist())
    training_ids = sorted(shuffled_ids[val_count:].tolist())
    split_payload = json.dumps(
        {"train": training_ids, "validation": validation_ids},
        separators=(",", ":"),
    )
    args.training_split_hash = hashlib.sha256(split_payload.encode()).hexdigest()
    args.training_place_ids = training_ids
    args.validation_place_ids = validation_ids

    too_small_train = [
        place_id
        for place_id in training_ids
        if len(places[place_id]) < args.images_per_place
    ]
    too_small_validation = [
        place_id for place_id in validation_ids if len(places[place_id]) < 2
    ]
    if too_small_train or too_small_validation:
        raise ValueError(
            "Not enough images per place for the requested training/validation "
            "sampling; lower the minimum-image threshold or adjust "
            "--images-per-place."
        )
    if len(training_ids) < args.batch_size:
        raise ValueError(
            f"Only {len(training_ids)} training places are available, fewer than "
            f"--batch-size={args.batch_size}."
        )

    print(
        f"GSV-XS split: {len(training_ids)} train places, "
        f"{len(validation_ids)} validation places; split seed={args.seed}"
    )
    dataset_options = (
        {"include_coordinates": True}
        if args.negative_mining in {"distance", "topk"} or args.mining_diagnostics
        else {}
    )
    training_dataset = PlaceDataset(
        {place_id: places[place_id] for place_id in training_ids},
        make_transform(training=args.data_augmentation),
        args.images_per_place,
        **dataset_options,
    )
    training_loader = DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=True,
    )

    model = ResNetDescriptor(
        pretrained=args.resume is None,
        **_model_kwargs(args),
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_recall = 1, -1.0
    if checkpoint is not None:
        if checkpoint.get("backbone_training") != args.backbone_training:
            raise ValueError("Resume checkpoint backbone mode does not match --backbone-training.")
        if checkpoint.get("backbone", "resnet18") != args.backbone:
            raise ValueError("Resume checkpoint architecture does not match --backbone.")
        if checkpoint.get("aggregation", "gem") != args.aggregation:
            raise ValueError(
                "Resume checkpoint aggregation does not match --aggregation."
            )
        saved_config = checkpoint.get("training_config")
        if saved_config is not None:
            current_config = {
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
            }
            mismatched = [
                key
                for key, value in saved_config.items()
                if current_config.get(key) != value
            ]
            if mismatched:
                raise ValueError(
                    "Resume checkpoint training settings do not match: "
                    + ", ".join(mismatched)
                )
        saved_split_hash = checkpoint.get("training_split_hash")
        if saved_split_hash and saved_split_hash != args.training_split_hash:
            raise ValueError(
                "Resume checkpoint was created with a different GSV-XS place split."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_recall = checkpoint["best_validation_recall_at_1"]
        _restore_rng_state(checkpoint)
        print(f"Resuming at epoch {start_epoch} from {args.resume}")
    else:
        _initialize_netvlad(model, places, training_ids, device, args)

    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_history(
        args.output_dir / "split.json",
        {
            "seed": args.seed,
            "hash": args.training_split_hash,
            "training_places": len(training_ids),
            "validation_places": len(validation_ids),
            "training_fraction": len(training_ids) / len(all_ids),
            "validation_fraction": len(validation_ids) / len(all_ids),
            "training_place_ids": training_ids,
            "validation_place_ids": validation_ids,
        },
    )
    history = previous_history.get("history", [])
    best_epoch = previous_history.get("best_epoch", start_epoch - 1)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        loss_total, steps = 0.0, 0
        pair_totals = {
            "positive_similarity_sum": torch.zeros((), dtype=torch.float64, device=device),
            "positive_pair_count": torch.zeros((), dtype=torch.int64, device=device),
            "negative_similarity_sum": torch.zeros((), dtype=torch.float64, device=device),
            "negative_pair_count": torch.zeros((), dtype=torch.int64, device=device),
        }
        mining_totals = {}
        for batch in training_loader:
            images, labels = batch[:2]
            coordinates = batch[2].flatten(0, 1).to(device, non_blocking=True) if len(batch) == 3 else None
            images = images.flatten(0, 1).to(device, non_blocking=True)
            labels = labels.flatten().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                descriptors = model(images)
            loss, pair_stats = contrastive_loss(
                descriptors, labels, margin, loss=args.loss, return_pair_stats=True,
                negative_mining=args.negative_mining, hard_negatives=args.hard_negatives,
                coordinates=coordinates, negative_exclusion_meters=args.negative_exclusion_meters,
                return_mining_stats=args.mining_diagnostics,
            )
            for name in pair_totals:
                pair_totals[name] += pair_stats[name]
            if args.mining_diagnostics:
                for name, value in pair_stats.items():
                    if name not in pair_totals:
                        if name not in mining_totals:
                            mining_totals[name] = value.clone()
                        else:
                            mining_totals[name] += value
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.item()
            steps += 1
            if steps >= args.steps_per_epoch:
                break

        if steps == 0:
            raise RuntimeError("The training data loader produced no batches.")
        val_recalls = validation_recall(model, places, validation_ids, device, args)
        current_recall = val_recalls[0]
        improved = current_recall >= best_recall
        if improved:
            best_recall = current_recall
            best_epoch = epoch
        mean_loss = loss_total / steps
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
            diagnostics = {name: total.item() for name, total in mining_totals.items()}
            candidates = diagnostics["candidate_negative_count"]
            selected = diagnostics["selected_negative_count"]
            diagnostics.update({
                "exclusion_threshold_m": args.negative_exclusion_meters,
                "within_exclusion_distance_fraction": diagnostics["within_exclusion_distance_count"] / candidates,
                "excluded_negative_fraction": diagnostics["excluded_negative_count"] / candidates,
                "eligible_negative_fraction": diagnostics["eligible_negative_count"] / candidates,
                "selected_negative_fraction": selected / candidates,
                "active_negative_fraction": diagnostics["active_negative_count"] / selected,
                "mean_selected_negative_similarity": diagnostics["selected_negative_similarity_sum"] / selected,
                "mean_selected_negative_distance": diagnostics["selected_negative_distance_sum"] / selected,
                "mean_positive_loss": diagnostics["positive_loss_sum"] / steps,
                "mean_negative_loss": diagnostics["negative_loss_sum"] / steps,
            })
            entry["negative_mining_diagnostics"] = diagnostics
        history.append(entry)
        print(
            f"Epoch {epoch}/{args.epochs}: loss={mean_loss:.4f}, "
            f"validation R@1/R@5/R@10/R@20={val_recalls}"
        )
        save_checkpoint(
            args.output_dir / "last.pt",
            model,
            optimizer,
            scaler,
            epoch,
            best_recall,
            args,
        )
        if improved:
            save_checkpoint(
                args.output_dir / "best.pt",
                model,
                optimizer,
                scaler,
                epoch,
                best_recall,
                args,
            )
        _write_history(
            history_path,
            {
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
                    "backbone_training": args.backbone_training,
                    "aggregation": args.aggregation,
                    "netvlad_init_images": args.netvlad_init_images,
                },
                "history": history,
                "best_epoch": best_epoch,
                "best_validation_R@1": best_recall,
            },
        )
