"""GSV-XS training loop and resumable checkpoint handling."""

import json
import torch
from torch.utils.data import DataLoader

from datasets.train_dataset import PlaceDataset, group_gsv_images
from datasets.transforms import make_transform
from evaluation import validation_recall
from models import ResNetDescriptor
from utils import contrastive_loss, loss_margin, loss_metadata, mining_metadata, save_checkpoint, model_kwargs, \
    write_json, build_epoch_entry, build_history_payload, initialize_netvlad, split_places, split_hash, restore_rng_state


def _train_one_epoch(model, training_loader, optimizer, scaler, margin, device, args):
    """Run one epoch with BatchNorm kept in eval mode for small place batches."""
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
        images, _, coordinates = batch
        coordinates = coordinates.flatten(0, 1)
        images = images.flatten(0, 1).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            descriptors = model(images)

        loss, pair_stats = contrastive_loss(
            descriptors,
            coordinates,
            margin,
            loss=args.loss,
            return_pair_stats=True,
            negative_mining=args.negative_mining,
            hard_negatives=args.hard_negatives,
            positive_distance_meters=args.positive_dist_threshold,
            negative_exclusion_meters=args.negative_exclusion_meters,
            return_mining_stats=args.mining_diagnostics,
        )

        for name in pair_totals:
            pair_totals[name] += pair_stats[name]
        if args.mining_diagnostics:
            for name, value in pair_stats.items():
                if name not in pair_totals:
                    mining_totals[name] = value.clone() if name not in mining_totals else mining_totals[name] + value

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_total += loss.item()
        steps += 1
        if steps >= args.steps_per_epoch:
            break

    return loss_total / steps, steps, pair_totals, mining_totals

def train(args, device):
    margin = loss_margin(args)
    current_loss = loss_metadata(args.loss, margin)
    current_mining = mining_metadata(args)
    history_path = args.output_dir / "training_history.json"

    checkpoint = None
    previous_history = {}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        saved_optimizer = checkpoint.get("optimizer")
        if saved_optimizer != args.optimizer:
            raise ValueError(
                f"Resume checkpoint optimizer {saved_optimizer!r} does not match "
                f"--optimizer {args.optimizer!r}; start a new run."
            )
        saved_weight_decays = {
            group["weight_decay"] for group in checkpoint["optimizer_state_dict"]["param_groups"]
        }
        if saved_weight_decays != {args.weight_decay}:
            raise ValueError(
                f"Resume checkpoint weight decay {sorted(saved_weight_decays)} does not match "
                f"--weight-decay {args.weight_decay}; start a new run."
            )
        if history_path.is_file():
            previous_history = json.loads(history_path.read_text())

    places = group_gsv_images(args.train_dir, args.min_images_per_place)
    training_ids, validation_ids, moved_count = split_places(
        places,
        args.val_fraction,
        args.seed,
        args.split_exclusion_meters,
    )
    args.training_split_hash = split_hash(training_ids, validation_ids)

    print(
        f"GSV-XS split: {len(training_ids)} train places, "
        f"{len(validation_ids)} validation places; split seed={args.seed}"
    )
    print(
        f"Moved {moved_count} validation places within "
        f"{args.split_exclusion_meters:g} m of a training place to training"
    )

    training_dataset = PlaceDataset(
        {place_id: places[place_id] for place_id in training_ids},
        make_transform(training=args.data_augmentation),
        args.images_per_place,
        include_coordinates=True,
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

    model = ResNetDescriptor(pretrained=args.resume is None, **model_kwargs(args)).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_recall = 1, -1.0

    if checkpoint is not None:
        if "positive_distance_threshold_m" not in checkpoint:
            raise ValueError(
                "Resume checkpoint predates geographic positive selection; start a new run."
            )
        if checkpoint["positive_distance_threshold_m"] != args.positive_dist_threshold:
            raise ValueError(
                "Resume checkpoint uses a different positive distance threshold."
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
        restore_rng_state(checkpoint)
        print(f"Resuming at epoch {start_epoch} from {args.resume}")
    else:
        initialize_netvlad(model, places, training_ids, device, args)

    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[args.optimizer]
    optimizer = optimizer_class(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_places = len(training_ids) + len(validation_ids)
    write_json(
        args.output_dir / "split.json",
        {
            "seed": args.seed,
            "hash": args.training_split_hash,
            "training_places": len(training_ids),
            "validation_places": len(validation_ids),
            "training_fraction": len(training_ids) / total_places,
            "validation_fraction": len(validation_ids) / total_places,
            "split_exclusion_meters": args.split_exclusion_meters,
            "moved_validation_places": moved_count,
            "training_place_ids": training_ids,
            "validation_place_ids": validation_ids,
        },
    )

    history = previous_history.get("history", [])
    best_epoch = previous_history.get("best_epoch", start_epoch - 1)

    for epoch in range(start_epoch, args.epochs + 1):
        mean_loss, steps, pair_totals, mining_totals = _train_one_epoch(
            model, training_loader, optimizer, scaler, margin, device, args
        )
        val_recalls = validation_recall(model, places, validation_ids, device, args)
        improved = val_recalls[0] >= best_recall
        if improved:
            best_recall = val_recalls[0]
            best_epoch = epoch

        entry = build_epoch_entry(epoch, mean_loss, steps, pair_totals, mining_totals, val_recalls, args)
        history.append(entry)
        print(
            f"Epoch {epoch}/{args.epochs}: loss={mean_loss:.4f}, "
            f"validation R@1/R@5/R@10/R@20={val_recalls}"
        )

        save_checkpoint(args.output_dir / "last.pt", model, optimizer, scaler, epoch, best_recall, args)
        if improved:
            save_checkpoint(args.output_dir / "best.pt", model, optimizer, scaler, epoch, best_recall, args)
        write_json(
            history_path,
            build_history_payload(model, current_loss, current_mining, history, best_epoch, best_recall, args),
        )