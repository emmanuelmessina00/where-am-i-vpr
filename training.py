"""GSV-XS training loop and resumable checkpoint handling."""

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
from utils import contrastive_loss, loss_margin, save_checkpoint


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

    model.initialize_aggregation(torch.cat(local_batches), seed=args.seed)
    print(
        f"Initialized {args.netvlad_clusters} NetVLAD clusters from "
        f"{collected} local training features."
    )

def train(args, device):
    margin = loss_margin(args)
    history_path = args.output_dir / "training_history.json"
    checkpoint = None
    # Loading of checkpoint a previous history
    previous_history = {}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if history_path.is_file():
            previous_history = json.loads(history_path.read_text())

    # Dividing of place_id in train/val
    places = group_gsv_images(args.train_dir, args.min_images_per_place)
    all_ids = sorted(places)
    rng = np.random.default_rng(args.seed)
    shuffled_ids = rng.permutation(all_ids)
    val_count = max(1, round(len(all_ids) * args.val_fraction))
    validation_ids = sorted(shuffled_ids[:val_count].tolist())
    training_ids = sorted(shuffled_ids[val_count:].tolist())

    print(
        f"GSV-XS split: {len(training_ids)} train places, "
        f"{len(validation_ids)} validation places; split seed={args.seed}"
    )

    dataset_options = (
        {"include_coordinates": True}
        if args.negative_mining in {"distance", "topk"}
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
    # Creation of ResNetDescriptor
    model = ResNetDescriptor(
        pretrained=args.resume is None,
        **_model_kwargs(args),
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_recall = 1, -1.0

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_recall = checkpoint["best_validation_recall_at_1"]
        print(f"Resuming at epoch {start_epoch} from {args.resume}")
    else:
        _initialize_netvlad(model, places, training_ids, device, args) #

    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_history(
        args.output_dir / "split.json",
        {
            "seed": args.seed,
            "training_places": len(training_ids),
            "validation_places": len(validation_ids),
            "training_place_ids": training_ids,
            "validation_place_ids": validation_ids,
        },
    )

    history = previous_history.get("history", [])
    best_epoch = previous_history.get("best_epoch", start_epoch - 1)

    #Loop around epoch with BN in eval, contrastive loss, validation and best.pt
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()

        loss_total, steps = 0.0, 0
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
            loss = contrastive_loss(
                descriptors,
                labels,
                margin,
                loss=args.loss,
                negative_mining=args.negative_mining,
                hard_negatives=args.hard_negatives,
                coordinates=coordinates,
                negative_exclusion_meters=args.negative_exclusion_meters,
            )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_total += loss.item()
            steps += 1
            if steps >= args.steps_per_epoch:
                break

        val_recalls = validation_recall(model, places, validation_ids, device, args)
        current_recall = val_recalls[0]
        improved = current_recall >= best_recall
        if improved:
            best_recall = current_recall
            best_epoch = epoch

        mean_loss = loss_total / steps
        history.append(
            {
                "epoch": epoch,
                "mean_train_loss": mean_loss,
                "validation_R@1": val_recalls[0],
                "validation_R@5": val_recalls[1],
                "validation_R@10": val_recalls[2],
                "validation_R@20": val_recalls[3],
            }
        )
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

        #Writing of history saving the loss, recall, best_epoch
        _write_history(
            history_path,
            {
                "backbone_training": args.backbone_training,
                "backbone": args.backbone,
                "aggregation": args.aggregation,
                "aggregation_config": model.aggregation_config,
                "loss": args.loss,
                "margin": margin,
                "negative_mining": args.negative_mining,
                "data_augmentation": args.data_augmentation,
                "history": history,
                "best_epoch": best_epoch,
                "best_validation_R@1": best_recall,
            },
        )
