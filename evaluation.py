"""Descriptor extraction and recall evaluation."""
import json
import random

import numpy as np
import torch

from datasets.test_dataset import benchmark_sets
from datasets.train_dataset import group_gsv_images
from datasets.transforms import IMAGE_SUFFIXES
from utils import extract_descriptors, recall_at_n, RECALL_VALUES, seed_everything, write_json, frozen_baseline


# Evaluate all test benchmarks (SF-XS, Tokyo-XS, SVOX).
def evaluate_benchmarks(model, data_root, device, args):
    results = {}
    for dataset_name, database_folder, query_sets in benchmark_sets(data_root):
        database_paths = sorted(
            path
            for path in database_folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

        database_descriptors = extract_descriptors(
            model, database_paths, device, args.eval_batch_size, args.num_workers
        )
        results[dataset_name] = {}
        for subset_name, query_folder in query_sets:
            query_paths = sorted(
                path
                for path in query_folder.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )

            query_descriptors = extract_descriptors(
                model, query_paths, device, args.eval_batch_size, args.num_workers
            )
            metrics = recall_at_n(
                database_descriptors,
                query_descriptors,
                database_paths,
                query_paths,
                args.positive_dist_threshold,
            )
            results[dataset_name][subset_name] = metrics
            print(f"{dataset_name} / {subset_name}: {metrics}")
    return results

# Compute GSV-XS validation Recall@N on sampled gallery/query pairs.
def validation_recall(model, places, validation_ids, device, args):
    rng = random.Random(args.seed)
    gallery_paths, query_paths = [], []
    gallery_ids = []
    for place_id in validation_ids:
        reference, query = rng.sample(places[place_id], 2)
        gallery_paths.append(reference)
        query_paths.append(query)
        gallery_ids.append(place_id)
    gallery_indices = {place_id: index for index, place_id in enumerate(gallery_ids)}
    gallery = extract_descriptors(
        model, gallery_paths, device, args.eval_batch_size, args.num_workers
    )
    queries = extract_descriptors(
        model, query_paths, device, args.eval_batch_size, args.num_workers
    )
    gallery = torch.from_numpy(gallery).to(device)
    queries = torch.from_numpy(queries).to(device)
    hits = np.zeros(len(RECALL_VALUES), dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(queries), 256):
            rankings = (queries[start : start + 256] @ gallery.T).topk(
                min(max(RECALL_VALUES), len(gallery)), dim=1
            ).indices.cpu().numpy()
            for offset, ranked_indices in enumerate(rankings):
                query_id = gallery_ids[start + offset]
                positive = gallery_indices[query_id]
                for value_index, recall_value in enumerate(RECALL_VALUES):
                    if positive in ranked_indices[:recall_value]:
                        hits[value_index] += 1
    return (hits / len(query_paths) * 100).round(2).tolist()

def validate_frozen(args, device):
    split = json.loads(args.split.read_text())
    validation_ids = split.get("validation_place_ids")
    places = group_gsv_images(args.train_dir, min_images_per_place=2)

    args.seed = split["seed"]
    seed_everything(args.seed)
    model = frozen_baseline(device, args.backbone_cut)
    recalls = validation_recall(model, places, validation_ids, device, args)
    metrics = {f"R@{k}": recall for k, recall in zip(RECALL_VALUES, recalls, strict=True)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "frozen_validation.json"
    write_json(
        result_path,
        {
            "model": "ImageNet ResNet18 + GAP (frozen)",
            "backbone_cut": args.backbone_cut,
            "output_dimensionality": model.output_dim,
            "split": str(args.split),
            "seed": args.seed,
            "validation_places": len(validation_ids),
            "metrics": metrics,
        },
    )
    summary = ", ".join(f"{name}={recall:.2f}%" for name, recall in metrics.items())
    print(f"GSV-XS frozen GAP validation ({args.backbone_cut}, {model.output_dim}-D): {summary}")
    print(f"Saved metrics to {result_path}")