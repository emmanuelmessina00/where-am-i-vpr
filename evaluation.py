"""Descriptor extraction and recall evaluation."""
import json
import random

from datasets.test_dataset import benchmark_sets
from datasets.train_dataset import group_gsv_images
from datasets.transforms import IMAGE_SUFFIXES
from utils import extract_descriptors, recall_at_n, RECALL_VALUES, seed_everything, write_json, frozen_baseline


# Evaluate all test benchmarks (SF-XS, Tokyo-XS, SVOX).
def evaluate_benchmarks(model, data_root, device, args):
    results = {}
    for dataset_name, use_haversine, database_folder, query_sets in benchmark_sets(data_root):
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
                use_haversine=use_haversine,
            )
            results[dataset_name][subset_name] = metrics
            print(f"{dataset_name} / {subset_name}: {metrics}")
    return results

# Compute GSV-XS validation Recall@N on sampled gallery/query pairs.
def validation_recall(model, places, validation_ids, device, args):
    rng = random.Random(args.seed)
    gallery_paths, query_paths = [], []
    for place_id in validation_ids:
        reference, query = rng.sample(places[place_id], 2)
        gallery_paths.append(reference)
        query_paths.append(query)
    gallery = extract_descriptors(
        model, gallery_paths, device, args.eval_batch_size, args.num_workers
    )
    queries = extract_descriptors(
        model, query_paths, device, args.eval_batch_size, args.num_workers
    )
    metrics = recall_at_n(
        gallery, queries, gallery_paths, query_paths, args.positive_dist_threshold,
        device=device, use_haversine=True,
    )
    return [metrics[f"R@{value}"] for value in RECALL_VALUES]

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
            "positive_distance_threshold_m": args.positive_dist_threshold,
            "metrics": metrics,
        },
    )
    summary = ", ".join(f"{name}={recall:.2f}%" for name, recall in metrics.items())
    print(f"GSV-XS frozen GAP validation ({args.backbone_cut}, {model.output_dim}-D): {summary}")
    print(f"Saved metrics to {result_path}")