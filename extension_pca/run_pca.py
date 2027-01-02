import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import random
import numpy as np
import torch

from datasets.test_dataset import benchmark_sets
from datasets.train_dataset import group_gsv_images
from datasets.transforms import IMAGE_SUFFIXES
from parser import parse_args
from extension_pca.transforms import PCA, PCAWhitening, LearnedWhitening
from utils import (
    compute_storage_stats,
    extract_descriptors,
    load_model_from_checkpoint,
    plot_recall_curves,
    recall_at_n,
    write_pca_markdown, seed_everything,
)

def _list_images(folder):
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )

#Prepare the pairs required by LearnedWhitening : neg_pairs and pos_pairs
def _sample_pairs(place_ids, num_pairs, seed=42):
    rng = np.random.default_rng(seed)
    by_place = {}
    for idx, pid in enumerate(place_ids):
        by_place.setdefault(pid, []).append(idx)

    valid_places = [pid for pid, idxs in by_place.items() if len(idxs) >= 2]
    all_places = list(by_place.keys())

    pos_pairs = [
        tuple(rng.choice(by_place[rng.choice(valid_places)], size=2, replace=False))
        for _ in range(num_pairs)
    ]
    neg_pairs = [
        (rng.choice(by_place[p1]), rng.choice(by_place[p2]))
        for p1, p2 in (rng.choice(all_places, size=2, replace=False) for _ in range(num_pairs))
    ]
    return np.asarray(pos_pairs, dtype=np.int64), np.asarray(neg_pairs, dtype=np.int64)

def _load_training_split_paths(all_places, split_path, max_train_images=None, seed=42):
    if not split_path.is_file():
        raise FileNotFoundError(
            f"split.json not found at {split_path}. Pass --split explicitly."
        )
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    training_ids = set(split_data["training_place_ids"])

    train_places = {
        pid: paths for pid, paths in all_places.items() if pid in training_ids
    }
    if not train_places:
        raise ValueError(f"No training places from {split_path} found in training dir.")

    selected_pids = sorted(train_places)
    if max_train_images is not None:
        rng = np.random.default_rng(seed)
        rng.shuffle(selected_pids)

    train_paths, train_place_ids = [], []
    used_places = 0
    for pid in selected_pids:
        for p in train_places[pid]:
            train_paths.append(p)
            train_place_ids.append(pid)
        used_places += 1
        if max_train_images is not None and len(train_paths) >= max_train_images:
            break

    return train_paths, train_place_ids, used_places

def _load_validation_pairs(all_places, split_path):
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    rng = random.Random(split_data["seed"])
    gallery_paths, query_paths = [], []
    for place_id in split_data["validation_place_ids"]:
        reference, query = rng.sample(all_places[place_id], 2)
        gallery_paths.append(reference)
        query_paths.append(query)
    return gallery_paths, query_paths

def run_pca(argv=None):
    args = parse_args(argv)
    if not args.checkpoint:
        raise ValueError("Provide at least one --checkpoint.")

    seed_everything(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Index GSV-XS places once; each checkpoint filters to its own split.json training_place_ids
    all_places = group_gsv_images(args.train_dir, min_images_per_place=2)
    if not all_places:
        raise FileNotFoundError(f"No places found in {args.train_dir}")

    results = {}
    for ckpt in args.checkpoint:
        name = ckpt.parent.name
        split_path = args.split or (ckpt.parent / "split.json")
        train_paths, train_place_ids, num_train_places = _load_training_split_paths(
            all_places,
            split_path,
            max_train_images=args.pca_max_train_images,
            seed=args.seed,
        )
        pos_pairs, neg_pairs = _sample_pairs(
            train_place_ids, args.pca_num_pairs, seed=args.seed
        )

        print(
            f"[{name}] Loading checkpoint and extracting {len(train_paths)} train descriptors "
            f"from {num_train_places} training places ({split_path})...",
            flush=True,
        )
        model = load_model_from_checkpoint(ckpt, device)

        X_train = extract_descriptors(
            model, train_paths, device, args.eval_batch_size, args.num_workers
        )
        orig_dim = X_train.shape[1]
        dims = [d for d in args.pca_dims if d < orig_dim]

        print(f"[{name}] Extracting {args.pca_eval} descriptors (orig_dim={orig_dim})...", flush=True)
        if args.pca_eval == "validation":
            gallery_paths, query_paths = _load_validation_pairs(all_places, split_path)
            eval_sets = [("GSV-XS", True, gallery_paths, [("validation", query_paths)])]
        else:
            eval_sets = [
                (ds, use_haversine, _list_images(db_folder),
                 [(sub, _list_images(q_folder)) for sub, q_folder in query_sets])
                for ds, use_haversine, db_folder, query_sets in benchmark_sets(args.data_root)
            ]
        eval_data = {}
        for dataset_name, use_haversine, db_paths, query_sets in eval_sets:
            db_desc = extract_descriptors(
                model, db_paths, device, args.eval_batch_size, args.num_workers
            )
            for subset_name, q_paths in query_sets:
                q_desc = extract_descriptors(
                    model, q_paths, device, args.eval_batch_size, args.num_workers
                )
                eval_data[(dataset_name, subset_name)] = (
                    db_desc, q_desc, db_paths, q_paths, use_haversine
                )

        # Fit PCA, PCA + Whitening, and Learned Whitening strictly on the training split
        print(f"[{name}] Fitting PCA / PCAWhitening / LearnedWhitening (max_dim={max(dims)})...", flush=True)
        max_dim = max(dims)
        pca = PCA(max_dim=max_dim).fit(X_train)
        pcaw = PCAWhitening(max_dim=max_dim, eps=args.pca_eps).fit(X_train)
        lw = LearnedWhitening(max_dim=max_dim, eps=args.pca_eps).fit(X_train, pos_pairs, neg_pairs)

        runs = []
        for (ds, sub), (db_d, q_d, db_p, q_p, use_haversine) in eval_data.items():
            metrics = recall_at_n(
                db_d, q_d, db_p, q_p, args.positive_dist_threshold,
                use_haversine=use_haversine, device=device,
            )
            runs.append({
                "method": "original", "dim": orig_dim, "dataset": ds, "subset": sub,
                **compute_storage_stats(orig_dim, orig_dim, len(db_d)), **metrics,
            })

        for method, tf in [("pca", pca), ("pca_whitening", pcaw), ("learned_whitening", lw)]:
            for d in dims:
                for (ds, sub), (db_d, q_d, db_p, q_p, use_haversine) in eval_data.items():
                    db_proj = tf.transform(db_d, d)
                    q_proj = tf.transform(q_d, d)
                    metrics = recall_at_n(
                        db_proj, q_proj, db_p, q_p, args.positive_dist_threshold,
                        use_haversine=use_haversine, device=device,
                    )
                    runs.append({
                        "method": method, "dim": d, "dataset": ds, "subset": sub,
                        **compute_storage_stats(orig_dim, d, len(db_d)), **metrics,
                    })

        results[name] = {
            "metadata": {
                "original_dim": orig_dim,
                "bytes_per_float": 4,
                "split": str(split_path),
                "train_places": num_train_places,
                "train_images": len(train_paths),
            },
            "runs": runs,
        }

        for ds, sub in eval_data:
            subset_runs = [r for r in runs if r["dataset"] == ds and r["subset"] == sub]
            plot_recall_curves(
                subset_runs, f"{name} - {ds}/{sub}", output_dir / f"recall_{name}_{ds}_{sub}.png"
            )
        print(f"[{name}] Done.", flush=True)

    (output_dir / "results_pca.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_pca_markdown(output_dir / "results_pca.md", results)
    print(f"Saved PCA results to {output_dir}", flush=True)


if __name__ == "__main__":
    run_pca()