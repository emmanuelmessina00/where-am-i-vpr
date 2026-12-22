import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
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
    write_pca_markdown,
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


def run_pca(argv=None):
    args = parse_args(argv)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preparing dataset
    places = group_gsv_images(args.train_dir, min_images_per_place=2)

    if not places:
        raise FileNotFoundError(f"No places found in {args.train_dir}")
    train_paths, train_place_ids = [], []
    for pid, paths in places.items():
        for p in paths:
            train_paths.append(p)
            train_place_ids.append(pid)
    pos_pairs, neg_pairs = _sample_pairs(train_place_ids, args.pca_num_pairs, seed=args.seed)

    results = {}
    for ckpt in args.checkpoint:
        # From the checkpoint we extract model, descriptors
        name = ckpt.parent.name
        model = load_model_from_checkpoint(ckpt, device)

        X_train = extract_descriptors(
            model, train_paths, device, args.eval_batch_size, args.num_workers
        )
        orig_dim = X_train.shape[1]
        dims = [d for d in args.pca_dims if d < orig_dim] #filtering dimensions grower than model requires

        eval_data = {}
        for dataset_name, db_folder, query_sets in benchmark_sets(args.data_root):
            db_paths = _list_images(db_folder)
            db_desc = extract_descriptors(
                model, db_paths, device, args.eval_batch_size, args.num_workers
            )
            for subset_name, q_folder in query_sets:
                q_paths = _list_images(q_folder)
                q_desc = extract_descriptors(
                    model, q_paths, device, args.eval_batch_size, args.num_workers
                )
                eval_data[(dataset_name, subset_name)] = (db_desc, q_desc, db_paths, q_paths)

        # Fitting of the methods PCA, PCA + Whitening, Learned Whitening
        max_dim = max(dims)
        pcaw = PCAWhitening(max_dim=max_dim, eps=args.pca_eps).fit(X_train)
        lw = LearnedWhitening(max_dim=max_dim, eps=args.pca_eps).fit(X_train, pos_pairs, neg_pairs)
        lw = LearnedWhitening(max_dim=max_dim).fit(X_train, pos_pairs, neg_pairs)

        runs = []
        #evaluation with original methods using recall_at_n
        for (ds, sub), (db_d, q_d, db_p, q_p) in eval_data.items():
            metrics = recall_at_n(db_d, q_d, db_p, q_p, args.positive_dist_threshold)
            runs.append({
                "method": "original", "dim": orig_dim, "dataset": ds, "subset": sub,
                **compute_storage_stats(orig_dim, orig_dim, len(db_d)), **metrics,
            })

        # The same thing but with PCA, PCA + Whitening, Learned Whitening
        for method, tf in [("pca", pca), ("pca_whitening", pcaw), ("learned_whitening", lw)]:
            for d in dims:
                for (ds, sub), (db_d, q_d, db_p, q_p) in eval_data.items():
                    db_proj = tf.transform(db_d, d)
                    q_proj = tf.transform(q_d, d)
                    metrics = recall_at_n(db_proj, q_proj, db_p, q_p, args.positive_dist_threshold)
                    runs.append({
                        "method": method, "dim": d, "dataset": ds, "subset": sub,
                        **compute_storage_stats(orig_dim, d, len(db_d)), **metrics,
                    })

        results[name] = {
            "metadata": {"original_dim": orig_dim, "bytes_per_float": 4},
            "runs": runs,
        }

        #Plots with (dataset, subset)
        for ds, sub in eval_data:
            subset_runs = [r for r in runs if r["dataset"] == ds and r["subset"] == sub]
            plot_recall_curves(
                subset_runs, f"{name} - {ds}/{sub}", output_dir / f"recall_{name}_{ds}_{sub}.png"
            )

    (output_dir / "results_pca.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_pca_markdown(output_dir / "results_pca.md", results)


if __name__ == "__main__":
    run_pca()