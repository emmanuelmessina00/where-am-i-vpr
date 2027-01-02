import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from matplotlib import pyplot as plt

from evaluation import validation_recall
from extension_pca.run_pca import _load_training_split_paths, _sample_pairs, run_pca
from extension_pca.transforms import _pair_covariance, LearnedWhitening, PCA, PCAWhitening
from datasets.train_dataset import group_gsv_images
from models.resnet import ResNetDescriptor
from utils import (
    RECALL_VALUES,
    compute_storage_stats,
    l2_normalization,
    load_model_from_checkpoint,
)


class ExtensionPCAHelperTests(unittest.TestCase):
    def test_l2_normalization_handles_normal_and_zero_vectors(self):
        x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        normed = l2_normalization(x)
        self.assertEqual(normed.dtype, np.float32)
        self.assertTrue(np.isfinite(normed).all())
        np.testing.assert_allclose(normed[0], np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(normed[1], np.array([0.0, 0.0], dtype=np.float32), atol=1e-6)

    def test_compute_storage_stats_exact_values(self):
        stats = compute_storage_stats(
            original_dim=16384, target_dim=256, num_db_images=1024, bytes_per_float=4
        )
        self.assertEqual(stats["bytes_per_descriptor"], 1024)
        self.assertEqual(stats["db_memory_bytes"], 1024 * 1024)
        self.assertAlmostEqual(stats["db_memory_mb"], 1.0, places=6)
        self.assertAlmostEqual(stats["compression_ratio"], 64.0, places=6)

    def test_sample_pairs_respects_place_ids(self):
        place_ids = ["p0", "p0", "p1", "p1", "p2", "p2", "p2"]
        pos_pairs, neg_pairs = _sample_pairs(place_ids, num_pairs=50, seed=42)
        self.assertEqual(pos_pairs.shape, (50, 2))
        self.assertEqual(neg_pairs.shape, (50, 2))
        for i, j in pos_pairs:
            self.assertNotEqual(i, j)
            self.assertEqual(place_ids[i], place_ids[j])
        for i, j in neg_pairs:
            self.assertNotEqual(place_ids[i], place_ids[j])

    def test_load_training_split_paths_filters_validation_and_caps_by_place(self):
        all_places = {
            "p0": [Path("0@p0@.jpg"), Path("1@p0@.jpg")],
            "p1": [Path("0@p1@.jpg"), Path("1@p1@.jpg")],
            "p2": [Path("0@p2@.jpg"), Path("1@p2@.jpg")],
            "val0": [Path("0@val0@.jpg"), Path("1@val0@.jpg")],
        }
        with tempfile.TemporaryDirectory() as directory:
            split_path = Path(directory) / "split.json"
            with self.assertRaises(FileNotFoundError):
                _load_training_split_paths(all_places, split_path)

            split_path.write_text(
                json.dumps({"training_place_ids": ["p0", "p1", "p2"]}),
                encoding="utf-8",
            )
            paths, pids, used = _load_training_split_paths(
                all_places, split_path, max_train_images=None, seed=42
            )
            self.assertEqual(used, 3)
            self.assertEqual(len(paths), 6)
            self.assertNotIn("val0", pids)

            capped_paths, capped_pids, capped_used = _load_training_split_paths(
                all_places, split_path, max_train_images=3, seed=42
            )
            self.assertEqual(capped_used, 2)
            self.assertEqual(len(capped_paths), 4)
            self.assertNotIn("val0", capped_pids)


class ExtensionPCATransformTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        centers = rng.normal(0.0, 2.0, size=(12, 8))
        samples, place_ids = [], []
        for idx, center in enumerate(centers):
            for _ in range(15):
                samples.append(center + rng.normal(0.0, 0.1, size=8))
                place_ids.append(f"p{idx}")
        self.X = np.asarray(samples, dtype=np.float32)
        self.pos_pairs, self.neg_pairs = _sample_pairs(place_ids, num_pairs=400, seed=0)

    def test_transform_before_fit_and_invalid_dims_raise(self):
        for tf in (PCA(max_dim=4), PCAWhitening(max_dim=4), LearnedWhitening(max_dim=4)):
            with self.assertRaises(RuntimeError):
                tf.transform(self.X, 4)
        pca = PCA(max_dim=4).fit(self.X)
        with self.assertRaises(ValueError):
            pca.transform(self.X, 0)
        with self.assertRaises(ValueError):
            pca.transform(self.X, 5)

    def test_pca_and_pca_whitening_shapes_norms_and_variance(self):
        pca = PCA(max_dim=6)
        self.assertIs(pca.fit(self.X), pca)
        proj = pca.transform(self.X, 4)
        self.assertEqual(proj.shape, (len(self.X), 4))
        self.assertEqual(proj.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(proj, axis=1), 1.0, atol=1e-5)

        pcaw = PCAWhitening(max_dim=6, eps=1e-6)
        self.assertIs(pcaw.fit(self.X), pcaw)
        raw_whitened = (self.X - pcaw.mean) @ pcaw.projection
        variances = np.var(raw_whitened, axis=0, ddof=1)
        np.testing.assert_allclose(variances, np.ones(6), atol=1e-2)

        proj_w = pcaw.transform(self.X, 4)
        self.assertEqual(proj_w.shape, (len(self.X), 4))
        self.assertEqual(proj_w.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(proj_w, axis=1), 1.0, atol=1e-5)

    def test_learned_whitening_whitens_positives_and_separates_negatives(self):
        lw = LearnedWhitening(max_dim=6, eps=1e-6)
        self.assertIs(lw.fit(self.X, self.pos_pairs, self.neg_pairs), lw)

        pos_diffs = (self.X[self.pos_pairs[:, 0]] - self.X[self.pos_pairs[:, 1]]) @ lw.projection
        neg_diffs = (self.X[self.neg_pairs[:, 0]] - self.X[self.neg_pairs[:, 1]]) @ lw.projection
        cov_pos = (pos_diffs.T @ pos_diffs) / len(pos_diffs)
        np.testing.assert_allclose(cov_pos, np.eye(6), atol=1e-2)

        neg_vars = np.mean(neg_diffs ** 2, axis=0)
        self.assertTrue(np.all(neg_vars > 1.0))
        self.assertTrue(np.all(neg_vars[:-1] >= neg_vars[1:] - 1e-1))

        proj = lw.transform(self.X, 4)
        self.assertEqual(proj.shape, (len(self.X), 4))
        self.assertEqual(proj.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(proj, axis=1), 1.0, atol=1e-5)

    def test_pair_covariance_matches_unchunked_result(self):
        for pairs in (self.pos_pairs, self.neg_pairs):
            diffs = self.X[pairs[:, 0]] - self.X[pairs[:, 1]]
            expected = (1 / len(pairs)) * (diffs.T @ diffs)
            for chunk_size in (1, 64, 400, 4096):
                cov = _pair_covariance(self.X, pairs, chunk_size)
                self.assertEqual(cov.dtype, expected.dtype)
                np.testing.assert_allclose(cov, expected, rtol=1e-4, atol=1e-5)


class ExtensionPCARunnerTests(unittest.TestCase):
    def test_validation_eval_matches_validation_recall_and_never_loads_test_sets(self):
        plt.switch_backend("Agg")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_dir, out_dir = root / "train", root / "out"
            train_dir.mkdir()
            pids = [f"p{n:02d}" for n in range(40)]
            for n, pid in enumerate(pids):
                for i in range(4):
                    (train_dir / f"{i}@0@0@0@0@{45 + n * 0.001:.5f}@7.00000@{pid}@.jpg").touch()
            split_path = root / "split.json"
            split_path.write_text(json.dumps({
                "seed": 7, "training_place_ids": pids[:10], "validation_place_ids": pids[10:],
            }))

            calls = []

            def fake_extract(model, paths, device, batch_size, num_workers):
                calls.append(list(paths))
                feats = []
                for path in paths:
                    fields = path.name.split("@")
                    place = np.random.default_rng(int(fields[-2][1:])).normal(size=16)
                    noise = np.random.default_rng([int(fields[-2][1:]), int(fields[0])]).normal(size=16)
                    feats.append(place + noise)
                return l2_normalization(np.asarray(feats))

            with (
                patch("extension_pca.run_pca.load_model_from_checkpoint", return_value=object()),
                patch("extension_pca.run_pca.extract_descriptors", side_effect=fake_extract),
                patch("evaluation.extract_descriptors", side_effect=fake_extract),
                patch("extension_pca.run_pca.benchmark_sets") as benchmarks,
            ):
                run_pca([
                    "--mode", "pca",
                    "--pca-eval", "validation",
                    "--train-dir", str(train_dir),
                    "--data-root", str(root / "missing"),
                    "--checkpoint", str(root / "model_run" / "best.pt"),
                    "--split", str(split_path),
                    "--output-dir", str(out_dir),
                    "--pca-dims", "8",
                    "--pca-num-pairs", "200",
                ])
                benchmarks.assert_not_called()
                _, gallery, queries = calls
                expected = validation_recall(
                    object(), group_gsv_images(train_dir, 2), pids[10:], torch.device("cpu"),
                    Namespace(seed=7, eval_batch_size=1, num_workers=0, positive_dist_threshold=25.0),
                )

            self.assertEqual(calls[3:], [gallery, queries])
            runs = json.loads((out_dir / "results_pca.json").read_text())["model_run"]["runs"]
            self.assertEqual({(r["dataset"], r["subset"]) for r in runs}, {("GSV-XS", "validation")})
            self.assertEqual(len(runs), 4)
            self.assertEqual([runs[0][f"R@{k}"] for k in RECALL_VALUES], expected)
            self.assertTrue(0 < expected[0] < 100)

    def test_run_pca_uses_training_split_only_and_writes_artifacts(self):
        plt.switch_backend("Agg")
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_dir = root / "gsv_xs_train"
            db_dir = root / "db"
            q_dir = root / "q"
            ckpt_dir = root / "model_run"
            out_dir = root / "pca_out"
            for folder in (train_dir, db_dir, q_dir, ckpt_dir):
                folder.mkdir(parents=True)

            # 4 place di training + 1 di validation (3 immagini ciascuno -> 12 train >= max_dim=8)
            for pid in ("p0", "p1", "p2", "p3", "val0"):
                for i in range(3):
                    (train_dir / f"{i}@{pid}@.jpg").touch()
            for i in range(4):
                (db_dir / f"{i}@db@.jpg").touch()
            for i in range(2):
                (q_dir / f"{i}@q@.jpg").touch()

            ckpt_path = ckpt_dir / "best.pt"
            ckpt_path.write_bytes(b"fake")
            (ckpt_dir / "split.json").write_text(
                json.dumps({"training_place_ids": ["p0", "p1", "p2", "p3"]}),
                encoding="utf-8",
            )

            seen_train_paths = []

            def fake_extract(model, paths, device, batch_size, num_workers):
                if not seen_train_paths:
                    seen_train_paths.extend(Path(p).name for p in paths)
                feats = rng.normal(size=(len(paths), 16)).astype(np.float32)
                return l2_normalization(feats)

            def fake_recall(db_d, q_d, db_p, q_p, threshold, *, use_haversine, device=None):
                self.assertTrue(use_haversine)
                return {
                    "R@1": 50.0,
                    "R@5": 75.0,
                    "R@10": 80.0,
                    "R@20": 90.0,
                    "queries": len(q_p),
                    "queries_without_positives": 0,
                    "positive_distance_threshold_m": threshold,
                }

            with (
                patch("extension_pca.run_pca.load_model_from_checkpoint", return_value=object()),
                patch("extension_pca.run_pca.extract_descriptors", side_effect=fake_extract),
                patch(
                    "extension_pca.run_pca.benchmark_sets",
                    return_value=[("FakeDS", True, db_dir, [("test", q_dir)])],
                ),
                patch("extension_pca.run_pca.recall_at_n", side_effect=fake_recall),
            ):
                run_pca([
                    "--mode", "pca",
                    "--train-dir", str(train_dir),
                    "--data-root", str(root),
                    "--checkpoint", str(ckpt_path),
                    "--output-dir", str(out_dir),
                    "--pca-dims", "32", "8", "4",
                    "--pca-num-pairs", "200",
                    "--num-workers", "0",
                ])

            # Il place di validation non deve mai entrare nel fit di PCA/whitening
            expected_train_names = sorted(f"{i}@{pid}@.jpg" for pid in ("p0", "p1", "p2", "p3") for i in range(3))
            self.assertEqual(sorted(seen_train_paths), expected_train_names)

            json_path = out_dir / "results_pca.json"
            md_path = out_dir / "results_pca.md"
            plot_path = out_dir / "recall_model_run_FakeDS_test.png"
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())
            self.assertTrue(plot_path.is_file() and plot_path.stat().st_size > 0)

            data = json.loads(json_path.read_text(encoding="utf-8"))
            entry = data["model_run"]
            self.assertEqual(entry["metadata"]["original_dim"], 16)
            self.assertEqual(entry["metadata"]["train_places"], 4)
            self.assertEqual(entry["metadata"]["train_images"], 12)
            # 1 original + 3 metodi * 2 dimensioni valide (8 e 4; 32 viene filtrata)
            self.assertEqual(len(entry["runs"]), 7)
            self.assertEqual(
                {r["method"] for r in entry["runs"]},
                {"original", "pca", "pca_whitening", "learned_whitening"},
            )
            self.assertEqual(
                {r["dim"] for r in entry["runs"] if r["method"] != "original"},
                {4, 8},
            )
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("| Model | Method | Dim (d) |", md_text)
            self.assertIn("learned_whitening", md_text)

    def test_load_model_from_checkpoint_legacy_avg(self):
        try:
            model = ResNetDescriptor("avg", backbone_training="frozen")
        except ValueError:
            model = ResNetDescriptor("gap", backbone_training="frozen")
        with tempfile.TemporaryDirectory() as directory:
            ckpt_path = Path(directory) / "best.pt"
            torch.save(
                {
                    "backbone": "resnet18",
                    "backbone_training": "frozen",
                    "aggregation": "avg",
                    "aggregation_config": {},
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            loaded = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
            self.assertFalse(loaded.training)
            self.assertEqual(loaded.output_dim, 256)


if __name__ == "__main__":
    unittest.main()