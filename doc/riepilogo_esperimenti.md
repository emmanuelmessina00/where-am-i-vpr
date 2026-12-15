# VPR project: summary of local experiments (AML track 4)

Generated from `training_history.json` files. All numbers are **validation** Recall@N (%) on the held-out GSV-XS places (6251 places, one query + one gallery image each), single seed (42), same split for every run. Backbone ResNet18 cut at conv4, GAP aggregation (256-D), SGD momentum 0.9, batch 32 places x 4 images, 1000 steps per epoch, weight decay 1e-4. Differences below roughly 0.6-1 point of R@1 should be considered noise (single seed).

**Frozen ImageNet GAP baseline (validation):** R@1/5/10/20 = 29.95 / 43.58 / 49.78 / 55.56


## 1. No mining (all pairs), lr 1e-4, 6 epochs

Every fine-tuned run gets worse than the frozen baseline from epoch 1 and keeps degrading (compare best epoch vs last epoch).

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| conv4 + euclid | conv4 | euclid (m=1) | none | on | 0.0001 | 6/6 | 1 | **27.82** | 39.83 / 45.75 / 51.38 | 21.84 |  |
| conv4 + cosine | conv4 | cosine (m=0.5) | none | on | 0.0001 | 6/6 | 1 | **26.00** | 37.74 / 42.99 / 48.44 | 16.17 |  |
| full + euclid | full | euclid (m=1) | none | on | 0.0001 | 6/6 | 1 | **25.56** | 37.34 / 42.22 / 47.27 | 15.90 |  |
| full + cosine | full | cosine (m=0.5) | none | on | 0.0001 | 6/6 | 1 | **21.44** | 30.94 / 35.45 / 40.33 | 10.22 |  |
| conv4 + euclid, lr 1e-5, 3 ep | conv4 | euclid (m=1) | none | on | 1e-05 | 3/3 | 1 | **29.79** | 43.64 / 49.74 / 55.64 | 29.66 | lower lr only slows the drift |


## 2. Top-k mining (k=5, 25 m exclusion), lr 1e-4, augmentation on

Mining makes fine-tuning beat the baseline and the curve rises every epoch.

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| conv4 + euclid (8 ep) | conv4 | euclid (m=1) | top-5 | on | 0.0001 | 8/8 | 8 | **34.65** | 49.91 / 55.74 / 61.64 | 34.65 | resumed 6 -> 8 epochs |
| conv4 + cosine | conv4 | cosine (m=0.5) | top-5 | on | 0.0001 | 6/6 | 6 | **31.93** | 46.79 / 52.71 / 58.79 | 31.93 |  |
| full + euclid | full | euclid (m=1) | top-5 | on | 0.0001 | 6/6 | 6 | **34.57** | 49.38 / 55.16 / 61.46 | 34.57 |  |
| full + cosine | full | cosine (m=0.5) | top-5 | on | 0.0001 | 6/6 | 6 | **32.86** | 47.27 / 53.69 / 59.77 | 32.86 |  |


## 3. Coordinate search, step 1: learning rate (full, euclid m=1.0, top-5, aug on, 3 epochs)

Start of the one-at-a-time search. lr 1e-4 was far too low for SGD.

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| lr 3e-5 | full | euclid (m=1) | top-5 | on | 3e-05 | 3/3 | 3 | **31.35** | 44.60 / 50.63 / 56.63 | 31.35 |  |
| lr 1e-4 (epoch-3 snapshot of the 6-ep run) | full | euclid (m=1) | top-5 | on | 0.0001 | 3/3 | 3 | **32.55** | 46.63 / 52.30 / 58.44 | 32.55 | no schedule: epoch 3 of a 6-ep run = a 3-ep run |
| lr 3e-4 | full | euclid (m=1) | top-5 | on | 0.0003 | 3/3 | 3 | **36.59** | 51.42 / 57.48 / 63.54 | 36.59 |  |
| lr 1e-3 | full | euclid (m=1) | top-5 | on | 0.001 | 3/3 | 3 | **45.22** | 60.79 / 66.84 / 72.52 | 45.22 |  |
| lr 3e-3 | full | euclid (m=1) | top-5 | on | 0.003 | 3/3 | 3 | **49.30** | 65.30 / 71.78 / 77.06 | 49.30 |  |
| lr 1e-2 | full | euclid (m=1) | top-5 | on | 0.01 | 3/3 | 3 | **51.08** | 68.50 / 74.60 / 80.40 | 51.08 |  |
| lr 3e-2 | full | euclid (m=1) | top-5 | on | 0.03 | 3/3 | 3 | **53.67** | 70.84 / 77.27 / 82.67 | 53.67 |  |
| lr 1e-1 | full | euclid (m=1) | top-5 | on | 0.1 | 3/3 | 2 | **54.98** | 70.82 / 77.08 / 82.85 | 54.52 |  |


## 4. Step 2: data augmentation (full, euclid m=1.0, top-5, lr 3e-2, 3 epochs)

RandAugment(num_ops=3) off vs on. Validation is clean images from the training domain, which is where augmentation is least useful; see section 9.

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| aug on | full | euclid (m=1) | top-5 | on | 0.03 | 3/3 | 3 | **53.67** | 70.84 / 77.27 / 82.67 | 53.67 |  |
| aug off | full | euclid (m=1) | top-5 | off | 0.03 | 3/3 | 3 | **57.94** | 74.21 / 80.24 / 85.17 | 57.94 |  |


## 5. Step 3: hard negatives k (full, euclid m=1.0, lr 3e-2, aug off, 3 epochs)

Fewer and harder negatives work better; k=1 is the lowest possible value.

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| k=1 | full | euclid (m=1) | top-1 | off | 0.03 | 3/3 | 3 | **63.86** | 78.93 / 83.46 / 87.52 | 63.86 |  |
| k=3 | full | euclid (m=1) | top-3 | off | 0.03 | 3/3 | 3 | **60.97** | 76.82 / 81.67 / 86.32 | 60.97 |  |
| k=5 | full | euclid (m=1) | top-5 | off | 0.03 | 3/3 | 3 | **57.94** | 74.21 / 80.24 / 85.17 | 57.94 |  |
| k=10 | full | euclid (m=1) | top-10 | off | 0.03 | 3/3 | 3 | **51.18** | 69.36 / 75.54 / 82.19 | 51.18 |  |


## 6. Step 4: Euclidean margin (full, lr 3e-2, aug off, k=1, 3 epochs)

Bell-shaped. Descriptors come from ReLU + GAP, so cosine >= 0 and the maximum distance is about 1.41: a margin above that never switches off.

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| m=0.5 | full | euclid (m=0.5) | top-1 | off | 0.03 | 3/3 | 3 | **60.60** | 75.64 / 80.60 / 85.28 | 60.60 |  |
| m=0.75 | full | euclid (m=0.75) | top-1 | off | 0.03 | 3/3 | 3 | **62.50** | 77.36 / 82.42 / 86.85 | 62.50 |  |
| m=1.0 | full | euclid (m=1) | top-1 | off | 0.03 | 3/3 | 3 | **63.86** | 78.93 / 83.46 / 87.52 | 63.86 |  |
| m=1.25 | full | euclid (m=1.25) | top-1 | off | 0.03 | 3/3 | 3 | **65.17** | 79.00 / 83.70 / 87.67 | 65.17 |  |
| m=1.5 | full | euclid (m=1.5) | top-1 | off | 0.03 | 3/3 | 3 | **63.69** | 77.91 / 82.32 / 86.51 | 63.69 |  |
| m=2.0 | full | euclid (m=2) | top-1 | off | 0.03 | 3/3 | 3 | **50.70** | 67.17 / 72.98 / 78.10 | 50.70 |  |


## 7. Second lr pass and conv4 vs full at the tuned config (euclid m=1.25, k=1, aug off, 3 epochs)

lr 3e-2 is an interior optimum (both neighbours are worse). conv4 uses the lr tuned for full, so it is not separately optimized.

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| full, lr 1e-2 | full | euclid (m=1.25) | top-1 | off | 0.01 | 3/3 | 3 | **62.85** | 77.41 / 82.15 / 86.61 | 62.85 |  |
| full, lr 3e-2 | full | euclid (m=1.25) | top-1 | off | 0.03 | 3/3 | 3 | **65.17** | 79.00 / 83.70 / 87.67 | 65.17 |  |
| full, lr 1e-1 | full | euclid (m=1.25) | top-1 | off | 0.1 | 3/3 | 3 | **60.98** | 76.23 / 80.90 / 85.63 | 60.98 |  |
| conv4, lr 3e-2 | conv4 | euclid (m=1.25) | top-1 | off | 0.03 | 3/3 | 3 | **63.21** | 77.41 / 82.21 / 86.88 | 63.21 |  |


## 8. Final configs, 6 epochs (euclid m=1.25, top-1, lr 3e-2, aug off)

Numbers to report. Runs marked (running) are still training when this file was generated.

| Run | Backbone | Loss | Mining | Aug | lr | Epochs | Best ep. | Best val R@1 | R@5 / R@10 / R@20 (best ep.) | Last-ep. R@1 | Note |
|---|---|---|---|---|---|---|---:|---:|---|---:|---|
| full | full | euclid (m=1.25) | top-1 | off | 0.03 | 6/6 | 5 | **67.17** | 80.61 / 85.36 / 88.91 | 66.21 |  |
| conv4 | conv4 | euclid (m=1.25) | top-1 | off | 0.03 | 6/6 | 6 | **65.25** | 79.70 / 84.34 / 88.19 | 65.25 |  |


## 9. Test results (intermediate check, NOT used for any selection)

Two intermediate checkpoints (full, euclid m=1.0, top-5, lr 3e-2, 3 epochs; with and without augmentation) were evaluated on the test sets
during development as a sanity check on cross-domain generalization. They were not used to choose hyperparameters, and no other model has been evaluated on the test.
The official test evaluation should be done once, on the configurations chosen by validation. This should be mentioned in the report.

Test Recall (%), R@1 / R@5 / R@10 / R@20, with the ImageNet GAP baseline for reference:

| Test set | ImageNet GAP (frozen) | lr 3e-2, aug on | lr 3e-2, aug off |
|---|---|---|---|
| SF-XS | 9.90 / 20.40 / 24.90 / 30.80 | 15.00 / 28.00 / 35.10 / 41.90 | 13.90 / 26.70 / 31.80 / 39.00 |
| Tokyo-XS | 25.71 / 43.17 / 54.60 / 63.81 | 25.40 / 47.30 / 58.41 / 68.89 | 24.13 / 41.90 / 52.38 / 65.71 |
| SVOX snow | 2.87 / 6.67 / 11.38 / 16.55 | 34.02 / 54.83 / 62.64 / 71.38 | 31.26 / 51.72 / 61.15 / 71.38 |
| SVOX rain | 1.92 / 7.15 / 13.98 / 20.70 | 38.53 / 57.74 / 64.57 / 71.29 | 37.78 / 55.92 / 63.71 / 72.79 |
| SVOX sun | 1.41 / 4.92 / 8.43 / 13.11 | 24.47 / 42.62 / 50.35 / 59.60 | 22.60 / 42.51 / 50.70 / 60.07 |
| SVOX night | 0.12 / 0.12 / 0.97 / 3.52 | 1.70 / 8.02 / 12.64 / 17.86 | 0.00 / 0.12 / 0.24 / 0.85 |
| SVOX overcast | 4.36 / 9.29 / 14.56 / 22.94 | 45.53 / 66.17 / 72.36 / 80.05 | 46.22 / 68.46 / 77.06 / 83.37 |

About 800-1000 queries per set: +-1.5 points of R@1 is noise (+-2.5 on Tokyo-XS, 315 queries). SF-XS has 34 of 1000 queries without any positive within 25 m, so R@N is capped at 96.6.
Note the large SVOX night R@20 difference (aug on 17.86 vs aug off 0.85), which validation cannot show.



## 10. Training time (6 epochs, Diana's PC, RTX 5060 Ti, includes per-epoch validation, from file timestamps)

| Run | No mining | With mining |
|---|---:|---:|
| conv4 + euclid | 12 min 41 s | - |
| conv4 + cosine | 12 min 24 s | 13 min 32 s |
| full + euclid | 15 min 50 s | 14 min 09 s (4 workers) |
| full + cosine | 16 min 15 s | 16 min 07 s |

full costs about 20-30% more time than conv4. Not a clean benchmark (other applications open, different worker counts).

## 11. Open points for the group

- Validation is in-domain (held-out GSV places). The augmentation and large-lr decisions would be better supported by a cross-domain validation: `data/sf_xs/val` (16k images, another city) exists but `--mode evaluate` cannot use it yet. Ask Davide whether it can be used for selection.
- Single seed: confirm the top configurations with more than one seed if time allows.
- Learning rate with SGD + momentum 0.9: values 1e-2 to 1e-1 are normal for SGD (ResNet on ImageNet starts at 0.1); the default 1e-4 was the unusual one. To be confirmed with Davide.
- Baseline row with all conv layers (512-D, frozen) and aggregators (GeM, NetVLAD, SALAD) still to do. Hyperparameters for them (GeM p, clusters) not yet searched.
