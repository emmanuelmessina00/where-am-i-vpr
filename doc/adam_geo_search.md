# GAP search with Adam on the geographic split: `full` vs `conv4`

Strategy selection on ResNet18 + GAP, as the spec asks: tune the GAP baseline for each fine-tuning strategy,
keep the strategy with the best validation R@1, then fix it for GeM, NetVLAD and SALAD.

All runs, logs and checkpoints are in the team's shared Google Drive folder `where-am-i-vpr/artifacts/`:
`tuning_avg_adam_geo_full` and `tuning_avg_adam_geo_conv4` for the searches, and
`tuning_avg_adam_geo_full_extra` and `tuning_avg_adam_geo_conv4_extra` for the extra checks in section 5.

**Fixed for every trial:** ResNet18 cut at conv4, GAP (256-D), Adam, weight decay 1e-4,
Euclidean contrastive loss, top-k mining with 25 m exclusion, 6 epochs × 1000 steps, 32 places × 4 images,
seed 42, geographic split (56,755 train / 5,759 validation places; 492 validation places within 25 m of a
training place moved to training). `full` trains all layers; `conv4` trains only conv4 (layer3).
Selection metric: best validation R@1 over the 6 epochs. Test sets not used.

**Search order (`tune.py`):** one setting at a time, starting from lr 1e-4, K=5, margin 1.0, augmentation on each stage keeps the best value found so far.

Reference: frozen ImageNet GAP on the same split, val R@1 **30.23**.

## 1. Learning rate (K=5, margin 1.0, aug on)

| lr | 1e-5 | 3e-5 | **1e-4** | 3e-4 | 1e-3 |
|---|---:|---:|---:|---:|---:|
| full | 54.73 | 58.48 | **59.28** | 56.03 | 47.66 |
| conv4 | 53.05 | 56.33 | **58.24** | 56.66 | 51.31 |

Both: interior optimum at 1e-4. conv4 is less sensitive to a large lr (1e-3: 51.31 vs 47.66), since fewer layers change.

## 2. Hard negatives K (lr 1e-4, margin 1.0, aug on)

| K | **1** | 3 | 5 | 10 |
|---|---:|---:|---:|---:|
| full | **66.82** | 62.70 | 59.28 | 52.44 |
| conv4 | **65.45** | 61.36 | 58.24 | 51.22 |

Both: the largest gain of the search (+7.5 / +7.2). Fewer, harder negatives are clearly better (same trend as the SGD search).

## 3. Euclidean margin (lr 1e-4, K=1, aug on)

| margin | 0.5 | 0.75 | 1.0 | **1.25** |
|---|---:|---:|---:|---:|
| full | 61.75 | 65.38 | 66.82 | **67.22** |
| conv4 | 62.27 | 64.20 | 65.45 | **66.42** |

## 4. Data augmentation (lr 1e-4, K=1, margin 1.25)

| augmentation | on | **off** |
|---|---:|---:|
| full | 67.22 | **69.14** |
| conv4 | 66.42 | **67.25** |

## 5. Extra checks around the winner

The sequential search chose lr at the starting config, and margin 1.25 was the top of its grid.
To check both, three plain `main.py` runs per strategy at the winning config (K=1, aug off, 6 epochs, same fixed options),
changing one value each. Folders: `tuning_avg_adam_geo_full_extra/`, `tuning_avg_adam_geo_conv4_extra/`. Each of them can be found from the common Drive folder inside the artifacts folder.

| change | full | conv4 |
|---|---:|---:|
| **winner (lr 1e-4, margin 1.25)** | **69.14** | **67.25** |
| lr 3e-5 | 66.75 | 64.16 |
| lr 3e-4 | 64.86 | 65.97 |
| margin 1.5 | 66.56 | 66.52 |

No change beats the winner for either strategy: lr 1e-4 and margin 1.25 are interior optima at the final config.

## 6. Winners: per-epoch validation

Both winners use lr 1e-4, K=1, margin 1.25, augmentation off.

**full** (`12-full-data-augmentation`)

| epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| train loss | 0.310 | 0.280 | 0.269 | 0.262 | 0.257 | 0.254 |
| val R@1 | 61.87 | 63.87 | 66.71 | 66.99 | 68.47 | **69.14** |
| val R@5 | 75.88 | 77.90 | 80.03 | 80.47 | 81.72 | 82.39 |
| val R@10 | 80.48 | 83.05 | 84.41 | 84.88 | 85.78 | 86.46 |
| val R@20 | 85.17 | 87.15 | 88.35 | 88.59 | 89.48 | 90.22 |

**conv4** (`12-conv4-data-augmentation`)

| epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| train loss | 0.314 | 0.284 | 0.274 | 0.267 | 0.262 | 0.259 |
| val R@1 | 60.05 | 62.74 | 64.87 | 65.34 | 66.78 | **67.25** |
| val R@5 | 74.42 | 76.84 | 79.11 | 79.70 | 80.80 | 80.99 |
| val R@10 | 79.51 | 81.77 | 83.75 | 84.42 | 85.45 | 85.61 |
| val R@20 | 84.09 | 86.58 | 87.88 | 88.44 | 89.13 | 89.77 |

Both were still improving at epoch 6 (best epoch = last epoch), so 6-epoch numbers are for comparing configs, not a ceiling.

## 7. Strategy decision

| strategy | best config | best val R@1 | R@5 | R@10 | R@20 |
|---|---|---:|---:|---:|---:|
| **full** | lr 1e-4, K=1, m 1.25, aug off | **69.14** | 82.39 | 86.46 | 90.22 |
| conv4 | lr 1e-4, K=1, m 1.25, aug off | 67.25 | 80.99 | 85.61 | 89.77 |

Both searches chose the same value on every axis, and `full` is ahead at each stage's chosen value and on every recall of the winner
(R@1 +1.89, about 109 of 5,759 validation places).

Conclusion of these experiments: `full` fine-tuning with lr 1e-4, K=1, margin 1.25, augmentation off is fixed for GeM, NetVLAD and SALAD.

## 8. Notes for the report

- Final values match the SGD search (K=1, margin 1.25, aug off); only the lr changed (3e-2 SGD → 1e-4 Adam).
  SGD numbers (`riepilogo_esperimenti.md`) used the old split, so they are not directly comparable.
- K=1 is the lowest possible value, so that axis can only be bounded on one side.
- Augmentation off wins on validation, which is in-domain (GSV-XS). The earlier test sanity check
  (`riepilogo_esperimenti.md`, section 9) suggested aug off may hurt SVOX night; discuss in the report, not used for selection.
- One seed per trial; differences under ~0.5 R@1 should not be over-interpreted.
