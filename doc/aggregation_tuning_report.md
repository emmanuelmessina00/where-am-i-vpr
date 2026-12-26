# Aggregation layer tuning

**Result:** GeM achieves the highest validation Recall@1 on GSV-XS (70.92%).
The follow-up ablation improves SALAD from 67.92% to 68.84% with Adam and
no weight decay. This report uses the validation split only: test data
should not inform the choice of hyperparameters, training budget, or
checkpoints.

## Protocol and selected configurations

The run in `artifacts/aggregation_tuning` contains 67 completed trials
(12 AVG, 15 GeM, 16 NetVLAD, and 24 SALAD), each with 6 epochs of 1,000
steps. The `full` fine-tuning strategy updates all retained ResNet18 backbone
blocks up to and including `conv4`. All trials use the same GSV-XS split
(seed 42): 56,757 training places and 5,757 validation places after moving
494 places that were within 25 m of training places into the training split.
The search varies one parameter at a time and retains the current
configuration on ties. Each layer's winning configuration and checkpoint
are selected by validation Recall@1.

| Layer | Winning trial | LR | RandAugment | Layer parameters | Baseline validation R@1 (%) | Best validation R@1 (%) | Gain (pp) | Epoch |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| AVG (GAP) | `12-full-data-augmentation` | `1e-4` | No | — | 59.56 | 69.20 | +9.64 | 6 |
| GeM | `11-full-euclidean-margin` | `1e-4` | Yes | `gem-p=3` (initial value, then learned) | 63.97 | **70.92** | +6.95 | 6 |
| NetVLAD | `13-full-netvlad-clusters` | `1e-5` | No | `netvlad-clusters=32`, `netvlad-init-images=256` | 59.61 | 70.07 | +10.46 | 5 |
| SALAD | `23-full-salad-dropout` | `1e-4` | Yes | `salad-clusters=32`, `salad-cluster-dim=256`, `salad-token-dim=128`, `salad-dropout=0` | 55.48 | 67.92 | +12.44 | 5 |

The baseline column reports the best R@1 of the trial with the starting
parameters, not the score from its first epoch. All winning tuning trials
use Adam (weight decay `1e-4`), Euclidean contrastive loss with a margin of
**1.25**, and `topk` mining with **K=1** and a geographic threshold of 25 m.

- **Mining:** holding the other settings fixed at that stage, changing
  from K=5 to K=1 improves validation R@1 by 7.51, 6.41, 7.38, and 9.14
  percentage points for AVG, GeM, NetVLAD, and SALAD, respectively. This
  is the largest single-step gain for all four layers.
- **Augmentation:** turning it off helps AVG (+1.60 pp) and NetVLAD (+0.62 pp).
  Keeping it on is slightly better for GeM (+0.33 pp) and SALAD (+0.06 pp),
  but one seed is not enough to establish whether these gains are repeatable.
- **Layer parameters:** none of the alternatives to `p=3` improves GeM in
  its dedicated search stage. NetVLAD gains 0.42 pp by going from 64 to 32
  clusters with 256 initialization images. For SALAD, removing dropout
  improves R@1 by 1.29 pp compared with 0.3, with the other settings of the
  winning trial held fixed.

## Validation results by epoch

Recall@1 (%) by epoch for the four winning trials. Bold marks the selected
checkpoint's epoch.

| Layer | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVG | 62.38 | 63.12 | 66.72 | 67.24 | 68.11 | **69.20** |
| GeM | 63.80 | 66.70 | 69.08 | 69.85 | 70.19 | **70.92** |
| NetVLAD | 66.23 | 68.23 | 69.01 | 69.64 | **70.07** | 69.81 |
| SALAD | 63.84 | 64.93 | 66.65 | 66.22 | **67.92** | 67.73 |

AVG and GeM are still improving at epoch 6. NetVLAD and SALAD peak at epoch 5
and drop by 0.26 and 0.19 percentage points, respectively, at epoch 6.
However, 19 out of 24 SALAD trials reach their best R@1 in the final epoch.
That warrants testing a longer budget without assuming SALAD will close
the gap. At epoch 6, SALAD slightly outperforms GeM at R@20 (90.41% vs.
90.24%), but R@20 is diagnostic only and does not change the R@1-based
selection.

These results are specific to this split, seed, and budget. The sequential
search does not measure all hyperparameter interactions or guarantee a
global optimum.

## Final training

Run from the project root:

```bash
bash bash/run_aggregation_training.sh
# Optional: custom directories and worker count
bash bash/run_aggregation_training.sh [train-dir] [data-root] [output-dir] [num-workers]
```

The [training script](../bash/run_aggregation_training.sh) uses the
configurations selected on validation and increases the budget to
**20 epochs of 1,000 steps** per layer, without assuming the last epoch
will be the best. For SALAD, it keeps Adam and the other ablation settings,
but sets `weight_decay=9.5e-9`, the coefficient from the
[official SALAD training configuration](https://github.com/serizba/salad/blob/6aede13a3f6c25750bf7fde10209c06cb73060bb/main.py#L34-L36).
The official training uses AdamW; only the coefficient is reused here,
and this exact value was not tested in the ablation. AVG, GeM, and NetVLAD
keep `weight_decay=1e-4`.

New runs start from ImageNet weights, not tuning checkpoints. When rerun
with the same paths and datasets, the script resumes from compatible final
training `last.pt` checkpoints if they exist. If a SALAD checkpoint was
trained with a `weight_decay` other than `9.5e-9`, use a new output
directory. Logs, validation metrics, and checkpoints are saved under
`artifacts/aggregation_training/<layer>/`. Test evaluation remains separate
and runs only after the configurations are fixed and the `best.pt`
checkpoints have been selected by validation Recall@1.

## SALAD optimizer and weight decay ablation

For the motivation and a summary of the results, see the
[SALAD ablation report](salad_weight_decay_ablation_report.md).

```bash
bash bash/run_salad_weight_decay_ablation.sh [train-dir] [output-dir] [num-workers]
```

The [ablation script](../bash/run_salad_weight_decay_ablation.sh) repeats
the winning SALAD trial for 6 epochs of 1,000 steps with three combinations:
Adam with `weight_decay=1e-4` (the tuning control), Adam with `weight_decay=0`,
and AdamW with `weight_decay=1e-4`. It skips AdamW with `weight_decay=0`,
which is equivalent to Adam without weight decay. All runs start from
ImageNet weights and use the same seed and split.
Use a new output directory for each invocation (default:
`artifacts/salad_optimizer_ablation`). The `comparison.md` summary compares
peak and final-epoch Recall@1 on GSV-XS validation; it does not use test
benchmarks.

| Optimizer | Weight decay | Best validation R@1 (%) | Best epoch | Validation R@1 at epoch 6 (%) |
| --- | ---: | ---: | ---: | ---: |
| Adam | `1e-4` | 67.92 | 5 | 67.73 |
| Adam | `0` | **68.84** | 6 | **68.84** |
| AdamW | `1e-4` | **68.84** | 6 | **68.84** |

With the same split, seed, and budget, removing weight decay from Adam
improves peak Recall@1 by **0.92 percentage points** and epoch-6 Recall@1
by **1.11 points**. Adam without weight decay and AdamW with `1e-4` produce
the same metrics in all six epochs and identical weights in their
`best.pt` checkpoints. **Adam with `weight_decay=0`** is the reference
configuration from the ablation: it achieves the same result without
switching optimizers. Its Recall@1 rises from 67.93% to 68.84% between
epochs 5 and 6, but one seed is not enough to establish whether the gain is
repeatable or persists with a longer budget.

Local sources: `artifacts/aggregation_tuning/<layer>/report.md`, `winners.json`,
and individual trials' `training_history.json` files. For the ablation, see
`artifacts/salad_optimizer_ablation/comparison.md` and the training histories
and checkpoints of the three runs.
