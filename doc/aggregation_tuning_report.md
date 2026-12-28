# Aggregation layer tuning

**Result:** In the original sequential search, GeM achieves the highest
validation Recall@1 on GSV-XS (70.92%). A subsequent SALAD run using the
paper's main aggregation and selected training settings reaches **72.99%**.
This report uses the validation split only: test data
should not inform the choice of hyperparameters, training budget, or
checkpoints.

## Protocol and selected configurations

The run in `artifacts/aggregation_tuning` contains 67 completed trials
(12 GAP, 15 GeM, 16 NetVLAD, and 24 SALAD), each with 6 epochs of 1,000
steps. The `full` fine-tuning strategy updates all retained ResNet18 backbone
blocks up to and including `conv4`. All trials use the same GSV-XS split
(seed 42): 56,757 training places and 5,757 validation places after moving
494 places that were within 25 m of training places into the training split.
The search varies one parameter at a time and retains the current
configuration on ties. Each layer's winning configuration and checkpoint
are selected by validation Recall@1.

| Layer | Winning trial | LR | RandAugment | Layer parameters | Baseline validation R@1 (%) | Best validation R@1 (%) | Gain (pp) | Epoch |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| GAP | `12-full-data-augmentation` | `1e-4` | No | — | 59.56 | 69.20 | +9.64 | 6 |
| GeM | `11-full-euclidean-margin` | `1e-4` | Yes | `gem-p=3` (initial value, then learned) | 63.97 | **70.92** | +6.95 | 6 |
| NetVLAD | `13-full-netvlad-clusters` | `1e-5` | No | `netvlad-clusters=32`, `netvlad-init-images=256` | 59.61 | 70.07 | +10.46 | 5 |
| SALAD | `23-full-salad-dropout` | `1e-4` | Yes | `salad-clusters=32`, `salad-cluster-dim=256`, `salad-token-dim=128`, `salad-dropout=0` | 55.48 | 67.92 | +12.44 | 5 |

The baseline column reports the best R@1 of the trial with the starting
parameters, not the score from its first epoch. All winning tuning trials
use Adam (weight decay `1e-4`), Euclidean contrastive loss with a margin of
**1.25**, and `topk` mining with **K=1** and a geographic threshold of 25 m.

- **Mining:** holding the other settings fixed at that stage, changing
  from K=5 to K=1 improves validation R@1 by 7.51, 6.41, 7.38, and 9.14
  percentage points for GAP, GeM, NetVLAD, and SALAD, respectively. This
  is the largest single-step gain for all four layers.
- **Augmentation:** turning it off helps GAP (+1.60 pp) and NetVLAD (+0.62 pp).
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
| GAP | 62.38 | 63.12 | 66.72 | 67.24 | 68.11 | **69.20** |
| GeM | 63.80 | 66.70 | 69.08 | 69.85 | 70.19 | **70.92** |
| NetVLAD | 66.23 | 68.23 | 69.01 | 69.64 | **70.07** | 69.81 |
| SALAD | 63.84 | 64.93 | 66.65 | 66.22 | **67.92** | 67.73 |

GAP and GeM are still improving at epoch 6. NetVLAD and SALAD peak at epoch 5
and drop by 0.26 and 0.19 percentage points, respectively, at epoch 6.
However, 19 out of 24 SALAD trials reach their best R@1 in the final epoch.
That warrants testing a longer budget without assuming SALAD will close
the gap. At epoch 6, SALAD slightly outperforms GeM at R@20 (90.41% vs.
90.24%), but R@20 is diagnostic only and does not change the R@1-based
selection.

These results are specific to this split, seed, and budget. The sequential
search does not measure all hyperparameter interactions or guarantee a
global optimum.


## SALAD paper settings and random-search motivation

A subsequent [SALAD run](../artifacts/salad_paper_training/training_history.json)
uses the paper's main aggregation configuration: **64 clusters, 128 dimensions
per cluster, a 256-dimensional global component and dropout 0.3**. It also
uses AdamW, learning rate `6e-5`, weight decay `9.5e-9` and batches of
60 places with four images each. Like the tuning trials, it uses full ResNet18
fine-tuning, GSV-XS, Euclidean contrastive loss with margin 1.25, top-1
negative mining, augmentation and split seed 42.

| Validation run | Best R@1 (%) | Best epoch | Epochs |
| --- | ---: | ---: | ---: |
| Original sequential search: SALAD | 67.92 | 5 | 6 |
| SALAD optimizer ablation: Adam, no weight decay | 68.84 | 6 | 6 |
| Original sequential search: GeM | 70.92 | 6 | 6 |
| SALAD with paper-inspired settings | **72.99** | 6 | 6 |
| Final training: SALAD | 71.50 | 17 | 20 |
| Final training: GeM | 72.90 | 16 | 20 |

The paper-inspired run achieves R@1/R@5/R@10/R@20 of
**72.99/85.46/88.59/91.85%** at epoch 6, improving by 5.07 percentage
points over the original SALAD tuning winner and 2.07 points over its GeM
winner. It was still improving at the last epoch. The 20-epoch results use
different configurations and training budgets; the 0.09-point difference
from final GeM is not enough to establish a reliable ranking.

These are not controlled one-parameter comparisons: optimizer, weight decay,
learning rate, batch size and SALAD dimensions/dropout changed together.
Although both six-epoch runs set a limit of 1,000 batches per epoch, the
paper-inspired batch size of 60 yields only 945 full batches from 56,757
training places; the original batch size of 32 reaches the 1,000-batch cap.
The larger batch processes more images per step and changes the negative
mining candidates. The gain therefore cannot be attributed to one change.
This is also **not a full reproduction of the paper**: the local model uses
ResNet18 with pooled global features and a constant learning rate, rather
than DINOv2, multi-similarity loss and the paper's learning-rate schedule.

The result motivates testing a broader search: the original sequential
procedure varies one parameter at a time and fixes optimizer, weight decay and
batch size, so it can miss interactions and configurations outside its search
space. The new [Optuna random search](../tune_optuna.py) samples these choices
jointly with the aggregation parameters. It is an experiment, not evidence
that Optuna or random search will necessarily outperform the earlier method.

From the project root, run all four aggregation searches with:

```bash
bash bash/run_optuna_aggregation_tuning.sh [train-dir] [output-dir] [n-trials] [num-workers]
```

By default this completes 20 trials per aggregator, each with six epochs and at
most 1,000 batches per epoch, using validation R@1 for selection. On failure it
reuses the study for up to three retries without counting failed trials toward
the budget. Re-running the script adds trials to each existing study. Compare
search methods under an explicitly
matched compute budget and repeat promising configurations with multiple
seeds; use held-out test benchmarks only after tuning and model selection.

