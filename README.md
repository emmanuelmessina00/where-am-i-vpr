# Visual Place Recognition Project (a.y. 2026-27)

PyTorch implementation of the mandatory Visual Place Recognition baselines
from `doc/project_4_VPR_AML2026.pdf`.

## Setup

```bash
conda create -n vpr-project python=3.11
conda activate vpr-project
python -m pip install --upgrade pip
python -m pip install -e .
```

For local Windows GPU runs corresponding to the SLURM jobs, see
[`powershell/README.md`](powershell/README.md).

For Google Colab runs from the terminal, see [`colab/README.md`](colab/README.md).

## Data

```bash
python download_datasets.py --data-root data
```

Already extracted datasets are reused. Use `--force` only to download and
extract them again. Keep `data/` on persistent storage in Colab to avoid
repeated Google Drive downloads.

The project uses GSV-XS train/validation images for training and the following
test sets for evaluation:

- SF-XS test;
- Tokyo-XS test;
- SVOX Snow, Rain, Sun, Night and Overcast.

## Architecture

All trained models use ImageNet-pretrained ResNet18, truncated after the `conv4`
(`layer3` in torchvision) block. With 224 x 224 input this produces 256 x 14 x
14 local features. A second frozen GAP baseline keeps the full ResNet18 through
`conv5` (`layer4`), which produces 512 x 7 x 7 features.

Available aggregations are:

| Aggregation | Output dimensionality with defaults |
|---|---:|
| GAP | 256 (512 for the frozen `conv5` baseline) |
| GeM | 256 |
| NetVLAD, 64 clusters | 16,384 |
| SALAD, 64 clusters, 128 cluster dimensions, 256 token dimensions | 8,448 |

The non-fine-tuned evaluation baselines are ImageNet ResNet18 + GAP, cut at
`conv4` (256-D) and at `conv5` (512-D).
NetVLAD centroids are initialized by MiniBatchKMeans on local features sampled
only from the GSV-XS training split.

SALAD follows the optimal-transport aggregation from the project reference,
using three Sinkhorn iterations that update cluster mass before feature mass.
For the ResNet implementation, the global token is obtained by global average
pooling of the same `conv4` feature map. Older SALAD checkpoints still load, but
the new update order changes their descriptors. Retrain SALAD to compare
results with the aligned implementation and regenerate any cached descriptors.

## Training

Create a deterministic place-disjoint split and train one aggregation. Validation
places with an image within 25 m of a training image (`--split-exclusion-meters`)
are moved to training, so validation is also geographically separate from training.
The geographic split, training pair selection (including negative filtering),
and GSV-XS validation use Haversine distance on the latitude and longitude in
the image filenames.

The launchers in `bash/` default to `artifacts/haversine_*` to keep these runs
separate from older runs. An explicit `output-dir` argument overrides the default.

```bash
python main.py --mode train \
  --aggregation gem \
  --backbone-training full \
  --train-dir data/gsv_xs/train \
  --output-dir artifacts/resnet18_gem
```

The supported backbone modes are:

- `full`: fine-tune all preserved ResNet18 layers;
- `conv4`: freeze preceding blocks and train `conv4`;
- `frozen`: train only the aggregation layer.

Their trade-offs and the selection procedure are documented in
[`doc/fine_tuning_strategies.md`](doc/fine_tuning_strategies.md).

Examples for the other learned aggregators:

```bash
python main.py --mode train --aggregation netvlad \
  --output-dir artifacts/resnet18_netvlad

python main.py --mode train --aggregation salad \
  --output-dir artifacts/resnet18_salad
```

Batch elements are places and each place contributes four images by default.
Positive image pairs are those at most 25 m apart by Haversine distance, regardless
of place ID; other pairs are negative. `--positive-dist-threshold` changes this
threshold for training, validation and test evaluation.
Training images use RandAugment by default (`--data-augmentation`). Pass
`--no-data-augmentation` to disable it while keeping resize and normalization.
Validation and evaluation preprocessing is unchanged.

Choose the training objective with `--loss euclidean` (default) or
`--loss cosine`. For L2-normalized descriptors, let $d_{ij}=\lVert x_i-x_j\rVert_2$.
The Euclidean option uses the pairwise contrastive loss from [Radenović, Tolias and Chum,
*Fine-tuning CNN Image Retrieval with No Human Annotation*](https://arxiv.org/pdf/1711.02512),
§3.3, Eq. (6):

$$
\mathcal{L}
= \operatorname{mean}_{\text{positive}}\left(\tfrac12 d_{ij}^2\right)
+ \operatorname{mean}_{\text{negative}}\left(\tfrac12\max(0,\tau-d_{ij})^2\right)
$$

The two means exclude self-pairs and require at least one pair of each type.
Set `--euclidean-margin` to choose $\tau$ in units of Euclidean descriptor
distance (dimensionless, from 0 to 2), not geographic meters or squared distance.
The default is `1.0`. For `--loss cosine`, with cosine similarity $s$, the
positive term is $1-s$ and the negative term is $\max(0,s-m)$.
Set $m$ with `--similarity-margin` (from `-1` to `1`, default `0.5`).
Since $d^2=2-2s$ for unit descriptors, the default thresholds activate the
same negatives, but the penalties and gradients are not equivalent.
Neither option changes how retrieval is ranked.

Optional in-batch negative mining is enabled with
`--negative-mining topk --hard-negatives 5 --negative-exclusion-meters 50`.
For each image it selects up to five most similar geographically negative images,
excluding pairs at or below 50 metres. The place-disjoint split uses the same metric.
Each selected directed pair contributes to the negative mean; if
fewer than K are eligible, all eligible pairs are used. Training fails if a
batch has no positive pairs or no eligible negative pairs, or coordinates are
invalid. At the default 25 m, geographic negative exclusion is redundant:
these pairs are already positive. Set a larger exclusion distance to filter
additional negatives. The default `--negative-mining none` uses all geographic
negative pairs. Mining settings are saved in checkpoints.
Different settings require a new output directory. The recorded
`train_pair_similarity` statistics still describe all positive and negative
pairs in the batch, not only the selected hard negatives.

To measure the contribution of the two mining operations, run the same
configuration with four mining modes (or use
`bash/run_negative_mining_ablation.sh`, which enables diagnostics):

| `--negative-mining` | Hard-negative selection | Additional geographic exclusion |
|---|---:|---:|
| `none` | No | No |
| `hard` | Yes | No |
| `distance` | No | Yes |
| `topk` | Yes | Yes |

Keep `--hard-negatives` and `--negative-exclusion-meters` fixed across the
four runs, set the exclusion distance above the positive threshold, and use
identical seeds and train/validation splits. Repeating each
configuration with multiple seeds gives a more reliable estimate. If $R$
denotes validation Recall@1, the hard-selection main effect is estimated as
$\tfrac12[(R_{hard}+R_{topk})-(R_{none}+R_{distance})]$, and the geographic
exclusion main effect as
$\tfrac12[(R_{distance}+R_{topk})-(R_{none}+R_{hard})]$. The difference
$(R_{topk}-R_{distance})-(R_{hard}-R_{none})$ measures their interaction.

Every run writes:

- `split.json`: split seed, percentages and exact place IDs;
- `last.pt`: latest resumable state;
- `best.pt`: best validation Recall@1 state;
- `training_history.json`: loss metadata, per-epoch losses and validation recalls.

Each new history entry also records training cosine similarity sums, pair
counts, and pair-weighted mean similarities separately for positive and
negative pairs. These describe the training batches processed during the
epoch, while model weights are changing; they are not validation metrics.
When resuming an older run, earlier entries remain unchanged and do not gain
statistics retroactively.

With `--mining-diagnostics`, each epoch also records
`negative_mining_diagnostics`: the counts and fractions of candidate negatives
within the geographic threshold, actually excluded, eligible, selected, and
active (inside the loss margin); selected-negative mean cosine similarity and
Euclidean descriptor distance; and mean positive and negative loss terms.
Counts use directed image pairs in every mode; fractions use all candidate
negative pairs as denominator, except the active fraction, which uses selected
negatives. The within-threshold count is measured even when filtering is off;
the excluded count is then zero. Similarity and distance means are weighted by
selected pairs; loss terms are averaged over training steps and include the
Euclidean loss's 0.5 factor. Valid GSV-XS coordinates are required in all modes. These statistics only
cover epochs run with the flag enabled.

Training and descriptor extraction use FP32. Checkpoints contain model,
optimizer, RNG, epoch, split, aggregation configuration and loss metadata.

### Resume

Use the original settings, including the same `--loss` and corresponding
margin and `--positive-dist-threshold`. Start a new training run instead of
resuming a checkpoint created before training switched to Haversine.
Repeat `--no-data-augmentation` when resuming a run that disabled it.
Checkpoints and history record the setting; older runs without it are treated
as having augmentation enabled. Set the new total epoch target:

```bash
python main.py --mode train \
  --aggregation gem \
  --output-dir artifacts/resnet18_gem \
  --loss euclidean \
  --euclidean-margin 1.0 \
  --epochs 6 \
  --resume artifacts/resnet18_gem/last.pt
```

Resume rejects a different loss or margin in the checkpoint or in any
existing training history. To switch objectives, start a new run without
`--resume` and use a separate output directory.

### Optuna random hyperparameter search

```bash
python tune_optuna.py --aggregation salad --n-trials 20 --num-workers 8 \
  --output-dir artifacts/optuna_random_salad
```

This searches configurations jointly with Optuna's `RandomSampler`, maximizing
the best GSV-XS validation Recall@1. It defaults to SALAD and full-backbone
training; `--aggregation gap`, `gem`, or `netvlad` selects another layer.
It samples the learning rate, optimizer, weight decay, batch size, hard-negative
count, loss margin, augmentation, and the layer parameters listed below.
All parameters are sampled from finite sets. The learning-rate options are
`1e-4`, `1e-5`, `3e-5`, `3e-4`, and `1e-3` from `tune.py`, plus `6e-5`
from the paper-inspired run. Batch sizes are 32 or 60 places,
and weight decay is selected from `0`, `9.5e-9`, `1e-6`, and `1e-4`.
Random sampling can repeat a configuration. No pruning is applied.
The CLI and newly generated metadata use `gap` for global average pooling.
Existing checkpoints using the earlier label remain readable.
Each trial uses seed 42, six epochs, and at most 1,000 batches per epoch.
Different batch sizes change the number of images and mining candidates, so
equal epochs do not imply equal computational cost. Large configurations may
require substantial GPU memory. No test benchmarks run.

The output directory contains `study.db`, per-trial training logs, histories
and checkpoints, and `best.json` with the validation-selected configuration.
`--n-trials` adds that many trials to an existing study; the data path, layer,
backbone strategy, budget and search seed must remain unchanged. Interrupted
trials are not resumed: subsequent invocations start new trials. Do not run
multiple processes against the same output directory. Test the final choice
on held-out benchmarks only after tuning and model selection are complete.
Studies created with an earlier learning-rate search space cannot be continued
with this search; use a new output directory.

To run the Optuna search sequentially for all four aggregators:

```bash
bash bash/run_optuna_aggregation_tuning.sh [train-dir] [output-dir] [n-trials] [num-workers]
```

By default this completes 20 additional trials per aggregator, writing separate
studies under `artifacts/haversine_optuna_aggregation_tuning_discrete/<aggregation>`. Set
`STRATEGY=conv4` to search with that backbone strategy, or `PYTHON` to select
another interpreter. If Optuna fails, the script retries the current aggregator
up to three times, keeping completed trials and starting only as many new trials
as needed to reach the original budget. Failed or interrupted training is not
resumed from a checkpoint. If all retries fail, the script exits with the last
error. Re-running the script adds the requested number of trials to each
existing study, including aggregators that completed in an earlier run.
This script does not evaluate the test benchmarks.

### Sequential hyperparameter search

```bash
python tune.py --output-dir artifacts/tuning --num-workers 2
python tune.py --aggregation gem --output-dir artifacts/tuning_gem --num-workers 2
```

The default command runs 24 fresh trainings (6 epochs of 1000 steps each)
with ResNet18 + GAP, Euclidean loss and top-k mining. For each of `conv4` and
`full`, it starts from the defaults in [tune.py](tune.py) and searches learning
rate, K, Euclidean margin and augmentation in that order. Each stage keeps the
best configuration by validation Recall@1 and retains the incumbent on ties.
All trials use the same split seed and budget. No test benchmarks are run.

Select `--aggregation gem`, `netvlad` or `salad` to also search the selected
layer's parameters, after the shared stages. The proposed values (defaults
first) are:

| Layer | Parameter | Values |
| --- | --- | --- |
| GeM | initial `--gem-p` | 3, 1, 2, 4 |
| NetVLAD | `--netvlad-clusters` | 64, 32, 128 |
| NetVLAD | `--netvlad-init-images` | 256, 128, 64 |
| SALAD | `--salad-clusters` | 64, 32, 15, 128 |
| SALAD | `--salad-cluster-dim` | 128, 64, 32, 256 |
| SALAD | `--salad-token-dim` | 256, 64, 32, 128, 512 |
| SALAD | `--salad-dropout` | 0.3, 0, 0.5 |

The [GeM paper](doc/%5B19%5D.pdf), Table 1, uses a shared initial `p=3`;
Figure 4 illustrates `p=1, 3, 10` (not a sweep of trainable initializations).
The [NetVLAD paper](doc/%5B2%5D.pdf), Section 5.1 and Appendix A, uses
64 clusters. Its [official initialization code](https://github.com/Relja/netvlad/blob/master/getClusters.m)
samples up to 100 features per image from 500 images, for up to 50,000 features.
Here, initialization samples all spatial features per image and caps the total
at 50,000, so those image counts are not directly comparable; 512 images can
hit the same cap as 256 and is not included in the sweep.

The [SALAD paper](doc/%5B13%5D.pdf), Section 4.1, uses 64 clusters, 128
cluster dimensions, 256 token dimensions and dropout 0.3. It also reports
smaller configurations `(32, 64, 64)` and `(15, 32, 32)` for
`(clusters, cluster dimensions, token dimensions)`. The paper labels the latter
as `512 + 32`, although its own `clusters * cluster_dim + token_dim` formula
gives `15 * 32 + 32 = 512` total. The
[official SALAD implementation](https://github.com/serizba/salad/blob/main/models/aggregators/salad.py)
uses the same formula; we do not assume which part of the paper's label is a typo.
The sequential search varies one parameter at a time, so it does not guarantee
testing those three-value configurations together.

The remaining alternatives are exploratory, not previously validated optima.
The paper results use different backbones and training setups, so they do not
establish optimal settings for this ResNet18 implementation. The complete search
uses 30, 32 or 48 trials respectively, across both backbone strategies; larger
descriptors can increase memory and training time.

Use `--train-dir` to point to a different GSV-XS training directory.
Completed trials are reused when the same `--output-dir` is supplied again;
an interrupted trial resumes from its `last.pt`. Use `--num-workers 2` on
the laptop to reduce Windows shared-memory pressure, or the default 8 on HPC.
Use a separate output directory for each aggregation and for new Adam searches;
older SGD checkpoints cannot be resumed with Adam.
The directory holds each trial's history and checkpoints and, on completion,
`report.md` with the full comparison and a winning checkpoint for each strategy.
It also writes `winners.json` with the validation-selected checkpoints.

To tune all four aggregations without evaluating the test benchmarks:

```bash
bash bash/run_aggregation_tuning.sh [train-dir] [output-dir] [num-workers]
```

By default this uses the previously selected `full` fine-tuning strategy for
every aggregation. Set `STRATEGY=conv4` to use that strategy consistently
instead, and `PYTHON` to override `.venv/bin/python`. Shared training settings
are searched again for each aggregation. The script only needs the GSV-XS
training directory and writes the per-aggregation reports and validation-selected
checkpoints under `artifacts/haversine_aggregation_tuning` by default. On failure
it retries the current aggregation up to three times in the same directory,
reusing completed trials and resuming interrupted trials with a checkpoint.
If all retries fail, it exits with the last error. See the
[paper reference](doc/aggregation_paper_reference.md) for the source settings
and search-space limitations.

### Train and evaluate the selected aggregation configurations

```bash
bash bash/run_aggregation_training.sh [train-dir] [data-root] [output-dir] [num-workers]
```

This runs the four validation-selected `full` configurations from the
[aggregation tuning report](doc/aggregation_tuning_report.md) for 20 epochs
each, using Adam with `--weight-decay 9.5e-9` for SALAD and `1e-4` for the
other layers. It starts from ImageNet weights or resumes from the final run's own
`last.pt` if present (reuse the same data paths and training configuration).
It then evaluates each `best.pt` and both frozen GAP baselines. The default output is
`artifacts/haversine_aggregation_training`, with benchmark results in `evaluation/`.
Set `PYTHON` to override `.venv/bin/python`.

To train the best configurations across the sequential, paper-inspired and
Optuna runs instead, use:

```bash
bash bash/run_selected_aggregation_training.sh [train-dir] [data-root] [output-dir] [num-workers]
```

This trains GAP, GeM and NetVLAD with their best Optuna settings and SALAD
with its best paper-inspired settings from the
[aggregation tuning report](doc/aggregation_tuning_report.md), for 20 epochs
each. It then evaluates all four validation-selected `best.pt` checkpoints and
both frozen GAP baselines on SF-XS, Tokyo-XS and the five SVOX test subsets.
Results and the evaluation log are written under `evaluation/`; training logs
are saved per layer. The output directory must be new (default:
`artifacts/haversine_selected_aggregation_training`); interrupted runs are not resumed.
The 60-place batch can require substantial GPU memory. Set `PYTHON` to choose
another interpreter.

### Train SALAD with paper aggregation settings

```bash
bash bash/run_salad_paper_training.sh [train-dir] [output-dir] [num-workers]
```

The six-epoch run uses the paper's main SALAD dimensions, dropout, AdamW,
initial learning rate, weight decay, and batch size. It retains this project's
ResNet18, GSV-XS data, contrastive loss, and constant learning rate rather than
reproducing the complete paper pipeline. The output directory must be new;
by default it is `artifacts/haversine_salad_paper_training`. Set `PYTHON` to override
`.venv/bin/python`. Training output and errors are saved both to `train.log`
in the output directory and to a uniquely named file in `log/`.

### Validate the frozen GAP baseline

Evaluate the ImageNet-pretrained ResNet18 + GAP baseline on the same GSV-XS
validation split as a fine-tuned GAP run, without training or running the
test benchmarks:

```bash
python main.py --mode validate-frozen \
  --train-dir data/gsv_xs/train \
  --split artifacts/resnet18_gap_conv4_cosine/split.json \
  --output-dir artifacts/resnet18_gap_frozen

python main.py --mode validate-frozen \
  --backbone-cut conv5 \
  --train-dir data/gsv_xs/train \
  --split artifacts/resnet18_gap_conv4_cosine/split.json \
  --output-dir artifacts/resnet18_gap_frozen_conv5
```

`--backbone-cut` selects the last ResNet18 block kept: `conv4` (default, 256-D)
or `conv5` (512-D). It only applies to this mode and is unrelated to
`--backbone-training conv4`. Use a separate `--output-dir` per cut, because both
write the same file name.

The command reuses the validation place IDs and seed from `split.json`. It
prints Recall@1/5/10/20 and writes `frozen_validation.json`. Compare its
`metrics["R@1"]` with `best_validation_R@1` in the `conv4` and `full` runs'
`training_history.json` files, provided the runs used the same split, seed and
positive distance threshold.

## Evaluation

Evaluate both ImageNet GAP baselines and one or more checkpoints:

```bash
python main.py --mode evaluate \
  --data-root data \
  --checkpoint artifacts/resnet18_gem/best.pt \
  --checkpoint artifacts/resnet18_netvlad/best.pt \
  --checkpoint artifacts/resnet18_salad/best.pt \
  --output-dir artifacts/results
```

Evaluation retrieves the top 20 descriptors by cosine similarity and considers
database images within 25 m positive. SF-XS and Tokyo-XS use Haversine distance
on the latitude and longitude in the filenames. SVOX uses Euclidean distance
on UTM easting/northing because its filenames do not include latitude and
longitude. Recall values for SF-XS and Tokyo-XS can differ from earlier results
that used UTM positives. The reports include Recall@1, Recall@5, Recall@10,
Recall@20, output dimensionality and the number of queries.

Results are saved as:

- `results.json` for machine-readable data;
- `results.md` with the table required for the project report.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover ResNet `conv4` and `conv5` shapes, all aggregation layers, trainability
modes, contrastive loss and report generation.
