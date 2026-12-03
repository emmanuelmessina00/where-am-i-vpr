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

All models use ImageNet-pretrained ResNet18, truncated after the `conv4`
(`layer3` in torchvision) block. With 224 x 224 input this produces 256 x 14 x
14 local features.

Available aggregations are:

| Aggregation | Output dimensionality with defaults |
|---|---:|
| GAP | 256 |
| GeM | 256 |
| NetVLAD, 64 clusters | 16,384 |
| SALAD, 64 clusters, 128 cluster dimensions, 256 token dimensions | 8,448 |

The non-fine-tuned evaluation baseline is always ImageNet ResNet18 + GAP.
NetVLAD centroids are initialized by MiniBatchKMeans on local features sampled
only from the GSV-XS training split.

SALAD follows the optimal-transport aggregation from the project reference. For
the ResNet implementation, the global token is obtained by global average
pooling of the same `conv4` feature map.

## Training

Create a deterministic place-disjoint split and train one aggregation:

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
Training uses L2-normalized cosine descriptors and:

\[
L = mean(1 - cosine_positive) + mean(relu(cosine_negative - margin)).
\]

The default margin is 0.5. Every run writes:

- `split.json`: split seed, percentages and exact place IDs;
- `last.pt`: latest resumable state;
- `best.pt`: best validation Recall@1 state;
- `training_history.json`: losses and validation recalls.

Checkpoints contain model, optimizer, scaler, RNG, epoch, split, aggregation
configuration and loss metadata.

### Resume

Use the original settings and set the new total epoch target:

```bash
python main.py --mode train \
  --aggregation gem \
  --output-dir artifacts/resnet18_gem \
  --epochs 6 \
  --resume artifacts/resnet18_gem/last.pt
```

## Evaluation

Evaluate the ImageNet GAP baseline and one or more checkpoints:

```bash
python main.py --mode evaluate \
  --data-root data \
  --checkpoint artifacts/resnet18_gem/best.pt \
  --checkpoint artifacts/resnet18_netvlad/best.pt \
  --checkpoint artifacts/resnet18_salad/best.pt \
  --output-dir artifacts/results
```

Evaluation retrieves the top 20 descriptors by cosine similarity and considers
database images within 25 m positive. The reports include Recall@1, Recall@5,
Recall@10, Recall@20, output dimensionality and the number of queries.

Results are saved as:

- `results.json` for machine-readable data;
- `results.md` with the table required for the project report.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover ResNet `conv4` shape, all aggregation layers, trainability
modes, contrastive loss and report generation.
