# VPR hyperparameter reference

The defaults below come from the [command-line parser](../parser.py).
Individual SLURM jobs can override them. The four GAP training jobs currently
request six epochs instead of the CLI default of three.

## Aggregation-specific hyperparameters

Select the aggregation with `--aggregation`: `gap` (GAP), `gem` (default),
`netvlad`, or `salad`.

| Aggregation | Option | Default | Meaning |
| --- | --- | ---: | --- |
| GAP (`gap`) | None | — | Global average pooling has no trainable parameters. With a frozen backbone, it is an inference-only baseline. |
| GeM (`gem`) | `--gem-p` | `3.0` | **Initial value of the trainable pooling exponent.** At `p = 1` the power mean reduces to the arithmetic mean; higher values give larger activations more weight. The exponent is learned during training, even with a frozen backbone. |
| NetVLAD (`netvlad`) | `--netvlad-clusters` | `64` | Fixed number of clusters. The descriptor has `256 × clusters` components. The cluster count is not learned; the centroids themselves are trainable. |
| NetVLAD | `--netvlad-init-images` | `256` | Maximum number of training images sampled during k-means initialization. This controls initialization only; the centroids and assignment layer are trained afterward. |
| SALAD (`salad`) | `--salad-clusters` | `64` | Fixed number of clusters, from `1` to `195` with the current spatial grid. |
| SALAD | `--salad-cluster-dim` | `128` | Fixed feature dimension per cluster; the projection weights are learned. |
| SALAD | `--salad-token-dim` | `256` | Fixed dimension of the global component; the projection weights are learned. The full descriptor has `clusters × cluster_dim + token_dim` components. |
| SALAD | `--salad-dropout` | `0.3` | Fixed dropout probability in the local feature and assignment score branches, in `[0, 1)`. |

See [the aggregation implementations](../models/aggregators.py) for the
trainable parameters and [the descriptor model](../models/resnet.py) for how
each aggregation is connected to the backbone.

## Shared training hyperparameters

| Option | Default | Meaning |
| --- | ---: | --- |
| `--backbone` | `resnet18` | Backbone architecture. ResNet18 is the only supported option. |
| `--backbone-training` | `full` | `full` trains the whole retained backbone; `conv4` trains only its last retained block; `frozen` trains no backbone layers. Trainable aggregation layers are still optimized. |
| `--loss` | `euclidean` | Contrastive objective: `euclidean` or `cosine`. This does not change retrieval ranking. |
| `--euclidean-margin` | `1.0` | Fixed negative-pair margin in Euclidean descriptor distance, from `0` to `2`. Used only with `--loss euclidean`. |
| `--similarity-margin` | `0.5` | Fixed negative-pair threshold in cosine similarity, from `-1` to `1`. Used only with `--loss cosine`. |
| `--optimizer` | `adam` | `adam` or `adamw`. When resuming, this must match the saved optimizer. |
| `--learning-rate` | `1e-4` | Optimizer learning rate. There is no learning-rate schedule in the current training loop. |
| `--weight-decay` | `1e-4` | L2 penalty with Adam or decoupled weight decay with AdamW. When resuming, this must match the saved value. |
| `--batch-size` | `32` | Number of **places** per training batch. |
| `--images-per-place` | `4` | Number of images sampled per place per batch. Together with `--batch-size`, this gives `32 × 4 = 128` images per batch by default. |
| `--min-images-per-place` | `4` | Minimum number of images a place must have to be eligible for the training/validation split. |
| `--epochs` | `3` | Total epoch target, including already completed epochs when resuming. |
| `--steps-per-epoch` | `1000` | Maximum number of training steps per epoch. |
| `--val-fraction` | `0.1` | Fraction of eligible places reserved for validation. The split is place-disjoint. |
| `--split-exclusion-meters` | `25.0` | After the random place split, validation places with an image within this distance of a training image are moved to training, so validation is geographically separate from training. `0` gives the previous place-ID-only split. |
| `--seed` | `42` | Seed for reproducibility, including the place split and image sampling. |

For details on backbone modes, loss formulas, and model selection, see
[Fine-tuning strategies](fine_tuning_strategies.md).

## Fixed settings and evaluation options

- **Input image size:** `224 × 224`, fixed in the [image transforms](../datasets/transforms.py).
- **SALAD Sinkhorn iterations:** `3`, fixed in the [SALAD implementation](../models/aggregators.py).
- **`--eval-batch-size` (`64`) and `--num-workers` (`8`):** operational
  settings for evaluation batch size and data loading, not model
  hyperparameters.
- **`--positive-dist-threshold` (`25.0 m`):** geographic distance threshold
  for positive matches in the test benchmarks. It is not a training loss
  margin or a setting for the GSV-XS place-ID validation.
