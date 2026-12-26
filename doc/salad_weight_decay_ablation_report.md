# SALAD: optimizer and weight decay ablation

## Why the ablation was needed

The SALAD tuning runs used Adam with `weight_decay` fixed at `1e-4`, while the
[official SALAD training configuration](https://github.com/serizba/salad/blob/6aede13a3f6c25750bf7fde10209c06cb73060bb/main.py#L34-L36)
uses AdamW with `9.5e-9`. Adam adds the L2 penalty to the gradient; AdamW
applies weight decay directly to the weights. The
[ablation script](../bash/run_salad_weight_decay_ablation.sh) tests whether
the penalty used during tuning hurts SALAD and whether switching to AdamW
makes a difference at the same coefficient.

All three runs use the same SALAD configuration, GSV-XS split, and seed (42),
with 6 epochs of 1,000 steps each. The comparison uses validation data only;
no test benchmarks are used.

## Results

| Optimizer | Weight decay | Best validation Recall@1 | Best epoch | Validation Recall@1 at epoch 6 |
| --- | ---: | ---: | ---: | ---: |
| Adam (control) | `1e-4` | 67.92% | 5 | 67.73% |
| Adam | `0` | **68.84%** | 6 | **68.84%** |
| AdamW | `1e-4` | **68.84%** | 6 | **68.84%** |

Removing weight decay from Adam improved peak Recall@1 by **0.92 percentage
points**. AdamW with `1e-4` and Adam with `0` produced the same metrics at
every epoch and identical model weights in their best checkpoints. Switching
optimizers provided no observable benefit in this experiment. The result is
limited to one seed and a six-epoch budget.

The [final training script](../bash/run_aggregation_training.sh) keeps Adam
for SALAD and uses `9.5e-9`, borrowing only the coefficient from the official
configuration. This exact value was not tested in the ablation.

Source: [run comparison](../artifacts/salad_optimizer_ablation/comparison.md).
