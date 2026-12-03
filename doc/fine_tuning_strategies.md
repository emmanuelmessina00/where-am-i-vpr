# ResNet18 Fine-Tuning Strategies

All mandatory experiments use an ImageNet-pretrained ResNet18 and truncate it
after `conv4`. With a 224 x 224 input, the resulting feature map has shape
256 x 14 x 14.

The project must use the same GSV-XS split, loss, and validation procedure for
every comparison. Selection is based exclusively on Recall@1 on the validation
set, without inspecting the test datasets.

## `full`

```bash
python main.py --mode train --aggregation avg --backbone-training full ...
```

All parameters of the backbone from `conv1` through `conv4`, as well as those of
the aggregator, are trainable. BatchNorm layers remain in evaluation mode to
stabilize batches containing only a few places. This is the most expressive
strategy, but it may require more memory, adapt more strongly to GSV-XS, and be
more sensitive to the learning rate.

## `conv4`

```bash
python main.py --mode train --aggregation avg --backbone-training conv4 ...
```

`conv1`, `conv2`, and `conv3` remain frozen; only `conv4` and the aggregator are
trained. This preserves generic low- and mid-level ImageNet visual features
while adapting the highest semantic level to the VPR task. It is the usual
trade-off between adaptability, stability, and computational cost.

## `frozen`

```bash
python main.py --mode train --aggregation gem --backbone-training frozen ...
```

No ResNet parameter is updated: only the aggregator parameters are trained.
This is useful for measuring the specific contribution of GeM, NetVLAD, or
SALAD to the ImageNet feature extractor. `avg --backbone-training frozen` is
not a valid training run because it contains no trainable parameters; the GAP
baseline is evaluated directly in pretrained mode.

## Recommended Protocol

1. Evaluate `frozen` GAP as the ImageNet baseline and train the two GAP
   candidates `full` and `conv4`, keeping the split, batch, images per place,
   resolution, loss, margin, seed, and training budget identical.
2. Select the strategy with the best validation Recall@1.
3. Freeze this choice before inspecting test results.
4. Use the selected strategy for GeM, NetVLAD, and SALAD without further
   optimization on the test set.
5. Save the results of every run and its corresponding `split.json` alongside
   the checkpoints.

Frozen GAP coincides with the non-fine-tuned ImageNet baseline and does not
require a checkpoint produced by training.

## Loss

The experiments use L2-normalized descriptors and the cosine contrastive loss:

\[
\mathcal{L}
= \frac{1}{|P|}\sum_{(i,j)\in P}(1-s_{ij})
+ \frac{1}{|N|}\sum_{(i,j)\in N}\max(0,s_{ij}-m),
\]

where \(s_{ij}\) is the cosine similarity, \(P\) contains same-place pairs
excluding diagonal entries, \(N\) contains different-place pairs, and \(m\) is
the margin configured through `--similarity-margin`.
