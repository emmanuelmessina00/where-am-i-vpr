# Generalization after 20 epochs of aggregation training

**Result:** ResNet18 + **GeM** generalizes best overall in this run. Its
validation-selected checkpoint leads on GSV-XS validation (79.09% R@1) and has
the highest mean test R@1 across seven conditions (47.80%), winning six of
them with a 256-dimensional descriptor. **NetVLAD** is the stronger choice
on SVOX night and if the priority is performance on the hardest condition.

## Protocol

The four configurations from the [tuning report](aggregation_tuning_report.md)
were trained for 20 epochs with full ResNet18 fine-tuning through `conv4`.
All used the same GSV-XS split (56,757 training and 5,757 validation places),
seed 42, batches of 60 places with four images each, augmentation, learning
rate `6e-5`, and Euclidean contrastive loss with top-1 negative mining. GAP,
GeM and NetVLAD used Adam, no weight decay and margin 0.5; the paper-inspired
SALAD configuration used AdamW, weight decay `9.5e-9` and margin 1.25.

The checkpoint for each layer was selected by GSV-XS validation R@1 before
running the tests. The test sets were SF-XS, Tokyo-XS, and the five SVOX
conditions. Gallery images were ranked by cosine similarity, and a match
within 25 m of the query counted as positive. Two frozen ImageNet GAP
baselines were also evaluated.

## Training and validation

All recall and loss values below were cross-checked against the
[terminal log](../log/selected-aggregation-20261229.log) and per-layer
training histories. Recall is in percent; changes in recall are in
percentage points (pp).

| Layer | Mean train loss, epoch 1 → 20 | Val. R@1, e1 | e6 | e10 | e15 | e20 | Best val. R@1 (epoch) | Δ e6 to best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GAP | 0.0569 → 0.0427 | 64.89 | 73.11 | 74.90 | 76.03 | 76.85 | 76.85 (20) | +3.74 |
| GeM | 0.0559 → 0.0424 | 68.33 | 76.45 | 77.26 | 78.53 | 79.09 | **79.09 (20)** | +2.64 |
| NetVLAD | 0.0620 → 0.0434 | 66.74 | 73.53 | 74.85 | 75.53 | 75.79 | 76.41 (19) | +2.88 |
| SALAD | 0.3595 → 0.2600 | 66.94 | 72.62 | 74.26 | 74.54 | 75.51 | 76.13 (18) | +3.51 |

GeM led validation R@1 at every epoch; at its selected checkpoint,
R@5/R@10/R@20 were 89.35/91.92/93.92. All four models improved beyond
epoch 6. NetVLAD and SALAD finished 0.62 pp below their respective peaks even
as train loss kept falling. This late dip is not enough to establish
overfitting from one run. SALAD's loss is not directly comparable in
magnitude because its margin differs. As a secondary training diagnostic,
mean negative-pair cosine similarity fell for every layer while positive-pair
similarity stayed high or increased. For GeM the negative mean went from
0.923 to 0.870, while the positive mean went from 0.969 to 0.973; this
describes the training batches, not transfer to unseen data.

## Held-out test results

The primary transfer metric is the unweighted mean of the seven test
conditions' R@1 values. It gives each condition equal weight, so SVOX
contributes five of the seven terms. All figures below are calculated from
the [evaluation JSON](../artifacts/selected_aggregation_training/evaluation/results.json).

| Model | Dim. | SF-XS | Tokyo-XS | Snow | Rain | Sun | Night | Overcast | Mean R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen GAP (conv4) | 256 | 9.90 | 25.71 | 2.87 | 1.92 | 1.41 | 0.12 | 4.24 | 6.60 |
| Frozen GAP (conv5) | 512 | 9.90 | 16.83 | 3.91 | 3.63 | 2.34 | 0.73 | 7.00 | 6.33 |
| GAP | 256 | 27.60 | 41.27 | 71.72 | 56.78 | 37.47 | 1.34 | 75.80 | 44.57 |
| GeM | 256 | **31.10** | **42.22** | **73.45** | **62.54** | **41.92** | 2.31 | **81.08** | **47.80** |
| NetVLAD | 16,384 | 26.30 | 39.68 | 69.08 | 51.87 | 33.02 | **6.56** | 76.49 | 43.29 |
| SALAD | 8,448 | 25.60 | 34.60 | 62.18 | 52.93 | 27.40 | 1.22 | 72.48 | 39.49 |

| Fine-tuned model | Mean R@5 | Mean R@10 | Mean R@20 | R@1, equal weight per dataset | R@1, weighted by query count |
|---|---:|---:|---:|---:|---:|
| GAP | 58.74 | 64.50 | 70.22 | 39.16 | 45.04 |
| GeM | **60.67** | **67.20** | **72.31** | **41.86** | **48.55** |
| NetVLAD | 59.11 | 65.98 | 72.22 | 37.79 | 43.70 |
| SALAD | 55.69 | 61.91 | 67.85 | 34.48 | 40.17 |

The equal-dataset calculation averages SF-XS, Tokyo-XS and the mean of the
five SVOX conditions, giving SVOX one third of the weight. The query-weighted
column uses the reported query counts and rounded per-condition scores.
As in the evaluator, the denominator includes queries with no positive
gallery match (34 of 1,000 on SF-XS; none on the other conditions).

## Interpretation and recommendation

- **GeM is the best default.** It leads fine-tuned GAP by 3.23 pp in mean
  test R@1 at the same descriptor size, and stays first under both
  alternative weighting schemes. Its advantage at R@20 is much smaller:
  only 0.09 pp over NetVLAD in the seven-condition mean.
- **NetVLAD handles night best, although absolute recall remains low.**
  On SVOX night it scores 6.56% R@1 and 34.14% R@20, versus GeM's 2.31%
  and 18.47%. It also beats GeM on Tokyo-XS at R@5, R@10 and R@20, though
  not at R@1. If the criterion is maximizing the minimum R@1 across the
  seven conditions, NetVLAD wins. Its descriptor is 64 times wider than GeM's.
- **Validation alone does not capture domain shift.** NetVLAD and SALAD
  differ by only 0.28 pp in best GSV-XS validation R@1 but by 3.80 pp in
  mean test R@1. SALAD ranks last among the fine-tuned models in mean test
  R@1 despite improving with longer training. SVOX night is the hardest
  condition for every model.

These are comparisons of trained configurations, not isolated effects of the
aggregation layers. The study uses one training seed and one set of test
benchmarks, so small differences should not be treated as conclusive. The
test results describe transfer for the already-selected checkpoints; they
should not be used to retune them.
