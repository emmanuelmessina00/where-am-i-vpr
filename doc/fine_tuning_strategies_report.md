# Sequential hyperparameter search

ResNet18 + GAP, Euclidean loss, top-k mining. Trials are ranked by best validation Recall@1 (%).

| Trial | Fine-tuning | Stage | LR | K | Euclidean margin | Augmentation | Best val R@1 (%) | Best epoch |
|---|---|---|---:|---:|---:|---|---:|---:|
| [01-conv4-baseline](01-conv4-baseline/training_history.json) | conv4 | baseline | 0.0001 | 5 | 1.0 | yes | 34.0700 | 6 |
| [02-conv4-learning-rate](02-conv4-learning-rate/training_history.json) | conv4 | learning-rate | 0.0003 | 5 | 1.0 | yes | 38.0300 | 6 |
| [03-conv4-learning-rate](03-conv4-learning-rate/training_history.json) | conv4 | learning-rate | 0.001 | 5 | 1.0 | yes | 43.6900 | 6 |
| [04-conv4-learning-rate](04-conv4-learning-rate/training_history.json) | conv4 | learning-rate | 0.003 | 5 | 1.0 | yes | 47.5300 | 6 |
| [05-conv4-learning-rate](05-conv4-learning-rate/training_history.json) | conv4 | learning-rate | 0.01 | 5 | 1.0 | yes | 50.9000 | 6 |
| [06-conv4-learning-rate](06-conv4-learning-rate/training_history.json) | conv4 | learning-rate | 0.03 | 5 | 1.0 | yes | 54.7800 | 6 |
| [07-conv4-hard-negatives](07-conv4-hard-negatives/training_history.json) | conv4 | hard-negatives | 0.03 | 1 | 1.0 | yes | 62.6100 | 6 |
| [08-conv4-hard-negatives](08-conv4-hard-negatives/training_history.json) | conv4 | hard-negatives | 0.03 | 3 | 1.0 | yes | 58.4400 | 6 |
| [09-conv4-hard-negatives](09-conv4-hard-negatives/training_history.json) | conv4 | hard-negatives | 0.03 | 10 | 1.0 | yes | 48.9000 | 6 |
| [10-conv4-euclidean-margin](10-conv4-euclidean-margin/training_history.json) | conv4 | euclidean-margin | 0.03 | 1 | 0.5 | yes | 57.8900 | 6 |
| [11-conv4-euclidean-margin](11-conv4-euclidean-margin/training_history.json) | conv4 | euclidean-margin | 0.03 | 1 | 0.75 | yes | 61.6400 | 6 |
| [12-conv4-euclidean-margin](12-conv4-euclidean-margin/training_history.json) | conv4 | euclidean-margin | 0.03 | 1 | 1.25 | yes | 63.9900 | 6 |
| [13-conv4-data-augmentation](13-conv4-data-augmentation/training_history.json) | conv4 | data-augmentation | 0.03 | 1 | 1.25 | no | 65.8500 | 6 |
| [14-full-baseline](14-full-baseline/training_history.json) | full | baseline | 0.0001 | 5 | 1.0 | yes | 34.6500 | 6 |
| [15-full-learning-rate](15-full-learning-rate/training_history.json) | full | learning-rate | 0.0003 | 5 | 1.0 | yes | 41.1100 | 6 |
| [16-full-learning-rate](16-full-learning-rate/training_history.json) | full | learning-rate | 0.001 | 5 | 1.0 | yes | 48.6200 | 6 |
| [17-full-learning-rate](17-full-learning-rate/training_history.json) | full | learning-rate | 0.003 | 5 | 1.0 | yes | 49.9900 | 6 |
| [18-full-learning-rate](18-full-learning-rate/training_history.json) | full | learning-rate | 0.01 | 5 | 1.0 | yes | 52.7900 | 6 |
| [19-full-learning-rate](19-full-learning-rate/training_history.json) | full | learning-rate | 0.03 | 5 | 1.0 | yes | 56.2300 | 6 |
| [20-full-hard-negatives](20-full-hard-negatives/training_history.json) | full | hard-negatives | 0.03 | 1 | 1.0 | yes | 64.1000 | 5 |
| [21-full-hard-negatives](21-full-hard-negatives/training_history.json) | full | hard-negatives | 0.03 | 3 | 1.0 | yes | 59.7700 | 6 |
| [22-full-hard-negatives](22-full-hard-negatives/training_history.json) | full | hard-negatives | 0.03 | 10 | 1.0 | yes | 49.8200 | 6 |
| [23-full-euclidean-margin](23-full-euclidean-margin/training_history.json) | full | euclidean-margin | 0.03 | 1 | 0.5 | yes | 60.9300 | 6 |
| [24-full-euclidean-margin](24-full-euclidean-margin/training_history.json) | full | euclidean-margin | 0.03 | 1 | 0.75 | yes | 62.7300 | 6 |
| [25-full-euclidean-margin](25-full-euclidean-margin/training_history.json) | full | euclidean-margin | 0.03 | 1 | 1.25 | yes | 66.0500 | 6 |
| [26-full-data-augmentation](26-full-data-augmentation/training_history.json) | full | data-augmentation | 0.03 | 1 | 1.25 | no | 67.4300 | 6 |

## Winning configurations

- **conv4**: `13-conv4-data-augmentation` (65.8500% at epoch 6). [Best checkpoint](13-conv4-data-augmentation/best.pt)
- **full**: `26-full-data-augmentation` (67.4300% at epoch 6). [Best checkpoint](26-full-data-augmentation/best.pt)
