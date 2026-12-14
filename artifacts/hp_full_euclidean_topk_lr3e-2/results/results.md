# Visual Place Recognition results

| Model | Aggregation | Dim. | Dataset | Subset | R@1 | R@5 | R@10 |
|---|---:|---:|---|---|---:|---:|---:|
| ImageNet ResNet18 + GAP | AVG | 256 | SF-XS | test | 9.90 | 20.40 | 24.90 |
| ImageNet ResNet18 + GAP | AVG | 256 | Tokyo-XS | test | 25.71 | 43.17 | 54.60 |
| ImageNet ResNet18 + GAP | AVG | 256 | SVOX | snow | 2.87 | 6.67 | 11.38 |
| ImageNet ResNet18 + GAP | AVG | 256 | SVOX | rain | 1.92 | 7.15 | 13.98 |
| ImageNet ResNet18 + GAP | AVG | 256 | SVOX | sun | 1.41 | 4.92 | 8.43 |
| ImageNet ResNet18 + GAP | AVG | 256 | SVOX | night | 0.12 | 0.12 | 0.97 |
| ImageNet ResNet18 + GAP | AVG | 256 | SVOX | overcast | 4.36 | 9.29 | 14.56 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2/best.pt) | AVG | 256 | SF-XS | test | 15.00 | 28.00 | 35.10 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2/best.pt) | AVG | 256 | Tokyo-XS | test | 25.40 | 47.30 | 58.41 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2/best.pt) | AVG | 256 | SVOX | snow | 34.02 | 54.83 | 62.64 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2/best.pt) | AVG | 256 | SVOX | rain | 38.53 | 57.74 | 64.57 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2/best.pt) | AVG | 256 | SVOX | sun | 24.47 | 42.62 | 50.35 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2/best.pt) | AVG | 256 | SVOX | night | 1.70 | 8.02 | 12.64 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2/best.pt) | AVG | 256 | SVOX | overcast | 45.53 | 66.17 | 72.36 |
