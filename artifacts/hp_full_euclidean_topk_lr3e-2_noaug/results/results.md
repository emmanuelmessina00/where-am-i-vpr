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
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2_noaug/best.pt) | AVG | 256 | SF-XS | test | 13.90 | 26.70 | 31.80 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2_noaug/best.pt) | AVG | 256 | Tokyo-XS | test | 24.13 | 41.90 | 52.38 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2_noaug/best.pt) | AVG | 256 | SVOX | snow | 31.26 | 51.72 | 61.15 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2_noaug/best.pt) | AVG | 256 | SVOX | rain | 37.78 | 55.92 | 63.71 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2_noaug/best.pt) | AVG | 256 | SVOX | sun | 22.60 | 42.51 | 50.70 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2_noaug/best.pt) | AVG | 256 | SVOX | night | 0.00 | 0.12 | 0.24 |
| GSV-XS ResNet18 + AVG (full backbone, hp_full_euclidean_topk_lr3e-2_noaug/best.pt) | AVG | 256 | SVOX | overcast | 46.22 | 68.46 | 77.06 |
