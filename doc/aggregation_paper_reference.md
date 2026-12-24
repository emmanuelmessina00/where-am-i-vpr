# Aggregation layers: paper and repository evidence

Scope: the PDFs in this directory and `contrastive-loss/`, and the corresponding
local repositories. "Uses" distinguishes a paper's own experiments from
comparisons to existing methods. Defaults are not evidence of an automated
hyperparameter search.

| Paper | Layers used or compared | Settings and repository evidence |
| --- | --- | --- |
| [NetVLAD](%5B2%5D.pdf), Section 5.1 and Appendix A | NetVLAD; max pooling baseline. | Uses **64 clusters** throughout, not a cluster-count sweep. The [official code](https://github.com/Relja/netvlad/blob/652dbe71aa45c691961ddd9f6cf902574e6bdc2f/addLayers.m#L43) also sets 64. Its [initialization](https://github.com/Relja/netvlad/blob/652dbe71aa45c691961ddd9f6cf902574e6bdc2f/getClusters.m#L17) targets 50,000 descriptors, up to 100 per image, from 500 images. |
| [Fine-tuning CNN Image Retrieval with No Human Annotation](%5B19%5D.pdf), Table 1 | Proposes and trains **GeM**; compares published NetVLAD results. | Shared exponent initialized at **p=3** and learned; the paper also tests a fixed p=3 and per-channel initial ranges [2, 5] and [2, 10]. These ranges are *different per-channel variants*, not a scalar search space. [GeM code](https://github.com/filipradenovic/cnnimageretrieval-pytorch/blob/1e66a417afa2247edde6d35f3a9a2a465778a3a8/cirtorch/layers/pooling.py#L35) defaults to p=3, epsilon=1e-6. |
| [Deep Visual Geo-localization Benchmark](%5B5%5D.pdf), Sections 4.1-4.2 | Experiments with **GeM and NetVLAD**. | [Repository defaults](https://github.com/gmberton/deep-visual-geo-localization-benchmark/blob/4af519437403171ec8196f884381a4b1d9d28210/parser.py#L47): NetVLAD 64 clusters; [GeM code](https://github.com/gmberton/deep-visual-geo-localization-benchmark/blob/4af519437403171ec8196f884381a4b1d9d28210/model/aggregation.py#L29): p=3, epsilon=1e-6. The code initializes NetVLAD from 50,000 descriptors (100 per image). No aggregation-parameter search was found in the repository. |
| [SALAD](%5B13%5D.pdf), Sections 4.1 and 4.3 | Proposes **SALAD**; reports trained GeM and NetVLAD baselines/ablations. | Main SALAD: **64 clusters, 128 cluster dimensions, 256 token dimensions, dropout 0.3**, hidden width 512. For the smaller variants, interpreting the descriptor labels' suffix as token dimension gives `(clusters, cluster_dim, token_dim)` of `(32, 64, 64)` and `(15, 32, 32)`. The latter's stated `512 + 32` label conflicts with `15*32 + 32 = 512`. [Training config](https://github.com/serizba/salad/blob/6aede13a3f6c25750bf7fde10209c06cb73060bb/main.py#L19) and [layer](https://github.com/serizba/salad/blob/6aede13a3f6c25750bf7fde10209c06cb73060bb/models/aggregators/salad.py#L66) confirm the main settings and 3 Sinkhorn iterations. The [GeM implementation](https://github.com/serizba/salad/blob/6aede13a3f6c25750bf7fde10209c06cb73060bb/models/aggregators/gem.py#L9) defaults to p=3; the main training script runs SALAD, not a parameter sweep. Baseline/ablation configurations are not all reproduced by that script. |
| [MegaLoc](%5B3%5D.pdf), Section 3.1 | Uses **SALAD**; compares NetVLAD, AP-GeM and SALAD models. | SALAD uses **64 clusters, 256 cluster dimensions, 256 token dimensions**, hidden width 512; a separate projection maps 16640 to 8448. The [model](https://github.com/gmberton/MegaLoc/blob/5fe0dd697c4a70ba3e23607f6716ab3c606b16db/megaloc_model.py#L405) confirms these values; its aggregator defaults to dropout 0.3 and 3 Sinkhorn iterations. No aggregation search is provided in this inference-oriented repository. |
| [Siamese Network of Deep Fisher-Vector Descriptors](contrastive-loss/51.pdf), Sections 3 and 4 | Uses Fisher vectors and sum/max pooling; **compares** published NetVLAD. | No GeM, NetVLAD or SALAD layer is trained as the paper's proposed method. No corresponding repository was identified among the supplied repositories. |
| [CNN Image Retrieval Learns from BoW](contrastive-loss/59.pdf), Sections 3 and 4 | Uses MAC/max pooling; **compares** published NetVLAD. | No GeM, NetVLAD or SALAD layer is trained as the paper's proposed method. The supplied GeM repository implements the later paper above, not evidence that this earlier MAC experiment used GeM. |
| [Fine-tuning CNN Image Retrieval](contrastive-loss/60.pdf) | Duplicate of `[19].pdf` (identical SHA-256). | See the GeM row above. |

[Project brief](project_4_VPR_AML2026.pdf) is an assignment, not a research
paper: it asks for GeM, NetVLAD and SALAD and validation-only model selection.

## Coverage in this project

All directly comparable scalar defaults and reported variant values above are
already present in [the search space](../tune.py): GeM p=3; NetVLAD clusters=64;
SALAD clusters 15/32/64, cluster dimensions 32/64/128/256, token dimensions
32/64/256, and dropout 0.3. No values needed adding.

This is a **sequential one-parameter-at-a-time search**, not a Cartesian grid:
individual values are visited, but the smaller SALAD tuples and the MegaLoc
tuple are not guaranteed to be evaluated together. GeM's exponent is trained
after initialization. NetVLAD's `--netvlad-init-images` samples *all* spatial
features per image with a 50,000-feature cap, unlike the references' 100 per
image; 500 images is therefore not an equivalent setting. Hidden width 512,
three Sinkhorn iterations and GeM epsilon 1e-6 are fixed rather than searched.
This project's SALAD substitutes a pooled CNN feature for the ViT global token
and does not implement MegaLoc's final projection; the cited architectures and
training data differ, so their values are reference points, not proven optima.
