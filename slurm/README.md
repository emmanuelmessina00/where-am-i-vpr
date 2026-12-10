# SLURM jobs for GAP experiments

From the `where-am-i-vpr` directory, submit:

```bash
cd ADVML/where-am-i-vpr
sbatch slurm/train_avg_full.sbatch
sbatch slurm/train_avg_conv4.sbatch
```

Once the `conv4` job has written `artifacts/resnet18_avg_conv4/split.json`, submit:

```bash
sbatch slurm/evaluate_avg_frozen.sbatch
```

The jobs use one GPU from the `gpu_a40` partition, eight CPUs, 48 GB RAM, and a
4-hour walltime for 6-epoch training jobs (1 hour for frozen GAP validation).
Training jobs automatically resume from `last.pt` if it exists in their
output directory, and save validation-selected `best.pt` checkpoints under
`artifacts/`. After training, each job automatically evaluates `best.pt` on the
configured test sets and writes `results.json` and `results.md` in the same run
directory.

Auto-resume assumes a checkpoint from the current training code with the
same Euclidean margin (these jobs use the default `1.0`).

`evaluate_avg_frozen.sbatch` validates the ImageNet-pretrained GAP baseline
on GSV-XS with the `conv4` run's validation place IDs and seed. It runs
neither training nor test benchmarks and writes
`artifacts/resnet18_avg_frozen/frozen_validation.json`.

The `full` and `conv4` runs use the same seed, split configuration, batch
construction, loss and step budget so that their validation Recall@1 can be
compared directly.
