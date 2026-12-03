# SLURM jobs for GAP experiments

From the `where-am-i-vpr` directory, submit:

```bash
cd ADVML/where-am-i-vpr
sbatch slurm/train_avg_full.sbatch
sbatch slurm/train_avg_conv4.sbatch
sbatch slurm/evaluate_avg_frozen.sbatch
```

The jobs use one GPU from the `gpu_a40` partition, eight CPUs, 48 GB RAM, and a
4-hour walltime for 6-epoch training jobs (1 hour for frozen GAP evaluation).
Training jobs automatically resume from `last.pt` if it exists in their
output directory, and save validation-selected `best.pt` checkpoints under
`artifacts/`. After training, each job automatically evaluates `best.pt` on the
configured test sets and writes `results.json` and `results.md` in the same run
directory.

`evaluate_avg_frozen.sbatch` intentionally performs evaluation rather than
training: a frozen ResNet18 with Global Average Pooling has no trainable
parameters. It evaluates the required ImageNet-pretrained GAP baseline.

The `full` and `conv4` runs use the same seed, split configuration, batch
construction, loss and step budget so that their validation Recall@1 can be
compared directly.
