# SLURM jobs for GAP experiments

From the `where-am-i-vpr` directory, submit:

```bash
cd ADVML/where-am-i-vpr
# Cosine contrastive loss
sbatch slurm/train_avg_full_cosine.sbatch
sbatch slurm/train_avg_conv4_cosine.sbatch

# Euclidean contrastive loss
sbatch slurm/train_avg_full_euclidean.sbatch
sbatch slurm/train_avg_conv4_euclidean.sbatch
```

Once the cosine `conv4` job has written
`artifacts/resnet18_avg_conv4_cosine/split.json`, submit:

```bash
sbatch slurm/evaluate_avg_frozen.sbatch
```

The jobs use one GPU from the `gpu_a40` partition, eight CPUs, 48 GB RAM, and a
4-hour walltime for 10-epoch training jobs (1 hour for frozen GAP validation).
Training jobs automatically resume from `last.pt` if it exists in their
output directory, and save validation-selected `best.pt` checkpoints under
`artifacts/`. After training, each job automatically evaluates `best.pt` on the
configured test sets and writes `results.json` and `results.md` in the same run
directory.

Cosine jobs use `--loss cosine` with the default `--similarity-margin 0.5`;
Euclidean jobs use `--loss euclidean` with the default `--euclidean-margin 1.0`.
Each job writes to `artifacts/resnet18_avg_<backbone>_<loss>` and includes
the loss in its SLURM job name for the logs. Each job resumes only from
`last.pt` in its own directory and requires the same loss and margin.

`evaluate_avg_frozen.sbatch` validates the ImageNet-pretrained GAP baseline
on GSV-XS with the cosine `conv4` run's validation place IDs and seed. It runs
neither training nor test benchmarks and writes
`artifacts/resnet18_avg_frozen/frozen_validation.json`.

The training jobs use the same seed, split configuration, batch construction
and step budget, so their validation Recall@1 can be compared directly.

## Sequential hyperparameter search

From the repository root, with the Linux virtual environment in `.venv`
and GSV-XS in `data/gsv_xs/train`, submit:

```bash
mkdir -p log
sbatch slurm/tune.sbatch
```

The tuning job runs all 26 GAP trials sequentially on one A40 GPU without test
benchmark evaluation. It writes the trial artifacts and final `report.md`
to `artifacts/tuning_<job-id>/`. Logs go to `log/vpr-gap-tune_<job-id>.out`
and `log/vpr-gap-tune_<job-id>.err`.

The requested walltime is four days. Check the partition and account limits
before submitting; override the request with `sbatch --time=...` if needed.
Allow enough time for the whole sweep: it does not resume a previous job.
