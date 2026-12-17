# Google Colab runs from the terminal

These scripts run the project on a Colab GPU with the
[Colab CLI](https://github.com/googlecolab/google-colab-cli), without a
notebook. The commands are the same `main.py` and `tune.py` commands used on the
cluster and on the local GPU; only the `./colab/run.sh` prefix changes.

## Requirements

- macOS or Linux (the Colab CLI does not support Windows);
- the CLI: `uv tool install google-colab-cli`. The first command opens the
  browser to sign in to Google.

## Start a session

From the repository root:

```bash
./colab/run.sh setup
```

This starts a T4 session named `vpr` (or reuses it if it is running), mounts
Google Drive and downloads the datasets. Approve the Drive access in the browser
with the same Google account used for Colab. Set `COLAB_GPU=L4` (or `A100`) to
request another GPU for a new session.

## Run an experiment

Only committed files are sent to Colab, so commit before running. The commit
hash is written at the top of every log. Pushing is not needed.

Quick check, a few steps only:

```bash
./colab/run.sh main.py --mode train --aggregation avg \
  --epochs 1 --steps-per-epoch 20 --num-workers 2 \
  --output-dir artifacts/colab_check
```

Best `full` configuration from [`doc/tune_report.md`](../doc/tune_report.md):

```bash
./colab/run.sh main.py --mode train \
  --aggregation avg \
  --backbone-training full \
  --loss euclidean \
  --euclidean-margin 1.25 \
  --negative-mining topk \
  --hard-negatives 1 \
  --learning-rate 0.03 \
  --no-data-augmentation \
  --epochs 6 \
  --num-workers 2 \
  --output-dir artifacts/colab_avg_full_tuned
```

Evaluate it on the test sets:

```bash
./colab/run.sh main.py --mode evaluate \
  --checkpoint artifacts/colab_avg_full_tuned/best.pt \
  --num-workers 2 \
  --output-dir artifacts/colab_avg_full_tuned
```

The standard T4 machine has two CPUs, hence `--num-workers 2`.

## Results

| Path in the commands | Location |
|---|---|
| `artifacts/`, `log/` | Google Drive, `My Drive/where-am-i-vpr/`; kept after the session ends |
| `data/` | disk of the Colab machine; `setup` downloads it again in a new session |

To copy a result file to the local machine:

```bash
mkdir -p artifacts/colab_avg_full_tuned
colab download -s vpr \
  content/where-am-i-vpr/artifacts/colab_avg_full_tuned/training_history.json \
  artifacts/colab_avg_full_tuned/training_history.json
```

## Disconnections, cancelling and resuming

- Ctrl-C, closing the terminal or losing the connection does **not** stop a run:
  it continues on Colab. Print its latest output with `./colab/run.sh log`.
- A second command waits until the current run has finished.
- To cancel the current run, use `colab restart-kernel -s vpr`.
- If the session is lost, run `./colab/run.sh setup` again and repeat the training
  command with `--resume artifacts/<run>/last.pt`.

## Stop the session

```bash
./colab/run.sh stop
```

An active session uses compute units even when idle. `stop` waits for the current
run, writes pending files to Drive and releases the machine. Check the balance
with `colab usage` and the active sessions with `colab sessions`.
