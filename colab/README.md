# Google Colab runs from the terminal

These scripts run the project on a Colab GPU with the
[Colab CLI](https://github.com/googlecolab/google-colab-cli), without a
notebook. The commands are the same `main.py` and `tune.py` commands used on the
cluster and on the local GPU; only the `./colab/run.sh` prefix changes.

## Requirements

- macOS or Linux (the Colab CLI does not support Windows);
- the CLI: `uv tool install google-colab-cli`. The first command opens the
  browser to sign in to Google.

## Store the datasets on Google Drive (once)

The dataset archives are kept on Google Drive in
`My Drive/where-am-i-vpr/datasets/`, so they are downloaded only once. This needs
about 10.4 GB of free Drive space. In a temporary notebook on
[colab.research.google.com](https://colab.research.google.com) (no GPU needed),
run this cell and wait for `Done`:

```python
from google.colab import drive
drive.mount('/content/drive')

import shutil, zipfile
from pathlib import Path
import gdown

TARGET = Path('/content/drive/MyDrive/where-am-i-vpr/datasets')
FILES = {  # name: (official Drive file ID, size in bytes)
    'tokyo_xs.zip': ('15QB3VNKj93027UAQWv7pzFQO1JDCdZj2', 141384557),
    'sf_xs.zip':    ('1tQqEyt3go3vMh4fj_LZrRcahoTbzzH-y', 1027728254),
    'svox.zip':     ('16iuk8voW65GaywNUQlWAbDt6HZzAJ_t9', 3506974311),
    'gsv_xs.zip':   ('1q7usSe9_5xV5zTfN-1In4DlmF5ReyU_A', 5674511837),
}

TARGET.mkdir(parents=True, exist_ok=True)
for name, (file_id, size) in FILES.items():
    saved = TARGET / name
    if saved.is_file() and saved.stat().st_size == size:
        print(f'{name}: already in Drive')
        continue
    local = Path('/content') / name
    gdown.download(id=file_id, output=str(local))
    if not zipfile.is_zipfile(local) or local.stat().st_size != size:
        raise RuntimeError(f'{name}: wrong or incomplete download, run the cell again')
    shutil.copy(local, saved)
    local.unlink()
    print(f'{name}: saved to Drive')

drive.flush_and_unmount()  # wait until everything is uploaded
print('Done')
```

## Start a session

From the repository root:

```bash
./colab/run.sh setup
```

This starts a T4 session named `vpr` (or reuses it if it is running), mounts
Google Drive and unpacks the datasets from Drive to the Colab machine, because
reading hundreds of thousands of images through the Drive mount is slow. Approve
the Drive access in the browser with the same Google account used for Colab. Set
`COLAB_GPU=L4` (or `A100`) to request another GPU for a new session.

Only the folders used by the experiments (`EXPECTED_PATHS` in
`download_datasets.py`) are unpacked. The SVOX training images, needed only for
the uncertainty extension, are not. Run `setup` once per session, then run as
many experiments as needed.

## Run an experiment

Only committed files are sent to Colab, so commit before running. The commit
hash is written at the top of every log. Pushing is not needed.

Quick check, a few steps only:

```bash
./colab/run.sh main.py --mode train --aggregation avg \
  --epochs 1 --steps-per-epoch 20 --num-workers 2 \
  --output-dir artifacts/colab_check
```

Best `full` configuration from [`doc/adam_geo_search.md`](../doc/adam_geo_search.md):

```bash
./colab/run.sh main.py --mode train \
  --aggregation avg \
  --backbone-training full \
  --loss euclidean \
  --euclidean-margin 1.25 \
  --negative-mining topk \
  --hard-negatives 1 \
  --learning-rate 1e-4 \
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
| `data/` | disk of the Colab machine; `setup` unpacks it again from Drive in a new session |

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
