# Local experiments with PowerShell

These scripts are the equivalents of the jobs in `slurm/`. They require Windows,
a working NVIDIA driver, and a Python environment with the project installed and
a CUDA-enabled build of PyTorch. Follow the [project setup](../README.md) and the
[official PyTorch instructions](https://pytorch.org/get-started/locally/) to
install a PyTorch version with compatible CUDA support. Activate the environment
before running the scripts; `python` must refer to that environment.
The scripts check that PyTorch detects CUDA and stop if it is unavailable.

## Create the environment with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
make sure the NVIDIA driver is up to date. From the repository root:

```powershell
.\powershell\create_venv.ps1
.\.venv\Scripts\Activate.ps1
python download_datasets.py --data-root data
```

The script creates `.venv` with Python 3.11, installs the project and its
dependencies with `uv pip install --torch-backend auto --editable .`, and checks
CUDA availability. The PyTorch backend is selected based on the NVIDIA driver.
It requires a version of uv that supports `--torch-backend`; it does not
overwrite an existing environment. To select another Python version compatible
with the project, use `-PythonVersion "3.12"`. Activation remains a separate
command so that it takes effect in the current PowerShell session.

## Run the experiments

Download the datasets as described in the main README. From the repository root,
in PowerShell, run the desired experiments one at a time:

```powershell
.\powershell\train_avg_full_cosine.ps1
.\powershell\train_avg_conv4_cosine.ps1
.\powershell\train_avg_full_euclidean.ps1
.\powershell\train_avg_conv4_euclidean.ps1
```

Once the cosine `conv4` run has created `split.json`, validate the frozen
baseline on the same split:

```powershell
.\powershell\evaluate_avg_frozen.ps1
```

To train and evaluate the cosine `conv4` negative-mining experiment:

```powershell
.\powershell\train_avg_conv4_cosine_mining.ps1
```

It selects up to five hard negatives per image after excluding images within
25 metres, saves to `artifacts/resnet18_avg_conv4_cosine_topk`, and resumes
only a compatible `last.pt` from that directory. After successful training,
it evaluates `best.pt` and the frozen baseline on the test benchmarks, saving
reports in the run's `results` directory. Use `-HardNegatives` and
`-ExclusionMeters` to change the mining settings; resume requires the same
settings. Other batch and worker parameters are the same as the standard
training script.

The scripts also work from other directories when invoked by their path.
They use the same parameters, directories under `artifacts`, automatic resume
from `last.pt`, and evaluation of `best.pt` as the SLURM jobs. Output and errors
are displayed in the terminal; there are no SLURM queues, time limits, or logs.

To accommodate the laptop's memory and CPUs, you can adjust the parameters
(defaults: 32 places per training batch, 64 images per evaluation batch,
8 workers):

```powershell
.\powershell\train_avg_conv4_cosine.ps1 -BatchSize 8 -EvalBatchSize 16 -NumWorkers 0
.\powershell\evaluate_avg_frozen.ps1 -EvalBatchSize 16 -NumWorkers 0
```

Changing the training batch size changes the experiment and may prevent
resuming from a checkpoint created with a different batch size. Use the same
training settings for consistent comparisons. To select a specific interpreter,
pass `-Python "C:\path\python.exe"` to any of the experiment scripts.
If the PowerShell execution policy blocks the scripts, check its local
configuration or launch a single execution with
`powershell -ExecutionPolicy Bypass -File .\powershell\train_avg_conv4_cosine.ps1`.
