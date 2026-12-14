param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("train", "validate-frozen")]
    [string]$Mode,
    [ValidateSet("full", "conv4")]
    [string]$Backbone = "conv4",
    [ValidateSet("cosine", "euclidean")]
    [string]$Loss = "cosine",
    [ValidateRange(0, 2147483647)]
    [int]$NumWorkers = 8,
    [ValidateRange(1, 2147483647)]
    [int]$BatchSize = 32,
    [ValidateRange(1, 2147483647)]
    [int]$EvalBatchSize = 64,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$projectDir = Split-Path -Parent $PSScriptRoot
Push-Location $projectDir
try {
    if ($Mode -eq "validate-frozen") {
        $split = "artifacts\resnet18_avg_conv4_cosine\split.json"
        if (-not (Test-Path -LiteralPath $split -PathType Leaf)) {
            throw "$split is missing. Run powershell\train_avg_conv4_cosine.ps1 first."
        }
    }

    & $Python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Python could not use CUDA. Check the active environment, PyTorch installation, and NVIDIA driver."
    }

    if ($Mode -eq "validate-frozen") {
        & $Python -u main.py --mode validate-frozen `
            --train-dir data\gsv_xs\train `
            --split $split `
            --output-dir artifacts\resnet18_avg_frozen `
            --eval-batch-size $EvalBatchSize `
            --num-workers $NumWorkers
        if ($LASTEXITCODE -ne 0) {
            throw "Frozen baseline validation failed with exit code $LASTEXITCODE."
        }
        return
    }

    $outputDir = "artifacts\resnet18_avg_${Backbone}_${Loss}"
    $resumeArgs = @()
    $lastCheckpoint = Join-Path $outputDir "last.pt"
    if (Test-Path -LiteralPath $lastCheckpoint -PathType Leaf) {
        $resumeArgs = @("--resume", $lastCheckpoint)
    }

    & $Python -u main.py --mode train `
        --loss $Loss `
        --aggregation avg `
        --backbone-training $Backbone `
        --train-dir data\gsv_xs\train `
        --output-dir $outputDir `
        --epochs 6 `
        --steps-per-epoch 1000 `
        --batch-size $BatchSize `
        --images-per-place 4 `
        --val-fraction 0.1 `
        --eval-batch-size $EvalBatchSize `
        --num-workers $NumWorkers `
        --seed 42 `
        @resumeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Training failed with exit code $LASTEXITCODE; evaluation was not started."
    }

    & $Python -u main.py --mode evaluate `
        --data-root data `
        --checkpoint (Join-Path $outputDir "best.pt") `
        --output-dir $outputDir `
        --eval-batch-size $EvalBatchSize `
        --num-workers $NumWorkers `
        --seed 42
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
