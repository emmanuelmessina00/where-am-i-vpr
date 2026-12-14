param(
    [ValidateRange(0, 2147483647)]
    [int]$NumWorkers = 8,
    [ValidateRange(2, 2147483647)]
    [int]$BatchSize = 32,
    [ValidateRange(1, 2147483647)]
    [int]$EvalBatchSize = 64,
    [ValidateRange(1, 2147483647)]
    [int]$HardNegatives = 5,
    [ValidateRange(0, 10000000)]
    [double]$ExclusionMeters = 25,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$projectDir = Split-Path -Parent $PSScriptRoot
Push-Location $projectDir
try {
    & $Python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Python could not use CUDA. Check the environment, PyTorch installation, and NVIDIA driver."
    }

    $outputDir = "artifacts\resnet18_avg_conv4_cosine_topk"
    $resumeArgs = @()
    $lastCheckpoint = Join-Path $outputDir "last.pt"
    if (Test-Path -LiteralPath $lastCheckpoint -PathType Leaf) {
        $resumeArgs = @("--resume", $lastCheckpoint)
    }
    $distance = $ExclusionMeters.ToString([System.Globalization.CultureInfo]::InvariantCulture)
    & $Python -u main.py --mode train `
        --loss cosine `
        --aggregation avg `
        --backbone-training conv4 `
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
        --negative-mining topk `
        --hard-negatives $HardNegatives `
        --negative-exclusion-meters $distance `
        @resumeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Training failed with exit code $LASTEXITCODE."
    }

    & $Python -u main.py --mode evaluate `
        --data-root data `
        --checkpoint (Join-Path $outputDir "best.pt") `
        --output-dir (Join-Path $outputDir "results") `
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
