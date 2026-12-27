param(
    [int]$NumWorkers = 8,
    [int]$EvalBatchSize = 64,
    [string]$Python = "python"
)

& "$PSScriptRoot\run_experiment.ps1" -Mode validate-frozen @PSBoundParameters
