param(
    [int]$NumWorkers = 8,
    [int]$BatchSize = 32,
    [int]$EvalBatchSize = 64,
    [string]$Python = "python"
)

& "$PSScriptRoot\run_experiment.ps1" -Mode train -Backbone conv4 -Loss euclidean @PSBoundParameters
