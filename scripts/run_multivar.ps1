# Multivariate forecasting runs, executed sequentially.
# Launched detached so it survives a terminal/session restart:
#   Start-Process powershell -ArgumentList "-File","scripts\run_multivar.ps1" -WindowStyle Hidden
Set-Location (Split-Path $PSScriptRoot -Parent)
foreach ($ds in "ETTh1", "ETTh2", "ETTm1") {
    if (Test-Path "results\raw\fc_${ds}_multivar.json") {
        Write-Output "skip $ds (already done)"
        continue
    }
    Write-Output "=== $ds multivariate ==="
    python -u train.py $ds forecast_multivar --loader forecast_csv `
        --batch-size 8 --repr-dims 320 --max-threads 8 --seed 42 --eval `
        --result-json "results/raw/fc_${ds}_multivar.json" `
        1>"results\raw\${ds}_multivar.log" 2>"results\raw\${ds}_multivar.err"
    Write-Output "$ds exit=$LASTEXITCODE"
}
Write-Output "ALL MULTIVARIATE RUNS COMPLETE"
