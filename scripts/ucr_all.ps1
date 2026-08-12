# Windows equivalent of ucr_4.sh + ucr_8.sh + ucr_16.sh.
# Run from the repository root:  .\scripts\ucr_all.ps1
$ErrorActionPreference = "Stop"
foreach ($bs in 4, 8, 16) {
    foreach ($ds in "ArrowHead", "GunPoint", "Coffee", "ECG200") {
        Write-Host "=== $ds  batch-size=$bs ===" -ForegroundColor Cyan
        python -u train.py $ds UCR --loader UCR --batch-size $bs --repr-dims 320 --max-threads 8 --seed 42 --eval
    }
}
