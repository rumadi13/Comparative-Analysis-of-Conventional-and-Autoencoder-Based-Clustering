# Reproduce the full study on Windows (PowerShell).
#   .\scripts\run_all.ps1                                # paper configuration, data in .\data (or $env:HCCLUST_DATA_ROOT)
#   .\scripts\run_all.ps1 -Config configs/quick.yaml     # smoke test (about 30 min)
#   .\scripts\run_all.ps1 -DataRoot "D:/data"            # folder with F3_Demo_2023.zip, Penobscot.zip, "volve dataset"
param(
    [string]$Config = "configs/default.yaml",
    [string]$DataRoot = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = Join-Path $root "src"
$env:PYTHONWARNINGS = "ignore"
if ($DataRoot -ne "") { $env:HCCLUST_DATA_ROOT = $DataRoot }

python -m hcclust inspect --config $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m pytest tests -p no:cacheprovider
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m hcclust run --config $Config
exit $LASTEXITCODE
