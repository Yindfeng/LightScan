param(
    [string]$Python = "python",
    [string]$BuildRoot = (Join-Path $PSScriptRoot "build"),
    [string]$DistRoot = (Join-Path $PSScriptRoot "dist")
)
$ErrorActionPreference = "Stop"
& $Python -m PyInstaller --noconfirm --workpath $BuildRoot --distpath $DistRoot (Join-Path $PSScriptRoot "LightScan.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
& $Python (Join-Path $PSScriptRoot "package_release.py") $DistRoot
if ($LASTEXITCODE -ne 0) { throw "Release archive creation failed." }

