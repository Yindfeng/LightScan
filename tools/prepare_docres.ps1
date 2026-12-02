<#
.SYNOPSIS
Build DocRes's compressed ONNX model in a separate conversion environment.
.EXAMPLE
.\tools\prepare_docres.ps1 -Python 'C:\Python312\python.exe' -OutputRoot 'D:\LightScan-model-build'
.NOTES
Downloads pinned sources and CPU conversion dependencies. Only OutputRoot is
written; the application's Python environment and assets are not modified.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputRoot,
    [string]$Python = 'python',
    [switch]$IncludeInt8
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Invoke-Checked {
    param([string]$Executable, [string[]]$StepArguments)
    & $Executable @StepArguments
    if ($LASTEXITCODE -ne 0) {
        throw ('Command failed with exit code {0}: {1}' -f $LASTEXITCODE, $Executable)
    }
}

function Get-VerifiedSource {
    param([string]$Name, [object]$Entry, [string]$Directory)
    if ($null -eq $Entry -or $Entry.sha256 -notmatch '^[0-9a-fA-F]{64}$') {
        throw "Missing source or invalid SHA256 in manifest: $Name"
    }
    $sourceUri = [Uri]$Entry.url
    if ($sourceUri.Scheme -ne 'https') { throw "Source URL must use HTTPS: $Name" }
    $destination = Join-Path $Directory $Name
    if (Test-Path -LiteralPath $destination -PathType Leaf) {
        $existingHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash
        $existingSize = (Get-Item -LiteralPath $destination).Length
        if ($existingHash -eq $Entry.sha256 -and $existingSize -eq [long]$Entry.bytes) {
            Write-Host "Verified existing source: $Name"
            return
        }
    }
    $partial = "$destination.download-$([Guid]::NewGuid().ToString('N'))"
    try {
        Write-Host "Downloading source: $Name"
        Invoke-WebRequest -Uri $sourceUri.AbsoluteUri -OutFile $partial -UseBasicParsing -TimeoutSec 300
        $actualHash = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash
        $actualSize = (Get-Item -LiteralPath $partial).Length
        if ($actualHash -ne $Entry.sha256 -or $actualSize -ne [long]$Entry.bytes) {
            throw "Downloaded source size or SHA256 mismatch: $Name"
        }
        Move-Item -LiteralPath $partial -Destination $destination -Force
        Write-Host "Verified downloaded source: $Name"
    }
    finally {
        if (Test-Path -LiteralPath $partial -PathType Leaf) {
            Remove-Item -LiteralPath $partial -Force
        }
    }
}

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $repositoryRoot 'validation\docres-sources.json'
$converterPath = Join-Path $PSScriptRoot 'convert_docres.py'
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$buildRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)
if (Test-Path -LiteralPath $buildRoot -PathType Leaf) {
    throw 'OutputRoot must be a directory, not a file.'
}
New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null
$buildRoot = (Get-Item -LiteralPath $buildRoot).FullName
$environmentRoot = Join-Path $buildRoot 'conversion-venv'
$conversionPython = Join-Path $environmentRoot 'Scripts\python.exe'
$pipCache = Join-Path $buildRoot 'pip-cache'

# A dedicated venv keeps build-only PyTorch/ONNX packages out of the application.
Invoke-Checked $Python @('-c', "import sys; assert sys.version_info[:2] == (3, 12), 'Use a Python 3.12 executable with -Python'")
if (-not (Test-Path -LiteralPath $conversionPython -PathType Leaf)) {
    Invoke-Checked $Python @('-m', 'venv', $environmentRoot)
}
Invoke-Checked $conversionPython @('-c', "import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 12), 'Expected an isolated Python 3.12 venv'")
Invoke-Checked $conversionPython @('-m', 'pip', '--require-virtualenv', '--cache-dir', $pipCache,
    'install', '--disable-pip-version-check', 'torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cpu')
Invoke-Checked $conversionPython @('-m', 'pip', '--require-virtualenv', '--cache-dir', $pipCache,
    'install', '--disable-pip-version-check', 'numpy==2.2.6', 'onnx==1.18.0', 'einops==0.8.1')

[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
foreach ($sourceName in @('restormer_arch.py', 'docres.pkl')) {
    $sourceEntry = $manifest.files.PSObject.Properties[$sourceName].Value
    Get-VerifiedSource -Name $sourceName -Entry $sourceEntry -Directory $buildRoot
}
$conversionArguments = @($converterPath, '--work-dir', $buildRoot, '--manifest', $manifestPath)
if ($IncludeInt8) { $conversionArguments += '--int8' }
Invoke-Checked $conversionPython $conversionArguments
Write-Host "Prepared model: $(Join-Path $buildRoot 'restoration.onnx.gz')"
