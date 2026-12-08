# Portable PowerShell wrapper to run NanoLM-Lab scripts with project root on PYTHONPATH.
# Override interpreter via $env:NANOLM_PYTHON and optional cache root via $env:NANOLM_CACHE_ROOT.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$ProjectRoot;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = $ProjectRoot
}
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

if ($env:NANOLM_CACHE_ROOT) {
    $CacheRoot = $env:NANOLM_CACHE_ROOT
    if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $CacheRoot ".cache\huggingface" }
    if (-not $env:HF_HUB_CACHE) { $env:HF_HUB_CACHE = Join-Path $CacheRoot ".cache\huggingface\hub" }
    if (-not $env:TORCH_HOME) { $env:TORCH_HOME = Join-Path $CacheRoot ".cache\torch" }
    if (-not $env:PIP_CACHE_DIR) { $env:PIP_CACHE_DIR = Join-Path $CacheRoot ".cache\pip" }
    if (-not $env:MPLCONFIGDIR) { $env:MPLCONFIGDIR = Join-Path $CacheRoot ".cache\matplotlib" }
    if (-not $env:TMP) { $env:TMP = Join-Path $CacheRoot ".tmp" }
    if (-not $env:TEMP) { $env:TEMP = Join-Path $CacheRoot ".tmp" }
}

if ($env:NANOLM_PYTHON) {
    $PyExe = $env:NANOLM_PYTHON
} elseif ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $PyExe = Join-Path $env:CONDA_PREFIX "python.exe"
} else {
    $PyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($PyCmd) {
        $PyExe = $PyCmd.Source
    } else {
        Write-Error "Python interpreter not found. Set `$env:NANOLM_PYTHON or activate your environment."
        exit 1
    }
}

if (-not (Test-Path $PyExe)) {
    Write-Error "Python interpreter not found at $PyExe"
    exit 1
}

& $PyExe @args
exit $LASTEXITCODE
