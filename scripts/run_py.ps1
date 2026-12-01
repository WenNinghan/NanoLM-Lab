# Wrapper script to invoke the dedicated PyTorch environment while redirecting
# all caches and temp files away from C:\ to D:\AntigravityWork\.

$env:HF_HOME = "D:\AntigravityWork\.cache\huggingface"
$env:HF_HUB_CACHE = "D:\AntigravityWork\.cache\huggingface\hub"
$env:TORCH_HOME = "D:\AntigravityWork\.cache\torch"
$env:PIP_CACHE_DIR = "D:\AntigravityWork\.cache\pip"
$env:TMP = "D:\AntigravityWork\.tmp"
$env:TEMP = "D:\AntigravityWork\.tmp"
$env:PYTHONPATH = "G:\AI项目\NanoLM-Lab"
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

$PyExe = "D:\Anaconda\envs\pytorch\python.exe"
if (-not (Test-Path $PyExe)) {
    Write-Error "Python interpreter not found at $PyExe"
    exit 1
}

& $PyExe @args
exit $LASTEXITCODE
