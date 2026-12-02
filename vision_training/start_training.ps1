$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$TrainLauncher = Join-Path $ScriptDir "start_training.py"

if (Test-Path $VenvPython) {
    & $VenvPython $TrainLauncher @args
} else {
    & python $TrainLauncher @args
}
exit $LASTEXITCODE
