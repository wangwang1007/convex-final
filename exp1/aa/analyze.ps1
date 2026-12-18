$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = ".\.venv\Scripts\python.exe"
& $python aa/stats.py *> aa/stats.log
if ($LASTEXITCODE -ne 0) {throw 'stats.py failed'}
& $python -u aa/replay.py *> aa/replay.log
if ($LASTEXITCODE -ne 0) {throw 'replay.py failed'}
& $python aa/plot.py *> aa/plot.log
if ($LASTEXITCODE -ne 0) {throw 'plot.py failed'}
