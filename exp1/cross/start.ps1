Set-Location (Split-Path $PSScriptRoot -Parent)
$proc=Start-Process -WindowStyle Hidden -FilePath (Resolve-Path .venv/Scripts/python.exe) -ArgumentList '-u','cross/benchmark.py' -RedirectStandardOutput (Join-Path (Get-Location) "cross/progress.log") -RedirectStandardError (Join-Path (Get-Location) "cross/error.log") -PassThru
$proc.Id
