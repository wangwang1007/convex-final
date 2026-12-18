Set-Location (Split-Path $PSScriptRoot -Parent)
$proc=Start-Process -WindowStyle Hidden -FilePath (Resolve-Path .venv/Scripts/python.exe) -ArgumentList '-u','joint/compare.py' -RedirectStandardOutput (Join-Path (Get-Location) "joint/progress.log") -RedirectStandardError (Join-Path (Get-Location) "joint/error.log") -PassThru
$proc.Id
