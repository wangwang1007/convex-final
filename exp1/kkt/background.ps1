param([string]$task)
Set-Location (Split-Path $PSScriptRoot -Parent)
$proc=Start-Process -WindowStyle Hidden -FilePath (Resolve-Path .venv/Scripts/python.exe) -ArgumentList '-u',"kkt/$task.py" -RedirectStandardOutput (Join-Path (Get-Location) "kkt/$task.log") -RedirectStandardError (Join-Path (Get-Location) "kkt/$task.err") -PassThru
$proc.Id
