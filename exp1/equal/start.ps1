param([string]$Task='measure')
Set-Location (Split-Path $PSScriptRoot -Parent)
$proc=Start-Process -WindowStyle Hidden -FilePath (Resolve-Path .venv/Scripts/python.exe) -ArgumentList '-u',"equal/$Task.py" -RedirectStandardOutput (Join-Path (Get-Location) "equal/$Task.log") -RedirectStandardError (Join-Path (Get-Location) "equal/$Task.err") -PassThru
$proc.Id
