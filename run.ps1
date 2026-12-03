# Windows entry point: runs run.sh with Git Bash. Same commands:
#   .\run.ps1 up | down | status | check | logs | test | train | k8s | k8s-status | k8s-down
$bash = @("$env:ProgramFiles\Git\bin\bash.exe", "${env:ProgramFiles(x86)}\Git\bin\bash.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $bash) { Write-Error "Git Bash not found: install Git for Windows, or run run.sh from WSL"; exit 1 }
& $bash "$PSScriptRoot/run.sh" @args
exit $LASTEXITCODE
