param([Parameter(Mandatory)][string]$Project)

$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $root "Start_CTPro.cmd") --project $Project
exit $LASTEXITCODE
