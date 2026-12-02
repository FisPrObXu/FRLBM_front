param([Parameter(Mandatory)][string]$Project)

$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $root "Start_FRReact.cmd") --project $Project
exit $LASTEXITCODE
