param(
    [string]$CometRoot = "",
    [string]$PackageRoot = ""
)
$ErrorActionPreference = "Stop"

if (-not $PackageRoot) {
    $PackageRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
}
$PackageRoot = [IO.Path]::GetFullPath($PackageRoot)
$sourceDir = Join-Path $PackageRoot "frreact_workbench\dragonfly\plugin"
$sourceBridge = Join-Path $PackageRoot "frreact_workbench\dragonfly\frreact_dragonfly_bridge.py"
$pluginFiles = @("FRReactBridge.py", "mainform_frreact_bridge.py", "__init__.py")

if (-not (Test-Path -LiteralPath $sourceDir)) {
    throw "Plugin source directory not found: $sourceDir"
}
if (-not (Test-Path -LiteralPath $sourceBridge)) {
    throw "Bridge host not found: $sourceBridge"
}
foreach ($name in $pluginFiles) {
    if (-not (Test-Path -LiteralPath (Join-Path $sourceDir $name))) {
        throw "Plugin file not found: $(Join-Path $sourceDir $name)"
    }
}

if (-not $CometRoot) {
    $CometRoot = Join-Path $env:LOCALAPPDATA "Comet"
}
if (-not (Test-Path -LiteralPath $CometRoot)) {
    throw "Dragonfly user profile directory not found: $CometRoot`nStart Dragonfly once, or pass -CometRoot explicitly."
}

$dragonflies = @(Get-ChildItem -LiteralPath $CometRoot -Directory -Filter "Dragonfly*" -ErrorAction SilentlyContinue)
if ($dragonflies.Count -eq 0) {
    throw "No Dragonfly* profile found under: $CometRoot`nStart Dragonfly once, then run this installer again."
}

Write-Host "FRReact plugin source: $sourceDir"
Write-Host "Bridge host:        $sourceBridge"
Write-Host "Dragonfly profiles: $($dragonflies.Count)"
$installed = 0
foreach ($df in $dragonflies) {
    $pluginsRoot = Join-Path $df.FullName "pythonUserExtensions\Plugins"
    $dest = Join-Path $pluginsRoot "FRReactBridge"
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    foreach ($name in $pluginFiles) {
        Copy-Item -LiteralPath (Join-Path $sourceDir $name) `
                  -Destination (Join-Path $dest $name) -Force
    }
    $info = [ordered]@{
        plugin = "FRReact Native Bridge"
        package_root = $PackageRoot
        bridge_script = $sourceBridge
        installed_at = (Get-Date).ToString("o")
        installer = "tools/install_frlbm_plugin.ps1"
    }
    $info | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dest "install_info.json") -Encoding UTF8
    Write-Host "Installed: $dest"
    $installed++
}

$running = @(Get-Process -Name "Dragonfly" -ErrorAction SilentlyContinue)
if ($running.Count -gt 0) {
    Write-Host ""
    Write-Host "WARNING: Dragonfly is running. Close it completely and start it again"
    Write-Host "so that the newly installed plugin is loaded."
}
Write-Host ""
Write-Host "Installed plugin into $installed Dragonfly profile(s)."
Write-Host "Next: start Dragonfly -> Utilities -> FRReact Native Bridge."
exit 0
