param(
    [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$OutputDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "generated"),
    [string]$PythonBase = "C:\Program Files\Dragonfly\Python_env",
    [string]$Version = "v1.0.2",
    [string]$Stamp = (Get-Date -Format "yyyyMMdd"),
    [switch]$SkipRuntime,
    [switch]$SkipSmoke
)
$ErrorActionPreference = "Stop"

function Fail([string]$Message) {
    Write-Host "[ERROR] $Message" -ForegroundColor Red
    exit 1
}
function Copy-Tree([string]$From, [string]$To, [string[]]$ExcludeDirs = @()) {
    if (-not (Test-Path -LiteralPath $From)) { throw "Source directory not found: $From" }
    $roboArgs = @($From, $To, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/R:1", "/W:1")
    foreach ($dir in $ExcludeDirs) { $roboArgs += @("/XD", $dir) }
    & robocopy @roboArgs | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE): $From -> $To" }
}
function Copy-IfExists([string]$From, [string]$To) {
    if (Test-Path -LiteralPath $From) { Copy-Item -LiteralPath $From -Destination $To -Force }
}

$SourceRoot = [IO.Path]::GetFullPath($SourceRoot)
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
if (-not (Test-Path -LiteralPath (Join-Path $SourceRoot "frreact_workbench\__main__.py"))) {
    Fail "SourceRoot does not look like the FRReact project: $SourceRoot"
}
if (-not $SkipRuntime -and -not (Test-Path -LiteralPath (Join-Path $PythonBase "python.exe"))) {
    Fail "PythonBase not found: $PythonBase"
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$stage = Join-Path $OutputDir ("_FRReact_release_build_" + $Stamp + "_" + [guid]::NewGuid().ToString("N").Substring(0, 6))
$pkg = Join-Path $stage "FRReact_front"
New-Item -ItemType Directory -Path $pkg -Force | Out-Null

Write-Host "Build stage: $stage"
Write-Host "1/6 Copy source and documentation"
foreach ($name in @("frreact_workbench", "ctpro_workbench", "scripts", "tests", "docs", "examples")) {
    Copy-Tree (Join-Path $SourceRoot $name) (Join-Path $pkg $name) @("__pycache__", ".pytest_cache")
}
foreach ($name in @("README.md", "CHANGELOG.md", "requirements.txt",
                     "requirements.lock.txt", "run_workbench.cmd", "pytest.ini",
                     "Start_FRReact.cmd", "Install_FRReact_Plugin.cmd", "RELEASE_NOTES.md", "DATA_NOTES.md")) {
    Copy-IfExists (Join-Path $SourceRoot $name) (Join-Path $pkg $name)
}
Get-ChildItem -LiteralPath $SourceRoot -File -Filter "*.cmd" -ErrorAction SilentlyContinue |
    ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $pkg $_.Name) -Force }

Write-Host "2/6 Copy tools, release notes and plugin-ready files"
Copy-Tree (Join-Path $SourceRoot "tools") (Join-Path $pkg "tools") @("__pycache__")
$pluginReady = Join-Path $pkg "tools\FRReactBridge"
New-Item -ItemType Directory -Path $pluginReady -Force | Out-Null
foreach ($name in @("FRReactBridge.py", "mainform_frreact_bridge.py", "__init__.py")) {
    Copy-IfExists (Join-Path $SourceRoot "frreact_workbench\dragonfly\plugin\$name") (Join-Path $pluginReady $name)
}
$exports = Join-Path $pkg "exports\dragonfly_bridge"
New-Item -ItemType Directory -Path $exports -Force | Out-Null
@"
FRReact file bridge exchange directory.

Created automatically by FRReact Native Bridge and frreact_workbench.
The host writes only below this directory; do not place source data here.
"@ | Set-Content -LiteralPath (Join-Path $exports "README.txt") -Encoding UTF8

if (-not $SkipRuntime) {
    Write-Host "4/8 Build portable Python runtime"
    $rt = Join-Path $pkg "runtime"
    New-Item -ItemType Directory -Path $rt -Force | Out-Null
    $rootFiles = Get-ChildItem -LiteralPath $PythonBase -File | Where-Object {
        $_.Name -in @("python.exe", "pythonw.exe", "python310.dll", "python3.dll",
                      "ucrtbase.dll", "zlib.dll", "LICENSE", "LICENSE_PYTHON.txt") -or
        $_.Name -like "vcruntime*.dll" -or
        $_.Name -like "msvcp*.dll" -or
        $_.Name -like "concrt*.dll" -or
        $_.Name -like "vcamp*.dll" -or
        $_.Name -like "vcomp*.dll" -or
        $_.Name -like "api-ms-win-*.dll"
    }
    foreach ($f in $rootFiles) { Copy-Item -LiteralPath $f.FullName -Destination $rt -Force }
    Copy-Tree (Join-Path $PythonBase "DLLs") (Join-Path $rt "DLLs")
    Copy-Tree (Join-Path $PythonBase "Lib") (Join-Path $rt "Lib") @(
        (Join-Path $PythonBase "Lib\site-packages"), "__pycache__")
    $venvSite = Join-Path $SourceRoot ".venv\Lib\site-packages"
    if (-not (Test-Path -LiteralPath $venvSite)) { Fail "Virtual environment site-packages not found: $venvSite" }
    Copy-Tree $venvSite (Join-Path $rt "Lib\site-packages") @("__pycache__", ".pytest_cache")
    # Python extension modules on this workstation use conda-provided DLLs.
    # Copy only the small, tested support DLLs; do not copy MKL/conda bulk.
    $supportDlls = @(
        "ffi-8.dll", "libbz2.dll", "liblzma.dll", "libzstd.dll",
        "libjpeg.dll", "libtiff.dll", "libwebp.dll", "libwebpdecoder.dll",
        "libwebpdemux.dll", "libwebpmux.dll", "libxml2.dll",
        "libcrypto-3-x64.dll", "libssl-3-x64.dll"
    )
    foreach ($dll in $supportDlls) {
        Copy-IfExists (Join-Path $PythonBase "Library\bin\$dll") (Join-Path $rt $dll)
    }
    Copy-IfExists (Join-Path $PythonBase "Library\bin\ffi-8.dll") (Join-Path $rt "libffi-8.dll")
}

Write-Host "4/6 Write build manifest"
$runtimeVersion = "not-included"
if (-not $SkipRuntime) {
    $runtimeVersion = (& (Join-Path $pkg "runtime\python.exe") --version 2>&1 | Out-String).Trim()
}
$fileList = @(Get-ChildItem -LiteralPath $pkg -Recurse -File)
$totalBytes = ($fileList | Measure-Object Length -Sum).Sum
$manifest = [ordered]@{
    product = "FRReact"
    description_en = "Fluid$([char]0x2013)Rock Reactive Transport Simulator"
    package_version = $Version
    built_at = (Get-Date).ToString("o")
    runtime = if ($SkipRuntime) { "excluded" } else { "bundled Python 3.10.13" }
    runtime_version = $runtimeVersion
    included = @("frreact_workbench", "ctpro_workbench", "scripts", "tests", "docs", "examples", "exports", "tools") + $(if (-not $SkipRuntime) { @("runtime") })
    excluded = @("projects (all sample RAW data)", "results", "dragonfly_import",
                 ".venv", ".pytest_cache", "large multiroi_ui_project_* scratch projects")
    file_count = $fileList.Count
    uncompressed_bytes = [int64]$totalBytes
    uncompressed_gib = [math]::Round($totalBytes / 1GB, 2)
    launch = "Start_FRReact.cmd"
    plugin_install = "Install_FRReact_Plugin.cmd"
    bridge_exchange = "FRReact_front/exports/dragonfly_bridge"
    notes = "Includes the example1 and example2 project volumes. See DATA_NOTES.md."
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $pkg "RELEASE_MANIFEST.json") -Encoding UTF8

if (-not $SkipSmoke) {
    Write-Host "5/6 Smoke test portable runtime"
    if ($SkipRuntime) {
        Write-Host "Runtime skipped; smoke test skipped."
    } else {
        $oldPythonPath = $env:PYTHONPATH
        $oldQt = $env:QT_QPA_PLATFORM
        $env:PYTHONPATH = $pkg
        $env:QT_QPA_PLATFORM = "offscreen"
        Push-Location $pkg
        try {
            & (Join-Path $pkg "runtime\python.exe") -c "import sys; print(sys.version); import numpy, scipy, skimage, PySide6, vtkmodules, pyvista; from frreact_workbench.gui.main_window import WorkbenchWindow; print('RUNTIME_SMOKE_OK')"
            if ($LASTEXITCODE -ne 0) { Fail "Portable runtime import smoke test failed." }
        } finally {
            Pop-Location
            $env:PYTHONPATH = $oldPythonPath
            $env:QT_QPA_PLATFORM = $oldQt
        }
    }
} else {
    Write-Host "5/6 Smoke test skipped by request."
}

Write-Host "6/6 Compress package"
$zipPath = Join-Path $OutputDir ("FRReact_front-{0}-portable-{1}.zip" -f $Version, $Stamp)
$base = [IO.Path]::GetFileNameWithoutExtension($zipPath)
$suffix = 1
while (Test-Path -LiteralPath $zipPath) {
    $suffix++
    $zipPath = Join-Path $OutputDir ("{0}_{1}.zip" -f $base, $suffix)
}
Push-Location $stage
try {
    & tar.exe -a -c -f $zipPath FRReact_front
    if ($LASTEXITCODE -ne 0) { Fail "tar failed while creating ZIP." }
} finally {
    Pop-Location
}
$zipInfo = Get-Item -LiteralPath $zipPath
Write-Host ""
Write-Host "ZIP: $zipPath"
Write-Host "SIZE: $([math]::Round($zipInfo.Length / 1GB, 2)) GiB"
Write-Host "STAGE: $stage"
