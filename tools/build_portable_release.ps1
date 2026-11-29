param(
    [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$OutputDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "generated"),
    [string]$PythonBase = "C:\Program Files\Dragonfly\Python_env",
    [string]$Version = "v1.5.0",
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
if (-not (Test-Path -LiteralPath (Join-Path $SourceRoot "ctpro_workbench\__main__.py"))) {
    Fail "SourceRoot does not look like the CTPro project: $SourceRoot"
}
if (-not $SkipRuntime -and -not (Test-Path -LiteralPath (Join-Path $PythonBase "python.exe"))) {
    Fail "PythonBase not found: $PythonBase"
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$stage = Join-Path $OutputDir ("_FRLBM_release_build_" + $Stamp + "_" + [guid]::NewGuid().ToString("N").Substring(0, 6))
$pkg = Join-Path $stage "ctpro_workbench"
New-Item -ItemType Directory -Path $pkg -Force | Out-Null

Write-Host "Build stage: $stage"
Write-Host "1/8 Copy source and documentation"
foreach ($name in @("ctpro_workbench", "scripts", "tests", "docs", "examples")) {
    Copy-Tree (Join-Path $SourceRoot $name) (Join-Path $pkg $name) @("__pycache__", ".pytest_cache")
}
foreach ($name in @("README.md", "CHANGELOG.md", "requirements.txt",
                     "requirements.lock.txt", "run_workbench.cmd", "pytest.ini",
                     "Start_CTPro.cmd", "Install_FRLBM_Plugin.cmd", "RELEASE_NOTES.md", "DATA_NOTES.md")) {
    Copy-IfExists (Join-Path $SourceRoot $name) (Join-Path $pkg $name)
}
Get-ChildItem -LiteralPath $SourceRoot -File -Filter "*.cmd" -ErrorAction SilentlyContinue |
    ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $pkg $_.Name) -Force }

Write-Host "2/8 Copy selected 60R evidence"
$art = Join-Path $pkg "artifacts\frlbm_native"
New-Item -ItemType Directory -Path $art -Force | Out-Null
$evidence = @(
    "phase6_package_verification.json",
    "native_tool_preparation.json",
    "final_full_tests_final.log",
    "full60r_native_tab.png",
    "frlbm_v150_native_tab.png",
    "frlbm_v150_native_tab_final.png",
    "frlbm_v150_multiroi_import.png",
    "frlbm_v150_multiroi_phase.png",
    "multiroi_ui_validation_20261126_235705.json",
    "multiroi_ui_validation_20261127_004132.json"
)
foreach ($name in $evidence) {
    Copy-IfExists (Join-Path $SourceRoot "artifacts\frlbm_native\$name") (Join-Path $art $name)
}
$darkSource = Join-Path $SourceRoot "artifacts\frlbm_native\dark60r_20261127_130328"
$darkDest = Join-Path $art "dark60r_20261127_130328"
if (Test-Path -LiteralPath $darkSource) {
    New-Item -ItemType Directory -Path $darkDest -Force | Out-Null
    Copy-Tree $darkSource $darkDest
}

Write-Host "3/8 Copy tools, release notes and plugin-ready files"
Copy-Tree (Join-Path $SourceRoot "tools") (Join-Path $pkg "tools") @("__pycache__")
$pluginReady = Join-Path $pkg "tools\FRLBMBridge"
New-Item -ItemType Directory -Path $pluginReady -Force | Out-Null
foreach ($name in @("FRLBMBridge.py", "mainform_frlbm_bridge.py", "__init__.py")) {
    Copy-IfExists (Join-Path $SourceRoot "ctpro_workbench\dragonfly\plugin\$name") (Join-Path $pluginReady $name)
}
$exports = Join-Path $pkg "exports\dragonfly_bridge"
New-Item -ItemType Directory -Path $exports -Force | Out-Null
@"
FRLBM file bridge exchange directory.

Created automatically by FRLBM Native Bridge and ctpro_workbench.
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

Write-Host "5/8 Write build manifest"
$runtimeVersion = "not-included"
if (-not $SkipRuntime) {
    $runtimeVersion = (& (Join-Path $pkg "runtime\python.exe") --version 2>&1 | Out-String).Trim()
}
$fileList = @(Get-ChildItem -LiteralPath $pkg -Recurse -File)
$totalBytes = ($fileList | Measure-Object Length -Sum).Sum
$manifest = [ordered]@{
    product = "FRLBM v1.5.0 Workbench"
    package_version = $Version
    built_at = (Get-Date).ToString("o")
    runtime = if ($SkipRuntime) { "excluded" } else { "bundled Python 3.10.13" }
    runtime_version = $runtimeVersion
    included = @("ctpro_workbench", "scripts", "tests", "docs", "examples",
                 "selected artifacts/frlbm_native evidence", "runtime", "tools")
    excluded = @("projects (all sample RAW data)", "results", "dragonfly_import",
                 ".venv", ".pytest_cache", "large multiroi_ui_project_* scratch projects")
    file_count = $fileList.Count
    uncompressed_bytes = [int64]$totalBytes
    uncompressed_gib = [math]::Round($totalBytes / 1GB, 2)
    launch = "Start_CTPro.cmd"
    plugin_install = "Install_FRLBM_Plugin.cmd"
    bridge_exchange = "ctpro_workbench/exports/dragonfly_bridge"
    notes = "No 60R RAW or other projects/*.raw is included; see DATA_NOTES.md."
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $pkg "RELEASE_MANIFEST.json") -Encoding UTF8

if (-not $SkipSmoke) {
    Write-Host "6/8 Smoke test portable runtime"
    if ($SkipRuntime) {
        Write-Host "Runtime skipped; smoke test skipped."
    } else {
        $oldPythonPath = $env:PYTHONPATH
        $oldQt = $env:QT_QPA_PLATFORM
        $env:PYTHONPATH = $pkg
        $env:QT_QPA_PLATFORM = "offscreen"
        Push-Location $pkg
        try {
            & (Join-Path $pkg "runtime\python.exe") -c "import sys; print(sys.version); import numpy, scipy, skimage, PySide6, vtkmodules, pyvista; from ctpro_workbench.gui.main_window import WorkbenchWindow; print('RUNTIME_SMOKE_OK')"
            if ($LASTEXITCODE -ne 0) { Fail "Portable runtime import smoke test failed." }
        } finally {
            Pop-Location
            $env:PYTHONPATH = $oldPythonPath
            $env:QT_QPA_PLATFORM = $oldQt
        }
    }
} else {
    Write-Host "6/8 Smoke test skipped by request."
}

Write-Host "7/8 Create SHA256SUMS"
$sumPath = Join-Path $pkg "SHA256SUMS.txt"
$sumLines = @()
foreach ($rel in @("run_workbench.cmd", "ctpro_workbench\__main__.py",
                    "RELEASE_NOTES.md", "DATA_NOTES.md", "runtime\python.exe")) {
    $path = Join-Path $pkg $rel
    if (Test-Path -LiteralPath $path) {
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        $sumLines += ("{0}  {1}" -f $hash, $rel.Replace("\", "/"))
    }
}
$sumLines | Set-Content -LiteralPath $sumPath -Encoding ASCII

Write-Host "8/8 Compress package"
$zipPath = Join-Path $OutputDir ("FRLBM_{0}_portable_{1}.zip" -f $Version, $Stamp)
$base = [IO.Path]::GetFileNameWithoutExtension($zipPath)
$suffix = 1
while (Test-Path -LiteralPath $zipPath) {
    $suffix++
    $zipPath = Join-Path $OutputDir ("{0}_{1}.zip" -f $base, $suffix)
}
Push-Location $stage
try {
    & tar.exe -a -c -f $zipPath ctpro_workbench
    if ($LASTEXITCODE -ne 0) { Fail "tar failed while creating ZIP." }
} finally {
    Pop-Location
}
$zipHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$hashPath = $zipPath + ".sha256"
("{0}  {1}" -f $zipHash, [IO.Path]::GetFileName($zipPath)) |
    Set-Content -LiteralPath $hashPath -Encoding ASCII
$zipInfo = Get-Item -LiteralPath $zipPath
Write-Host ""
Write-Host "ZIP: $zipPath"
Write-Host "SIZE: $([math]::Round($zipInfo.Length / 1GB, 2)) GiB"
Write-Host "SHA256: $zipHash"
Write-Host "STAGE: $stage"
Write-Host "ZIP_SHA256_FILE: $hashPath"
