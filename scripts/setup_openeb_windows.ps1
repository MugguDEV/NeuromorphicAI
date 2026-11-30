<#
.SYNOPSIS
    Universal Windows 10/11 (x64) Setup & Build Script for Prophesee OpenEB 5.2.0
    in MugguDEV/NeuromorphicAI.

.DESCRIPTION
    Works on any Windows 10/11 64-bit PC (Windows PowerShell 5.1 or PowerShell 7+):
      1. Initializes git submodules (`openeb` 5.2.0 + `hdf5_ecf`) automatically.
      2. Protects against non-ASCII / Umlaut / long repo paths (e.g. `Faecher`, `Mueller`)
         by creating a pure-ASCII NTFS directory junction automatically (no admin needed).
      3. Detects or installs Python 3.10.11 (x64, per-user, with C++ dev headers/libs).
      4. Detects or downloads portable CMake 3.26.6 & FFmpeg (x64) automatically.
      5. Detects Visual Studio C++ Build Tools (`VCTools`); if missing, downloads
         `vs_buildtools.exe` and triggers the official UAC installer.
      6. Creates a Python 3.10 virtualenv and installs OpenEB + PyTorch (auto-detects
         NVIDIA CUDA GPU vs. CPU).
      7. Clones/bootstraps `vcpkg` (`2024.11.16`), applies the MSYS2 mirror URL fix,
         and compiles all `x64-windows` C++ dependencies.
      8. Configures & builds OpenEB 5.2.0 (`Release`, `-DBUILD_TESTING=OFF`) with
         Python 3.10 bindings.
      9. Generates `openeb_shell.cmd` in the repository root and verifies all
         Metavision C++ CLI tools and Python modules.

.PARAMETER WorkRoot
    Optional pure-ASCII workspace root for tools, venv, and junction (auto-selected if empty).
.PARAMETER VcpkgDir
    Optional explicit vcpkg path (defaults to `C:\vcpkg` if present/writable, else `<WorkRoot>\vcpkg`).
.PARAMETER Jobs
    Parallel CMake/MSBuild compile jobs (default: logical CPU count, capped at 8).
.PARAMETER CpuOnly
    Force CPU PyTorch even if an NVIDIA GPU is present.
.PARAMETER UseCuda
    Force CUDA PyTorch installation.
.PARAMETER InstallUsbDrivers
    Optional: install Prophesee EVK USB drivers via `wdi-simple.exe` (prompts UAC).
.PARAMETER WdiSimplePath
    Optional path to `wdi-simple.exe` (searches Downloads folder if omitted).
#>

[CmdletBinding()]
param(
    [string]$WorkRoot = "",
    [string]$VcpkgDir = "",
    [int]$Jobs = 0,
    [switch]$CpuOnly,
    [switch]$UseCuda,
    [switch]$InstallUsbDrivers,
    [string]$WdiSimplePath = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host "  $Message" -ForegroundColor Cyan
    Write-Host "========================================================================" -ForegroundColor Cyan
}

function Write-Info([string]$Message) {
    Write-Host "[INFO] $Message" -ForegroundColor Gray
}

function Write-Ok([string]$Message) {
    Write-Host "[OK]   $Message" -ForegroundColor Green
}

function Write-WarnMsg([string]$Message) {
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Invoke-DownloadFile([string]$Url, [string]$OutFile) {
    $parent = Split-Path -Parent $OutFile
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    Write-Info "Downloading: $Url"
    $iwParams = @{
        Uri     = $Url
        OutFile = $OutFile
    }
    if ($PSVersionTable.PSVersion.Major -lt 6) {
        $iwParams["UseBasicParsing"] = $true
    }
    $oldProg = $ProgressPreference
    try {
        $ProgressPreference = "SilentlyContinue"
        Invoke-WebRequest @iwParams
    } finally {
        $ProgressPreference = $oldProg
    }
}

function Test-DirectoryWritable([string]$CandidateDir) {
    try {
        if (-not (Test-Path -LiteralPath $CandidateDir)) {
            New-Item -ItemType Directory -Path $CandidateDir -Force -ErrorAction Stop | Out-Null
        }
        $probe = Join-Path $CandidateDir ".write_test_$([guid]::NewGuid().ToString('N')).tmp"
        [System.IO.File]::WriteAllText($probe, "ok")
        Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
        return $true
    } catch {
        return $false
    }
}

# ---------------------------------------------------------------------------
# 0. Architecture & Workspace Selection
# ---------------------------------------------------------------------------
if (-not [Environment]::Is64BitOperatingSystem) {
    throw "OpenEB 5.2.0 requires 64-bit Windows 10/11 (x64)."
}
if (-not [Environment]::Is64BitProcess) {
    $sysPs = Join-Path $env:WINDIR "sysnative\WindowsPowerShell\v1.0\powershell.exe"
    if (Test-Path -LiteralPath $sysPs) {
        Write-WarnMsg "Relaunching in 64-bit PowerShell..."
        & $sysPs -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath @PSBoundParameters
        exit $LASTEXITCODE
    }
    throw "Please run this script from 64-bit PowerShell."
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $ScriptDir "..")).Path
$RepoDrive = [System.IO.Path]::GetPathRoot($RepoRoot)

if ([string]::IsNullOrWhiteSpace($WorkRoot)) {
    $cand1 = Join-Path $RepoDrive "openeb_ws"
    $cand2 = "C:\openeb_ws"
    $cand3 = Join-Path $env:PUBLIC "openeb_ws"
    if ($cand1 -notmatch '[^\x00-\x7F]' -and (Test-DirectoryWritable $cand1)) {
        $WorkRoot = $cand1
    } elseif (Test-DirectoryWritable $cand2) {
        $WorkRoot = $cand2
    } elseif (Test-DirectoryWritable $cand3) {
        $WorkRoot = $cand3
    } else {
        throw "Could not create a writable ASCII workspace directory. Pass -WorkRoot D:\openeb_ws."
    }
} else {
    if ($WorkRoot -match '[^\x00-\x7F]') {
        throw "-WorkRoot '$WorkRoot' must contain only ASCII characters (no Umlauts)."
    }
    New-Item -ItemType Directory -Path $WorkRoot -Force | Out-Null
}

$ToolsDir = Join-Path $WorkRoot "tools"
$DownloadsDir = Join-Path $WorkRoot "downloads"
New-Item -ItemType Directory -Path $ToolsDir -Force | Out-Null
New-Item -ItemType Directory -Path $DownloadsDir -Force | Out-Null

if ([string]::IsNullOrWhiteSpace($VcpkgDir)) {
    if (Test-Path -LiteralPath "C:\vcpkg\vcpkg.exe") {
        $VcpkgDir = "C:\vcpkg"
    } elseif (Test-DirectoryWritable "C:\vcpkg") {
        $VcpkgDir = "C:\vcpkg"
    } else {
        $VcpkgDir = Join-Path $WorkRoot "vcpkg"
    }
}

$VenvDir = if (Test-Path -LiteralPath "C:\tmp\prophesee\py3venv\Scripts\python.exe") {
    "C:\tmp\prophesee\py3venv"
} else {
    Join-Path $WorkRoot "py3venv"
}

if ($Jobs -le 0) {
    $logical = [Environment]::ProcessorCount
    $Jobs = [Math]::Max(2, [Math]::Min(8, $logical))
}

Write-Step "OpenEB 5.2.0 Universal Windows Setup"
Write-Info "Repository   : $RepoRoot"
Write-Info "Workspace    : $WorkRoot"
Write-Info "vcpkg Dir    : $VcpkgDir"
Write-Info "Python Venv  : $VenvDir"
Write-Info "Build Jobs   : $Jobs"

# ---------------------------------------------------------------------------
# 1. Git & Submodules (`openeb` + `hdf5_ecf`)
# ---------------------------------------------------------------------------
Write-Step "Step 1/8: Checking Git & Submodules"

function Find-GitExe {
    $cmd = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:ProgramFiles\Git\cmd\git.exe",
        "${env:ProgramFiles(x86)}\Git\cmd\git.exe",
        "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    return $null
}

$GitExe = Find-GitExe
if (-not $GitExe) {
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Info "Installing Git for Windows via winget..."
        & $winget.Source install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
        $GitExe = Find-GitExe
    }
    if (-not $GitExe) {
        throw "Git for Windows not found. Please install Git from https://git-scm.com/download/win and re-run."
    }
}
$GitBinDir = Split-Path -Parent $GitExe
if (($env:PATH -split ';') -notcontains $GitBinDir) {
    $env:PATH = "$GitBinDir;$env:PATH"
}
Write-Ok "Git found: $GitExe"

$OpenEbCmake = Join-Path $RepoRoot "openeb\CMakeLists.txt"
$Hdf5EcfCmake = Join-Path $RepoRoot "openeb\sdk\modules\stream\cpp\3rdparty\hdf5_ecf\CMakeLists.txt"
if ((-not (Test-Path -LiteralPath $OpenEbCmake)) -or (-not (Test-Path -LiteralPath $Hdf5EcfCmake))) {
    Write-Info "Initializing git submodules ('openeb' 5.2.0 + 'hdf5_ecf')..."
    & $GitExe -C $RepoRoot submodule update --init --recursive
    if ($LASTEXITCODE -ne 0) {
        throw "git submodule update --init --recursive failed."
    }
}
Write-Ok "OpenEB submodule verified."

# ---------------------------------------------------------------------------
# 2. Pure-ASCII Path Guard (Automatic NTFS Junction for Umlauts / Long Paths)
# ---------------------------------------------------------------------------
Write-Step "Step 2/8: Checking Path Compatibility (ASCII / Length)"

$NeedsJunction = ($RepoRoot -match '[^\x00-\x7F]') -or ($RepoRoot.Length -gt 85) -or ($RepoRoot -match '\s')
if ($NeedsJunction) {
    $JunctionPath = Join-Path $WorkRoot "NeuromorphicAI"
    if (Test-Path -LiteralPath $JunctionPath) {
        $item = Get-Item -LiteralPath $JunctionPath -Force
        $isReparse = ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0
        if ($isReparse) {
            cmd /c rmdir "$JunctionPath" | Out-Null
        }
    }
    if (-not (Test-Path -LiteralPath $JunctionPath)) {
        Write-Info "Repo path has Umlauts/spaces or is long ('$RepoRoot'). Creating ASCII junction -> $JunctionPath"
        cmd /c mklink /J "$JunctionPath" "$RepoRoot" | Out-Null
        if (-not (Test-Path -LiteralPath (Join-Path $JunctionPath "openeb\CMakeLists.txt"))) {
            throw "Failed to create NTFS directory junction at $JunctionPath."
        }
    }
    $BuildRepoRoot = $JunctionPath
    Write-Ok "Using ASCII build path: $BuildRepoRoot"
} else {
    $BuildRepoRoot = $RepoRoot
    Write-Ok "Repo path is pure ASCII and short: $BuildRepoRoot"
}

# ---------------------------------------------------------------------------
# 3. Python 3.10 (x64, with C++ headers & python310.lib)
# ---------------------------------------------------------------------------
Write-Step "Step 3/8: Checking Python 3.10 (64-bit + Dev Libraries)"

function Find-Python310 {
    $candidates = @()
    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        try {
            $p = (& $pyLauncher.Source -3.10 -c "import sys; print(sys.executable)" 2>$null)
            if ($LASTEXITCODE -eq 0 -and $p) { $candidates += $p.Trim() }
        } catch {}
    }
    $candidates += @(
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "$WorkRoot\Python310\python.exe",
        "C:\Python310\python.exe",
        "$env:ProgramFiles\Python310\python.exe"
    )
    foreach ($exe in ($candidates | Select-Object -Unique)) {
        if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { continue }
        if ($exe -match "WindowsApps") { continue }
        $root = Split-Path -Parent $exe
        $lib = Join-Path $root "libs\python310.lib"
        $hdr = Join-Path $root "include\Python.h"
        if ((Test-Path -LiteralPath $lib) -and (Test-Path -LiteralPath $hdr)) {
            $arch = (& $exe -c "import struct; print(struct.calcsize('P') * 8)" 2>$null)
            if ($LASTEXITCODE -eq 0 -and $arch.Trim() -eq "64") {
                return $exe
            }
        }
    }
    return $null
}

$Py310Exe = Find-Python310
if (-not $Py310Exe) {
    $pyInstaller = Join-Path $DownloadsDir "python-3.10.11-amd64.exe"
    if (-not (Test-Path -LiteralPath $pyInstaller)) {
        Invoke-DownloadFile "https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe" $pyInstaller
    }
    $pyTargetDir = "$env:LOCALAPPDATA\Programs\Python\Python310"
    if ($pyTargetDir -match '[^\x00-\x7F]') {
        $pyTargetDir = Join-Path $WorkRoot "Python310"
    }
    Write-Info "Installing Python 3.10.11 (64-bit, per-user, no admin required) -> $pyTargetDir"
    $proc = Start-Process -FilePath $pyInstaller -ArgumentList @(
        "/quiet",
        "InstallAllUsers=0",
        "TargetDir=`"$pyTargetDir`"",
        "PrependPath=0",
        "Include_test=0",
        "Include_doc=0",
        "Include_dev=1",
        "Include_pip=1",
        "Include_launcher=0"
    ) -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "Python 3.10.11 installer exited with code $($proc.ExitCode)."
    }
    $Py310Exe = Find-Python310
    if (-not $Py310Exe) {
        throw "Python 3.10 installation finished, but python310.lib / Python.h were not found."
    }
}
$Py310Root = Split-Path -Parent $Py310Exe
Write-Ok "Python 3.10 x64 ready: $Py310Exe"

# ---------------------------------------------------------------------------
# 4. CMake & FFmpeg (Auto-detect or Portable Download)
# ---------------------------------------------------------------------------
Write-Step "Step 4/8: Checking CMake & FFmpeg"

function Find-CMakeExe {
    $portableCmake = Join-Path $ToolsDir "cmake-3.26.6-windows-x86_64\bin\cmake.exe"
    if (Test-Path -LiteralPath $portableCmake) { return $portableCmake }
    if (Test-Path -LiteralPath "C:\tools\cmake-3.26.6-windows-x86_64\bin\cmake.exe") {
        return "C:\tools\cmake-3.26.6-windows-x86_64\bin\cmake.exe"
    }
    $cmd = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($cmd -and ($cmd.Source -notmatch 'msys64|mingw|cygwin')) { return $cmd.Source }
    if (Test-Path -LiteralPath "$env:ProgramFiles\CMake\bin\cmake.exe") {
        return "$env:ProgramFiles\CMake\bin\cmake.exe"
    }
    return $null
}

$CMakeExe = Find-CMakeExe
if (-not $CMakeExe) {
    $cmakeZip = Join-Path $DownloadsDir "cmake-3.26.6-windows-x86_64.zip"
    if (-not (Test-Path -LiteralPath $cmakeZip)) {
        Invoke-DownloadFile "https://github.com/Kitware/CMake/releases/download/v3.26.6/cmake-3.26.6-windows-x86_64.zip" $cmakeZip
    }
    Write-Info "Extracting portable CMake 3.26.6 -> $ToolsDir"
    Expand-Archive -LiteralPath $cmakeZip -DestinationPath $ToolsDir -Force
    $CMakeExe = Find-CMakeExe
    if (-not $CMakeExe) { throw "Failed to set up portable CMake." }
}
$CMakeBinDir = Split-Path -Parent $CMakeExe
$CMakeVerRaw = (& $CMakeExe --version | Select-Object -First 1)
$CMakeMajor = 3
if ($CMakeVerRaw -match '(\d+)\.(\d+)\.(\d+)') {
    $CMakeMajor = [int]$Matches[1]
}
Write-Ok "CMake ready: $CMakeExe ($CMakeVerRaw)"

function Find-FFmpegExe {
    $cmd = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
    if ($cmd -and ($cmd.Source -notmatch 'msys64')) { return $cmd.Source }
    $patterns = @(
        (Join-Path $ToolsDir "ffmpeg*\bin\ffmpeg.exe"),
        "C:\tools\ffmpeg*\bin\ffmpeg.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\*FFmpeg*\*\bin\ffmpeg.exe"
    )
    foreach ($pat in $patterns) {
        $hit = Get-Item -Path $pat -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

$FFmpegExe = Find-FFmpegExe
if (-not $FFmpegExe) {
    $ffZip = Join-Path $DownloadsDir "ffmpeg-win64-gpl-shared.zip"
    if (-not (Test-Path -LiteralPath $ffZip)) {
        Invoke-DownloadFile "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl-shared.zip" $ffZip
    }
    Write-Info "Extracting portable FFmpeg -> $ToolsDir"
    Expand-Archive -LiteralPath $ffZip -DestinationPath $ToolsDir -Force
    $FFmpegExe = Find-FFmpegExe
    if (-not $FFmpegExe) { throw "Failed to set up portable FFmpeg." }
}
$FFmpegBinDir = Split-Path -Parent $FFmpegExe
Write-Ok "FFmpeg ready: $FFmpegExe"

# ---------------------------------------------------------------------------
# 5. Visual Studio C++ Build Tools (`VCTools` x64)
# ---------------------------------------------------------------------------
Write-Step "Step 5/8: Checking Visual Studio C++ Build Tools (MSVC x64)"

function Find-MsvcInstallation {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path -LiteralPath $vswhere)) { return $null }
    $instPath = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null)
    $instVer = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion 2>$null)
    if (-not $instPath) { return $null }
    $major = 17
    if ($instVer -match '^(\d+)\.') { $major = [int]$Matches[1] }
    $gen = switch ($major) {
        16 { "Visual Studio 16 2019" }
        17 { "Visual Studio 17 2022" }
        18 { "Visual Studio 18 2026" }
        default { "Visual Studio 17 2022" }
    }
    return @{
        Path      = $instPath.Trim()
        Version   = $instVer.Trim()
        Generator = $gen
    }
}

$MsvcInfo = Find-MsvcInstallation
if (-not $MsvcInfo) {
    Write-WarnMsg "Visual Studio C++ Build Tools (VCTools) not found."
    $vsBootstrapper = Join-Path $DownloadsDir "vs_buildtools.exe"
    if (-not (Test-Path -LiteralPath $vsBootstrapper)) {
        Invoke-DownloadFile "https://aka.ms/vs/17/release/vs_buildtools.exe" $vsBootstrapper
    }
    $vsArgs = "--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --addProductLang En-us"
    Write-Info "Starting Visual Studio 2022 Build Tools installer (please accept the Windows UAC prompt)..."
    try {
        $vsProc = Start-Process -FilePath $vsBootstrapper -ArgumentList $vsArgs -Verb RunAs -Wait -PassThru
        if ($vsProc.ExitCode -notin @(0, 3010)) {
            Write-WarnMsg "vs_buildtools.exe exited with code $($vsProc.ExitCode)."
        }
    } catch {
        throw (
            "Administrator confirmation is required once to install Visual Studio 2022 C++ Build Tools.`n" +
            "Please run in an Administrator PowerShell:`n" +
            "  Start-Process -FilePath `"$vsBootstrapper`" -ArgumentList `"$vsArgs`" -Wait`n" +
            "and then re-run this script."
        )
    }
    $MsvcInfo = Find-MsvcInstallation
    if (-not $MsvcInfo) {
        throw "MSVC C++ x64 Build Tools still not detected. If Windows requested a reboot (3010), reboot and re-run this script."
    }
}
Write-Ok "MSVC found: $($MsvcInfo.Path) (Generator: $($MsvcInfo.Generator))"

# ---------------------------------------------------------------------------
# 6. Python 3.10 Virtualenv & OpenEB / PyTorch Packages
# ---------------------------------------------------------------------------
Write-Step "Step 6/8: Setting Up Python 3.10 Virtualenv & PyTorch"

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Info "Creating Python 3.10 virtualenv -> $VenvDir"
    & $Py310Exe -m venv $VenvDir --system-site-packages
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python 3.10 virtualenv." }
}

$HasNvidiaGpu = [bool](Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)
$InstallCudaTorch = if ($CpuOnly) { $false } elseif ($UseCuda) { $true } else { $HasNvidiaGpu }

$ReqOpenEb = Join-Path $BuildRepoRoot "openeb\utils\python\requirements_openeb.txt"
$ReqTorch = if ($InstallCudaTorch) {
    Join-Path $BuildRepoRoot "openeb\utils\python\requirements_pytorch_cuda.txt"
} else {
    Join-Path $BuildRepoRoot "openeb\utils\python\requirements_pytorch_cpu.txt"
}

$VenvStamp = Join-Path $VenvDir ".openeb_520_deps.ok"
if (-not (Test-Path -LiteralPath $VenvStamp)) {
    Write-Info ("Installing OpenEB Python requirements (" + $(if ($InstallCudaTorch) { "CUDA" } else { "CPU" }) + ")...")
    & $VenvPy -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
    & $VenvPy -m pip install -r $ReqOpenEb -r $ReqTorch
    if ($LASTEXITCODE -ne 0) { throw "pip install of OpenEB requirements failed." }
    Set-Content -LiteralPath $VenvStamp -Value "ok" -Encoding Ascii
}
Write-Ok "Python 3.10 virtualenv ready: $VenvDir"

# ---------------------------------------------------------------------------
# 7. vcpkg (`2024.11.16`) + MSYS2 Mirror Patch + C++ Dependencies
# ---------------------------------------------------------------------------
Write-Step "Step 7/8: Building C++ Dependencies via vcpkg (x64-windows)"

# Sanitize session PATH so MinGW / MSYS2 / Conda never shadow MSVC or vcpkg tools
$CleanPathParts = $env:PATH -split ';' | Where-Object {
    $_ -and ($_ -notmatch 'msys64|mingw|cygwin|anaconda|miniconda')
}
$env:PATH = (@($CMakeBinDir, $FFmpegBinDir, $GitBinDir) + $CleanPathParts | Select-Object -Unique) -join ';'

$VcpkgExe = Join-Path $VcpkgDir "vcpkg.exe"
if (-not (Test-Path -LiteralPath (Join-Path $VcpkgDir ".git"))) {
    if (-not (Test-Path -LiteralPath $VcpkgExe)) {
        Write-Info "Cloning microsoft/vcpkg (tag 2024.11.16) -> $VcpkgDir"
        & $GitExe clone https://github.com/microsoft/vcpkg.git $VcpkgDir
        if ($LASTEXITCODE -ne 0) { throw "git clone vcpkg failed." }
        & $GitExe -C $VcpkgDir checkout 2024.11.16
        if ($LASTEXITCODE -ne 0) { throw "git checkout 2024.11.16 in vcpkg failed." }
    }
}

if (-not (Test-Path -LiteralPath $VcpkgExe)) {
    Write-Info "Bootstrapping vcpkg..."
    Push-Location -LiteralPath $VcpkgDir
    try {
        cmd /c bootstrap-vcpkg.bat -disableMetrics
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VcpkgExe)) {
            throw "bootstrap-vcpkg.bat failed."
        }
    } finally {
        Pop-Location
    }
}

$ManifestSrc = Join-Path $BuildRepoRoot "openeb\utils\windows\11\vcpkg-openeb.json"
$ManifestDst = Join-Path $VcpkgDir "vcpkg.json"
Copy-Item -LiteralPath $ManifestSrc -Destination $ManifestDst -Force

# Apply tested MSYS2 package mirror fix for vcpkg 2024.11.16
$AcquireMsys = Join-Path $VcpkgDir "scripts\cmake\vcpkg_acquire_msys.cmake"
$MsysPatchStamp = Join-Path $VcpkgDir "scripts\cmake\.msys_mirror_patched.ok"
if ((Test-Path -LiteralPath $AcquireMsys) -and (-not (Test-Path -LiteralPath $MsysPatchStamp))) {
    Write-Info "Updating outdated MSYS2 mirror URLs in vcpkg_acquire_msys.cmake..."
    if (-not (Test-Path -LiteralPath "$AcquireMsys.bak")) {
        Copy-Item -LiteralPath $AcquireMsys -Destination "$AcquireMsys.bak" -Force
    }
    $localContent = [System.IO.File]::ReadAllText($AcquireMsys, [System.Text.Encoding]::UTF8)
    $iwMsys = @{ Uri = "https://raw.githubusercontent.com/microsoft/vcpkg/master/scripts/cmake/vcpkg_acquire_msys.cmake" }
    if ($PSVersionTable.PSVersion.Major -lt 6) { $iwMsys["UseBasicParsing"] = $true }
    $upstreamContent = (Invoke-WebRequest @iwMsys).Content
    $marker = "macro(z_vcpkg_acquire_msys_declare_all_packages)"
    $localIdx = $localContent.IndexOf($marker)
    $upIdx = $upstreamContent.IndexOf($marker)
    if ($localIdx -gt 0 -and $upIdx -gt 0) {
        $merged = $localContent.Substring(0, $localIdx) + $upstreamContent.Substring($upIdx)
        [System.IO.File]::WriteAllText($AcquireMsys, $merged, (New-Object System.Text.UTF8Encoding($false)))
        Set-Content -LiteralPath $MsysPatchStamp -Value "ok" -Encoding Ascii
    }
}

Push-Location -LiteralPath $VcpkgDir
try {
    Write-Info "Running vcpkg install --triplet x64-windows (first run takes ~20-45 min, cached thereafter)..."
    & $VcpkgExe install --triplet x64-windows --x-install-root installed --clean-after-build
    if ($LASTEXITCODE -ne 0) {
        throw "vcpkg install failed."
    }
} finally {
    Pop-Location
}
Write-Ok "vcpkg x64-windows dependencies installed."

# ---------------------------------------------------------------------------
# 8. Configure & Build OpenEB 5.2.0 (`Release`) + Generate Launcher & Verify
# ---------------------------------------------------------------------------
Write-Step "Step 8/8: Compiling OpenEB 5.2.0 (Release) & Verifying"

$OpenEbSrcDir = Join-Path $BuildRepoRoot "openeb"
$OpenEbBuildDir = Join-Path $OpenEbSrcDir "build"
New-Item -ItemType Directory -Path $OpenEbBuildDir -Force | Out-Null

$CMakeArgs = @(
    "..",
    "-G", $MsvcInfo.Generator,
    "-A", "x64",
    "-DCMAKE_TOOLCHAIN_FILE=$OpenEbSrcDir\cmake\toolchains\vcpkg.cmake",
    "-DVCPKG_DIRECTORY=$VcpkgDir",
    "-DPYBIND11_PYTHON_VERSIONS=3.10",
    "-DPython3_ROOT_DIR=$Py310Root",
    "-DPython3_EXECUTABLE=$Py310Exe",
    "-DBUILD_TESTING=OFF"
)
if ($CMakeMajor -ge 4) {
    $CMakeArgs += "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
}

Push-Location -LiteralPath $OpenEbBuildDir
try {
    Write-Info "Configuring OpenEB with CMake..."
    & $CMakeExe @CMakeArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configuration of OpenEB failed." }

    Write-Info "Building OpenEB (Release, --parallel $Jobs)..."
    & $CMakeExe --build . --config Release --parallel $Jobs
    if ($LASTEXITCODE -ne 0) { throw "CMake Release build of OpenEB failed." }
} finally {
    Pop-Location
}

# Generate ready-to-use environment launcher in repository root
$SetupEnvBat = Join-Path $OpenEbBuildDir "utils\scripts\setup_env.bat"
if (-not (Test-Path -LiteralPath $SetupEnvBat)) {
    throw "Expected $SetupEnvBat was not generated by the OpenEB build."
}

$LauncherPath = Join-Path $RepoRoot "openeb_shell.cmd"
$LauncherLines = @(
    "@echo off",
    "set `"PATH=$CMakeBinDir;$FFmpegBinDir;%PATH%`"",
    "call `"$SetupEnvBat`"",
    "call `"$VenvDir\Scripts\activate.bat`"",
    "set PYTHONNOUSERSITE=1",
    "echo.",
    "echo [OpenEB 5.2.0 Environment Active]",
    "echo   Viewer : metavision_viewer.exe",
    "echo   Python : python (Python 3.10 + Metavision SDK + PyTorch)",
    "echo.",
    "if `"%~1`"==`"`" (",
    "    cmd /k",
    ") else (",
    "    cmd /c %*",
    ")"
)
[System.IO.File]::WriteAllLines($LauncherPath, $LauncherLines, [System.Text.Encoding]::ASCII)
Write-Ok "Created launcher: $LauncherPath"

# Optional USB driver installation for physical Prophesee EVK cameras
if ($InstallUsbDrivers) {
    if ([string]::IsNullOrWhiteSpace($WdiSimplePath)) {
        $dlWdi = Join-Path ([Environment]::GetFolderPath("UserProfile")) "Downloads\wdi-simple.exe"
        if (Test-Path -LiteralPath $dlWdi) { $WdiSimplePath = $dlWdi }
    }
    if ($WdiSimplePath -and (Test-Path -LiteralPath $WdiSimplePath)) {
        Write-Info "Installing Prophesee EVK USB drivers via wdi-simple.exe (accept UAC prompt)..."
        $drvCmd = "& `"$WdiSimplePath`" -n `"EVK`" -m `"Prophesee`" -v 0x04b4 -p 0x00f4; " +
                  "& `"$WdiSimplePath`" -n `"EVK`" -m `"Prophesee`" -v 0x04b4 -p 0x00f5; " +
                  "& `"$WdiSimplePath`" -n `"EVK`" -m `"Prophesee`" -v 0x04b4 -p 0x00f3"
        Start-Process -FilePath "powershell.exe" -ArgumentList "-NoProfile", "-Command", $drvCmd -Verb RunAs -Wait
        Write-Ok "Prophesee EVK USB drivers installed."
    } else {
        Write-WarnMsg "wdi-simple.exe not found. Download it from https://kdrive.infomaniak.com/app/share/975517/cb164518-e68f-49fd-a6a1-eea693783bd2 into Downloads and re-run with -InstallUsbDrivers."
    }
}

# Smoke-test C++ CLI & all Python bindings
Write-Info "Running final verification (C++ CLI + Python Metavision SDK imports)..."
& $LauncherPath metavision_software_info.exe
if ($LASTEXITCODE -ne 0) {
    throw "Verification failed: metavision_software_info.exe returned exit code $LASTEXITCODE."
}

& $LauncherPath python -c "import metavision_hal, metavision_sdk_base, metavision_sdk_core, metavision_sdk_stream, metavision_sdk_ui, metavision_core, metavision_core_ml; print('ALL_METAVISION_IMPORTS_OK')"
if ($LASTEXITCODE -ne 0) {
    throw "Verification failed: Python Metavision module import check returned exit code $LASTEXITCODE."
}

Write-Step "OpenEB 5.2.0 Setup Completed Successfully!"
Write-Host "To start an OpenEB terminal anytime, simply run or double-click:" -ForegroundColor Green
Write-Host "  $LauncherPath" -ForegroundColor Yellow
Write-Host ""
Write-Host "Or run commands directly through it, e.g.:" -ForegroundColor Green
Write-Host "  .\openeb_shell.cmd metavision_viewer.exe" -ForegroundColor Yellow
Write-Host "  .\openeb_shell.cmd python your_script.py" -ForegroundColor Yellow
