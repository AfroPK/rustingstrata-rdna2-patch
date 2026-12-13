<#
.SYNOPSIS
  Clones RustingStrata, installs the Vulkan 1.3 GPU topk_rows shader + RDNA2 patch, runs the GPU bit-exactness test, and builds a native release binary.

.PARAMETER InstallDir
  Target directory for the RustingStrata checkout and release build. Default: C:\Tools\rustingstrata-main

.PARAMETER Commit
  Verified upstream RustingStrata commit SHA tested on RX 6750 XT (ca1ec6f). Pass -Latest to test against origin/main.

.PARAMETER SkipTest
  Skip the live RX GPU hardware unit test (`vulkan_topk_rows_matches_cpu`).

.EXAMPLE
  .\scripts\apply-and-build.ps1
  .\scripts\apply-and-build.ps1 -InstallDir C:\Tools\rustingstrata-main -SkipTest
#>
[CmdletBinding()]
param(
  [string]$InstallDir = "C:\Tools\rustingstrata-main",
  [string]$Commit = "ca1ec6f62bf5f8623d67531ed8e1d572570932ba",
  [switch]$Latest,
  [switch]$SkipTest
)

$ErrorActionPreference = "Stop"

foreach ($tool in @("git", "cargo", "rustc")) {
  if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
    throw "Required tool '$tool' not found in PATH."
  }
}

$repoRoot    = Split-Path -Parent $PSScriptRoot
$patchFile   = Join-Path $repoRoot "patches\rustingstrata-rdna2.patch"
$topkComp    = Join-Path $repoRoot "shaders\topk_rows.comp"
$topkSpv     = Join-Path $repoRoot "shaders\topk_rows.spv"
$combineSpv  = Join-Path $repoRoot "shaders\moe_combine.spv"
$routeSpv    = Join-Path $repoRoot "shaders\moe_route.spv"
foreach ($req in @($patchFile, $topkComp, $topkSpv, $combineSpv, $routeSpv)) {
  if (-not (Test-Path $req)) { throw "Missing artifact: $req" }
}

if (-not (Test-Path $InstallDir)) {
  Write-Host "[1/5] Cloning RustingStudio/RustingStrata into $InstallDir..." -ForegroundColor Cyan
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $InstallDir) | Out-Null
  & git clone https://github.com/RustingStudio/RustingStrata.git $InstallDir
  if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
} else {
  Write-Host "[1/5] Fetching updates in $InstallDir..." -ForegroundColor Cyan
  & git -C $InstallDir fetch origin
  if ($LASTEXITCODE -ne 0) { throw "git fetch failed" }
}

Push-Location $InstallDir
try {
  if ($Latest) {
    Write-Host "[2/5] Checking out origin/main..." -ForegroundColor Cyan
    & git checkout --detach origin/main
  } else {
    Write-Host "[2/5] Checking out verified commit $Commit..." -ForegroundColor Cyan
    & git checkout --detach $Commit
  }
  if ($LASTEXITCODE -ne 0) { throw "git checkout failed" }

  Write-Host "[3/5] Installing Vulkan shaders (topk_rows, moe_combine, moe_route) and applying patches/rustingstrata-rdna2.patch..." -ForegroundColor Cyan
  Copy-Item -Path $topkComp   -Destination (Join-Path $InstallDir "src\vulkan\shaders\topk_rows.comp") -Force
  Copy-Item -Path $topkSpv    -Destination (Join-Path $InstallDir "src\vulkan\spv\topk_rows.spv") -Force
  Copy-Item -Path $combineSpv -Destination (Join-Path $InstallDir "src\vulkan\spv\moe_combine.spv") -Force
  Copy-Item -Path $routeSpv   -Destination (Join-Path $InstallDir "src\vulkan\spv\moe_route.spv") -Force

  & git apply --check $patchFile 2>$null
  if ($LASTEXITCODE -eq 0) {
    & git apply $patchFile
    if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
    Write-Host "  Applied rustingstrata-rdna2.patch" -ForegroundColor Green
  } else {
    & git apply --reverse --check $patchFile 2>$null
    if ($LASTEXITCODE -eq 0) {
      Write-Host "  Patch already applied; continuing." -ForegroundColor Yellow
    } else {
      throw "Patch does not apply cleanly on this commit. Use default verified commit ($Commit) or rebase src/gpu_model.rs, src/ops.rs, src/vulkan/mod.rs."
    }
  }

  $env:RUSTFLAGS = "-C target-cpu=native"

  if (-not $SkipTest) {
    Write-Host "[4/5] Running unit & live Vulkan GPU tests (chat, spv_smem, vulkan_topk_rows_matches_cpu)..." -ForegroundColor Cyan
    & cargo test --lib chat
    if ($LASTEXITCODE -ne 0) { throw "chat unit tests failed" }
    & cargo test --lib spv_smem
    if ($LASTEXITCODE -ne 0) { throw "SPIR-V shared-memory check failed" }
    & cargo test --lib vulkan_topk_rows_matches_cpu -- --nocapture
    if ($LASTEXITCODE -ne 0) { throw "GPU topk_rows unit test failed" }
  } else {
    Write-Host "[4/5] Skipping GPU unit test (-SkipTest)." -ForegroundColor Yellow
  }

  Write-Host "[5/5] Building native release binary (RUSTFLAGS='-C target-cpu=native')..." -ForegroundColor Cyan
  & cargo build --release
  if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }

  $bin = Join-Path $InstallDir "target\release\rustingstrata.exe"
  if (-not (Test-Path $bin)) { throw "Expected binary missing: $bin" }

  Write-Host "`nBuild succeeded:" -ForegroundColor Green
  Write-Host "  Binary: $bin"
  & $bin --version
} finally {
  Pop-Location
}
