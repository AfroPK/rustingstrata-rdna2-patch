<#
.SYNOPSIS
  Clones RustingStrata, installs the Vulkan 1.3 GPU topk_rows shader + RDNA2 patch, runs the GPU bit-exactness test, and builds a native release binary.

.PARAMETER InstallDir
  Target directory for the RustingStrata checkout and release build. Default: C:\Tools\rustingstrata-main

.PARAMETER Commit
  Verified upstream RustingStrata v1.8.4 commit SHA tested on RX 6750 XT (1430b05). Pass -Latest to test against origin/main.

.PARAMETER SkipTest
  Skip the live RX GPU hardware unit tests (`vulkan_topk_rows_matches_cpu`, `vulkan_hc_fusions_bit_exact`, `vulkan_moe_gemv_q_bit_exact`, `vulkan_attn_decode_gqa_matches_g1`, `vulkan_qsa_select_bit_exact`).

.EXAMPLE
  .\scripts\apply-and-build.ps1
  .\scripts\apply-and-build.ps1 -InstallDir C:\Tools\rustingstrata-main -SkipTest
#>
[CmdletBinding()]
param(
  [string]$InstallDir = "C:\Tools\rustingstrata-main",
  [string]$Commit = "1430b0515f5403d40064b119c18d6034b43e5dc7",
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
$spvFiles    = @(
  "topk_rows.spv",
  "hc_write_norm.spv",
  "hc_write_norm_nofp64.spv",
  "hc_mix_q.spv",
  "hc_mix_q_nofp64.spv",
  "gemv_q.spv",
  "moe_gemv_q.spv",
  "qsa_select.spv"
)
if (-not (Test-Path $patchFile)) { throw "Missing artifact: $patchFile" }
foreach ($spv in $spvFiles) {
  $p = Join-Path $repoRoot "shaders\$spv"
  if (-not (Test-Path $p)) { throw "Missing artifact: $p" }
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

  Write-Host "[3/5] Installing precompiled SPIR-V shaders and applying patches/rustingstrata-rdna2.patch..." -ForegroundColor Cyan
  foreach ($spv in $spvFiles) {
    Copy-Item -Path (Join-Path $repoRoot "shaders\$spv") -Destination (Join-Path $InstallDir "src\vulkan\spv\$spv") -Force
  }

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
    Write-Host "[4/5] Running unit & live Vulkan GPU tests (chat, spv_smem, topk_rows, hc_fusions, moe_gemv_q, attn_decode_gqa, qsa_select)..." -ForegroundColor Cyan
    & cargo test --lib chat
    if ($LASTEXITCODE -ne 0) { throw "chat unit tests failed" }
    & cargo test --bin rustingstrata reply_keep_len_drops_speculative_past_eos_and_limit
    if ($LASTEXITCODE -ne 0) { throw "reply_keep_len unit test failed" }
    & cargo test --lib shortlist_oob_sliding_window_and_prompt_ratio
    if ($LASTEXITCODE -ne 0) { throw "shortlist OOB unit test failed" }
    & cargo test --lib on_host_range_parsing
    if ($LASTEXITCODE -ne 0) { throw "host_attn range unit test failed" }
    & cargo test --lib spv_smem
    if ($LASTEXITCODE -ne 0) { throw "SPIR-V shared-memory check failed" }
    & cargo test --lib vulkan_topk_rows_matches_cpu -- --nocapture
    if ($LASTEXITCODE -ne 0) { throw "GPU topk_rows unit test failed" }
    & cargo test --lib vulkan_hc_fusions_bit_exact -- --nocapture
    if ($LASTEXITCODE -ne 0) { throw "GPU HC fusions bit-exact test failed" }
    & cargo test --lib vulkan_moe_gemv_q_bit_exact -- --nocapture
    if ($LASTEXITCODE -ne 0) { throw "GPU moe_gemv_q bit-exact test failed" }
    & cargo test --lib vulkan_attn_decode_gqa_matches_g1 -- --nocapture
    if ($LASTEXITCODE -ne 0) { throw "GPU attn_decode_gqa unit test failed" }
    & cargo test --lib vulkan_qsa_select_bit_exact -- --nocapture
    if ($LASTEXITCODE -ne 0) { throw "GPU qsa_select bit-exact test failed" }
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
