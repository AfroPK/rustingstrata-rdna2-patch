<#
.SYNOPSIS
  Optional: recompile shaders\topk_rows.comp into shaders\topk_rows.spv using glslang or glslc.
  Only needed if you modify shaders\topk_rows.comp (a precompiled Vulkan 1.3 SPIR-V binary is already committed).

.PARAMETER RustingStrataDir
  Path to a RustingStrata checkout providing src\vulkan\shaders\common.glsl.
#>
[CmdletBinding()]
param(
  [string]$RustingStrataDir = "C:\Tools\rustingstrata-main"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$srcNames   = @("topk_rows", "gemv_q", "moe_gemv_q", "qsa_select", "hc_write_norm", "hc_mix_q")
$nofp64List = @("hc_write_norm", "hc_mix_q")
$incDir   = Join-Path $RustingStrataDir "src\vulkan\shaders"

if (-not (Test-Path (Join-Path $incDir "common.glsl"))) {
  throw "common.glsl not found in $incDir. Pass -RustingStrataDir pointing at a RustingStrata checkout."
}

$glslc = Get-Command glslc -ErrorAction SilentlyContinue
$glslang = Get-Command glslang, glslangValidator -ErrorAction SilentlyContinue | Select-Object -First 1

foreach ($name in $srcNames) {
  $srcComp = Join-Path $repoRoot "shaders\$name.comp"
  $outSpv  = Join-Path $repoRoot "shaders\$name.spv"
  if (-not (Test-Path $srcComp)) { throw "Missing shader source: $srcComp" }
  if ($glslc) {
    & $glslc.Source --target-env=vulkan1.3 -O "-I$incDir" -o $outSpv $srcComp
  } elseif ($glslang) {
    $tmp = [System.IO.Path]::Combine([System.IO.Path]::GetTempPath(), "${name}_glslang.comp")
    $src = Get-Content -Raw $srcComp
    $src = $src -replace "(?m)^(#version\s+\d+\r?\n)", "`$1#extension GL_GOOGLE_include_directive : require`n"
    [System.IO.File]::WriteAllText($tmp, $src, (New-Object System.Text.UTF8Encoding($false)))
    try {
      & $glslang.Source -V --target-env vulkan1.3 "-I$incDir" -o $outSpv $tmp
    } finally {
      Remove-Item -Force -ErrorAction SilentlyContinue $tmp
    }
  } else {
    throw "Neither glslc nor glslang found in PATH (install via: scoop install glslang)."
  }
  if ($LASTEXITCODE -ne 0) { throw "SPIR-V compilation failed for $name" }
  Get-Item $outSpv | Select-Object Name, Length, LastWriteTime

  if ($nofp64List -contains $name) {
    $outNoFp64 = Join-Path $repoRoot "shaders\${name}_nofp64.spv"
    if ($glslc) {
      & $glslc.Source --target-env=vulkan1.3 -O -DNO_FP64 "-I$incDir" -o $outNoFp64 $srcComp
    } else {
      $tmp = [System.IO.Path]::Combine([System.IO.Path]::GetTempPath(), "${name}_nofp64_glslang.comp")
      $src = Get-Content -Raw $srcComp
      $src = $src -replace "(?m)^(#version\s+\d+\r?\n)", "`$1#extension GL_GOOGLE_include_directive : require`n#define NO_FP64 1`n"
      [System.IO.File]::WriteAllText($tmp, $src, (New-Object System.Text.UTF8Encoding($false)))
      try {
        & $glslang.Source -V --target-env vulkan1.3 "-I$incDir" -o $outNoFp64 $tmp
      } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmp
      }
    }
    if ($LASTEXITCODE -ne 0) { throw "SPIR-V NO_FP64 compilation failed for $name" }
    Get-Item $outNoFp64 | Select-Object Name, Length, LastWriteTime
  }
}
