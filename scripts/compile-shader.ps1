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
$srcComp  = Join-Path $repoRoot "shaders\topk_rows.comp"
$outSpv   = Join-Path $repoRoot "shaders\topk_rows.spv"
$incDir   = Join-Path $RustingStrataDir "src\vulkan\shaders"

if (-not (Test-Path (Join-Path $incDir "common.glsl"))) {
  throw "common.glsl not found in $incDir. Pass -RustingStrataDir pointing at a RustingStrata checkout."
}

$glslc = Get-Command glslc -ErrorAction SilentlyContinue
$glslang = Get-Command glslang, glslangValidator -ErrorAction SilentlyContinue | Select-Object -First 1

if ($glslc) {
  & $glslc.Source --target-env=vulkan1.3 -O "-I$incDir" -o $outSpv $srcComp
} elseif ($glslang) {
  & $glslang.Source -V --target-env vulkan1.3 "-I$incDir" -o $outSpv $srcComp
} else {
  throw "Neither glslc nor glslang found in PATH (install via: scoop install glslang)."
}

if ($LASTEXITCODE -ne 0) { throw "SPIR-V compilation failed" }
Get-Item $outSpv | Select-Object Name, Length, LastWriteTime
