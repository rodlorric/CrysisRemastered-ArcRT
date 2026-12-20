# Compiles a GLSL compute ray-query shader to SPIR-V, validates it, and generates an embedded C++ header.
# Usage: common\build_shader.ps1 -Comp <file.comp> -OutHeader <file.h> -ArrayName <symbol> [-VulkanBin <path>]
param(
    [Parameter(Mandatory = $true)][string]$Comp,
    [Parameter(Mandatory = $true)][string]$OutHeader,
    [Parameter(Mandatory = $true)][string]$ArrayName,
    [string]$VulkanBin = $(if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK 'Bin' } else { '' })
)
$ErrorActionPreference = 'Stop'

if (-not $VulkanBin) {
    $cmd = Get-Command glslangValidator.exe -ErrorAction SilentlyContinue
    if ($cmd) { $VulkanBin = Split-Path -Parent $cmd.Source }
}
if (-not $VulkanBin -or -not (Test-Path (Join-Path $VulkanBin 'glslangValidator.exe'))) {
    throw 'Vulkan SDK not found. Install the Vulkan SDK, set VULKAN_SDK, or pass -VulkanBin.'
}

$spv = Join-Path ([System.IO.Path]::GetTempPath()) ('arcrt-rq-' + [guid]::NewGuid() + '.spv')
try {
    & (Join-Path $VulkanBin 'glslangValidator.exe') -V --target-env vulkan1.2 -S comp $Comp -o $spv
    if ($LASTEXITCODE -ne 0) { throw "glslangValidator failed for $Comp" }
    & (Join-Path $VulkanBin 'spirv-val.exe') --target-env vulkan1.2 --scalar-block-layout $spv
    if ($LASTEXITCODE -ne 0) { throw "spirv-val failed for $Comp" }

    $bytes = [System.IO.File]::ReadAllBytes($spv)
} finally {
    Remove-Item $spv -ErrorAction SilentlyContinue
}

$words = for ($i = 0; $i -lt $bytes.Length; $i += 4) { '0x{0:x8}' -f [BitConverter]::ToUInt32($bytes, $i) }
$compName = Split-Path -Leaf $Comp

$sb = [System.Text.StringBuilder]::new()
[void]$sb.AppendLine('#pragma once')
[void]$sb.AppendLine('')
[void]$sb.AppendLine('#include <cstdint>')
[void]$sb.AppendLine('')
[void]$sb.AppendLine("// Generated from $compName by common/build_shader.ps1. Do not edit by hand.")
[void]$sb.AppendLine("inline constexpr uint32_t ${ArrayName}[] = {")
for ($i = 0; $i -lt $words.Count; $i += 8) {
    [void]$sb.AppendLine('    ' + (($words[$i..([Math]::Min($i + 7, $words.Count - 1))]) -join ', ') + ',')
}
[void]$sb.AppendLine('};')

$outDir = Split-Path -Parent $OutHeader
if ($outDir -and -not (Test-Path $outDir)) {
    [void](New-Item -ItemType Directory -Path $outDir -Force)
}
[System.IO.File]::WriteAllText((Resolve-Path -LiteralPath $outDir).Path + '\' + (Split-Path $OutHeader -Leaf), $sb.ToString())
"wrote $OutHeader ($($bytes.Length) bytes of SPIR-V)"
