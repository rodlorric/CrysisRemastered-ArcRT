[CmdletBinding()]
param(
    [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$shaderDir = Join-Path $root 'src\shaders\d3d11'
if ([string]::IsNullOrEmpty($OutDir)) {
    $OutDir = Join-Path $root 'build\generated\shaders\d3d11'
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$fxc = $env:FXC_PATH
if (-not $fxc -or -not (Test-Path $fxc)) {
    $fxc = Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64\fxc.exe' -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $fxc) {
    throw 'fxc.exe not found in Windows Kits (set FXC_PATH if installed elsewhere)'
}

function Compile-Shader {
    param(
        [string]$Source,
        [string]$Profile,
        [string]$Entry,
        [string]$HeaderName,
        [string]$VarName,
        [string[]]$Defines = @()
    )

    $srcPath = Join-Path $shaderDir $Source
    $csoPath = Join-Path ([System.IO.Path]::GetTempPath()) ('crysis3-d3d-' + [guid]::NewGuid() + '.cso')
    $hdrPath = Join-Path $OutDir $HeaderName

    try {
        $args = @('/nologo', '/O3', '/T', $Profile, '/E', $Entry, '/Fo', $csoPath)
        foreach ($d in $Defines) {
            $args += @('/D', $d)
        }
        $args += $srcPath

        & $fxc @args
        if ($LASTEXITCODE -ne 0) {
            throw "fxc failed for $Source ($HeaderName)"
        }

        $bytes = [System.IO.File]::ReadAllBytes($csoPath)
    } finally {
        Remove-Item $csoPath -ErrorAction SilentlyContinue
    }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine('#pragma once')
    [void]$sb.AppendLine('#include <cstdint>')
    [void]$sb.AppendLine("inline constexpr uint8_t ${VarName}[] = {")
    for ($i = 0; $i -lt $bytes.Length; $i += 16) {
        $end = [Math]::Min($i + 15, $bytes.Length - 1)
        $line = ($bytes[$i..$end] | ForEach-Object { '0x{0:x2}' -f $_ }) -join ', '
        $comma = if ($end -lt ($bytes.Length - 1)) { ',' } else { '' }
        [void]$sb.AppendLine("    $line$comma")
    }
    [void]$sb.AppendLine('};')
    [void]$sb.AppendLine("inline constexpr size_t ${VarName}_size = sizeof(${VarName});")
    [System.IO.File]::WriteAllText($hdrPath, $sb.ToString())
    Write-Host ("Compiled {0,-28} -> {1,6} bytes ({2})" -f $HeaderName, $bytes.Length, $Profile)
}

Compile-Shader -Source 'ReflFilterOpt.hlsl'      -Profile 'ps_5_0' -Entry 'main'     -HeaderName 'ReflFilterOpt.h'          -VarName 'kReflFilterOptDxbc'
Compile-Shader -Source 'ReflFilterOpt.hlsl'      -Profile 'ps_5_0' -Entry 'main'     -HeaderName 'ReflFilterFastOpt.h'      -VarName 'kReflFilterFastOptDxbc'     -Defines @('FAST_MODE=1')
Compile-Shader -Source 'ReflFilterOpt.hlsl'      -Profile 'ps_5_0' -Entry 'main'     -HeaderName 'ReflFilterMedOpt.h'       -VarName 'kReflFilterMedOptDxbc'      -Defines @('TAP_COUNT=45')
Compile-Shader -Source 'ReflFilterOpt.hlsl'      -Profile 'ps_5_0' -Entry 'main'     -HeaderName 'ReflFilterMedFastOpt.h'   -VarName 'kReflFilterMedFastOptDxbc'  -Defines @('TAP_COUNT=45', 'FAST_MODE=1')
Compile-Shader -Source 'ReflShadeOpt.hlsl'       -Profile 'ps_5_0' -Entry 'main'     -HeaderName 'ReflShadeOpt.h'           -VarName 'kReflShadeOptDxbc'
Compile-Shader -Source 'ReflShadeOpt.hlsl'       -Profile 'ps_5_0' -Entry 'main'     -HeaderName 'ReflShadeFastOpt.h'       -VarName 'kReflShadeFastOptDxbc'      -Defines @('FAST_MODE=1')
Compile-Shader -Source 'SsdoOpt.hlsl'            -Profile 'cs_5_0' -Entry 'main'             -HeaderName 'SsdoOpt.h'                -VarName 'kSsdoOptDxbc'
Compile-Shader -Source 'SsdoOpt.hlsl'            -Profile 'cs_5_0' -Entry 'main'             -HeaderName 'SsdoFastOpt.h'            -VarName 'kSsdoFastOptDxbc'           -Defines @('FAST_MODE=1')
Compile-Shader -Source 'ShadowMaskOpt.hlsl'      -Profile 'ps_5_0' -Entry 'main'             -HeaderName 'ShadowMaskOpt.h'          -VarName 'kShadowMaskOptDxbc'
Compile-Shader -Source 'ShadowMaskOpt.hlsl'      -Profile 'ps_5_0' -Entry 'main'             -HeaderName 'ShadowMaskFastOpt.h'      -VarName 'kShadowMaskFastOptDxbc'     -Defines @('FAST_MODE=1')
Compile-Shader -Source 'VolFogShadowOpt.hlsl'    -Profile 'ps_5_0' -Entry 'main'             -HeaderName 'VolFogShadowOpt.h'        -VarName 'kVolFogShadowOptDxbc'
Compile-Shader -Source 'VolFogShadowOpt.hlsl'    -Profile 'ps_5_0' -Entry 'main'             -HeaderName 'VolFogShadowFastOpt.h'    -VarName 'kVolFogShadowFastOptDxbc'   -Defines @('FAST_MODE=1')
Compile-Shader -Source 'SsrComputeOpt.hlsl'      -Profile 'cs_5_0' -Entry 'main'             -HeaderName 'SsrComputeOpt.h'          -VarName 'kSsrComputeOptDxbc'
Compile-Shader -Source 'SsrComputeOpt.hlsl'      -Profile 'cs_5_0' -Entry 'main'             -HeaderName 'SsrComputeFastOpt.h'      -VarName 'kSsrComputeFastOptDxbc'     -Defines @('FAST_MODE=1')
Compile-Shader -Source 'DeferredLightOpt.hlsl'   -Profile 'ps_5_0' -Entry 'main'             -HeaderName 'DeferredLightOpt.h'       -VarName 'kDeferredLightOptDxbc'
Compile-Shader -Source 'DeferredLightOpt.hlsl'   -Profile 'ps_5_0' -Entry 'main'             -HeaderName 'DeferredLightFastOpt.h'   -VarName 'kDeferredLightFastOptDxbc'  -Defines @('FAST_MODE=1')
Compile-Shader -Source 'TemporalAaOpt.hlsl'      -Profile 'ps_5_0' -Entry 'main'             -HeaderName 'TemporalAaOpt.h'          -VarName 'kTemporalAaOptDxbc'
