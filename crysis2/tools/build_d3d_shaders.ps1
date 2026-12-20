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
    $csoPath = Join-Path ([System.IO.Path]::GetTempPath()) ('crysis2-d3d-' + [guid]::NewGuid() + '.cso')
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
Compile-Shader -Source 'ReflShadeOpt.hlsl'       -Profile 'ps_5_0' -Entry 'main'     -HeaderName 'ReflShadeOpt.h'           -VarName 'kReflShadeOptDxbc'
Compile-Shader -Source 'SvoDiffuseTraceOpt.hlsl' -Profile 'cs_5_0' -Entry 'main'     -HeaderName 'SvoDiffuseTraceOpt.h'     -VarName 'kSvoDiffuseTraceOptDxbc'
Compile-Shader -Source 'SvoDiffuseTraceOpt.hlsl' -Profile 'cs_5_0' -Entry 'main'     -HeaderName 'SvoDiffuseTraceFastOpt.h' -VarName 'kSvoDiffuseTraceFastOptDxbc' -Defines @('FAST_MODE=1')
Compile-Shader -Source 'SvoDiffFilterOpt.hlsl'   -Profile 'ps_5_0' -Entry 'PrepPS'   -HeaderName 'SvoDiffFilterPrepPS.h'    -VarName 'kSvoDiffFilterPrepPsDxbc'
Compile-Shader -Source 'SvoDiffFilterOpt.hlsl'   -Profile 'cs_5_0' -Entry 'FilterCS' -HeaderName 'SvoDiffFilterCS.h'        -VarName 'kSvoDiffFilterCsDxbc'       -Defines @('COMPILE_CS=1')
Compile-Shader -Source 'SvoDiffFilterOpt.hlsl'   -Profile 'cs_5_0' -Entry 'FilterCS' -HeaderName 'SvoDiffFilterFastCS.h'    -VarName 'kSvoDiffFilterFastCsDxbc'   -Defines @('COMPILE_CS=1', 'FAST_MODE=1')
