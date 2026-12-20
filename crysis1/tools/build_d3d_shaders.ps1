# Compiles the D3D11 HLSL replacements in src\shaders\d3d11\ into embedded DXBC headers using FXC.
# Usage: tools\build_d3d_shaders.ps1 [-FxcPath <path\to\fxc.exe>] [-OutDir <dir>]
param(
    [string]$FxcPath = $env:FXC_PATH,
    [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'

if (-not $FxcPath) {
    $cmd = Get-Command fxc.exe -ErrorAction SilentlyContinue
    if ($cmd) { $FxcPath = $cmd.Source }
}
if (-not $FxcPath) {
    $kitRoot = 'C:\Program Files (x86)\Windows Kits\10\bin'
    $found = Get-ChildItem -Path $kitRoot -Filter fxc.exe -Recurse -ErrorAction SilentlyContinue |
             Where-Object { $_.FullName -match '\\x64\\fxc\.exe$' } |
             Sort-Object FullName -Descending |
             Select-Object -First 1
    if ($found) { $FxcPath = $found.FullName }
}
if (-not $FxcPath -and [Environment]::UserInteractive) {
    $FxcPath = (Read-Host 'fxc.exe not found. Enter full path to fxc.exe (or press Enter to abort)').Trim('"')
}
if (-not $FxcPath -or -not (Test-Path $FxcPath)) {
    throw 'fxc.exe not found. Install the Windows 10/11 SDK, set FXC_PATH, or pass -FxcPath.'
}

$shaderDir = Join-Path $PSScriptRoot '..\src\shaders\d3d11'
if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot '..\build\generated\shaders\d3d11' }
if (-not (Test-Path $OutDir)) { [void](New-Item -ItemType Directory -Path $OutDir -Force) }
$jobs = @(
    @{ Src = 'ReflFilterOpt.hlsl';      Profile = 'ps_5_0'; Var = 'kReflFilterOptPS';          Out = 'ReflFilterOpt.h';          Defines = @() }
    @{ Src = 'ReflFilterOpt.hlsl';      Profile = 'ps_5_0'; Var = 'kReflFilterFastOptPS';      Out = 'ReflFilterFastOpt.h';      Defines = @('/DFAST_MODE=1') }
    @{ Src = 'ReflFilterOpt.hlsl';      Profile = 'ps_5_0'; Var = 'kReflFilterTileOptPS';      Out = 'ReflFilterTileOpt.h';      Defines = @('/DUSE_TILE_MASK=1') }
    @{ Src = 'ReflFilterOpt.hlsl';      Profile = 'ps_5_0'; Var = 'kReflFilterTileFastOptPS';  Out = 'ReflFilterTileFastOpt.h';  Defines = @('/DUSE_TILE_MASK=1', '/DFAST_MODE=1') }
    @{ Src = 'ReflTileMarkCS.hlsl';     Profile = 'cs_5_0'; Var = 'kReflTileMarkCS';           Out = 'ReflTileMarkCS.h';         Defines = @() }
    @{ Src = 'ReflTileDilateCS.hlsl';   Profile = 'cs_5_0'; Var = 'kReflTileDilateCS';         Out = 'ReflTileDilateCS.h';       Defines = @() }
    @{ Src = 'ReflShadeOpt.hlsl';       Profile = 'ps_5_0'; Var = 'kReflShadeOptPS';           Out = 'ReflShadeOpt.h';           Defines = @() }
    @{ Src = 'ReflShadeOpt.hlsl';       Profile = 'ps_5_0'; Var = 'kReflShadeTileUavOptPS';    Out = 'ReflShadeTileUavOpt.h';    Defines = @('/DUSE_TILE_UAV=1') }
    @{ Src = 'SvoDiffuseTraceOpt.hlsl'; Profile = 'cs_5_0'; Var = 'kSvoDiffuseTraceOptCS';     Out = 'SvoDiffuseTraceOpt.h';     Defines = @() }
    @{ Src = 'SvoDiffuseTraceOpt.hlsl'; Profile = 'cs_5_0'; Var = 'kSvoDiffuseTraceFastOptCS'; Out = 'SvoDiffuseTraceFastOpt.h'; Defines = @('/DFAST_MODE=1') }
    @{ Src = 'SvoDiffFilterOpt.hlsl';   Profile = 'ps_5_0'; Entry = 'PrepPS';   Var = 'kSvoDiffFilterPrepPS'; Out = 'SvoDiffFilterPrepPS.h'; Defines = @() }
    @{ Src = 'SvoDiffFilterOpt.hlsl';   Profile = 'cs_5_0'; Entry = 'FilterCS'; Var = 'kSvoDiffFilterCS';     Out = 'SvoDiffFilterCS.h';     Defines = @('/DCOMPILE_CS=1') }
    @{ Src = 'SvoDiffFilterOpt.hlsl';   Profile = 'cs_5_0'; Entry = 'FilterCS'; Var = 'kSvoDiffFilterFastCS'; Out = 'SvoDiffFilterFastCS.h'; Defines = @('/DCOMPILE_CS=1', '/DFAST_MODE=1') }
)

foreach ($j in $jobs) {
    $src = Join-Path $shaderDir $j.Src
    $out = Join-Path $OutDir $j.Out
    $entry = if ($j.ContainsKey('Entry')) { $j.Entry } else { 'main' }
    & $FxcPath /nologo /T $j.Profile /E $entry /O3 /I $shaderDir @($j.Defines) /Vn $j.Var /Fh $out $src
    if ($LASTEXITCODE -ne 0) { throw "fxc.exe failed on $($j.Src) (exit $LASTEXITCODE)" }
    "wrote $out"
}
