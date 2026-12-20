#pragma once

#include <windows.h>

// Crysis 3 Remastered: drop-in D3D11 shader replacements for ReflFilter, ReflShade, DeferredLight, ShadowMask,
// VolFogShadow, TemporalAA, SSDO, and SSR_Compute.
// Every replacement is locked to the exact DXBC byte size and 16-byte checksum of the original game shader.
// ARCRT_D3D11_OPT=0 disables all D3D11 replacements; ARCRT_FAST_MODE=1 selects perceptual fast variants.
namespace d3d11_opt
{
bool Enabled();
void InstallIat(HMODULE exeModule);
FARPROC HookProc(const char* name, FARPROC fn);
} // namespace d3d11_opt
