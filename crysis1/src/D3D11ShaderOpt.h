#pragma once

#include <windows.h>

// Crysis Remastered: bit-exact (0-diff) D3D11 shader replacements targeting the four heaviest RT/SVO passes
// (ps 0x4dd71883 ReflFilter, ps 0x0d0a4bf8 ReflShade, cs 0xfa050718 SvoDiffuseTrace, ps 0x99183aee SvoDiffFilter).
// Every replacement is locked to the exact DXBC byte size and 16-byte checksum of the original game shader.
// ARCRT_D3D11_OPT=0 disables all D3D11 replacements; ARCRT_FAST_MODE=1 selects perceptual fast variants.
namespace d3d11_opt
{
bool Enabled();
FARPROC HookProc(const char* name, FARPROC fn);
} // namespace d3d11_opt
