#pragma once

#include <windows.h>

// Crysis 2 Remastered: drop-in D3D11 shader replacements targeting the four heaviest RT/SVO passes
// (ps 0x1d575ac7 ReflFilter, ps 0xd0b64d49 ReflShade, cs 0xdcad487d SvoDiffuseTrace, ps 0x494f0675 SvoDiffFilter).
// Every replacement is locked to the exact DXBC byte size and 16-byte checksum of the original game shader.
// ARCRT_D3D11_OPT=0 disables all D3D11 replacements; ARCRT_FAST_MODE=1 selects perceptual fast variants.
namespace d3d11_opt
{
bool Enabled();
void InstallIat(HMODULE exeModule);
FARPROC HookProc(const char* name, FARPROC fn);
} // namespace d3d11_opt
