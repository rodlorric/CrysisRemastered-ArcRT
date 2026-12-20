#pragma once

#include <d3d11.h>

namespace refl_tile
{
using PFN_CreatePS = HRESULT(STDMETHODCALLTYPE*)(ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*,
                                                 ID3D11PixelShader**);
using PFN_CreateCS = HRESULT(STDMETHODCALLTYPE*)(ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*,
                                                 ID3D11ComputeShader**);
using PFN_PSSetShader = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11PixelShader*,
                                                 ID3D11ClassInstance* const*, UINT);
using PFN_CSSetShader = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11ComputeShader*,
                                                 ID3D11ClassInstance* const*, UINT);
using DrawCallback = void (*)(void* user);

void Init(ID3D11Device* dev, PFN_CreatePS realCreatePS, PFN_CreateCS realCreateCS, bool fastMode);
bool IsActive();

void RunShadeDraw(ID3D11DeviceContext* ctx, PFN_PSSetShader realPS, ID3D11PixelShader* origOptShadePs,
                  DrawCallback drawFn, void* drawUser);

void RunFilterDraw(ID3D11DeviceContext* ctx, PFN_PSSetShader realPS, PFN_CSSetShader realCS,
                   ID3D11PixelShader* origOptFilterPs, DrawCallback drawFn, void* drawUser);
} // namespace refl_tile
