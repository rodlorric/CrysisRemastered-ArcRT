// 8x8 empty-tile culling pass for Crysis Remastered's RT reflection filter.
//  1. During ReflShade (RunShadeDraw), a UAV-enabled pixel shader marks each 8x8 tile that writes non-empty
//     reflection data into a raw tile mask texture (rawTex).
//  2. Before ReflFilter (RunFilterDraw), if ReflShade didn't mark the current input textures, ReflTileMarkCS
//     generates rawTex directly from the reflection buffer; ReflTileDilateCS then dilates rawTex into dilTex
//     to cover the filter kernel's neighborhood footprint.
//  3. ReflFilter runs with a tile-aware pixel shader that samples dilTex and skips empty 8x8 tiles cleanly.
#include "ReflTileCullPass.h"

#include "CrysisRayQuery.h"
#include "shaders/d3d11/ReflFilterTileFastOpt.h"
#include "shaders/d3d11/ReflFilterTileOpt.h"
#include "shaders/d3d11/ReflShadeTileUavOpt.h"
#include "shaders/d3d11/ReflTileDilateCS.h"
#include "shaders/d3d11/ReflTileMarkCS.h"

#include <atomic>
#include <mutex>

namespace
{
template <typename T> void SafeRelease(T*& p)
{
    if (p != nullptr)
    {
        p->Release();
        p = nullptr;
    }
}

template <typename T, size_t N> void ReleaseArray(T* (&arr)[N])
{
    for (auto*& p : arr)
        SafeRelease(p);
}

struct State
{
    std::mutex mutex;
    ID3D11Device* device = nullptr;
    std::atomic<bool> active{ false };
    std::atomic<bool> tileLogged{ false };
    std::atomic<bool> shadeMarkLogged{ false };

    ID3D11PixelShader* tilePs = nullptr;
    ID3D11PixelShader* shadeUavPs = nullptr;
    ID3D11ComputeShader* markCs = nullptr;
    ID3D11ComputeShader* dilateCs = nullptr;

    ID3D11Texture2D* rawTex = nullptr;
    ID3D11ShaderResourceView* rawSrv = nullptr;
    ID3D11UnorderedAccessView* rawUav = nullptr;

    ID3D11Texture2D* dilTex = nullptr;
    ID3D11ShaderResourceView* dilSrv = nullptr;
    ID3D11UnorderedAccessView* dilUav = nullptr;

    UINT tileW = 0;
    UINT tileH = 0;
} gState;

// Targets the last ReflShade draw wrote while marking tiles (compared by identity only, never dereferenced).
ID3D11Resource* gShadeMarkedRes[2] = {};
UINT gShadeMarkedW = 0;
UINT gShadeMarkedH = 0;
bool gShadeMarked = false;

void ReleaseTileTargetsLocked()
{
    SafeRelease(gState.rawSrv);
    SafeRelease(gState.rawUav);
    SafeRelease(gState.rawTex);
    SafeRelease(gState.dilSrv);
    SafeRelease(gState.dilUav);
    SafeRelease(gState.dilTex);
    gState.tileW = 0;
    gState.tileH = 0;
}

void ClearResourcesLocked()
{
    SafeRelease(gState.tilePs);
    SafeRelease(gState.shadeUavPs);
    SafeRelease(gState.markCs);
    SafeRelease(gState.dilateCs);
    ReleaseTileTargetsLocked();
    gState.active.store(false, std::memory_order_release);
}

bool GetTexture2DDims(ID3D11View* view, UINT& w, UINT& h, ID3D11Resource** outRes = nullptr)
{
    if (view == nullptr)
        return false;

    ID3D11Resource* res = nullptr;
    view->GetResource(&res);
    if (res == nullptr)
        return false;
    if (outRes != nullptr)
        *outRes = res;

    ID3D11Texture2D* tex = nullptr;
    res->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&tex));
    res->Release();
    if (tex == nullptr)
        return false;

    D3D11_TEXTURE2D_DESC desc = {};
    tex->GetDesc(&desc);
    tex->Release();
    w = desc.Width;
    h = desc.Height;
    return w > 0 && h > 0;
}

bool EnsureTileTargetsLocked(UINT tw, UINT th)
{
    if (gState.tileW == tw && gState.tileH == th && gState.dilSrv != nullptr && gState.rawUav != nullptr)
        return true;

    ReleaseTileTargetsLocked();
    if (gState.device == nullptr)
        return false;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = tw;
    td.Height = th;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8_UINT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

    if (FAILED(gState.device->CreateTexture2D(&td, nullptr, &gState.rawTex)) ||
        FAILED(gState.device->CreateTexture2D(&td, nullptr, &gState.dilTex)) ||
        FAILED(gState.device->CreateShaderResourceView(gState.rawTex, nullptr, &gState.rawSrv)) ||
        FAILED(gState.device->CreateUnorderedAccessView(gState.rawTex, nullptr, &gState.rawUav)) ||
        FAILED(gState.device->CreateShaderResourceView(gState.dilTex, nullptr, &gState.dilSrv)) ||
        FAILED(gState.device->CreateUnorderedAccessView(gState.dilTex, nullptr, &gState.dilUav)))
    {
        ReleaseTileTargetsLocked();
        return false;
    }

    gState.tileW = tw;
    gState.tileH = th;
    return true;
}

// The UAV marks only describe the targets' full contents if the draw writes every pixel of both.
bool ReflShadeCoversTargets(ID3D11DeviceContext* ctx, UINT w, UINT h)
{
    D3D11_VIEWPORT vp = {};
    UINT numVp = 1;
    ctx->RSGetViewports(&numVp, &vp);
    if (numVp < 1 || vp.TopLeftX > 0.0f || vp.TopLeftY > 0.0f || vp.TopLeftX + vp.Width < float(w) ||
        vp.TopLeftY + vp.Height < float(h))
        return false;

    bool ok = true;
    ID3D11RasterizerState* rs = nullptr;
    ctx->RSGetState(&rs);
    if (rs != nullptr)
    {
        D3D11_RASTERIZER_DESC rd = {};
        rs->GetDesc(&rd);
        ok = !rd.ScissorEnable;
        rs->Release();
    }

    ID3D11DepthStencilState* ds = nullptr;
    UINT stencilRef = 0;
    ctx->OMGetDepthStencilState(&ds, &stencilRef);
    if (ds != nullptr)
    {
        D3D11_DEPTH_STENCIL_DESC dd = {};
        ds->GetDesc(&dd);
        ok = ok && !dd.DepthEnable && !dd.StencilEnable;
        ds->Release();
    }

    return ok;
}

bool BuildTileMask(ID3D11DeviceContext* ctx, refl_tile::PFN_CSSetShader realCS, ID3D11ShaderResourceView*& outDilSrv,
                   ID3D11PixelShader*& outTilePs)
{
    ID3D11ShaderResourceView* srvs[2] = {};
    ctx->PSGetShaderResources(0, 2, srvs);
    if (srvs[0] == nullptr || srvs[1] == nullptr)
    {
        ReleaseArray(srvs);
        return false;
    }

    ID3D11RenderTargetView* rtv0 = nullptr;
    ctx->OMGetRenderTargets(1, &rtv0, nullptr);

    UINT w0 = 0, h0 = 0, w1 = 0, h1 = 0, wr = 0, hr = 0;
    ID3D11Resource* in0 = nullptr;
    ID3D11Resource* in1 = nullptr;
    const bool dimsOk = GetTexture2DDims(srvs[0], w0, h0, &in0) && GetTexture2DDims(srvs[1], w1, h1, &in1) &&
                        GetTexture2DDims(rtv0, wr, hr) && w0 == w1 && h0 == h1 && w0 == wr && h0 == hr;
    const bool marked = gShadeMarked && in0 == gShadeMarkedRes[0] && in1 == gShadeMarkedRes[1] &&
                        w0 == gShadeMarkedW && h0 == gShadeMarkedH;
    gShadeMarked = false;
    SafeRelease(rtv0);

    if (!dimsOk)
    {
        ReleaseArray(srvs);
        return false;
    }

    const UINT tw = (w0 + 7u) / 8u;
    const UINT th = (h0 + 7u) / 8u;
    ID3D11ShaderResourceView* rawSrv = nullptr;
    ID3D11UnorderedAccessView* rawUav = nullptr;
    ID3D11UnorderedAccessView* dilUav = nullptr;
    ID3D11ComputeShader* markCs = nullptr;
    ID3D11ComputeShader* dilateCs = nullptr;

    {
        std::lock_guard<std::mutex> lock(gState.mutex);
        if (!gState.active.load(std::memory_order_relaxed) || !EnsureTileTargetsLocked(tw, th))
        {
            ReleaseArray(srvs);
            return false;
        }
        rawSrv = gState.rawSrv;
        rawUav = gState.rawUav;
        dilUav = gState.dilUav;
        outDilSrv = gState.dilSrv;
        markCs = gState.markCs;
        dilateCs = gState.dilateCs;
        outTilePs = gState.tilePs;
    }

    ID3D11ComputeShader* prevCs = nullptr;
    ID3D11ShaderResourceView* prevCsSrvs[2] = {};
    ID3D11UnorderedAccessView* prevCsUav0 = nullptr;
    ctx->CSGetShader(&prevCs, nullptr, nullptr);
    ctx->CSGetShaderResources(0, 2, prevCsSrvs);
    ctx->CSGetUnorderedAccessViews(0, 1, &prevCsUav0);

    ID3D11ShaderResourceView* nullSrvs[2] = {};
    ID3D11UnorderedAccessView* nullUav = nullptr;

    if (!marked)
    {
        realCS(ctx, markCs, nullptr, 0);
        ctx->CSSetShaderResources(0, 2, srvs);
        ctx->CSSetUnorderedAccessViews(0, 1, &rawUav, nullptr);
        ctx->Dispatch(tw, th, 1);
        ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
        ctx->CSSetShaderResources(0, 2, nullSrvs);
    }

    realCS(ctx, dilateCs, nullptr, 0);
    ctx->CSSetShaderResources(0, 1, &rawSrv);
    ctx->CSSetUnorderedAccessViews(0, 1, &dilUav, nullptr);
    ctx->Dispatch((tw + 7u) / 8u, (th + 7u) / 8u, 1);
    ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
    ctx->CSSetShaderResources(0, 1, nullSrvs);

    realCS(ctx, prevCs, nullptr, 0);
    ctx->CSSetShaderResources(0, 2, prevCsSrvs);
    ctx->CSSetUnorderedAccessViews(0, 1, &prevCsUav0, nullptr);

    SafeRelease(prevCs);
    ReleaseArray(prevCsSrvs);
    SafeRelease(prevCsUav0);
    ReleaseArray(srvs);

    if (!gState.tileLogged.exchange(true, std::memory_order_relaxed))
        Log("D3D11 ReflFilter tile culling active on %ux%u (%ux%u tiles, marked by ReflShade: %d)", w0, h0, tw, th,
            marked ? 1 : 0);

    return true;
}
} // namespace

namespace refl_tile
{
void Init(ID3D11Device* dev, PFN_CreatePS realCreatePS, PFN_CreateCS realCreateCS, bool fastMode)
{
    std::lock_guard<std::mutex> lock(gState.mutex);
    if (gState.device == dev && gState.active.load(std::memory_order_relaxed))
        return;

    if (gState.device != nullptr)
        ClearResourcesLocked();
    gState.device = dev;

    if (realCreatePS == nullptr || realCreateCS == nullptr)
        return;

    const uint8_t* psCode = fastMode ? kReflFilterTileFastOptPS : kReflFilterTileOptPS;
    const SIZE_T psSize = fastMode ? sizeof(kReflFilterTileFastOptPS) : sizeof(kReflFilterTileOptPS);

    HRESULT hPs = realCreatePS(dev, psCode, psSize, nullptr, &gState.tilePs);
    HRESULT hShade =
        realCreatePS(dev, kReflShadeTileUavOptPS, sizeof(kReflShadeTileUavOptPS), nullptr, &gState.shadeUavPs);
    HRESULT hMark = realCreateCS(dev, kReflTileMarkCS, sizeof(kReflTileMarkCS), nullptr, &gState.markCs);
    HRESULT hDil = realCreateCS(dev, kReflTileDilateCS, sizeof(kReflTileDilateCS), nullptr, &gState.dilateCs);

    if (FAILED(hPs) || FAILED(hShade) || FAILED(hMark) || FAILED(hDil))
    {
        ClearResourcesLocked();
        Log("D3D11 ReflFilter tile culling init failed: ps=0x%08x shade=0x%08x mark=0x%08x dil=0x%08x",
            unsigned(hPs), unsigned(hShade), unsigned(hMark), unsigned(hDil));
        return;
    }

    gState.active.store(true, std::memory_order_release);
    Log("D3D11 ps 0x4dd71883 (ReflFilter) 8x8 empty-tile culling active%s", fastMode ? " (fast mode: 41-tap)" : "");
}

bool IsActive() { return gState.active.load(std::memory_order_acquire); }

void RunShadeDraw(ID3D11DeviceContext* ctx, PFN_PSSetShader realPS, ID3D11PixelShader* origOptShadePs,
                  DrawCallback drawFn, void* drawUser)
{
    gShadeMarked = false;
    ID3D11RenderTargetView* rtvs[3] = {};
    ID3D11DepthStencilView* dsv = nullptr;
    ctx->OMGetRenderTargets(3, rtvs, &dsv);

    UINT w0 = 0, h0 = 0, w1 = 0, h1 = 0;
    ID3D11Resource* r0 = nullptr;
    ID3D11Resource* r1 = nullptr;
    ID3D11PixelShader* shadeUavPs = nullptr;
    ID3D11UnorderedAccessView* rawUav = nullptr;

    bool ok = rtvs[2] == nullptr && GetTexture2DDims(rtvs[0], w0, h0, &r0) &&
              GetTexture2DDims(rtvs[1], w1, h1, &r1) && w0 == w1 && h0 == h1 && ReflShadeCoversTargets(ctx, w0, h0);
    if (ok)
    {
        std::lock_guard<std::mutex> lock(gState.mutex);
        ok = gState.active.load(std::memory_order_relaxed) && EnsureTileTargetsLocked((w0 + 7u) / 8u, (h0 + 7u) / 8u);
        if (ok)
        {
            shadeUavPs = gState.shadeUavPs;
            rawUav = gState.rawUav;
        }
    }

    if (!gState.shadeMarkLogged.exchange(true, std::memory_order_relaxed))
        Log("D3D11 ReflShade tile marking %s", ok ? "active" : "unavailable (ReflFilter uses the compute scan)");

    if (ok)
    {
        const UINT zeros[4] = {};
        ctx->ClearUnorderedAccessViewUint(rawUav, zeros);
        ctx->OMSetRenderTargetsAndUnorderedAccessViews(2, rtvs, dsv, 2, 1, &rawUav, nullptr);
        realPS(ctx, shadeUavPs, nullptr, 0);

        drawFn(drawUser);

        ID3D11UnorderedAccessView* nullUav = nullptr;
        ctx->OMSetRenderTargetsAndUnorderedAccessViews(2, rtvs, dsv, 2, 1, &nullUav, nullptr);
        realPS(ctx, origOptShadePs, nullptr, 0);

        gShadeMarkedRes[0] = r0;
        gShadeMarkedRes[1] = r1;
        gShadeMarkedW = w0;
        gShadeMarkedH = h0;
        gShadeMarked = true;
    }
    else
    {
        drawFn(drawUser);
    }

    ReleaseArray(rtvs);
    SafeRelease(dsv);
}

void RunFilterDraw(ID3D11DeviceContext* ctx, PFN_PSSetShader realPS, PFN_CSSetShader realCS,
                   ID3D11PixelShader* origOptFilterPs, DrawCallback drawFn, void* drawUser)
{
    ID3D11ShaderResourceView* dilSrv = nullptr;
    ID3D11PixelShader* tilePs = nullptr;
    if (!BuildTileMask(ctx, realCS, dilSrv, tilePs))
    {
        drawFn(drawUser);
        return;
    }

    ID3D11ShaderResourceView* prevSrv18 = nullptr;
    ctx->PSGetShaderResources(18, 1, &prevSrv18);
    ctx->PSSetShaderResources(18, 1, &dilSrv);
    realPS(ctx, tilePs, nullptr, 0);

    drawFn(drawUser);

    ctx->PSSetShaderResources(18, 1, &prevSrv18);
    SafeRelease(prevSrv18);
    realPS(ctx, origOptFilterPs, nullptr, 0);
}
} // namespace refl_tile
