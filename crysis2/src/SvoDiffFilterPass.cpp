// Two-pass replacement for Crysis 2 Remastered's SvoDiffFilter pixel shader.
//  1. PrepPS packs per-pixel SVOGI diffuse inputs into two intermediate render targets (prepTex[0..1]).
//  2. SvoDiffFilterCS loads tiles of prepTex into shared local memory (SLM) and evaluates the spatial filter
//     with far fewer redundant texture fetches, writing results directly to the bound RTVs via cached UAVs
//     (or falling back to scratch UAV textures + CopyResource if an RTV lacks D3D11_BIND_UNORDERED_ACCESS).
#include "SvoDiffFilterPass.h"

#include "CrysisRayQuery.h"
#include "shaders/d3d11/SvoDiffFilterCS.h"
#include "shaders/d3d11/SvoDiffFilterFastCS.h"
#include "shaders/d3d11/SvoDiffFilterPrepPS.h"

#include <atomic>
#include <mutex>
#include <unordered_map>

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
    std::atomic<bool> logged{ false };

    ID3D11PixelShader* prepPs = nullptr;
    ID3D11ComputeShader* filterCs = nullptr;

    ID3D11Texture2D* prepTex[2] = {};
    ID3D11RenderTargetView* prepRtv[2] = {};
    ID3D11ShaderResourceView* prepSrv[2] = {};
    UINT prepW = 0;
    UINT prepH = 0;

    std::unordered_map<ID3D11Resource*, ID3D11UnorderedAccessView*> uavCache;
    ID3D11Texture2D* scratchTex[4] = {};
    ID3D11UnorderedAccessView* scratchUav[4] = {};
    DXGI_FORMAT scratchFmt[4] = {};
    UINT scratchW = 0;
    UINT scratchH = 0;
} gState;

void ClearResourcesLocked()
{
    SafeRelease(gState.prepPs);
    SafeRelease(gState.filterCs);
    ReleaseArray(gState.prepRtv);
    ReleaseArray(gState.prepSrv);
    ReleaseArray(gState.prepTex);
    gState.prepW = 0;
    gState.prepH = 0;

    for (auto& [res, uav] : gState.uavCache)
        SafeRelease(uav);
    gState.uavCache.clear();

    ReleaseArray(gState.scratchUav);
    ReleaseArray(gState.scratchTex);
    for (auto& fmt : gState.scratchFmt)
        fmt = DXGI_FORMAT_UNKNOWN;
    gState.scratchW = 0;
    gState.scratchH = 0;
    gState.active.store(false, std::memory_order_release);
}

bool EnsurePrepTargets(UINT w, UINT h)
{
    if (gState.prepW == w && gState.prepH == h && gState.prepSrv[0] != nullptr && gState.prepSrv[1] != nullptr)
        return true;

    ReleaseArray(gState.prepRtv);
    ReleaseArray(gState.prepSrv);
    ReleaseArray(gState.prepTex);
    gState.prepW = 0;
    gState.prepH = 0;

    constexpr DXGI_FORMAT kPrepFormats[2] = { DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_FLOAT };
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

    for (int i = 0; i < 2; i++)
    {
        td.Format = kPrepFormats[i];
        if (FAILED(gState.device->CreateTexture2D(&td, nullptr, &gState.prepTex[i])) ||
            FAILED(gState.device->CreateRenderTargetView(gState.prepTex[i], nullptr, &gState.prepRtv[i])) ||
            FAILED(gState.device->CreateShaderResourceView(gState.prepTex[i], nullptr, &gState.prepSrv[i])))
        {
            ReleaseArray(gState.prepRtv);
            ReleaseArray(gState.prepSrv);
            ReleaseArray(gState.prepTex);
            return false;
        }
    }

    gState.prepW = w;
    gState.prepH = h;
    return true;
}

bool EnsureScratchUavs(UINT w, UINT h, const D3D11_TEXTURE2D_DESC rdesc[4])
{
    bool same = (gState.scratchW == w && gState.scratchH == h);
    for (int i = 0; i < 4 && same; i++)
        same = (gState.scratchUav[i] != nullptr && gState.scratchFmt[i] == rdesc[i].Format);
    if (same)
        return true;

    ReleaseArray(gState.scratchUav);
    ReleaseArray(gState.scratchTex);
    for (auto& fmt : gState.scratchFmt)
        fmt = DXGI_FORMAT_UNKNOWN;
    gState.scratchW = 0;
    gState.scratchH = 0;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;

    for (int i = 0; i < 4; i++)
    {
        td.Format = rdesc[i].Format;
        if (FAILED(gState.device->CreateTexture2D(&td, nullptr, &gState.scratchTex[i])) ||
            FAILED(gState.device->CreateUnorderedAccessView(gState.scratchTex[i], nullptr, &gState.scratchUav[i])))
            return false;
        gState.scratchFmt[i] = rdesc[i].Format;
    }

    gState.scratchW = w;
    gState.scratchH = h;
    return true;
}

ID3D11UnorderedAccessView* GetOrCreateUav(ID3D11Resource* res, DXGI_FORMAT fmt)
{
    if (auto it = gState.uavCache.find(res); it != gState.uavCache.end())
        return it->second;

    if (gState.uavCache.size() >= 64)
    {
        for (auto& [k, v] : gState.uavCache)
            SafeRelease(v);
        gState.uavCache.clear();
    }

    D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
    ud.Format = fmt;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    ID3D11UnorderedAccessView* uav = nullptr;
    if (FAILED(gState.device->CreateUnorderedAccessView(res, &ud, &uav)))
        return nullptr;

    gState.uavCache[res] = uav;
    return uav;
}

struct ComputeStateSnapshot
{
    ID3D11ComputeShader* cs = nullptr;
    ID3D11Buffer* cb0 = nullptr;
    ID3D11SamplerState* samplers[2] = {};
    ID3D11ShaderResourceView* srvs[6] = {};
    ID3D11ShaderResourceView* srv10 = nullptr;
    ID3D11ShaderResourceView* prep[2] = {};
    ID3D11UnorderedAccessView* uavs[4] = {};

    void Save(ID3D11DeviceContext* ctx)
    {
        ctx->CSGetShader(&cs, nullptr, nullptr);
        ctx->CSGetConstantBuffers(0, 1, &cb0);
        ctx->CSGetSamplers(7, 2, samplers);
        ctx->CSGetShaderResources(0, 6, srvs);
        ctx->CSGetShaderResources(10, 1, &srv10);
        ctx->CSGetShaderResources(20, 2, prep);
        ctx->CSGetUnorderedAccessViews(0, 4, uavs);
    }

    void Restore(ID3D11DeviceContext* ctx, svo_diff_pass::PFN_CSSetShader realCS)
    {
        realCS(ctx, cs, nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, &cb0);
        ctx->CSSetSamplers(7, 2, samplers);
        ctx->CSSetShaderResources(0, 6, srvs);
        ctx->CSSetShaderResources(10, 1, &srv10);
        ctx->CSSetShaderResources(20, 2, prep);
        ctx->CSSetUnorderedAccessViews(0, 4, uavs, nullptr);
    }

    ~ComputeStateSnapshot()
    {
        SafeRelease(cs);
        SafeRelease(cb0);
        ReleaseArray(samplers);
        ReleaseArray(srvs);
        SafeRelease(srv10);
        ReleaseArray(prep);
        ReleaseArray(uavs);
    }
};
} // namespace

namespace svo_diff_pass
{
void Init(ID3D11Device* dev, PFN_CreatePS realCreatePS, PFN_CreateCS realCreateCS, bool fastMode)
{
    std::lock_guard<std::mutex> lock(gState.mutex);
    if (gState.device == dev)
        return;

    if (gState.device != nullptr)
        ClearResourcesLocked();
    gState.device = dev;

    const uint8_t* csData = fastMode ? kSvoDiffFilterFastCsDxbc : kSvoDiffFilterCsDxbc;
    const size_t csSize = fastMode ? kSvoDiffFilterFastCsDxbc_size : kSvoDiffFilterCsDxbc_size;
    if (SUCCEEDED(realCreatePS(dev, kSvoDiffFilterPrepPsDxbc, kSvoDiffFilterPrepPsDxbc_size, nullptr, &gState.prepPs)) &&
        SUCCEEDED(realCreateCS(dev, csData, csSize, nullptr, &gState.filterCs)))
    {
        gState.active.store(true, std::memory_order_release);
    }
    else
    {
        Log("D3D11 SvoDiffFilter SLM shaders creation FAILED");
    }
}

bool IsActive() { return gState.active.load(std::memory_order_acquire); }

void RunDraw(ID3D11DeviceContext* ctx, PFN_PSSetShader realPS, PFN_CSSetShader realCS, ID3D11PixelShader* origFilterPs,
             DrawCallback drawFn, void* drawUser)
{
    ID3D11RenderTargetView* rtvs[4] = {};
    ID3D11DepthStencilView* dsv = nullptr;
    ctx->OMGetRenderTargets(4, rtvs, &dsv);

    ID3D11Resource* res[4] = {};
    D3D11_TEXTURE2D_DESC rdesc[4] = {};
    ID3D11UnorderedAccessView* uavs[4] = {};
    bool ok = true;
    bool directUav = true;

    for (int i = 0; i < 4; i++)
    {
        if (rtvs[i] == nullptr)
        {
            ok = false;
            break;
        }
        rtvs[i]->GetResource(&res[i]);
        ID3D11Texture2D* tex = nullptr;
        if (res[i] == nullptr || FAILED(res[i]->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&tex))) ||
            tex == nullptr)
        {
            ok = false;
            break;
        }
        tex->GetDesc(&rdesc[i]);
        tex->Release();
        if (rdesc[i].Width != rdesc[0].Width || rdesc[i].Height != rdesc[0].Height)
        {
            ok = false;
            break;
        }
        if ((rdesc[i].BindFlags & D3D11_BIND_UNORDERED_ACCESS) == 0)
            directUav = false;
    }

    ID3D11PixelShader* prepPs = nullptr;
    ID3D11ComputeShader* filterCs = nullptr;
    ID3D11RenderTargetView* prepRtv[2] = {};
    ID3D11ShaderResourceView* prepSrv[2] = {};
    ID3D11Texture2D* scratchTex[4] = {};

    if (ok)
    {
        std::lock_guard<std::mutex> lock(gState.mutex);
        ok = (gState.device != nullptr && gState.prepPs != nullptr && gState.filterCs != nullptr);
        if (ok && directUav)
        {
            for (int i = 0; i < 4; i++)
            {
                uavs[i] = GetOrCreateUav(res[i], rdesc[i].Format);
                if (uavs[i] == nullptr)
                {
                    directUav = false;
                    break;
                }
            }
        }
        if (ok && !directUav)
        {
            ok = EnsureScratchUavs(rdesc[0].Width, rdesc[0].Height, rdesc);
            if (ok)
            {
                for (int i = 0; i < 4; i++)
                {
                    uavs[i] = gState.scratchUav[i];
                    scratchTex[i] = gState.scratchTex[i];
                }
            }
        }
        ok = ok && EnsurePrepTargets(rdesc[0].Width, rdesc[0].Height);
        if (ok)
        {
            prepPs = gState.prepPs;
            filterCs = gState.filterCs;
            prepRtv[0] = gState.prepRtv[0];
            prepRtv[1] = gState.prepRtv[1];
            prepSrv[0] = gState.prepSrv[0];
            prepSrv[1] = gState.prepSrv[1];
        }
    }

    if (ok)
    {
        ID3D11Buffer* psCb0 = nullptr;
        ID3D11SamplerState* psSamplers[2] = {};
        ID3D11ShaderResourceView* psSrvs[6] = {};
        ID3D11ShaderResourceView* psSrv10 = nullptr;
        ctx->PSGetConstantBuffers(0, 1, &psCb0);
        ctx->PSGetSamplers(7, 2, psSamplers);
        ctx->PSGetShaderResources(0, 6, psSrvs);
        ctx->PSGetShaderResources(10, 1, &psSrv10);

        // Pass 1: PrepPS using the game's vertex shader (interpolants stay exact)
        ctx->OMSetRenderTargets(2, prepRtv, nullptr);
        realPS(ctx, prepPs, nullptr, 0);
        drawFn(drawUser);

        ID3D11RenderTargetView* nullRtvs[4] = {};
        ctx->OMSetRenderTargets(4, nullRtvs, nullptr);

        // Pass 2: 16x16 SLM-shared 17x17 bilateral + temporal filter writing u0..u3
        ComputeStateSnapshot savedCs;
        savedCs.Save(ctx);

        realCS(ctx, filterCs, nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, &psCb0);
        ctx->CSSetSamplers(7, 2, psSamplers);
        ctx->CSSetShaderResources(0, 6, psSrvs);
        ctx->CSSetShaderResources(10, 1, &psSrv10);
        ctx->CSSetShaderResources(20, 2, prepSrv);
        ctx->CSSetUnorderedAccessViews(0, 4, uavs, nullptr);
        ctx->Dispatch((rdesc[0].Width + 15u) / 16u, (rdesc[0].Height + 15u) / 16u, 1);

        ID3D11UnorderedAccessView* nullUavs[4] = {};
        ID3D11ShaderResourceView* nullSrvs[6] = {};
        ctx->CSSetUnorderedAccessViews(0, 4, nullUavs, nullptr);
        ctx->CSSetShaderResources(0, 6, nullSrvs);
        ctx->CSSetShaderResources(10, 1, nullSrvs);
        ctx->CSSetShaderResources(20, 2, nullSrvs);

        if (!directUav)
        {
            for (int i = 0; i < 4; i++)
                ctx->CopyResource(res[i], scratchTex[i]);
        }

        savedCs.Restore(ctx, realCS);
        ctx->OMSetRenderTargets(4, rtvs, dsv);
        realPS(ctx, origFilterPs, nullptr, 0);

        SafeRelease(psCb0);
        ReleaseArray(psSamplers);
        SafeRelease(psSrv10);
        ReleaseArray(psSrvs);

        if (!gState.logged.exchange(true, std::memory_order_relaxed))
            Log("D3D11 SvoDiffFilter SLM compute active on %ux%u", rdesc[0].Width, rdesc[0].Height);
    }
    else
    {
        drawFn(drawUser);
    }

    ReleaseArray(res);
    ReleaseArray(rtvs);
    SafeRelease(dsv);
}
} // namespace svo_diff_pass
