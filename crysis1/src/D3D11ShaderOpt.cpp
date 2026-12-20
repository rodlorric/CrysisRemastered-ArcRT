#include "D3D11ShaderOpt.h"

#include "CrysisRayQuery.h"
#include "ReflTileCullPass.h"
#include "SvoDiffFilterPass.h"

#include "shaders/d3d11/ReflFilterFastOpt.h"
#include "shaders/d3d11/ReflFilterOpt.h"
#include "shaders/d3d11/ReflShadeOpt.h"
#include "shaders/d3d11/SvoDiffuseTraceFastOpt.h"
#include "shaders/d3d11/SvoDiffuseTraceOpt.h"

#include <d3d11.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <mutex>

// How it works
// ------------
// Intercepting D3D11CreateDevice hooks CreatePixelShader / CreateComputeShader on the device and shader-bind / draw
// calls on the immediate context. Each target shader is matched by exact DXBC byte size and 16-byte header MD5:
//  - ps 0x4dd71883 (ReflFilter) + ps 0x0d0a4bf8 (ReflShade): ReflTileCullPass marks non-zero 8x8 tiles via UAV (u2),
//    dilates 3x3 tiles, and skips empty tiles completely in ReflFilter.
//  - ps 0x99183aee (SvoDiffFilter): SvoDiffFilterPass replaces it with a PrepPS pass + 16x16 SLM compute filter.
//  - cs 0xfa050718 (SvoDiffuseTrace): replaced directly with the optimized compute shader.
// Setting ARCRT_FAST_MODE=1 selects the perceptual fast variants of ReflFilter, SvoDiffFilter, and SvoDiffuseTrace.

namespace
{
// Exact DXBC byte sizes and 16-byte MD5 checksums (bytes 4..19 of the DXBC header) of the game shaders we replace.
struct ShaderDesc
{
    const char* name;
    SIZE_T origSize;
    uint8_t origChecksum[16];
    const uint8_t* optCode;
    SIZE_T optSize;
    const uint8_t* fastCode;
    SIZE_T fastSize;
};

constexpr size_t kReflFilterSlot = 0;
constexpr size_t kReflShadeSlot = 1;
constexpr size_t kSvoDiffFilterSlot = 2;

constexpr ShaderDesc kPixelShaders[] = {
    {
        "ps 0x4dd71883 (ReflFilter)",
        14108,
        { 0xda, 0x7e, 0x21, 0x8b, 0x79, 0x7f, 0xff, 0x77, 0x0a, 0xce, 0x33, 0x97, 0x88, 0x94, 0x23, 0x14 },
        kReflFilterOptPS,
        sizeof(kReflFilterOptPS),
        kReflFilterFastOptPS,
        sizeof(kReflFilterFastOptPS),
    },
    {
        "ps 0x0d0a4bf8 (ReflShade)",
        21016,
        { 0x7d, 0x45, 0xc2, 0x1a, 0x2d, 0x5f, 0xff, 0x58, 0x5a, 0x7d, 0xb0, 0x7a, 0x40, 0xa9, 0x9d, 0x1c },
        kReflShadeOptPS,
        sizeof(kReflShadeOptPS),
        nullptr,
        0,
    },
    {
        "ps 0x99183aee (SvoDiffFilter)",
        7760,
        { 0xee, 0x3a, 0x18, 0x99, 0x09, 0x59, 0x39, 0xa0, 0x46, 0x62, 0xb8, 0x8d, 0x09, 0xc7, 0x3c, 0x50 },
        nullptr,
        0,
        nullptr,
        0,
    },
};

constexpr ShaderDesc kComputeShaders[] = {
    {
        "cs 0xfa050718 (SvoDiffuseTrace)",
        36348,
        { 0x12, 0x8d, 0xd2, 0x80, 0x44, 0x81, 0x39, 0xeb, 0x4c, 0xb8, 0xbd, 0x30, 0x69, 0xcc, 0xec, 0xff },
        kSvoDiffuseTraceOptCS,
        sizeof(kSvoDiffuseTraceOptCS),
        kSvoDiffuseTraceFastOptCS,
        sizeof(kSvoDiffuseTraceFastOptCS),
    },
};

template <typename ShaderT> struct ShaderSlot
{
    std::atomic<ShaderT*> orig{ nullptr };
    std::atomic<ShaderT*> opt{ nullptr };
};

// ID3D11Device / ID3D11DeviceContext vtable indices (Windows SDK d3d11.h)
constexpr size_t kSlotCreatePixelShader = 15;
constexpr size_t kSlotCreateComputeShader = 18;
constexpr size_t kSlotPSSetShader = 9;
constexpr size_t kSlotDrawIndexed = 12;
constexpr size_t kSlotDraw = 13;
constexpr size_t kSlotDrawIndexedInstanced = 20;
constexpr size_t kSlotDrawInstanced = 21;
constexpr size_t kSlotCSSetShader = 69;

template <typename Fn> class VtblHook
{
public:
    bool Install(void* obj, size_t slot, Fn hook)
    {
        if (obj == nullptr)
            return false;
        void** vtbl = *reinterpret_cast<void***>(obj);
        if (vtbl == nullptr)
            return false;

        std::lock_guard<std::mutex> lock(mu_);
        if (vtbl[slot] == reinterpret_cast<void*>(hook))
            return true;

        DWORD old = 0;
        if (!VirtualProtect(&vtbl[slot], sizeof(void*), PAGE_READWRITE, &old))
            return false;
        void* prev = InterlockedExchangePointer(&vtbl[slot], reinterpret_cast<void*>(hook));
        VirtualProtect(&vtbl[slot], sizeof(void*), old, &old);

        if (prev != reinterpret_cast<void*>(hook))
        {
            const size_t n = count_.load(std::memory_order_relaxed);
            for (size_t i = 0; i < n; i++)
            {
                if (entries_[i].vtbl == vtbl)
                {
                    entries_[i].orig = reinterpret_cast<Fn>(prev);
                    return true;
                }
            }
            if (n < kMax)
            {
                entries_[n] = { vtbl, reinterpret_cast<Fn>(prev) };
                count_.store(n + 1, std::memory_order_release);
            }
        }
        return true;
    }

    Fn GetOrig(void* obj) const
    {
        void** vtbl = *reinterpret_cast<void***>(obj);
        const size_t n = count_.load(std::memory_order_acquire);
        for (size_t i = 0; i < n; i++)
        {
            if (entries_[i].vtbl == vtbl)
                return entries_[i].orig;
        }
        return n > 0 ? entries_[0].orig : nullptr;
    }

private:
    static constexpr size_t kMax = 32;
    struct Entry
    {
        void** vtbl;
        Fn orig;
    };
    mutable std::mutex mu_;
    Entry entries_[kMax] = {};
    std::atomic<size_t> count_{ 0 };
};

using PFN_D3D11CreateDevice = HRESULT(WINAPI*)(IDXGIAdapter*, D3D_DRIVER_TYPE, HMODULE, UINT,
                                               const D3D_FEATURE_LEVEL*, UINT, UINT, ID3D11Device**,
                                               D3D_FEATURE_LEVEL*, ID3D11DeviceContext**);
using PFN_Draw = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT);
using PFN_DrawIndexed = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, INT);
using PFN_DrawInstanced = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, UINT, UINT);
using PFN_DrawIndexedInstanced = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, UINT, INT, UINT);

std::mutex gInitMutex;
std::atomic<PFN_D3D11CreateDevice> realCreateDevice{ nullptr };

VtblHook<svo_diff_pass::PFN_CreatePS> gHookCreatePS;
VtblHook<svo_diff_pass::PFN_CreateCS> gHookCreateCS;
VtblHook<svo_diff_pass::PFN_PSSetShader> gHookPSSetShader;
VtblHook<svo_diff_pass::PFN_CSSetShader> gHookCSSetShader;
VtblHook<PFN_Draw> gHookDraw;
VtblHook<PFN_DrawIndexed> gHookDrawIndexed;
VtblHook<PFN_DrawInstanced> gHookDrawInstanced;
VtblHook<PFN_DrawIndexedInstanced> gHookDrawIndexedInstanced;

ShaderSlot<ID3D11PixelShader> gPixelSlots[std::size(kPixelShaders)];
ShaderSlot<ID3D11ComputeShader> gComputeSlots[std::size(kComputeShaders)];

thread_local bool gReflFilterBound = false;
thread_local bool gReflShadeBound = false;
thread_local bool gSvoDiffFilterBound = false;

bool FastMode()
{
    static const bool fast = SettingInt("ARCRT_FAST_MODE", 0) != 0;
    return fast;
}

bool MatchShader(const void* code, SIZE_T size, const ShaderDesc& desc)
{
    return size == desc.origSize && size >= 20 &&
           memcmp(static_cast<const uint8_t*>(code) + 4, desc.origChecksum, 16) == 0;
}

template <typename DrawFn> void DispatchHookedDraw(ID3D11DeviceContext* ctx, DrawFn&& draw)
{
    auto cb = [](void* user) { (*static_cast<DrawFn*>(user))(); };

    if (gSvoDiffFilterBound && svo_diff_pass::IsActive())
    {
        svo_diff_pass::RunDraw(ctx, gHookPSSetShader.GetOrig(ctx), gHookCSSetShader.GetOrig(ctx),
                               gPixelSlots[kSvoDiffFilterSlot].opt.load(std::memory_order_relaxed), cb, &draw);
        return;
    }

    if (gReflShadeBound && refl_tile::IsActive())
    {
        refl_tile::RunShadeDraw(ctx, gHookPSSetShader.GetOrig(ctx),
                                gPixelSlots[kReflShadeSlot].opt.load(std::memory_order_relaxed), cb, &draw);
        return;
    }

    if (gReflFilterBound && refl_tile::IsActive())
    {
        refl_tile::RunFilterDraw(ctx, gHookPSSetShader.GetOrig(ctx), gHookCSSetShader.GetOrig(ctx),
                                 gPixelSlots[kReflFilterSlot].opt.load(std::memory_order_relaxed), cb, &draw);
        return;
    }

    draw();
}

void STDMETHODCALLTYPE hkDraw(ID3D11DeviceContext* ctx, UINT vertexCount, UINT startVertex)
{
    auto fn = gHookDraw.GetOrig(ctx);
    DispatchHookedDraw(ctx, [&] { fn(ctx, vertexCount, startVertex); });
}

void STDMETHODCALLTYPE hkDrawIndexed(ID3D11DeviceContext* ctx, UINT indexCount, UINT startIndex, INT baseVertex)
{
    auto fn = gHookDrawIndexed.GetOrig(ctx);
    DispatchHookedDraw(ctx, [&] { fn(ctx, indexCount, startIndex, baseVertex); });
}

void STDMETHODCALLTYPE hkDrawInstanced(ID3D11DeviceContext* ctx, UINT vertexCount, UINT instanceCount,
                                       UINT startVertex, UINT startInstance)
{
    auto fn = gHookDrawInstanced.GetOrig(ctx);
    DispatchHookedDraw(ctx, [&] { fn(ctx, vertexCount, instanceCount, startVertex, startInstance); });
}

void STDMETHODCALLTYPE hkDrawIndexedInstanced(ID3D11DeviceContext* ctx, UINT indexCount, UINT instanceCount,
                                              UINT startIndex, INT baseVertex, UINT startInstance)
{
    auto fn = gHookDrawIndexedInstanced.GetOrig(ctx);
    DispatchHookedDraw(ctx, [&] { fn(ctx, indexCount, instanceCount, startIndex, baseVertex, startInstance); });
}

void EnsureDrawHooks(ID3D11DeviceContext* ctx)
{
    // d3d11.dll rewrites its Draw* vtable thunks as pipeline state changes; re-install when needed.
    gHookDraw.Install(ctx, kSlotDraw, &hkDraw);
    gHookDrawIndexed.Install(ctx, kSlotDrawIndexed, &hkDrawIndexed);
    gHookDrawInstanced.Install(ctx, kSlotDrawInstanced, &hkDrawInstanced);
    gHookDrawIndexedInstanced.Install(ctx, kSlotDrawIndexedInstanced, &hkDrawIndexedInstanced);
}

void STDMETHODCALLTYPE hkPSSetShader(ID3D11DeviceContext* ctx, ID3D11PixelShader* ps,
                                     ID3D11ClassInstance* const* classInstances, UINT numClassInstances)
{
    bool isReflFilter = false;
    bool isReflShade = false;
    bool isSvoDiff = false;
    if (ps != nullptr && numClassInstances == 0)
    {
        for (size_t i = 0; i < std::size(gPixelSlots); i++)
        {
            if (ps == gPixelSlots[i].orig.load(std::memory_order_acquire))
            {
                isReflFilter = (i == kReflFilterSlot);
                isReflShade = (i == kReflShadeSlot);
                isSvoDiff = (i == kSvoDiffFilterSlot);
                ps = gPixelSlots[i].opt.load(std::memory_order_relaxed);
                break;
            }
        }
    }

    gReflFilterBound = isReflFilter;
    gReflShadeBound = isReflShade;
    gSvoDiffFilterBound = isSvoDiff;
    if ((isSvoDiff && svo_diff_pass::IsActive()) || ((isReflFilter || isReflShade) && refl_tile::IsActive()))
        EnsureDrawHooks(ctx);

    gHookPSSetShader.GetOrig(ctx)(ctx, ps, classInstances, numClassInstances);
}

void STDMETHODCALLTYPE hkCSSetShader(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs,
                                     ID3D11ClassInstance* const* classInstances, UINT numClassInstances)
{
    if (cs != nullptr && numClassInstances == 0)
    {
        for (const auto& slot : gComputeSlots)
        {
            if (cs == slot.orig.load(std::memory_order_acquire))
            {
                cs = slot.opt.load(std::memory_order_relaxed);
                break;
            }
        }
    }

    gHookCSSetShader.GetOrig(ctx)(ctx, cs, classInstances, numClassInstances);
}

bool EnsureContextHooked(ID3D11Device* device)
{
    ID3D11DeviceContext* ctx = nullptr;
    device->GetImmediateContext(&ctx);
    if (ctx == nullptr)
        return false;

    bool ok = gHookPSSetShader.Install(ctx, kSlotPSSetShader, &hkPSSetShader) &&
              gHookCSSetShader.Install(ctx, kSlotCSSetShader, &hkCSSetShader);
    ctx->Release();
    return ok;
}

template <typename ShaderT, typename CreateFn, size_t N>
void ArmShaderReplacement(ID3D11Device* device, const void* code, SIZE_T size, ShaderT* created, CreateFn createFn,
                          const ShaderDesc (&descs)[N], ShaderSlot<ShaderT> (&slots)[N], bool isPixel)
{
    for (size_t i = 0; i < N; i++)
    {
        if (!MatchShader(code, size, descs[i]) || slots[i].orig.load(std::memory_order_acquire) != nullptr)
            continue;

        std::lock_guard<std::mutex> lock(gInitMutex);
        if (slots[i].orig.load(std::memory_order_relaxed) != nullptr || !EnsureContextHooked(device))
            return;

        ShaderT* opt = nullptr;
        HRESULT hr = S_OK;
        const bool useFast = FastMode() && descs[i].fastCode != nullptr;
        const uint8_t* replCode = useFast ? descs[i].fastCode : descs[i].optCode;
        const SIZE_T replSize = useFast ? descs[i].fastSize : descs[i].optSize;
        if (replCode != nullptr)
            hr = createFn(device, replCode, replSize, nullptr, &opt);
        else
            opt = created;

        if (SUCCEEDED(hr) && opt != nullptr)
        {
            created->AddRef();
            slots[i].opt.store(opt, std::memory_order_relaxed);
            if (isPixel && (i == kReflFilterSlot || i == kReflShadeSlot))
                refl_tile::Init(device, gHookCreatePS.GetOrig(device), gHookCreateCS.GetOrig(device), FastMode());
            else if (isPixel && i == kSvoDiffFilterSlot)
                svo_diff_pass::Init(device, gHookCreatePS.GetOrig(device), gHookCreateCS.GetOrig(device), FastMode());
            slots[i].orig.store(created, std::memory_order_release);
            Log("D3D11 %s %s replacement active", descs[i].name, useFast ? "fast-mode" : "optimized");
        }
        else
        {
            Log("D3D11 %s replacement creation failed: 0x%08x", descs[i].name, unsigned(hr));
        }
        return;
    }
}

HRESULT STDMETHODCALLTYPE hkCreatePixelShader(ID3D11Device* device, const void* code, SIZE_T size,
                                              ID3D11ClassLinkage* linkage, ID3D11PixelShader** out)
{
    auto realFn = gHookCreatePS.GetOrig(device);
    HRESULT hr = realFn(device, code, size, linkage, out);
    if (SUCCEEDED(hr) && out != nullptr && *out != nullptr && size >= 20)
        ArmShaderReplacement(device, code, size, *out, realFn, kPixelShaders, gPixelSlots, true);
    return hr;
}

HRESULT STDMETHODCALLTYPE hkCreateComputeShader(ID3D11Device* device, const void* code, SIZE_T size,
                                                ID3D11ClassLinkage* linkage, ID3D11ComputeShader** out)
{
    auto realFn = gHookCreateCS.GetOrig(device);
    HRESULT hr = realFn(device, code, size, linkage, out);
    if (SUCCEEDED(hr) && out != nullptr && *out != nullptr && size >= 20)
        ArmShaderReplacement(device, code, size, *out, realFn, kComputeShaders, gComputeSlots, false);
    return hr;
}

HRESULT WINAPI hkD3D11CreateDevice(IDXGIAdapter* adapter, D3D_DRIVER_TYPE driverType, HMODULE software, UINT flags,
                                   const D3D_FEATURE_LEVEL* featureLevels, UINT featureLevelCount, UINT sdkVersion,
                                   ID3D11Device** outDevice, D3D_FEATURE_LEVEL* outLevel,
                                   ID3D11DeviceContext** outContext)
{
    auto fn = realCreateDevice.load(std::memory_order_relaxed);
    HRESULT hr = fn(adapter, driverType, software, flags, featureLevels, featureLevelCount, sdkVersion, outDevice,
                    outLevel, outContext);
    if (SUCCEEDED(hr) && outDevice != nullptr && *outDevice != nullptr)
    {
        gHookCreatePS.Install(*outDevice, kSlotCreatePixelShader, &hkCreatePixelShader);
        gHookCreateCS.Install(*outDevice, kSlotCreateComputeShader, &hkCreateComputeShader);
    }

    return hr;
}
} // namespace

bool d3d11_opt::Enabled()
{
    static const bool enabled = SettingInt("ARCRT_D3D11_OPT", 1) != 0;
    return enabled;
}

FARPROC d3d11_opt::HookProc(const char* name, FARPROC fn)
{
    if (!Enabled() || fn == nullptr || strcmp(name, "D3D11CreateDevice") != 0)
        return fn;

    realCreateDevice.store(reinterpret_cast<PFN_D3D11CreateDevice>(fn), std::memory_order_relaxed);
    return reinterpret_cast<FARPROC>(&hkD3D11CreateDevice);
}
