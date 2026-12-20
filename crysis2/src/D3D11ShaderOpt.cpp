#include "D3D11ShaderOpt.h"

#include "CrysisRayQuery.h"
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
#include <mutex>

namespace
{
// ---- DXBC match table (exact byte size + 16-byte DXBC MD5 checksum at header offset 4) ----
struct ShaderMatch
{
    const char* name;
    size_t origSize;
    uint8_t origMd5[16];
    const uint8_t* optData;
    size_t optSize;
    const uint8_t* fastData;
    size_t fastSize;
};

constexpr size_t kReflFilterSlot = 0;
constexpr size_t kReflShadeSlot = 1;
constexpr size_t kSvoDiffFilterSlot = 2;

constexpr ShaderMatch kPixelTargets[] = {
    {
        "ReflFilter (ps 0x1d575ac7)",
        16444,
        { 0xc7, 0x5a, 0x57, 0x1d, 0x97, 0xea, 0x80, 0xf1, 0x1a, 0x36, 0xbf, 0x0a, 0xb2, 0xa4, 0x09, 0x29 },
        kReflFilterOptDxbc,
        kReflFilterOptDxbc_size,
        kReflFilterFastOptDxbc,
        kReflFilterFastOptDxbc_size,
    },
    {
        "ReflShade (ps 0xd0b64d49)",
        37636,
        { 0x49, 0x4d, 0xb6, 0xd0, 0x62, 0x3e, 0x32, 0x0a, 0x74, 0xe0, 0xdd, 0x1f, 0x56, 0xbc, 0xcb, 0x91 },
        kReflShadeOptDxbc,
        kReflShadeOptDxbc_size,
        nullptr,
        0,
    },
    {
        "SvoDiffFilter (ps 0x494f0675)",
        8440,
        { 0x75, 0x06, 0x4f, 0x49, 0xe0, 0xd9, 0xba, 0x0e, 0x37, 0x79, 0xf6, 0x0a, 0xaa, 0x32, 0x18, 0xe2 },
        nullptr,
        0,
        nullptr,
        0,
    },
};

constexpr ShaderMatch kComputeTargets[] = {
    {
        "SvoDiffuseTrace (cs 0xdcad487d)",
        45660,
        { 0x7d, 0x48, 0xad, 0xdc, 0x3a, 0xb3, 0xa5, 0xb1, 0x5f, 0xba, 0x52, 0xf4, 0x5b, 0xd5, 0x68, 0x80 },
        kSvoDiffuseTraceOptDxbc,
        kSvoDiffuseTraceOptDxbc_size,
        kSvoDiffuseTraceFastOptDxbc,
        kSvoDiffuseTraceFastOptDxbc_size,
    },
};

bool MatchesTarget(const void* bytecode, size_t size, const ShaderMatch& t)
{
    if (bytecode == nullptr || size != t.origSize || size < 20)
        return false;
    const auto* b = static_cast<const uint8_t*>(bytecode);
    return b[0] == 'D' && b[1] == 'X' && b[2] == 'B' && b[3] == 'C' && memcmp(b + 4, t.origMd5, 16) == 0;
}

// ---- Per-vtable hook table (Crysis 2 Remastered creates ~20 probe/WARP devices with distinct vtables) ----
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

using PFN_D3D11CreateDevice = HRESULT(WINAPI*)(IDXGIAdapter*, D3D_DRIVER_TYPE, HMODULE, UINT, const D3D_FEATURE_LEVEL*,
                                               UINT, UINT, ID3D11Device**, D3D_FEATURE_LEVEL*, ID3D11DeviceContext**);
using PFN_Draw = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT);
using PFN_DrawIndexed = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, INT);
using PFN_DrawInstanced = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, UINT, UINT);
using PFN_DrawIndexedInstanced = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, UINT, INT, UINT);
using PFN_DrawAuto = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*);

// D3D11 COM vtable indices (d3d11.h)
constexpr size_t kSlotCreatePixelShader = 15;
constexpr size_t kSlotCreateComputeShader = 18;
constexpr size_t kSlotPSSetShader = 9;
constexpr size_t kSlotDrawIndexed = 12;
constexpr size_t kSlotDraw = 13;
constexpr size_t kSlotDrawIndexedInstanced = 20;
constexpr size_t kSlotDrawInstanced = 21;
constexpr size_t kSlotDrawAuto = 38;
constexpr size_t kSlotCSSetShader = 69;

std::atomic<PFN_D3D11CreateDevice> realD3D11CreateDevice{ nullptr };
VtblHook<svo_diff_pass::PFN_CreatePS> gHookCreatePS;
VtblHook<svo_diff_pass::PFN_CreateCS> gHookCreateCS;
VtblHook<svo_diff_pass::PFN_PSSetShader> gHookPSSetShader;
VtblHook<svo_diff_pass::PFN_CSSetShader> gHookCSSetShader;
VtblHook<PFN_Draw> gHookDraw;
VtblHook<PFN_DrawIndexed> gHookDrawIndexed;
VtblHook<PFN_DrawInstanced> gHookDrawInstanced;
VtblHook<PFN_DrawIndexedInstanced> gHookDrawIndexedInstanced;
VtblHook<PFN_DrawAuto> gHookDrawAuto;

bool gOptEnabled = true;
bool gFastMode = false;
std::once_flag gConfigOnce;

void InitConfig()
{
    std::call_once(gConfigOnce, []
                   {
                       gOptEnabled = SettingInt("ARCRT_D3D11_OPT", 1) != 0;
                       gFastMode = SettingInt("ARCRT_FAST_MODE", 0) != 0;
                   });
}

template <typename ShaderT> struct ShaderSlot
{
    std::atomic<ShaderT*> orig{ nullptr };
    std::atomic<ShaderT*> opt{ nullptr };
};

ShaderSlot<ID3D11PixelShader> gPixelSlots[std::size(kPixelTargets)];
ShaderSlot<ID3D11ComputeShader> gComputeSlots[std::size(kComputeTargets)];
thread_local bool gSvoDiffFilterBound = false;

template <typename DrawFn> void DispatchHookedDraw(ID3D11DeviceContext* ctx, DrawFn&& draw)
{
    if (gSvoDiffFilterBound && svo_diff_pass::IsActive())
    {
        svo_diff_pass::RunDraw(
            ctx, gHookPSSetShader.GetOrig(ctx), gHookCSSetShader.GetOrig(ctx),
            gPixelSlots[kSvoDiffFilterSlot].orig.load(std::memory_order_relaxed),
            [](void* user) { (*static_cast<DrawFn*>(user))(); }, &draw);
    }
    else
    {
        draw();
    }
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

void STDMETHODCALLTYPE hkDrawAuto(ID3D11DeviceContext* ctx)
{
    auto fn = gHookDrawAuto.GetOrig(ctx);
    DispatchHookedDraw(ctx, [&] { fn(ctx); });
}

// Re-patch Draw* vtable slots because d3d11.dll dynamically rewrites them on state transitions.
void EnsureDrawHooks(ID3D11DeviceContext* ctx)
{
    gHookDrawIndexed.Install(ctx, kSlotDrawIndexed, &hkDrawIndexed);
    gHookDraw.Install(ctx, kSlotDraw, &hkDraw);
    gHookDrawIndexedInstanced.Install(ctx, kSlotDrawIndexedInstanced, &hkDrawIndexedInstanced);
    gHookDrawInstanced.Install(ctx, kSlotDrawInstanced, &hkDrawInstanced);
    gHookDrawAuto.Install(ctx, kSlotDrawAuto, &hkDrawAuto);
}

void STDMETHODCALLTYPE hkPSSetShader(ID3D11DeviceContext* ctx, ID3D11PixelShader* ps,
                                     ID3D11ClassInstance* const* instances, UINT count)
{
    gSvoDiffFilterBound = false;

    if (ps != nullptr)
    {
        if (ps == gPixelSlots[kReflFilterSlot].orig.load(std::memory_order_relaxed))
        {
            if (auto* opt = gPixelSlots[kReflFilterSlot].opt.load(std::memory_order_relaxed))
                ps = opt;
        }
        else if (ps == gPixelSlots[kReflShadeSlot].orig.load(std::memory_order_relaxed))
        {
            if (auto* opt = gPixelSlots[kReflShadeSlot].opt.load(std::memory_order_relaxed))
                ps = opt;
        }
        else if (ps == gPixelSlots[kSvoDiffFilterSlot].orig.load(std::memory_order_relaxed))
        {
            gSvoDiffFilterBound = true;
            EnsureDrawHooks(ctx);
        }
    }

    gHookPSSetShader.GetOrig(ctx)(ctx, ps, instances, count);
}

void STDMETHODCALLTYPE hkCSSetShader(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs,
                                     ID3D11ClassInstance* const* instances, UINT count)
{
    if (cs != nullptr && cs == gComputeSlots[0].orig.load(std::memory_order_relaxed))
    {
        if (auto* opt = gComputeSlots[0].opt.load(std::memory_order_relaxed))
            cs = opt;
    }

    gHookCSSetShader.GetOrig(ctx)(ctx, cs, instances, count);
}

void InitDeviceContextAndAuxShaders(ID3D11Device* dev)
{
    ID3D11DeviceContext* ctx = nullptr;
    dev->GetImmediateContext(&ctx);
    if (ctx != nullptr)
    {
        gHookPSSetShader.Install(ctx, kSlotPSSetShader, &hkPSSetShader);
        gHookCSSetShader.Install(ctx, kSlotCSSetShader, &hkCSSetShader);
        EnsureDrawHooks(ctx);
        ctx->Release();
    }

    svo_diff_pass::Init(dev, gHookCreatePS.GetOrig(dev), gHookCreateCS.GetOrig(dev), gFastMode);
}

template <typename ShaderT, typename CreateFn, size_t N>
void ArmShaderReplacement(ID3D11Device* dev, CreateFn realFn, const void* bytecode, SIZE_T size,
                          ID3D11ClassLinkage* linkage, ShaderT* origShader, const ShaderMatch (&targets)[N],
                          ShaderSlot<ShaderT> (&slots)[N])
{
    for (size_t i = 0; i < N; i++)
    {
        const auto& t = targets[i];
        if (!MatchesTarget(bytecode, size, t))
            continue;

        InitDeviceContextAndAuxShaders(dev);
        slots[i].orig.store(origShader, std::memory_order_relaxed);

        if (t.optData == nullptr)
        {
            Log("D3D11 shader intercept armed: %s (%zu B, SLM compute%s)", t.name, size,
                gFastMode ? ", FAST_MODE" : "");
            return;
        }

        const bool useFast = gFastMode && t.fastData != nullptr;
        const uint8_t* data = useFast ? t.fastData : t.optData;
        const size_t dataSize = useFast ? t.fastSize : t.optSize;
        ShaderT* opt = nullptr;
        if (SUCCEEDED(realFn(dev, data, dataSize, linkage, &opt)) && opt != nullptr)
        {
            slots[i].opt.store(opt, std::memory_order_relaxed);
            Log("D3D11 shader replacement armed: %s (%zu -> %zu B%s)", t.name, size, dataSize,
                useFast ? ", FAST_MODE" : "");
        }
        else
        {
            Log("D3D11 shader replacement FAILED to create: %s", t.name);
        }
        return;
    }
}

HRESULT STDMETHODCALLTYPE hkCreatePixelShader(ID3D11Device* dev, const void* bytecode, SIZE_T size,
                                              ID3D11ClassLinkage* linkage, ID3D11PixelShader** out)
{
    auto realFn = gHookCreatePS.GetOrig(dev);
    const HRESULT hr = realFn(dev, bytecode, size, linkage, out);
    if (SUCCEEDED(hr) && out != nullptr && *out != nullptr)
        ArmShaderReplacement(dev, realFn, bytecode, size, linkage, *out, kPixelTargets, gPixelSlots);
    return hr;
}

HRESULT STDMETHODCALLTYPE hkCreateComputeShader(ID3D11Device* dev, const void* bytecode, SIZE_T size,
                                                ID3D11ClassLinkage* linkage, ID3D11ComputeShader** out)
{
    auto realFn = gHookCreateCS.GetOrig(dev);
    const HRESULT hr = realFn(dev, bytecode, size, linkage, out);
    if (SUCCEEDED(hr) && out != nullptr && *out != nullptr)
        ArmShaderReplacement(dev, realFn, bytecode, size, linkage, *out, kComputeTargets, gComputeSlots);
    return hr;
}

HRESULT WINAPI hkD3D11CreateDevice(IDXGIAdapter* adapter, D3D_DRIVER_TYPE driverType, HMODULE software, UINT flags,
                                   const D3D_FEATURE_LEVEL* featureLevels, UINT numLevels, UINT sdkVersion,
                                   ID3D11Device** outDevice, D3D_FEATURE_LEVEL* outLevel,
                                   ID3D11DeviceContext** outContext)
{
    const HRESULT hr = realD3D11CreateDevice.load(std::memory_order_relaxed)(
        adapter, driverType, software, flags, featureLevels, numLevels, sdkVersion, outDevice, outLevel, outContext);
    if (SUCCEEDED(hr) && outDevice != nullptr && *outDevice != nullptr)
    {
        gHookCreatePS.Install(*outDevice, kSlotCreatePixelShader, &hkCreatePixelShader);
        gHookCreateCS.Install(*outDevice, kSlotCreateComputeShader, &hkCreateComputeShader);
    }
    return hr;
}
} // namespace

namespace d3d11_opt
{
bool Enabled()
{
    InitConfig();
    return gOptEnabled;
}

void InstallIat(HMODULE exeModule)
{
    InitConfig();
    if (!Enabled())
        return;

    void* orig = nullptr;
    if (HookIatByName(exeModule, "d3d11.dll", "D3D11CreateDevice", reinterpret_cast<void*>(&hkD3D11CreateDevice),
                      &orig) &&
        orig != nullptr)
    {
        realD3D11CreateDevice.store(reinterpret_cast<PFN_D3D11CreateDevice>(orig), std::memory_order_relaxed);
    }
}

FARPROC HookProc(const char* name, FARPROC fn)
{
    InitConfig();
    if (!Enabled() || name == nullptr || fn == nullptr)
        return fn;

    if (strcmp(name, "D3D11CreateDevice") == 0)
    {
        realD3D11CreateDevice.store(reinterpret_cast<PFN_D3D11CreateDevice>(fn), std::memory_order_relaxed);
        return reinterpret_cast<FARPROC>(&hkD3D11CreateDevice);
    }
    return fn;
}
} // namespace d3d11_opt
