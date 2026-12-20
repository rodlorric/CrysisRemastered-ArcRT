#include "D3D11ShaderOpt.h"

#include "CrysisRayQuery.h"

#include "shaders/d3d11/DeferredLightFastOpt.h"
#include "shaders/d3d11/DeferredLightOpt.h"
#include "shaders/d3d11/ReflFilterFastOpt.h"
#include "shaders/d3d11/ReflFilterMedFastOpt.h"
#include "shaders/d3d11/ReflFilterMedOpt.h"
#include "shaders/d3d11/ReflFilterOpt.h"
#include "shaders/d3d11/ReflShadeFastOpt.h"
#include "shaders/d3d11/ReflShadeOpt.h"
#include "shaders/d3d11/ShadowMaskFastOpt.h"
#include "shaders/d3d11/ShadowMaskOpt.h"
#include "shaders/d3d11/SsdoFastOpt.h"
#include "shaders/d3d11/SsdoOpt.h"
#include "shaders/d3d11/SsrComputeFastOpt.h"
#include "shaders/d3d11/SsrComputeOpt.h"
#include "shaders/d3d11/TemporalAaOpt.h"
#include "shaders/d3d11/VolFogShadowFastOpt.h"
#include "shaders/d3d11/VolFogShadowOpt.h"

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

constexpr ShaderMatch kPixelTargets[] = {
    {
        "ReflFilter (ps 0xc0fc68dd)",
        16352,
        { 0xdd, 0x68, 0xfc, 0xc0, 0x63, 0x60, 0x91, 0xd8, 0xbb, 0x74, 0x87, 0xf5, 0x0e, 0x40, 0x41, 0x42 },
        kReflFilterOptDxbc,
        kReflFilterOptDxbc_size,
        kReflFilterFastOptDxbc,
        kReflFilterFastOptDxbc_size,
    },
    {
        "ReflFilter_Med (ps 0x2dc99ce3)",
        16352,
        { 0xe3, 0x9c, 0xc9, 0x2d, 0xe5, 0x11, 0xd6, 0xec, 0xfe, 0x35, 0x8c, 0x96, 0xab, 0x2e, 0x37, 0xbf },
        kReflFilterMedOptDxbc,
        kReflFilterMedOptDxbc_size,
        kReflFilterMedFastOptDxbc,
        kReflFilterMedFastOptDxbc_size,
    },
    {
        "ReflShade (ps 0xa4623a45)",
        33696,
        { 0x45, 0x3a, 0x62, 0xa4, 0x59, 0x38, 0x58, 0xd2, 0xec, 0x1f, 0xac, 0x4a, 0x10, 0x1e, 0xb1, 0xad },
        kReflShadeOptDxbc,
        kReflShadeOptDxbc_size,
        kReflShadeFastOptDxbc,
        kReflShadeFastOptDxbc_size,
    },
    {
        "ShadowMask (ps 0xc4f7400c)",
        8272,
        { 0x0c, 0x40, 0xf7, 0xc4, 0x7b, 0x80, 0x1b, 0xe7, 0x25, 0x0b, 0x97, 0x33, 0x4b, 0xf5, 0x3e, 0x8b },
        kShadowMaskOptDxbc,
        kShadowMaskOptDxbc_size,
        kShadowMaskFastOptDxbc,
        kShadowMaskFastOptDxbc_size,
    },
    {
        "VolFogShadow (ps 0x31cbb613)",
        4972,
        { 0x13, 0xb6, 0xcb, 0x31, 0xc8, 0xb4, 0x28, 0x01, 0x4c, 0xae, 0xc0, 0x2e, 0xa5, 0x4f, 0xd7, 0xe8 },
        kVolFogShadowOptDxbc,
        kVolFogShadowOptDxbc_size,
        kVolFogShadowFastOptDxbc,
        kVolFogShadowFastOptDxbc_size,
    },
    {
        "DeferredLight (ps 0x80371a52)",
        8828,
        { 0x52, 0x1a, 0x37, 0x80, 0x62, 0x11, 0xc7, 0x8c, 0x4b, 0xf7, 0x31, 0x22, 0x67, 0xf6, 0xef, 0xf7 },
        kDeferredLightOptDxbc,
        kDeferredLightOptDxbc_size,
        kDeferredLightFastOptDxbc,
        kDeferredLightFastOptDxbc_size,
    },
    {
        "TemporalAA (ps 0x25db14f9)",
        7932,
        { 0xf9, 0x14, 0xdb, 0x25, 0xee, 0x69, 0x74, 0x46, 0xfb, 0xdc, 0x52, 0x7f, 0x43, 0x03, 0x30, 0x96 },
        kTemporalAaOptDxbc,
        kTemporalAaOptDxbc_size,
        nullptr,
        0,
    },
};

constexpr ShaderMatch kComputeTargets[] = {
    {
        "SSDO (cs 0xc4530afe)",
        21124,
        { 0xfe, 0x0a, 0x53, 0xc4, 0x72, 0xab, 0x48, 0xac, 0x3c, 0xe6, 0x51, 0x08, 0x7b, 0xf8, 0xb4, 0x4e },
        kSsdoOptDxbc,
        kSsdoOptDxbc_size,
        kSsdoFastOptDxbc,
        kSsdoFastOptDxbc_size,
    },
    {
        "SSR_Compute (cs 0xfe98db7c)",
        9712,
        { 0x7c, 0xdb, 0x98, 0xfe, 0x60, 0x4b, 0x71, 0x11, 0xe5, 0xd9, 0x9e, 0x8e, 0xba, 0x79, 0x23, 0x66 },
        kSsrComputeOptDxbc,
        kSsrComputeOptDxbc_size,
        kSsrComputeFastOptDxbc,
        kSsrComputeFastOptDxbc_size,
    },
};

bool MatchesTarget(const void* bytecode, size_t size, const ShaderMatch& t)
{
    if (bytecode == nullptr || size != t.origSize || size < 20)
        return false;
    const auto* b = static_cast<const uint8_t*>(bytecode);
    return b[0] == 'D' && b[1] == 'X' && b[2] == 'B' && b[3] == 'C' && memcmp(b + 4, t.origMd5, 16) == 0;
}

// ---- Per-vtable hook table (CryEngine creates multiple probe/WARP devices with distinct vtables) ----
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
using PFN_CreatePS = HRESULT(STDMETHODCALLTYPE*)(ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*,
                                                 ID3D11PixelShader**);
using PFN_CreateCS = HRESULT(STDMETHODCALLTYPE*)(ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*,
                                                 ID3D11ComputeShader**);

constexpr size_t kSlotCreatePixelShader = 15;
constexpr size_t kSlotCreateComputeShader = 18;

std::atomic<PFN_D3D11CreateDevice> realD3D11CreateDevice{ nullptr };
VtblHook<PFN_CreatePS> gHookCreatePS;
VtblHook<PFN_CreateCS> gHookCreateCS;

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

template <typename ShaderT, typename CreateFn, size_t N>
HRESULT TryReplaceShader(ID3D11Device* dev, CreateFn realFn, const void* bytecode, SIZE_T size,
                         ID3D11ClassLinkage* linkage, const ShaderMatch (&targets)[N], const char* kind, ShaderT** out)
{
    for (size_t i = 0; i < N; i++)
    {
        const auto& t = targets[i];
        if (!MatchesTarget(bytecode, size, t))
            continue;

        const bool useFast = gFastMode && t.fastData != nullptr;
        const uint8_t* data = useFast ? t.fastData : t.optData;
        const size_t dataSize = useFast ? t.fastSize : t.optSize;
        const HRESULT hr = realFn(dev, data, dataSize, linkage, out);
        if (SUCCEEDED(hr) && out != nullptr && *out != nullptr)
        {
            Log("D3D11 %s replaced: %s (%zu -> %zu B%s)", kind, t.name, size, dataSize, useFast ? ", FAST_MODE" : "");
            return hr;
        }
        Log("D3D11 %s replacement FAILED: %s (hr=0x%08x)", kind, t.name, unsigned(hr));
        break;
    }
    return realFn(dev, bytecode, size, linkage, out);
}

HRESULT STDMETHODCALLTYPE hkCreatePixelShader(ID3D11Device* dev, const void* bytecode, SIZE_T size,
                                              ID3D11ClassLinkage* linkage, ID3D11PixelShader** out)
{
    return TryReplaceShader(dev, gHookCreatePS.GetOrig(dev), bytecode, size, linkage, kPixelTargets, "shader", out);
}

HRESULT STDMETHODCALLTYPE hkCreateComputeShader(ID3D11Device* dev, const void* bytecode, SIZE_T size,
                                                ID3D11ClassLinkage* linkage, ID3D11ComputeShader** out)
{
    return TryReplaceShader(dev, gHookCreateCS.GetOrig(dev), bytecode, size, linkage, kComputeTargets,
                            "compute shader", out);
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
