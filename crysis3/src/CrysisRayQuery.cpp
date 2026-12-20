#include <windows.h>

#include "CrysisRayQuery.h"
#include "D3D11ShaderOpt.h"
#include "VkAbi.h"
#include "shaders/Crysis3Remastered_RayQuery.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <intrin.h>
#include <type_traits>
#include <unordered_map>
#include <vector>

// How it works
// ------------
// Crysis 3 Remastered imports vkGetInstanceProcAddr and vkGetDeviceProcAddr from vulkan-1.dll via its static IAT
// (and also resolves vkGetInstanceProcAddr via GetProcAddress) and keeps two volk-style dispatch tables in .data.
//  - vkCreateDevice: also enable VK_KHR_ray_query (+ shaderStorageBufferArrayNonUniformIndexing in Vulkan12Features).
//  - vkCreateDescriptorSetLayout: make ray tracing bindings visible to the compute stage, so the game's own
//    descriptor sets and pipeline layout can be used directly by the compute replacement.
//  - vkCreateRayTracingPipelinesKHR: recognize the game's RT pipeline (exact 4 shader FNV-1a hashes + 4-group layout).
//  - vkCmdBindPipeline / vkCmdBindDescriptorSets: track ray tracing / compute bind state per command buffer.
//  - vkCmdTraceRaysKHR: when the game's RT pipeline is bound, dispatch the ray query compute shader with the
//    same descriptor sets instead, then restore the compute bind state.

namespace
{
using VkResult = int32_t;
using PFN_vkVoidFunction = void (*)();
using PFN_GetInstanceProcAddr = PFN_vkVoidFunction (*)(void*, const char*);
using PFN_GetDeviceProcAddr = PFN_vkVoidFunction (*)(void*, const char*);
using PFN_CreateDevice = VkResult (*)(void*, const void*, const void*, void**);
using PFN_DestroyDevice = void (*)(void*, const void*);
using PFN_GetPhysicalDeviceFeatures2 = void (*)(void*, void*);
using PFN_CreateShaderModule = VkResult (*)(void*, const void*, const void*, void**);
using PFN_DestroyShaderModule = void (*)(void*, void*, const void*);
using PFN_CreateDSL = VkResult (*)(void*, const void*, const void*, void**);
using PFN_CreateRTPipelines = VkResult (*)(void*, void*, void*, uint32_t, const void*, const void*, void**);
using PFN_CreateComputePipelines = VkResult (*)(void*, void*, uint32_t, const void*, const void*, void**);
using PFN_DestroyPipeline = void (*)(void*, void*, const void*);
using PFN_BeginCB = VkResult (*)(void*, const void*);
using PFN_CmdBindPipeline = void (*)(void*, uint32_t, void*);
using PFN_CmdBindDescriptorSets = void (*)(void*, uint32_t, void*, uint32_t, uint32_t, void* const*, uint32_t,
                                           const uint32_t*);
using PFN_CmdTraceRays = void (*)(void*, const void*, const void*, const void*, const void*, uint32_t, uint32_t,
                                  uint32_t);
using PFN_CmdPipelineBarrier = void (*)(void*, uint32_t, uint32_t, uint32_t, uint32_t, const void*, uint32_t,
                                        const void*, uint32_t, const void*);
using namespace vk_abi;
using PFN_GetProcAddress = FARPROC(WINAPI*)(HMODULE, LPCSTR);
using PFN_CmdDispatch = void (*)(void*, uint32_t, uint32_t, uint32_t);
using PFN_GetPhysicalDeviceProperties = void (*)(void*, void*);
using PFN_WaitForFences = VkResult (*)(void*, uint32_t, const void*, uint32_t, uint64_t);
using PFN_DeviceWaitIdle = VkResult (*)(void*);
using PFN_QueueSubmit = VkResult (*)(void*, uint32_t, const void*, void*);

constexpr uint32_t kMaxSets = 8;

// FNV-1a 64 of Crysis 3 Remastered's RT pipeline stages (RayGenerationNV, MissNV, ClosestHitNV, AnyHitNV)
constexpr uint64_t kStageHashes[4] = {
    0xc5b62e9afd7e5841ull,
    0x3e3915827e094894ull,
    0x018b6a87b0008d00ull,
    0x00256ac8bf46110eull,
};
constexpr uint32_t kStageTypes[4] = { kStageRaygen, kStageMiss, kStageClosestHit, kStageAnyHit };

uint64_t Fnv1a(const uint8_t* data, size_t size)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < size; i++)
        h = (h ^ data[i]) * 0x100000001b3ull;
    return h;
}

struct Lock
{
    SRWLOCK& l;
    explicit Lock(SRWLOCK& lock) : l(lock) { AcquireSRWLockExclusive(&l); }
    ~Lock() { ReleaseSRWLockExclusive(&l); }
    Lock(const Lock&) = delete;
    Lock& operator=(const Lock&) = delete;
};

// ---- real functions ----
std::atomic<PFN_GetProcAddress> realGetProcAddress{ nullptr };
std::atomic<PFN_GetInstanceProcAddr> realGIPA{ nullptr };
std::atomic<PFN_GetDeviceProcAddr> realGDPA{ nullptr };
std::atomic<PFN_CreateDevice> realCreateDevice{ nullptr };
std::atomic<PFN_DestroyDevice> realDestroyDevice{ nullptr };
std::atomic<PFN_CreateShaderModule> realCreateShaderModule{ nullptr };
std::atomic<PFN_DestroyShaderModule> realDestroyShaderModule{ nullptr };
std::atomic<PFN_CreateDSL> realCreateDSL{ nullptr };
std::atomic<PFN_CreateRTPipelines> realCreateRTPipelines{ nullptr };
std::atomic<PFN_DestroyPipeline> realDestroyPipeline{ nullptr };
std::atomic<PFN_BeginCB> realBeginCB{ nullptr };
std::atomic<PFN_CmdBindPipeline> realBindPipeline{ nullptr };
std::atomic<PFN_CmdBindDescriptorSets> realBindSets{ nullptr };
std::atomic<PFN_CmdTraceRays> realTraceRays{ nullptr };
std::atomic<PFN_WaitForFences> realWaitForFences{ nullptr };
std::atomic<PFN_QueueSubmit> realQueueSubmit{ nullptr };

// ---- replacement state ----
SRWLOCK stateLock = SRWLOCK_INIT;
void* rqDevice = nullptr;
void* rqModule = nullptr;
void* gameRtPipeline = nullptr;
void* gameRtLayout = nullptr;
std::unordered_map<uint64_t, void*> rqPipelines; // (width << 32 | height) -> compute pipeline
PFN_CreateComputePipelines pCreateCompute = nullptr;
PFN_CmdPipelineBarrier pBarrier = nullptr;
PFN_CmdDispatch pDispatch = nullptr;
bool loggedFirstDispatch = false;
bool gRayQueryEnabled = true;
bool gFastMode = false;
uint32_t gSsrSteps = 32;
int gSubgroupSizeSetting = -1; // -1 = auto (16 on Intel Arc), 0 = driver default, 16/32 = forced
uint32_t gSubgroupSize = 0;
uint32_t gRayFlags = 16u; // 16u = CullBackFacingTriangles; +512u (SkipAABBsKHR) when RT maintenance1 is supported

SRWLOCK moduleLock = SRWLOCK_INIT;
std::unordered_map<void*, uint64_t> moduleHashes;

// ---- command buffer bind state ----
struct SetSlot
{
    void* layout;
    void* set;
};

struct PointState
{
    void* pipeline;
    SetSlot sets[kMaxSets];
    bool dynamicOffsets;
};

struct CBState
{
    PointState rt;
    PointState compute;
};

SRWLOCK cbLock = SRWLOCK_INIT;
std::unordered_map<void*, CBState> cbStates;

PointState& PointFor(CBState& state, uint32_t bindPoint) { return bindPoint == kBindRT ? state.rt : state.compute; }

void ReplaySets(void* cb, uint32_t bindPoint, const PointState& ps)
{
    auto fn = realBindSets.load();
    for (uint32_t i = 0; i < kMaxSets; i++)
    {
        if (ps.sets[i].set != nullptr)
            fn(cb, bindPoint, ps.sets[i].layout, i, 1, &ps.sets[i].set, 0, nullptr);
    }
}

void DestroyRqPipelines(void* device)
{
    auto destroyFn = realDestroyPipeline.load();
    for (auto& [key, pipeline] : rqPipelines)
    {
        if (pipeline != nullptr && destroyFn != nullptr)
            destroyFn(device, pipeline, nullptr);
    }
    rqPipelines.clear();
}

// ---- device ----
PFN_GetDeviceProcAddr VulkanGDPA()
{
    HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
    return vk != nullptr ? reinterpret_cast<PFN_GetDeviceProcAddr>(GetProcAddress(vk, "vkGetDeviceProcAddr"))
                         : nullptr;
}

bool SupportsRayQuery(void* physicalDevice)
{
    HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
    if (vk == nullptr)
        return false;
    auto getFeatures2 =
        reinterpret_cast<PFN_GetPhysicalDeviceFeatures2>(GetProcAddress(vk, "vkGetPhysicalDeviceFeatures2"));
    if (getFeatures2 == nullptr)
        return false;

    VkRayQueryFeatures rq;
    VkDescriptorIndexingFeatures di;
    di.pNext = &rq;

    alignas(8) uint8_t features2[256] = {};
    auto* hdr = reinterpret_cast<VkBaseStruct*>(features2);
    hdr->sType = kSTypePhysicalDeviceFeatures2;
    hdr->pNext = reinterpret_cast<VkBaseStruct*>(&di);
    getFeatures2(physicalDevice, features2);

    return rq.rayQuery != 0 && di.features[VkDescriptorIndexingFeatures::kStorageBufferNonUniform] != 0;
}

void StartTablePatcher(void* device);

VkResult hkCreateDevice(void* physicalDevice, const void* createInfo, const void* allocator, void** device)
{
    const auto* ci = reinterpret_cast<const VkDeviceCreateInfo*>(createInfo);
    bool hasRayQuery = false;
    bool hasAccelerationStructure = false;

    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++)
    {
        hasRayQuery |= strcmp(ci->ppEnabledExtensionNames[i], "VK_KHR_ray_query") == 0;
        hasAccelerationStructure |= strcmp(ci->ppEnabledExtensionNames[i], "VK_KHR_acceleration_structure") == 0;
    }

    if (hasAccelerationStructure)
    {
        HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
        auto getProps = vk ? reinterpret_cast<PFN_GetPhysicalDeviceProperties>(
                                 GetProcAddress(vk, "vkGetPhysicalDeviceProperties"))
                           : nullptr;
        if (getProps != nullptr)
        {
            alignas(8) uint8_t props[1024] = {};
            getProps(physicalDevice, props);
            uint32_t vendorId = 0;
            memcpy(&vendorId, props + 8, sizeof(uint32_t));
            if (gSubgroupSizeSetting < 0)
                gSubgroupSize = (vendorId == 0x8086u) ? 16u : 0u;
            else
                gSubgroupSize = static_cast<uint32_t>(gSubgroupSizeSetting);
        }
        else if (gSubgroupSizeSetting > 0)
        {
            gSubgroupSize = static_cast<uint32_t>(gSubgroupSizeSetting);
        }
    }

    if (hasAccelerationStructure && gRayQueryEnabled && !hasRayQuery && SupportsRayQuery(physicalDevice))
    {
        std::vector<const char*> exts(ci->ppEnabledExtensionNames,
                                      ci->ppEnabledExtensionNames + ci->enabledExtensionCount);
        exts.push_back("VK_KHR_ray_query");

        VkRayQueryFeatures rq;
        rq.rayQuery = 1;
        rq.pNext = ci->pNext;

        struct VkRayTracingMaintenance1Features
        {
            uint32_t sType = 1000386000u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR
            const void* pNext = nullptr;
            uint32_t rayTracingMaintenance1 = 0;
            uint32_t rayTracingPipelineTraceRaysIndirect2 = 0;
        } rtm1;
        {
            HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
            auto getFeatures2 = vk ? reinterpret_cast<PFN_GetPhysicalDeviceFeatures2>(
                                         GetProcAddress(vk, "vkGetPhysicalDeviceFeatures2"))
                                   : nullptr;
            if (getFeatures2 != nullptr)
            {
                alignas(8) uint8_t f2[256] = {};
                auto* hdr = reinterpret_cast<VkBaseStruct*>(f2);
                hdr->sType = kSTypePhysicalDeviceFeatures2;
                hdr->pNext = reinterpret_cast<VkBaseStruct*>(&rtm1);
                getFeatures2(physicalDevice, f2);
            }
            if (rtm1.rayTracingMaintenance1 != 0)
            {
                bool hasRtm1Ext = false;
                for (const char* e : exts)
                    hasRtm1Ext |= strcmp(e, "VK_KHR_ray_tracing_maintenance1") == 0;
                if (!hasRtm1Ext)
                    exts.push_back("VK_KHR_ray_tracing_maintenance1");
                rtm1.rayTracingPipelineTraceRaysIndirect2 = 0;
                rtm1.pNext = rq.pNext;
                rq.pNext = &rtm1;
                gRayFlags = 16u | 512u; // CullBackFacingTriangles | SkipAABBsKHR
            }
        }

        struct VkSubgroupSizeControlFeatures
        {
            uint32_t sType = 1000225002u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES
            const void* pNext = nullptr;
            uint32_t subgroupSizeControl = 1;
            uint32_t computeFullSubgroups = 1;
        } ssc;
        if (gSubgroupSize != 0)
        {
            bool hasSscExt = false;
            for (const char* e : exts)
                hasSscExt |= strcmp(e, "VK_EXT_subgroup_size_control") == 0;
            if (!hasSscExt)
                exts.push_back("VK_EXT_subgroup_size_control");
            ssc.pNext = rq.pNext;
            rq.pNext = &ssc;
        }

        struct VkShaderFloat16Int8Features
        {
            uint32_t sType = 1000082000u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES
            const void* pNext = nullptr;
            uint32_t shaderFloat16 = 1;
            uint32_t shaderInt8 = 0;
        } fp16Feat;
        bool hasVk12 = false;
        bool hasFp16Struct = false;

        VkDescriptorIndexingFeatures di;
        bool chained = false;
        for (auto* s = reinterpret_cast<VkBaseStruct*>(const_cast<void*>(rq.pNext)); s != nullptr; s = s->pNext)
        {
            if (s->sType == kSTypeDescriptorIndexingFeatures)
            {
                reinterpret_cast<VkDescriptorIndexingFeatures*>(s)
                    ->features[VkDescriptorIndexingFeatures::kStorageBufferNonUniform] = 1;
                chained = true;
            }
            else if (s->sType == kSTypeVulkan12Features)
            {
                auto* v12 = reinterpret_cast<VkVulkan12Features*>(s);
                v12->shaderStorageBufferArrayNonUniformIndexing = 1;
                v12->shaderFloat16 = 1;
                chained = true;
                hasVk12 = true;
            }
            else if (s->sType == 1000082000u)
            {
                reinterpret_cast<VkShaderFloat16Int8Features*>(s)->shaderFloat16 = 1;
                hasFp16Struct = true;
            }
        }
        if (!hasVk12 && !hasFp16Struct)
        {
            bool hasFp16Ext = false;
            for (const char* e : exts)
                hasFp16Ext |= strcmp(e, "VK_KHR_shader_float16_int8") == 0;
            if (!hasFp16Ext)
                exts.push_back("VK_KHR_shader_float16_int8");
            fp16Feat.pNext = rq.pNext;
            rq.pNext = &fp16Feat;
        }
        if (!chained)
        {
            di.features[VkDescriptorIndexingFeatures::kStorageBufferNonUniform] = 1;
            di.pNext = rq.pNext;
            rq.pNext = &di;
        }

        VkDeviceCreateInfo copy = *ci;
        copy.pNext = &rq;
        copy.enabledExtensionCount = uint32_t(exts.size());
        copy.ppEnabledExtensionNames = exts.data();

        VkResult result = realCreateDevice.load()(physicalDevice, &copy, allocator, device);
        Log("vkCreateDevice with VK_KHR_ray_query -> %d", result);

        if (result == 0)
        {
            {
                Lock lock(stateLock);
                rqDevice = *device;
            }
            if (realGDPA.load() == nullptr)
                realGDPA.store(VulkanGDPA());
            StartTablePatcher(*device);
            return result;
        }
    }

    return realCreateDevice.load()(physicalDevice, createInfo, allocator, device);
}

void hkDestroyDevice(void* device, const void* allocator)
{
    {
        Lock lock(stateLock);
        if (device == rqDevice)
        {
            DestroyRqPipelines(device);
            if (rqModule != nullptr && realDestroyShaderModule.load() != nullptr)
                realDestroyShaderModule.load()(device, rqModule, nullptr);
            rqModule = nullptr;
            rqDevice = nullptr;
            gameRtPipeline = nullptr;
            gameRtLayout = nullptr;
        }
    }
    {
        Lock lock(cbLock);
        cbStates.clear();
    }
    realDestroyDevice.load()(device, allocator);
}

// ---- shader modules ----
VkResult hkCreateShaderModule(void* device, const void* createInfo, const void* allocator, void** module)
{
    VkResult r = realCreateShaderModule.load()(device, createInfo, allocator, module);
    if (r == 0 && module != nullptr && *module != nullptr)
    {
        const auto* ci = reinterpret_cast<const VkShaderModuleCreateInfo*>(createInfo);
        if (ci->pCode != nullptr && ci->codeSize > 0)
        {
            const uint64_t hash = Fnv1a(ci->pCode, ci->codeSize);
            Lock lock(moduleLock);
            moduleHashes[*module] = hash;
        }
    }
    return r;
}

void hkDestroyShaderModule(void* device, void* module, const void* allocator)
{
    {
        Lock lock(moduleLock);
        moduleHashes.erase(module);
    }
    realDestroyShaderModule.load()(device, module, allocator);
}

// ---- descriptor set layouts ----
VkResult hkCreateDSL(void* device, const void* createInfo, const void* allocator, void** layout)
{
    if (!gRayQueryEnabled || device != rqDevice)
        return realCreateDSL.load()(device, createInfo, allocator, layout);

    const auto* ci = reinterpret_cast<const VkDescriptorSetLayoutCreateInfo*>(createInfo);
    bool hasRtBinding = false;
    for (uint32_t i = 0; i < ci->bindingCount && !hasRtBinding; i++)
        hasRtBinding = (ci->pBindings[i].stageFlags & kStagesRT) != 0;

    if (!hasRtBinding)
        return realCreateDSL.load()(device, createInfo, allocator, layout);

    std::vector<VkDescriptorSetLayoutBinding> bindings(ci->pBindings, ci->pBindings + ci->bindingCount);
    for (auto& b : bindings)
    {
        if (b.stageFlags & kStagesRT)
            b.stageFlags |= kStageCompute;
    }

    VkDescriptorSetLayoutCreateInfo copy = *ci;
    copy.pBindings = bindings.data();
    return realCreateDSL.load()(device, &copy, allocator, layout);
}

// ---- pipelines ----
bool IsGameRtPipeline(const VkRayTracingPipelineCreateInfoKHR* ci)
{
    if (ci->stageCount != 4 || ci->groupCount != 4 || ci->maxPipelineRayRecursionDepth != 1 ||
        ci->pLibraryInfo != nullptr)
        return false;

    {
        Lock lock(moduleLock);
        for (uint32_t i = 0; i < 4; i++)
        {
            const auto& s = ci->pStages[i];
            auto it = moduleHashes.find(s.module);
            if (s.stage != kStageTypes[i] || it == moduleHashes.end() || it->second != kStageHashes[i] ||
                s.pSpecializationInfo != nullptr)
                return false;
        }
    }

    constexpr uint32_t kUnused = 0xFFFFFFFF;
    const uint32_t expected[4][5] = {
        { 0, 0, kUnused, kUnused, kUnused },
        { 0, 1, kUnused, kUnused, kUnused },
        { 1, kUnused, 2, kUnused, kUnused },
        { 1, kUnused, 2, 3, kUnused },
    };
    for (uint32_t i = 0; i < 4; i++)
    {
        const auto& g = ci->pGroups[i];
        const uint32_t actual[5] = { g.type, g.generalShader, g.closestHitShader, g.anyHitShader, g.intersectionShader };
        if (memcmp(actual, expected[i], sizeof(actual)) != 0)
            return false;
    }

    return true;
}

bool InitRayQuery(void* device)
{
    if (rqModule != nullptr)
        return true;

    auto gdpa = VulkanGDPA();
    if (gdpa == nullptr)
        gdpa = realGDPA.load();
    pCreateCompute = reinterpret_cast<PFN_CreateComputePipelines>(gdpa(device, "vkCreateComputePipelines"));
    pBarrier = reinterpret_cast<PFN_CmdPipelineBarrier>(gdpa(device, "vkCmdPipelineBarrier"));
    pDispatch = reinterpret_cast<PFN_CmdDispatch>(gdpa(device, "vkCmdDispatch"));

    if (!pCreateCompute || !pBarrier || !pDispatch || !realCreateShaderModule.load() ||
        !realDestroyShaderModule.load() || !realDestroyPipeline.load() || !realBindPipeline.load() ||
        !realBindSets.load())
    {
        Log("missing Vulkan functions, ray query replacement disabled");
        return false;
    }

    VkShaderModuleCreateInfo mci = {};
    mci.sType = kSTypeShaderModuleCI;
    mci.codeSize = sizeof(kCrysis3RayQuerySpv);
    mci.pCode = reinterpret_cast<const uint8_t*>(kCrysis3RayQuerySpv);

    VkResult r = realCreateShaderModule.load()(device, &mci, nullptr, &rqModule);
    Log("ray query shader module -> %d", r);
    if (r != 0)
        rqModule = nullptr;

    return rqModule != nullptr;
}

VkResult hkCreateRTPipelines(void* device, void* deferredOp, void* cache, uint32_t count, const void* createInfo,
                             const void* allocator, void** pipelines)
{
    const auto* ci = reinterpret_cast<const VkRayTracingPipelineCreateInfoKHR*>(createInfo);
    bool isGame = gRayQueryEnabled && count == 1 && device == rqDevice && IsGameRtPipeline(ci);
    VkResult r = realCreateRTPipelines.load()(device, deferredOp, cache, count, createInfo, allocator, pipelines);

    if (r == 0 && isGame)
    {
        Lock lock(stateLock);
        if (InitRayQuery(device))
        {
            if (ci->layout != gameRtLayout)
                DestroyRqPipelines(device);
            gameRtPipeline = pipelines[0];
            gameRtLayout = ci->layout;
            Log("game RT pipeline recognized, ray query replacement active");
        }
    }
    else if (r == 0 && gRayQueryEnabled && count == 1 && device == rqDevice)
    {
        Log("RT pipeline not recognized (stages=%u groups=%u depth=%u), using the original path", ci->stageCount,
            ci->groupCount, ci->maxPipelineRayRecursionDepth);
    }

    return r;
}

void hkDestroyPipeline(void* device, void* pipeline, const void* allocator)
{
    {
        Lock lock(stateLock);
        if (pipeline != nullptr && pipeline == gameRtPipeline)
            gameRtPipeline = nullptr;
    }
    realDestroyPipeline.load()(device, pipeline, allocator);
}

// Called with stateLock held.
void* GetRqPipeline(uint32_t width, uint32_t height)
{
    uint64_t key = (uint64_t(width) << 32) | height;
    if (auto it = rqPipelines.find(key); it != rqPipelines.end())
        return it->second;

    uint32_t specData[5] = { width, height, gSsrSteps, gRayFlags, gFastMode ? 1u : 0u };
    struct MapEntry
    {
        uint32_t id, offset;
        size_t size;
    } entries[5] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 }, { 3, 12, 4 }, { 4, 16, 4 } };
    struct SpecInfo
    {
        uint32_t count;
        const void* entries;
        size_t size;
        const void* data;
    } spec = { 5, entries, sizeof(specData), specData };

    struct VkRequiredSubgroupSizeCI
    {
        uint32_t sType;
        const void* pNext;
        uint32_t requiredSubgroupSize;
    } reqSubgroup = { 1000225001u, nullptr, gSubgroupSize };

    VkComputePipelineCreateInfo ci = {};
    ci.sType = kSTypeComputePipelineCI;
    ci.stage.sType = kSTypePipelineShaderStageCI;
    if (gSubgroupSize != 0)
    {
        ci.stage.pNext = &reqSubgroup;
        ci.stage.flags = 0x2u; // VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
    }
    ci.stage.stage = kStageCompute;
    ci.stage.module = rqModule;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = &spec;
    ci.layout = gameRtLayout;
    ci.basePipelineIndex = -1;

    void* pipeline = nullptr;
    VkResult r = pCreateCompute(rqDevice, nullptr, 1, &ci, nullptr, &pipeline);
    Log("ray query compute pipeline %ux%u (ssrSteps=%u, fast=%u, subgroupSize=%u, rayFlags=0x%x) -> %d", width, height,
        gSsrSteps, gFastMode ? 1u : 0u, gSubgroupSize, gRayFlags, r);
    if (r != 0)
        pipeline = nullptr;

    rqPipelines[key] = pipeline;
    return pipeline;
}

// ---- command recording ----
VkResult hkBeginCB(void* cb, const void* info)
{
    VkResult r = realBeginCB.load()(cb, info);
    if (r == 0)
    {
        Lock lock(cbLock);
        cbStates[cb] = {};
    }
    return r;
}

void hkBindPipeline(void* cb, uint32_t bindPoint, void* pipeline)
{
    if (bindPoint == kBindRT || bindPoint == kBindCompute)
    {
        Lock lock(cbLock);
        PointFor(cbStates[cb], bindPoint).pipeline = pipeline;
    }
    realBindPipeline.load()(cb, bindPoint, pipeline);
}

void hkBindSets(void* cb, uint32_t bindPoint, void* layout, uint32_t first, uint32_t count, void* const* sets,
                uint32_t dynCount, const uint32_t* dynOffsets)
{
    if (bindPoint == kBindRT || bindPoint == kBindCompute)
    {
        Lock lock(cbLock);
        auto& state = PointFor(cbStates[cb], bindPoint);
        state.dynamicOffsets |= dynCount != 0;
        for (uint32_t i = 0; i < count && first + i < kMaxSets; i++)
            state.sets[first + i] = { layout, sets[i] };
    }
    realBindSets.load()(cb, bindPoint, layout, first, count, sets, dynCount, dynOffsets);
}

bool TraceWithRayQuery(void* cb, uint32_t width, uint32_t height, uint32_t depth)
{
    if (!gRayQueryEnabled)
        return false;

    CBState st;
    {
        Lock lock(cbLock);
        auto it = cbStates.find(cb);
        if (it == cbStates.end())
            return false;
        st = it->second;
    }

    void* pipeline = nullptr;
    {
        Lock lock(stateLock);
        if (gameRtPipeline == nullptr || st.rt.pipeline != gameRtPipeline || st.rt.dynamicOffsets ||
            st.compute.dynamicOffsets)
            return false;

        pipeline = GetRqPipeline(width, height);
        if (pipeline != nullptr && !loggedFirstDispatch)
        {
            Log("first ray query dispatch %ux%ux%u", width, height, depth);
            loggedFirstDispatch = true;
        }
    }

    if (pipeline == nullptr)
        return false;

    // Availability (src) stays broad: any earlier stage in the frame may have produced the dispatch's inputs.
    // Visibility (dst) is narrowed to exactly what the dispatch accesses, so the driver invalidates far less than a
    // blanket kAccessMemoryRead | kAccessMemoryWrite. Pixel output is unchanged; only the sync scope shrinks.
    VkMemoryBarrier preBarrier = { kSTypeMemoryBarrier, nullptr, kAccessMemoryWrite,
                                   kAccessUniformRead | kAccessShaderRead | kAccessShaderWrite |
                                       kAccessAccelStructRead };
    // The dispatch writes only storage images, so the flush side narrows to shader writes. The consumer side stays
    // broad: the game and the D3D11 handoff read the outputs through paths this code does not own.
    VkMemoryBarrier postBarrier = { kSTypeMemoryBarrier, nullptr, kAccessShaderWrite,
                                    kAccessMemoryRead | kAccessMemoryWrite };

    pBarrier(cb, kPipeStageAllCommands, kPipeStageComputeShader, 0, 1, &preBarrier, 0, nullptr, 0, nullptr);
    realBindPipeline.load()(cb, kBindCompute, pipeline);
    ReplaySets(cb, kBindCompute, st.rt);
    pDispatch(cb, (width + 15) / 16, (height + 7) / 8, depth);
    pBarrier(cb, kPipeStageComputeShader, kPipeStageAllCommands, 0, 1, &postBarrier, 0, nullptr, 0, nullptr);

    if (st.compute.pipeline != nullptr)
        realBindPipeline.load()(cb, kBindCompute, st.compute.pipeline);
    ReplaySets(cb, kBindCompute, st.compute);
    return true;
}

void hkTraceRays(void* cb, const void* raygen, const void* miss, const void* hit, const void* callable, uint32_t width,
                 uint32_t height, uint32_t depth)
{
    if (!TraceWithRayQuery(cb, width, height, depth))
        realTraceRays.load()(cb, raygen, miss, hit, callable, width, height, depth);
}

std::atomic<PFN_DeviceWaitIdle> realIatDeviceWaitIdle{ nullptr };
std::atomic<bool> gVkDeviceLost{ false };

bool IsDeviceLostCallSite(void* retAddr)
{
    // Crysis3Remastered.exe IsDeviceLost() (exe+0x13cfa42):
    //   call vkDeviceWaitIdle
    //   test eax, eax; je +7; mov al, 1; add rsp, 28h; ret; xor al, al; add rsp, 28h; ret
    static constexpr uint8_t kEpilogue[] = { 0x85, 0xC0, 0x74, 0x07, 0xB0, 0x01, 0x48, 0x83, 0xC4,
                                             0x28, 0xC3, 0x32, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3 };
    if (retAddr == nullptr)
        return false;
    return memcmp(retAddr, kEpilogue, sizeof(kEpilogue)) == 0;
}

VkResult hkWaitForFences(void* device, uint32_t fenceCount, const void* pFences, uint32_t waitAll, uint64_t timeout)
{
    // Crysis 3's CRendererVK::WaitForFrameFence() loops vkWaitForFences with a 10 us timeout (~1,600 syscalls/frame).
    // Widen that spin-poll to a single clean blocking wait (100 ms) so the render thread sleeps instead of spinning.
    if (timeout == 10000ULL)
        timeout = 100000000ULL;
    return realWaitForFences.load()(device, fenceCount, pFences, waitAll, timeout);
}

VkResult hkIatDeviceWaitIdle(void* device)
{
    if (IsDeviceLostCallSite(_ReturnAddress()))
    {
        static std::atomic<bool> sLoggedSkip{ false };
        if (!sLoggedSkip.exchange(true, std::memory_order_relaxed))
            Log("skipped per-frame IsDeviceLost() vkDeviceWaitIdle() stall");
        return gVkDeviceLost.load(std::memory_order_relaxed) ? -4 /* VK_ERROR_DEVICE_LOST */ : 0 /* VK_SUCCESS */;
    }
    VkResult r = realIatDeviceWaitIdle.load()(device);
    if (r == -4)
        gVkDeviceLost.store(true, std::memory_order_relaxed);
    return r;
}

VkResult hkQueueSubmit(void* queue, uint32_t submitCount, const void* pSubmits, void* fence)
{
    VkResult r = realQueueSubmit.load()(queue, submitCount, pSubmits, fence);
    if (r == -4)
        gVkDeviceLost.store(true, std::memory_order_relaxed);
    return r;
}

// ---- proc address hooks ----
struct HookEntry
{
    const char* name;
    void* hook;
    std::atomic<PFN_vkVoidFunction>* real;
};

template <typename T> std::atomic<PFN_vkVoidFunction>* AsGeneric(std::atomic<T>& a)
{
    static_assert(sizeof(std::atomic<T>) == sizeof(std::atomic<PFN_vkVoidFunction>));
    return reinterpret_cast<std::atomic<PFN_vkVoidFunction>*>(&a);
}

const HookEntry kDeviceHooks[] = {
    { "vkCmdTraceRaysKHR", (void*) &hkTraceRays, AsGeneric(realTraceRays) },
    { "vkWaitForFences", (void*) &hkWaitForFences, AsGeneric(realWaitForFences) },
    { "vkQueueSubmit", (void*) &hkQueueSubmit, AsGeneric(realQueueSubmit) },
    { "vkCreateRayTracingPipelinesKHR", (void*) &hkCreateRTPipelines, AsGeneric(realCreateRTPipelines) },
    { "vkCreateShaderModule", (void*) &hkCreateShaderModule, AsGeneric(realCreateShaderModule) },
    { "vkDestroyShaderModule", (void*) &hkDestroyShaderModule, AsGeneric(realDestroyShaderModule) },
    { "vkCreateDescriptorSetLayout", (void*) &hkCreateDSL, AsGeneric(realCreateDSL) },
    { "vkDestroyPipeline", (void*) &hkDestroyPipeline, AsGeneric(realDestroyPipeline) },
    { "vkBeginCommandBuffer", (void*) &hkBeginCB, AsGeneric(realBeginCB) },
    { "vkCmdBindPipeline", (void*) &hkBindPipeline, AsGeneric(realBindPipeline) },
    { "vkCmdBindDescriptorSets", (void*) &hkBindSets, AsGeneric(realBindSets) },
    { "vkDestroyDevice", (void*) &hkDestroyDevice, AsGeneric(realDestroyDevice) },
};

PFN_vkVoidFunction hkGDPA(void* device, const char* name)
{
    PFN_vkVoidFunction fn = realGDPA.load()(device, name);
    if (fn == nullptr || name == nullptr)
        return fn;

    for (const auto& e : kDeviceHooks)
    {
        if (strcmp(name, e.name) == 0)
        {
            e.real->store(fn);
            return reinterpret_cast<PFN_vkVoidFunction>(e.hook);
        }
    }
    return fn;
}

PFN_vkVoidFunction hkGIPA(void* instance, const char* name)
{
    PFN_vkVoidFunction fn = realGIPA.load()(instance, name);
    if (fn == nullptr || name == nullptr)
        return fn;

    if (strcmp(name, "vkCreateDevice") == 0)
    {
        realCreateDevice.store(reinterpret_cast<PFN_CreateDevice>(fn));
        return reinterpret_cast<PFN_vkVoidFunction>(&hkCreateDevice);
    }
    if (strcmp(name, "vkGetDeviceProcAddr") == 0)
    {
        realGDPA.store(reinterpret_cast<PFN_GetDeviceProcAddr>(fn));
        return reinterpret_cast<PFN_vkVoidFunction>(&hkGDPA);
    }
    return fn;
}

FARPROC WINAPI hkGetProcAddress(HMODULE module, LPCSTR name)
{
    auto gpa = realGetProcAddress.load();
    FARPROC fn = gpa != nullptr ? gpa(module, name) : GetProcAddress(module, name);
    if (fn != nullptr && reinterpret_cast<uintptr_t>(name) > 0xFFFF)
    {
        if (gRayQueryEnabled && strcmp(name, "vkGetInstanceProcAddr") == 0)
        {
            realGIPA.store(reinterpret_cast<PFN_GetInstanceProcAddr>(fn));
            return reinterpret_cast<FARPROC>(&hkGIPA);
        }
        if (gRayQueryEnabled && strcmp(name, "vkGetDeviceProcAddr") == 0)
        {
            realGDPA.store(reinterpret_cast<PFN_GetDeviceProcAddr>(fn));
            return reinterpret_cast<FARPROC>(&hkGDPA);
        }
        return d3d11_opt::HookProc(name, fn);
    }
    return fn;
}

// ---- game dispatch table (catches the second volk table in .data) ----
bool PatchDispatchTable(void* device)
{
    constexpr size_t kCount = std::size(kDeviceHooks);
    auto gdpa = VulkanGDPA();
    if (gdpa == nullptr)
        gdpa = realGDPA.load();
    if (gdpa == nullptr)
        return false;

    void* target[kCount];
    for (size_t i = 0; i < kCount; i++)
        target[i] = reinterpret_cast<void*>(gdpa(device, kDeviceHooks[i].name));

    if (target[0] == nullptr)
        return false;

    auto base = reinterpret_cast<BYTE*>(GetModuleHandleW(nullptr));
    auto nt = reinterpret_cast<IMAGE_NT_HEADERS*>(base + reinterpret_cast<IMAGE_DOS_HEADER*>(base)->e_lfanew);
    auto section = IMAGE_FIRST_SECTION(nt);

    for (WORD s = 0; s < nt->FileHeader.NumberOfSections; s++, section++)
    {
        if ((section->Characteristics & IMAGE_SCN_MEM_WRITE) == 0)
            continue;

        auto begin = reinterpret_cast<void**>(base + section->VirtualAddress);
        auto end = reinterpret_cast<void**>(base + section->VirtualAddress + section->Misc.VirtualSize);

        for (auto p = begin; p < end; p++)
        {
            if (*p != target[0])
                continue;

            auto lo = p - (std::min)(p - begin, ptrdiff_t{ 512 });
            auto hi = p + (std::min)(end - p, ptrdiff_t{ 512 });
            bool done[kCount] = {};
            int patched = 0;

            // Re-scan for 3 s (300 x 10 ms) to catch late/re-written volk table slots.
            for (int pass = 0; pass < 300; pass++)
            {
                for (auto q = lo; q < hi; q++)
                {
                    for (size_t i = 0; i < kCount; i++)
                    {
                        if (target[i] != nullptr && *q == target[i])
                        {
                            kDeviceHooks[i].real->store(reinterpret_cast<PFN_vkVoidFunction>(target[i]));
                            InterlockedExchangePointer(q, kDeviceHooks[i].hook);
                            patched += done[i] ? 0 : 1;
                            done[i] = true;
                        }
                    }
                }
                Sleep(10);
            }

            Log("patched %d of %zu entries in the game's Vulkan dispatch table at %p", patched, kCount, p);
            return true;
        }
    }

    return false;
}

void StartTablePatcher(void* device)
{
    HANDLE thread = CreateThread(
        nullptr, 0,
        [](LPVOID param) -> DWORD
        {
            for (int i = 0; i < 6000; i++)
            {
                if (PatchDispatchTable(param))
                    return 0;
                Sleep(10);
            }
            Log("secondary Vulkan dispatch table not found (IAT GDPA hooks remain active)");
            return 0;
        },
        device, 0, nullptr);
    if (thread != nullptr)
        CloseHandle(thread);
}
} // namespace

void crysis_rq::Install(HMODULE exeModule)
{
    gRayQueryEnabled = SettingInt("ARCRT_RAYQUERY", 1) != 0;
    gFastMode = SettingInt("ARCRT_FAST_MODE", 0) != 0;
    const int defaultSsrSteps = gFastMode ? 16 : 32;
    gSsrSteps = static_cast<uint32_t>(std::max(0, SettingInt("ARCRT_SSR_STEPS", defaultSsrSteps)));
    gSubgroupSizeSetting = SettingInt("ARCRT_SUBGROUP_SIZE", -1);

    if (!gRayQueryEnabled)
        Log("ray query replacement disabled by ARCRT_RAYQUERY=0 (original RT pipeline)");

    const bool needD3d = d3d11_opt::Enabled();
    if (!gRayQueryEnabled && !needD3d)
        return;

    if (needD3d)
        d3d11_opt::InstallIat(exeModule);

    if (gRayQueryEnabled)
    {
        void* orig = nullptr;
        if (HookIatByName(exeModule, "vulkan-1.dll", "vkGetInstanceProcAddr", (void*) &hkGIPA, &orig))
            realGIPA.store(reinterpret_cast<PFN_GetInstanceProcAddr>(orig));

        orig = nullptr;
        if (HookIatByName(exeModule, "vulkan-1.dll", "vkGetDeviceProcAddr", (void*) &hkGDPA, &orig))
            realGDPA.store(reinterpret_cast<PFN_GetDeviceProcAddr>(orig));

        orig = nullptr;
        if (HookIatByName(exeModule, "vulkan-1.dll", "vkDeviceWaitIdle", (void*) &hkIatDeviceWaitIdle, &orig))
            realIatDeviceWaitIdle.store(reinterpret_cast<PFN_DeviceWaitIdle>(orig));
    }

    void* orig = nullptr;
    if (HookIatByName(exeModule, "kernel32.dll", "GetProcAddress", reinterpret_cast<void*>(&hkGetProcAddress), &orig) &&
        orig != nullptr)
    {
        realGetProcAddress.store(reinterpret_cast<PFN_GetProcAddress>(orig));
    }
    else
    {
        Log("GetProcAddress import not found");
    }
}
