#include <windows.h>

#include "CrysisRayQuery.h"
#include "D3D11ShaderOpt.h"
#include "VkAbi.h"
#include "shaders/CrysisRemastered_RayQuery.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

// How it works
// ------------
// Wrapping vkGetInstanceProcAddr catches vkCreateDevice. Once the device exists, the game's own (volk style)
// dispatch table is found in memory and the other functions are swapped there:
//  - vkCreateDevice: also enable VK_KHR_ray_query (+ non-uniform storage buffer indexing).
//  - vkCreateDescriptorSetLayout: make ray tracing bindings visible to the compute stage, so the game's own
//    descriptor sets and pipeline layout can be used by the compute replacement.
//  - vkCreateRayTracingPipelinesKHR: recognize the game's RT pipeline (shader hashes + group layout).
//  - vkCmdBindPipeline / vkCmdBindDescriptorSets: track ray tracing / compute bind state per command buffer.
//  - vkCmdTraceRaysKHR: when the game's RT pipeline is bound, dispatch the ray query compute shader with the
//    same descriptor sets instead, then restore the compute bind state.
// The compute shader merges the raygen / miss / closest hit / any hit (alpha test) shaders into one shader
// using rayQueryEXT (see shaders/CrysisRemastered_RayQuery.comp).

namespace
{
using VkResult = int32_t;
using PFN_vkVoidFunction = void (*)(void);
using PFN_GetProcAddress = FARPROC(WINAPI*)(HMODULE, LPCSTR);
using PFN_GetInstanceProcAddr = PFN_vkVoidFunction (*)(void*, const char*);
using PFN_GetDeviceProcAddr = PFN_vkVoidFunction (*)(void*, const char*);
using PFN_CreateDevice = VkResult (*)(void*, const void*, const void*, void**);
using PFN_DestroyDevice = void (*)(void*, const void*);
using PFN_GetPhysicalDeviceFeatures2 = void (*)(void*, void*);
using PFN_GetPhysicalDeviceProperties = void (*)(void*, void*);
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
using PFN_CmdDispatch = void (*)(void*, uint32_t, uint32_t, uint32_t);
using namespace vk_abi;

constexpr uint32_t kMaxSets = 8;

// FNV-1a 64 of the game's RT pipeline stages (raygen, miss, closest hit, any hit) the replacement was built from
constexpr uint64_t kStageHashes[4] = { 0xe5631b0a8f38f72full, 0x3e3915827e094894ull, 0x62f7bf4bfde95c1full,
                                       0xd80f4bd569ff7017ull };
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

// ---- replacement state ----
SRWLOCK stateLock = SRWLOCK_INIT;
void* rqDevice = nullptr; // device created with VK_KHR_ray_query
void* rqModule = nullptr;
void* gameRtPipeline = nullptr;
void* gameRtLayout = nullptr;
std::unordered_map<uint64_t, void*> rqPipelines; // (width << 32 | height) -> compute pipeline
PFN_CreateComputePipelines pCreateCompute = nullptr;
PFN_CmdPipelineBarrier pBarrier = nullptr;
PFN_CmdDispatch pDispatch = nullptr;
bool loggedFirstDispatch = false;
bool gRayQueryEnabled = true;
uint32_t gSsrSteps = 32;
uint32_t gRayFlags = 0u;        // 0u default; | 512u (SkipAABBsKHR) when VK_KHR_ray_tracing_maintenance1 is supported
int gSubgroupSizeSetting = -1;  // -1 = auto (16 on Intel 0x8086, driver default elsewhere), 0 = driver default
uint32_t gSubgroupSize = 0;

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

// Call only for ray tracing or compute bind points.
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

// Called with stateLock held.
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

    // Only the ray tracing device (the one with acceleration structures) is of interest.
    if (hasAccelerationStructure && !hasRayQuery && SupportsRayQuery(physicalDevice))
    {
        std::vector<const char*> exts(ci->ppEnabledExtensionNames,
                                      ci->ppEnabledExtensionNames + ci->enabledExtensionCount);
        exts.push_back("VK_KHR_ray_query");

        VkRayQueryFeatures rq;
        rq.rayQuery = 1;
        rq.pNext = ci->pNext;

        HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
        auto getFeatures2 = vk ? reinterpret_cast<PFN_GetPhysicalDeviceFeatures2>(
                                     GetProcAddress(vk, "vkGetPhysicalDeviceFeatures2"))
                               : nullptr;

        struct VkRayTracingMaintenance1Features
        {
            uint32_t sType = 1000386000u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR
            const void* pNext = nullptr;
            uint32_t rayTracingMaintenance1 = 0;
            uint32_t rayTracingPipelineTraceRaysIndirect2 = 0;
        } rtm1;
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
            gRayFlags = 512u; // gl_RayFlagsSkipAABBsKHR
        }

        struct VkSubgroupSizeControlFeatures
        {
            uint32_t sType = 1000225002u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES
            const void* pNext = nullptr;
            uint32_t subgroupSizeControl = 0;
            uint32_t computeFullSubgroups = 0;
        } ssc;
        if (gSubgroupSize != 0)
        {
            if (getFeatures2 != nullptr)
            {
                alignas(8) uint8_t f2[256] = {};
                auto* hdr = reinterpret_cast<VkBaseStruct*>(f2);
                hdr->sType = kSTypePhysicalDeviceFeatures2;
                hdr->pNext = reinterpret_cast<VkBaseStruct*>(&ssc);
                getFeatures2(physicalDevice, f2);
            }
            if (ssc.subgroupSizeControl != 0 && ssc.computeFullSubgroups != 0)
            {
                bool hasSscExt = false;
                for (const char* e : exts)
                    hasSscExt |= strcmp(e, "VK_EXT_subgroup_size_control") == 0;
                if (!hasSscExt)
                    exts.push_back("VK_EXT_subgroup_size_control");
                ssc.pNext = rq.pNext;
                rq.pNext = &ssc;
            }
            else
            {
                gSubgroupSize = 0;
            }
        }

        // Non-uniform storage buffer indexing: set it in the game's features struct if it chains one,
        // otherwise add our own descriptor indexing features struct.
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
                reinterpret_cast<VkVulkan12Features*>(s)->shaderStorageBufferArrayNonUniformIndexing = 1;
                chained = true;
            }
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

// ---- shader modules (hashes, to recognize the game's RT pipeline) ----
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
    const auto* ci = reinterpret_cast<const VkDescriptorSetLayoutCreateInfo*>(createInfo);
    if (device != rqDevice)
        return realCreateDSL.load()(device, createInfo, allocator, layout);

    bool rt = false;
    for (uint32_t i = 0; i < ci->bindingCount && !rt; i++)
        rt = (ci->pBindings[i].stageFlags & kStagesRT) != 0;

    if (!rt)
        return realCreateDSL.load()(device, createInfo, allocator, layout);

    std::vector<VkDescriptorSetLayoutBinding> copyBindings(ci->pBindings, ci->pBindings + ci->bindingCount);
    for (auto& b : copyBindings)
    {
        if (b.stageFlags & kStagesRT)
            b.stageFlags |= kStageCompute;
    }

    VkDescriptorSetLayoutCreateInfo copy = *ci;
    copy.pBindings = copyBindings.data();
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

    // Expected hit group order: raygen, miss, {closest hit}, {closest hit + any hit}.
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
        if (g.type != expected[i][0] || g.generalShader != expected[i][1] ||
            g.closestHitShader != expected[i][2] || g.anyHitShader != expected[i][3] ||
            g.intersectionShader != expected[i][4])
            return false;
    }

    return true;
}

bool InitRayQuery(void* device)
{
    if (rqModule != nullptr)
        return true;

    auto gdpa = realGDPA.load();
    if (gdpa == nullptr)
        return false;

    pCreateCompute = reinterpret_cast<PFN_CreateComputePipelines>(gdpa(device, "vkCreateComputePipelines"));
    pBarrier = reinterpret_cast<PFN_CmdPipelineBarrier>(gdpa(device, "vkCmdPipelineBarrier"));
    pDispatch = reinterpret_cast<PFN_CmdDispatch>(gdpa(device, "vkCmdDispatch"));

    // The other functions used here are the real ones saved when the game's dispatch table was patched.
    if (!pCreateCompute || !pBarrier || !pDispatch || !realCreateShaderModule.load() ||
        !realDestroyShaderModule.load() || !realDestroyPipeline.load() || !realBindPipeline.load() ||
        !realBindSets.load())
    {
        Log("missing Vulkan functions, ray query replacement disabled");
        return false;
    }

    VkShaderModuleCreateInfo mci = {};
    mci.sType = kSTypeShaderModuleCI;
    mci.codeSize = sizeof(kCrysisRayQuerySpv);
    mci.pCode = reinterpret_cast<const uint8_t*>(kCrysisRayQuerySpv);

    // Call the real function directly so our module isn't tracked as a game module.
    VkResult r = realCreateShaderModule.load()(device, &mci, nullptr, &rqModule);
    Log("ray query shader module -> %d", r);

    if (r != 0)
        rqModule = nullptr;

    return rqModule != nullptr;
}

VkResult hkCreateRTPipelines(void* device, void* deferredOp, void* cache, uint32_t count, const void* createInfos,
                             const void* allocator, void** pipelines)
{
    const auto* ci = reinterpret_cast<const VkRayTracingPipelineCreateInfoKHR*>(createInfos);
    bool isGame = count == 1 && device == rqDevice && IsGameRtPipeline(ci);
    VkResult r = realCreateRTPipelines.load()(device, deferredOp, cache, count, createInfos, allocator, pipelines);

    if (r == 0 && isGame)
    {
        Lock lock(stateLock);

        if (InitRayQuery(device))
        {
            // Compute pipelines are created against the game's layout, recreate them if it changed.
            if (ci->layout != gameRtLayout)
                DestroyRqPipelines(device);

            gameRtPipeline = pipelines[0];
            gameRtLayout = ci->layout;
            Log("game RT pipeline recognized, ray query replacement active");
        }
    }
    else if (r == 0 && count == 1 && device == rqDevice)
    {
        Log("RT pipeline not recognized (game shaders changed?), using the original path");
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
    auto it = rqPipelines.find(key);

    if (it != rqPipelines.end())
        return it->second;

    // Launch size as specialization constants 0 / 1, SSR march step cap as 2, ray flags as 3
    uint32_t specData[4] = { width, height, gSsrSteps, gRayFlags };
    struct MapEntry
    {
        uint32_t id, offset;
        size_t size;
    } entries[4] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 }, { 3, 12, 4 } };
    struct SpecInfo
    {
        uint32_t count;
        const void* entries;
        size_t size;
        const void* data;
    } spec = { 4, entries, sizeof(specData), specData };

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
    Log("ray query compute pipeline %ux%u (SSR_STEPS=%u rayFlags=0x%x subgroupSize=%u) -> %d", width, height, gSsrSteps,
        gRayFlags, gSubgroupSize, r);

    if (r != 0)
        pipeline = nullptr;

    rqPipelines[key] = pipeline; // also caches failures, so the original path is used without retrying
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

    // The game's barriers target the ray tracing shader stage; cover the compute stage instead.
    VkMemoryBarrier preBarrier = { kSTypeMemoryBarrier, nullptr, kAccessMemoryWrite,
                                   kAccessUniformRead | kAccessShaderRead | kAccessShaderWrite |
                                       kAccessAccelStructRead };
    VkMemoryBarrier postBarrier = { kSTypeMemoryBarrier, nullptr, kAccessShaderWrite,
                                    kAccessMemoryRead | kAccessMemoryWrite };

    pBarrier(cb, kPipeStageAllCommands, kPipeStageComputeShader, 0, 1, &preBarrier, 0, nullptr, 0, nullptr);
    realBindPipeline.load()(cb, kBindCompute, pipeline);
    ReplaySets(cb, kBindCompute, st.rt);
    pDispatch(cb, (width + 15) / 16, (height + 7) / 8, depth);
    pBarrier(cb, kPipeStageComputeShader, kPipeStageAllCommands, 0, 1, &postBarrier, 0, nullptr, 0, nullptr);

    // Restore the game's compute bind state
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

// ---- proc address hooks ----
// The game loads vulkan-1.dll and fetches vkGetInstanceProcAddr through GetProcAddress; wrapping it catches
// vkCreateDevice. All other functions are swapped in the game's own dispatch table (below).
PFN_vkVoidFunction hkGIPA(void* instance, const char* name)
{
    PFN_vkVoidFunction fn = realGIPA.load()(instance, name);

    if (fn != nullptr && name != nullptr && strcmp(name, "vkCreateDevice") == 0)
    {
        realCreateDevice.store(reinterpret_cast<PFN_CreateDevice>(fn));
        return reinterpret_cast<PFN_vkVoidFunction>(&hkCreateDevice);
    }

    return fn;
}

FARPROC WINAPI hkGetProcAddress(HMODULE module, LPCSTR name)
{
    auto origFn = realGetProcAddress.load(std::memory_order_relaxed);
    FARPROC fn = origFn != nullptr ? origFn(module, name) : GetProcAddress(module, name);

    if (fn != nullptr && reinterpret_cast<uintptr_t>(name) > 0xFFFF)
    {
        if (gRayQueryEnabled && strcmp(name, "vkGetInstanceProcAddr") == 0)
        {
            realGIPA.store(reinterpret_cast<PFN_GetInstanceProcAddr>(fn));
            return reinterpret_cast<FARPROC>(&hkGIPA);
        }

        return d3d11_opt::HookProc(name, fn);
    }

    return fn;
}

// ---- game dispatch table ----
// The game keeps its device functions in its own (volk style) dispatch table, filled from a vkGetDeviceProcAddr
// it resolves without going through the hooked lookups. Once the device exists, locate that table in the exe's
// writable data by content (the slot holding vkCmdTraceRaysKHR) and swap the entries we need.
struct TableEntry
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

bool PatchDispatchTable(void* device)
{
    TableEntry entries[] = {
        { "vkCmdTraceRaysKHR", reinterpret_cast<void*>(&hkTraceRays), AsGeneric(realTraceRays) },
        { "vkCreateRayTracingPipelinesKHR", reinterpret_cast<void*>(&hkCreateRTPipelines),
          AsGeneric(realCreateRTPipelines) },
        { "vkCreateShaderModule", reinterpret_cast<void*>(&hkCreateShaderModule), AsGeneric(realCreateShaderModule) },
        { "vkDestroyShaderModule", reinterpret_cast<void*>(&hkDestroyShaderModule),
          AsGeneric(realDestroyShaderModule) },
        { "vkCreateDescriptorSetLayout", reinterpret_cast<void*>(&hkCreateDSL), AsGeneric(realCreateDSL) },
        { "vkDestroyPipeline", reinterpret_cast<void*>(&hkDestroyPipeline), AsGeneric(realDestroyPipeline) },
        { "vkBeginCommandBuffer", reinterpret_cast<void*>(&hkBeginCB), AsGeneric(realBeginCB) },
        { "vkCmdBindPipeline", reinterpret_cast<void*>(&hkBindPipeline), AsGeneric(realBindPipeline) },
        { "vkCmdBindDescriptorSets", reinterpret_cast<void*>(&hkBindSets), AsGeneric(realBindSets) },
        { "vkDestroyDevice", reinterpret_cast<void*>(&hkDestroyDevice), AsGeneric(realDestroyDevice) },
    };

    constexpr size_t kCount = std::size(entries);

    auto gdpa = realGDPA.load();
    if (gdpa == nullptr)
        return false;

    // Unwrapped function pointers, as the game's table holds them
    void* target[kCount];

    for (size_t i = 0; i < kCount; i++)
        target[i] = reinterpret_cast<void*>(gdpa(device, entries[i].name));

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

            // Found the vkCmdTraceRaysKHR slot; the table spans a few KB around it (alphabetical).
            // The game may still be filling it, so keep patching newly written entries for a few seconds.
            auto lo = p - (std::min)(p - begin, ptrdiff_t{ 512 });
            auto hi = p + (std::min)(end - p, ptrdiff_t{ 512 });
            bool done[kCount] = {};
            int patched = 0;

            for (int pass = 0; pass < 300; pass++) // ~3s
            {
                for (auto q = lo; q < hi; q++)
                {
                    for (size_t i = 0; i < kCount; i++)
                    {
                        if (target[i] != nullptr && *q == target[i])
                        {
                            entries[i].real->store(reinterpret_cast<PFN_vkVoidFunction>(target[i]));
                            InterlockedExchangePointer(q, entries[i].hook);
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
            // The table is filled right after device creation; poll for up to a minute.
            for (int i = 0; i < 6000; i++)
            {
                if (PatchDispatchTable(param))
                    return 0;

                Sleep(10);
            }

            Log("game Vulkan dispatch table not found, ray query replacement inactive");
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
    const int ssrOverride = SettingInt("ARCRT_SSR_STEPS", -1);
    gSsrSteps = (ssrOverride >= 0) ? static_cast<uint32_t>(ssrOverride)
                                   : (SettingInt("ARCRT_FAST_MODE", 0) != 0 ? 16u : 32u);
    gSubgroupSizeSetting = SettingInt("ARCRT_SUBGROUP_SIZE", -1);
    const bool d3dOptEnabled = d3d11_opt::Enabled();

    if (!gRayQueryEnabled)
        Log("ray query replacement disabled by ARCRT_RAYQUERY=0 (original RT pipeline)");
    if (!d3dOptEnabled)
        Log("D3D11 shader optimizations disabled by ARCRT_D3D11_OPT=0");
    if (!gRayQueryEnabled && !d3dOptEnabled)
        return;

    void* orig = nullptr;
    if (HookIatByName(exeModule, "kernel32.dll", "GetProcAddress", reinterpret_cast<void*>(&hkGetProcAddress), &orig) &&
        orig != nullptr)
    {
        realGetProcAddress.store(reinterpret_cast<PFN_GetProcAddress>(orig));
    }
    else
    {
        Log("GetProcAddress import not found, shader replacements inactive");
    }
}
