#pragma once

#include <cstddef>
#include <cstdint>

// Minimal x64 Vulkan C ABI definitions (avoids requiring vulkan.h at compile time).
namespace vk_abi
{
constexpr uint32_t kBindCompute = 1;
constexpr uint32_t kBindRT = 1000165000;

constexpr uint32_t kStageCompute = 0x20;
constexpr uint32_t kStageRaygen = 0x100;
constexpr uint32_t kStageAnyHit = 0x200;
constexpr uint32_t kStageClosestHit = 0x400;
constexpr uint32_t kStageMiss = 0x800;
constexpr uint32_t kStagesRT = 0x3F00; // raygen | any hit | closest hit | miss | intersection | callable

constexpr uint32_t kPipeStageTopOfPipe = 0x1;
constexpr uint32_t kPipeStageComputeShader = 0x800;
constexpr uint32_t kPipeStageBottomOfPipe = 0x2000;
constexpr uint32_t kPipeStageAllCommands = 0x10000;
constexpr uint32_t kAccessMemoryRead = 0x8000;
constexpr uint32_t kAccessMemoryWrite = 0x10000;
// Narrow access scopes for the ray query dispatch's own barriers. The dispatch reads uniforms (FrameParameters),
// sampled/storage images, storage buffers (vertex/index/material/instance) and the acceleration structure, and
// writes only storage images, so these cover every access it makes while flushing far less cache than
// kAccessMemoryRead | kAccessMemoryWrite.
constexpr uint32_t kAccessUniformRead = 0x8;
constexpr uint32_t kAccessShaderRead = 0x20;
constexpr uint32_t kAccessShaderWrite = 0x40;
constexpr uint32_t kAccessAccelStructRead = 0x200000;

constexpr uint32_t kSTypeQueryPoolCI = 11;
constexpr uint32_t kSTypeShaderModuleCI = 16;
constexpr uint32_t kQueryTypeTimestamp = 2;
constexpr uint32_t kQueryResult64Bit = 0x1;
constexpr size_t kPhysicalDevicePropsTimestampPeriodOffset = 720;
constexpr uint32_t kSTypePipelineShaderStageCI = 18;
constexpr uint32_t kSTypeComputePipelineCI = 29;
constexpr uint32_t kSTypeMemoryBarrier = 46;
constexpr uint32_t kSTypeVulkan12Features = 51;
constexpr uint32_t kSTypePhysicalDeviceFeatures2 = 1000059000;
constexpr uint32_t kSTypeDescriptorIndexingFeatures = 1000161001;
constexpr uint32_t kSTypeRayQueryFeatures = 1000348013;

struct VkBaseStruct
{
    uint32_t sType;
    VkBaseStruct* pNext;
};

struct VkDeviceCreateInfo
{
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    uint32_t queueCreateInfoCount;
    const void* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};
static_assert(sizeof(VkDeviceCreateInfo) == 72 && offsetof(VkDeviceCreateInfo, enabledExtensionCount) == 48);

struct VkRayQueryFeatures
{
    uint32_t sType = kSTypeRayQueryFeatures;
    const void* pNext = nullptr;
    uint32_t rayQuery = 0;
};

struct VkDescriptorIndexingFeatures
{
    uint32_t sType = kSTypeDescriptorIndexingFeatures;
    const void* pNext = nullptr;
    uint32_t features[20] = {};
    static constexpr int kStorageBufferNonUniform = 5;
};

struct VkVulkan12Features
{
    uint32_t sType;
    const void* pNext;
    uint32_t pad0[7];
    uint32_t shaderFloat16;
    uint32_t pad1[7];
    uint32_t shaderStorageBufferArrayNonUniformIndexing;
};
static_assert(offsetof(VkVulkan12Features, shaderFloat16) == 44);
static_assert(offsetof(VkVulkan12Features, shaderStorageBufferArrayNonUniformIndexing) == 76);

struct VkShaderModuleCreateInfo
{
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    size_t codeSize;
    const uint8_t* pCode;
};
static_assert(sizeof(VkShaderModuleCreateInfo) == 40 && offsetof(VkShaderModuleCreateInfo, codeSize) == 24);

struct VkDescriptorSetLayoutBinding
{
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    uint32_t stageFlags;
    const void* pImmutableSamplers;
};
static_assert(sizeof(VkDescriptorSetLayoutBinding) == 24 && offsetof(VkDescriptorSetLayoutBinding, stageFlags) == 12);

struct VkDescriptorSetLayoutCreateInfo
{
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};
static_assert(sizeof(VkDescriptorSetLayoutCreateInfo) == 32 &&
              offsetof(VkDescriptorSetLayoutCreateInfo, pBindings) == 24);

struct VkPipelineShaderStageCreateInfo
{
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    uint32_t stage;
    void* module;
    const char* pName;
    const void* pSpecializationInfo;
};
static_assert(sizeof(VkPipelineShaderStageCreateInfo) == 48 &&
              offsetof(VkPipelineShaderStageCreateInfo, module) == 24);

struct VkRayTracingShaderGroupCreateInfoKHR
{
    uint32_t sType;
    const void* pNext;
    uint32_t type;
    uint32_t generalShader;
    uint32_t closestHitShader;
    uint32_t anyHitShader;
    uint32_t intersectionShader;
    const void* pShaderGroupCaptureReplayHandle;
};
static_assert(sizeof(VkRayTracingShaderGroupCreateInfoKHR) == 48 &&
              offsetof(VkRayTracingShaderGroupCreateInfoKHR, type) == 16);

struct VkRayTracingPipelineCreateInfoKHR
{
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    uint32_t stageCount;
    const VkPipelineShaderStageCreateInfo* pStages;
    uint32_t groupCount;
    const VkRayTracingShaderGroupCreateInfoKHR* pGroups;
    uint32_t maxPipelineRayRecursionDepth;
    const void* pLibraryInfo;
    const void* pLibraryInterface;
    const void* pDynamicState;
    void* layout;
};
static_assert(offsetof(VkRayTracingPipelineCreateInfoKHR, layout) == 80);

struct VkComputePipelineCreateInfo
{
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    VkPipelineShaderStageCreateInfo stage;
    void* layout;
    void* basePipelineHandle;
    int32_t basePipelineIndex;
};
static_assert(sizeof(VkComputePipelineCreateInfo) == 96 && offsetof(VkComputePipelineCreateInfo, layout) == 72);

struct VkMemoryBarrier
{
    uint32_t sType;
    const void* pNext;
    uint32_t srcAccessMask;
    uint32_t dstAccessMask;
};
static_assert(sizeof(VkMemoryBarrier) == 24 && offsetof(VkMemoryBarrier, srcAccessMask) == 16);

struct VkQueryPoolCreateInfo
{
    uint32_t sType;
    const void* pNext;
    uint32_t flags;
    uint32_t queryType;
    uint32_t queryCount;
    uint32_t pipelineStatistics;
};
static_assert(sizeof(VkQueryPoolCreateInfo) == 32 && offsetof(VkQueryPoolCreateInfo, queryCount) == 24);
} // namespace vk_abi
