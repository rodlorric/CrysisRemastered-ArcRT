set(GEN_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders")
set(GEN_D3D_DIR "${GEN_SHADER_DIR}/d3d11")

set(VK_SHADER_HEADER "${GEN_SHADER_DIR}/Crysis3Remastered_RayQuery.h")
add_custom_command(
    OUTPUT "${VK_SHADER_HEADER}"
    COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File "${ARCRT_COMMON_DIR}/build_shader.ps1"
            -Comp "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/Crysis3Remastered_RayQuery.comp"
            -OutHeader "${VK_SHADER_HEADER}"
            -ArrayName kCrysis3RayQuerySpv
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/Crysis3Remastered_RayQuery.comp"
        "${ARCRT_COMMON_DIR}/build_shader.ps1"
    COMMENT "[Crysis 3] Compiling Vulkan ray query shader"
    VERBATIM
)

set(D3D_SHADER_HEADERS
    "${GEN_D3D_DIR}/ReflFilterOpt.h"
    "${GEN_D3D_DIR}/ReflFilterFastOpt.h"
    "${GEN_D3D_DIR}/ReflFilterMedOpt.h"
    "${GEN_D3D_DIR}/ReflFilterMedFastOpt.h"
    "${GEN_D3D_DIR}/ReflShadeOpt.h"
    "${GEN_D3D_DIR}/ReflShadeFastOpt.h"
    "${GEN_D3D_DIR}/SsdoOpt.h"
    "${GEN_D3D_DIR}/SsdoFastOpt.h"
    "${GEN_D3D_DIR}/ShadowMaskOpt.h"
    "${GEN_D3D_DIR}/ShadowMaskFastOpt.h"
    "${GEN_D3D_DIR}/VolFogShadowOpt.h"
    "${GEN_D3D_DIR}/VolFogShadowFastOpt.h"
    "${GEN_D3D_DIR}/SsrComputeOpt.h"
    "${GEN_D3D_DIR}/SsrComputeFastOpt.h"
    "${GEN_D3D_DIR}/DeferredLightOpt.h"
    "${GEN_D3D_DIR}/DeferredLightFastOpt.h"
    "${GEN_D3D_DIR}/TemporalAaOpt.h"
)
set(D3D_SHADER_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/ReflFilterOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/ReflShadeOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/SsdoOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/ShadowMaskOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/VolFogShadowOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/SsrComputeOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/DeferredLightOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/d3d11/TemporalAaOpt.hlsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_d3d_shaders.ps1"
)
add_custom_command(
    OUTPUT ${D3D_SHADER_HEADERS}
    COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_d3d_shaders.ps1"
            -OutDir "${GEN_D3D_DIR}"
    DEPENDS ${D3D_SHADER_SOURCES}
    COMMENT "[Crysis 3] Compiling D3D11 HLSL shaders"
    VERBATIM
)

add_library(ArcRT_Crysis3 SHARED
    src/dllmain.cpp
    src/CrysisRayQuery.cpp
    src/D3D11ShaderOpt.cpp
    "${VK_SHADER_HEADER}"
    ${D3D_SHADER_HEADERS}
)
target_include_directories(ArcRT_Crysis3 PRIVATE
    "${ARCRT_COMMON_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
set_target_properties(ArcRT_Crysis3 PROPERTIES
    OUTPUT_NAME version
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/crysis3"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/crysis3"
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
)
target_compile_definitions(ArcRT_Crysis3 PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_compile_options(ArcRT_Crysis3 PRIVATE /W4 /permissive- /utf-8)
target_link_options(ArcRT_Crysis3 PRIVATE /DEBUG /OPT:REF /OPT:ICF)
