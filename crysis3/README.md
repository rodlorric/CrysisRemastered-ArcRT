# Crysis 3 Remastered: ArcRT

Hardware ray tracing unlock, inline ray-query rewrite, and D3D11 shader optimizations for **Crysis 3 Remastered**, tuned for **Intel Arc** (and probably compatible with AMD and other hardware-RT GPUs, but untested).

## Performance (Intel Arc B580, 2560×1440 Native, Driver `32.0.101.9261`)

Measured with CapFrameX on a Ryzen 7 5800X3D + Intel Arc B580, 2560×1440 native fullscreen, Ray Tracing on **Very High** (`+sys_spec_raytracing 4 +r_VkDxSyncMethod 1`), Loop 2 after Loop 1 warm-up:

### `Fields` (`rt_fields`: open foliage, shadows, volumetric fog, RT reflections)

| Mode | Avg FPS | 1% Low (P1) | Gain vs Original |
|------|--------:|------------:|------------------|
| Original RT (`vkCmdTraceRaysKHR`) | 36.9 | 31.8 | 1.00× |
| Default (Exact) | **44.0** | **38.1** | **+19.2%** (+19.8% P1) |
| Fast Mode (`ARCRT_FAST_MODE=1`) | **48.9** | **42.1** | **+32.5%** (+32.4% P1) |

### `Canyon` (`rt_canyon`: heaviest foliage ray-query & BVH workload)

| Mode | Avg FPS | 1% Low (P1) | Gain vs Original |
|------|--------:|------------:|------------------|
| Original RT (`vkCmdTraceRaysKHR`) | 35.5 | 29.3 | 1.00× |
| Default (Exact) | **43.3** | **35.8** | **+22.0%** (+22.2% P1) |
| Fast Mode (`ARCRT_FAST_MODE=1`) | **48.1** | **40.3** | **+35.5%** (+37.5% P1) |

*(Additional fixed-timestep timedemos: **Jailbreak Sharp RT** `rt_jailbreak` **46.84 FPS** Exact / **50.47 FPS** Fast at 38.7–40.7 dB vs Stock; **River** `rt_river` **40.8+ FPS** Exact / **45.0+ FPS** Fast.)*

## Visual Parity

Default mode preserves exact image quality (the 10× diff below is black across static geometry, car/weapon RT reflections, volumetric fog, and shadows; residual diff is live wind-animated grass, floating dust particles, and pulsing HUD elements):

![Crysis 3 Remastered Fields IQ Comparison](../docs/images/crysis3_iq.jpg)
Full-res 2560×1440 (`Fields`): [Original RT](../docs/images/crysis3_original.jpg) | [ArcRT Exact](../docs/images/crysis3_exact.jpg) | [ArcRT Fast Mode](../docs/images/crysis3_fast.jpg)

![Crysis 3 Remastered Jailbreak IQ Comparison](../docs/images/crysis3_reflections_iq.jpg)
Full-res 2560×1440 (`Jailbreak` glass & screens): [Original RT](../docs/images/crysis3_reflections_original.jpg) | [ArcRT Exact](../docs/images/crysis3_reflections_exact.jpg) | [ArcRT Fast Mode](../docs/images/crysis3_reflections_fast.jpg)

## Install

1. Copy `version.dll` into `Crysis3Remastered\Bin64\`.
2. In game, turn on **Ray Tracing** (e.g. **Very High**). Recommended Steam launch option: `+r_VkDxSyncMethod 1`.

To verify it is working, load a level and open `Bin64\ArcRT.log`. You should see these lines:
- `RT device gate patched`
- `vkCreateDevice with VK_KHR_ray_query -> 0`
- `game RT pipeline recognized, ray query replacement active`
- `first ray query dispatch`
- `D3D11 shader replaced: ReflShade (ps 0xa4623a45)` (and the other active D3D11 shaders)

To uninstall, delete `version.dll` and `ArcRT.log` from `Bin64\`.

## Options

Set as Steam **Launch Options** or environment variables:

| Option | Effect |
|--------|--------|
| `+r_VkDxSyncMethod 1` | Uses a D3D11 fence instead of a shared texture mutex for Vulkan/D3D11 synchronization (recommended; avoid `+r_VkDeferWork 1`, which causes 1-frame reflection lag artifacts) |
| `ARCRT_FAST_MODE=1` | Enables optional fast mode: glossy-preserving strided `ReflFilter`, 16-tap `ShadowMask`, 8-step `VolFogShadow`, 16-tap `SSDO`, 16-step SSR pre-march; keeps hit normal maps on for crisp reflections (off by default) |
| `ARCRT_RAYQUERY=0` | Keeps hardware RT unlocked, runs the game's original Vulkan `vkCmdTraceRaysKHR` pipeline |
| `ARCRT_D3D11_OPT=0` | Disables the optimized D3D11 shader replacements (`ReflShade`, `ReflFilter`, `DeferredLight`, `ShadowMask`, `VolFogShadow`, `TemporalAA`, `SSDO`, `SSR_Compute`) |
| `ARCRT_SSR_STEPS=N` | Overrides pre-BVH SSR raymarch steps (`32` default, `16` fast, `0` = pure hardware BVH RT for ~1–2 ms extra perf at the cost of first-person weapon SSR self-reflections) |
| `ARCRT_SUBGROUP_SIZE=N` | Forces Vulkan ray query subgroup size via `VK_EXT_subgroup_size_control` (`-1` auto = `16` on Intel Arc, `0` = driver default, `16`/`32` = forced) |

## Building

Requires MSVC (VS 2022 Build Tools with Windows SDK `fxc.exe`), CMake 3.21+, and the Vulkan SDK (`glslangValidator` / `spirv-val`, via `VULKAN_SDK` or `PATH`).

```powershell
# Run from the repository root:
cmake -S . -B build -A x64
cmake --build build --config Release --target ArcRT_Crysis3
```

Output: `build\crysis3\Release\version.dll`

| File | Purpose |
|------|---------|
| `src\dllmain.cpp` | Entry point, `version.dll` proxy exports, logging, RTX check patch |
| `src\CrysisRayQuery.cpp` | Vulkan hooks and ray query replacement |
| `..\common\VkAbi.h` | Shared x64 Vulkan C ABI definitions used by `CrysisRayQuery.cpp` |
| `src\D3D11ShaderOpt.cpp` | D3D11 shader hook (`ReflFilter`, `ReflShade`, `DeferredLight`, `ShadowMask`, `VolFogShadow`, `TemporalAA`, `SSDO`, `SSR_Compute`) |
| `src\shaders\Crysis3Remastered_RayQuery.comp` | Ray query compute shader (compiled to SPIR-V at build time) |
| `src\shaders\d3d11\ReflFilterOpt.hlsl` | Optimized `ReflFilter` (`ps 0xc0fc68dd`) |
| `src\shaders\d3d11\ReflShadeOpt.hlsl` | Optimized `ReflShade` (`ps 0xa4623a45`) |
| `src\shaders\d3d11\DeferredLightOpt.hlsl` | Optimized `DeferredLight` (`ps 0x80371a52`) |
| `src\shaders\d3d11\ShadowMaskOpt.hlsl` | Optimized `ShadowMask` (`ps 0xc4f7400c`) |
| `src\shaders\d3d11\VolFogShadowOpt.hlsl` | Optimized `VolFogShadow` (`ps 0x31cbb613`) |
| `src\shaders\d3d11\TemporalAaOpt.hlsl` | Optimized `TemporalAA` (`ps 0x25db14f9`) |
| `src\shaders\d3d11\SsdoOpt.hlsl` | Optimized `SSDO` (`cs 0xc4530afe`) |
| `src\shaders\d3d11\SsrComputeOpt.hlsl` | Optimized `SSR_Compute` (`cs 0xfe98db7c`, Low/Medium RT) |
| `..\common\build_shader.ps1` | Compiles and validates the Vulkan ray query shader |
| `tools\build_d3d_shaders.ps1` | Compiles the D3D11 HLSL shaders into embedded headers |

## Disclaimer

- **Use at your own risk.** This mod is provided "as is", without warranty of any kind. The author is not responsible for any damage, crashes, data loss, or other issues caused by using this mod. This is an unofficial project and is not affiliated with or endorsed by Crytek or Intel.
- **AI/LLM disclosure.** Large Language Models (LLMs) were used to assist in the development of this project, including reverse engineering, shader analysis and rewriting, code generation, and documentation.

## License

Licensed under the [MIT License](../LICENSE).
