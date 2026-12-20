# Crysis 2 Remastered: ArcRT

Hardware ray tracing unlock, inline ray-query rewrite, and D3D11 shader optimizations for **Crysis 2 Remastered**, tuned for **Intel Arc** (and probably compatible with AMD and other hardware-RT GPUs, but untested).

## Performance (Intel Arc B580, 2560×1440 Native, Very High RT)

Measured on a Ryzen 7 5800X3D + Intel Arc B580 (driver `32.0.101.9261` for CapFrameX; `32.0.101.9175` for full timedemo & per-pass timings), 2560×1440 native, Ray Tracing on **Very High** (`sys_spec_RayTracing=4`):

### CapFrameX Timedemo (`BatteryPark\bench2.tmd`, 2,815 frames/loop; Loops 2–3 for mod, Loop 2 for Original)

| Mode | Avg FPS | 1% Low (P1) | 1% Low Avg | 0.2% Low (P0.2) | Gain vs Original |
|------|--------:|------------:|-----------:|----------------:|------------------|
| Original RT (`vkCmdTraceRaysKHR`) | 14.5 | 12.8 | 12.5 | 12.1 | 1.00× |
| Default (Exact) | **53.6** | **41.6** | **28.0** | **36.7** | **3.70×** (+269.7%) |
| Fast Mode (`ARCRT_FAST_MODE=1`) | **58.4** | **43.0** | **30.1** | **38.6** | **4.03×** (+302.8%) |

*(Note: Crysis 2's timedemo has a brief loop-restart pause between Loop 2 and Loop 3, which pulls down the arithmetic mean `1% Low Avg` relative to the 99th/99.8th percentile `P1` and `P0.2` frametimes.)*

### Full Timedemo (`BatteryPark\benchmark.tmd`, 4,408 frames)

| Mode | Play Time | Average FPS | Avg Frame Time | vs Original | vs RayQuery only |
|------|----------:|------------:|---------------:|------------:|-----------------:|
| Original RT (`vkCmdTraceRaysKHR`) | 311.80 s | **14.14 FPS** | 70.74 ms | 1.00× | - |
| RayQuery only (`ARCRT_D3D11_OPT=0`) | 101.82 s | **43.29 FPS** | 23.10 ms | **3.06×** | 1.00× |
| Default (Exact) | 89.05 s | **49.50 FPS** | 20.20 ms | **3.50×** | **+14.3%** (`-2.90 ms`) |
| Fast Mode (`ARCRT_FAST_MODE=1`) | 81.18 s | **54.30 FPS** | 18.42 ms | **3.84×** | **+25.4%** (`-4.68 ms`) |

### Per-Pass GPU Timings (Battery Park, averaged over the 4,408-frame timedemo)

| Pass | Original | Default (Exact) | Fast Mode (`ARCRT_FAST_MODE=1`) |
|------|---------:|----------------:|--------------------------------:|
| Vulkan RT (`vkCmdTraceRaysKHR`) | 54.95 ms | **3.81 ms** (**14.4×**) | **3.55 ms** (**15.5×**) |
| D3D11 `ReflShade` (`ps 0xd0b64d49`) | 1.94 ms | **0.72 ms** (**-63.0%**) | **0.72 ms** (**-62.7%**) |
| D3D11 `ReflFilter` (`ps 0x1d575ac7`) | 2.86 ms | **2.39 ms** (**-16.6%**) | **1.41 ms** (**-50.8%**) |
| D3D11 `SvoDiffuseTrace` (`cs 0xdcad487d`) | 1.07 ms | **0.94 ms** (**-12.3%**) | **0.70 ms** (**-34.3%**) |
| D3D11 `SvoDiffFilter` (`ps 0x494f0675`) | 0.65 ms | **0.58 ms** (**-11.2%**) | **0.33 ms** (**-49.2%**) |
| **Total 4 D3D11 RT/GI passes** | **6.52 ms** | **4.62 ms (-29.2%)** | **3.16 ms (-51.5%)** |
| **Combined Vulkan RT + 4 D3D11** | **61.47 ms** | **8.43 ms (7.3×)** | **6.71 ms (9.2×)** |

## Visual Parity

Default mode preserves exact image quality (the 10× diff below is black across static concrete, wet-floor RT reflections, and shadows; residual diff is live animated smoke, distant foliage, and pulsing HUD elements):

![Crysis 2 Remastered IQ Comparison](../docs/images/crysis2_iq.jpg)
Full-res 2560×1440: [Original RT](../docs/images/crysis2_original.jpg) | [ArcRT Exact](../docs/images/crysis2_exact.jpg) | [ArcRT Fast Mode](../docs/images/crysis2_fast.jpg)

## Install

1. Copy `version.dll` into `Crysis2Remastered\Bin64\`.
2. In game, turn on **Ray Tracing**.

To verify it is working, load a level and open `Bin64\ArcRT.log`. You should see these lines:
- `RT device gate patched`
- `vkCreateDevice with VK_KHR_ray_query -> 0`
- `game RT pipeline recognized, ray query replacement active`
- `first ray query dispatch`
- `D3D11 shader replacement armed` (for all four D3D11 passes)

To uninstall, delete `version.dll` and `ArcRT.log` from `Bin64\`.

## Options

Set as Steam **Launch Options** or environment variables:

| Option | Effect |
|--------|--------|
| `ARCRT_FAST_MODE=1` | Enables optional fast mode: fewer filter taps on rough reflections/GI, accelerated far-field diffuse trace (exact near-field AO), and 16-step pre-BVH SSR while leaving glossy reflections intact (off by default) |
| `ARCRT_RAYQUERY=0` | Keeps hardware RT unlocked, runs the game's original Vulkan RT pipeline |
| `ARCRT_D3D11_OPT=0` | Disables the optimized D3D11 reflection and GI shaders |
| `ARCRT_SSR_STEPS=N` | Overrides pre-BVH SSR march step cap (`32` default, `16` fast, `0` disables SSR) |
| `ARCRT_SUBGROUP_SIZE=N` | Overrides compute subgroup size (`-1` auto = `16` on Intel Arc via `VK_EXT_subgroup_size_control`, `0` = driver default) |

## Compatibility

Tested on Steam build 9461303 (AppID 2096600).

- The RTX check is located by pattern matching. If a future game update changes it, the log reports `RT device gate not found` and the game behaves as unmodded (`r_AllowNonRTXHWRT=2` in `Engine\Config\pc.cfg` still works).
- The ray query and D3D11 shader replacements only activate when the game's shaders match the exact versions they were built for; otherwise the game falls back to its original shaders automatically.
- Only tested on Intel Arc. Unlocking the RTX check should also let AMD GPUs use hardware ray tracing, though performance there is untested.
- **12 GB / 8 GB GPUs (VRAM tip):** In `Engine\Config\CVarGroups\sys_spec_Texture.cfg`, **Texture Quality = Can It Run Crysis (`4`)** sets `r_TexturesStreamPoolSize = 8192` (8 GB), whereas **Very High (`3`)** uses the exact same full-resolution textures and 16× anisotropy (`r_TexResolution=0`, `r_TexBumpResolution=0`, `r_TexturesStreamingMipBias=0`) with a 5,120 MB pool. On ≤12 GB GPUs (especially alongside Ray Tracing or OptiScaler Frame Generation), set **Texture Quality = Very High** in-game to prevent VRAM spillover into system RAM and mid-session FPS drops.

## Building

Requires MSVC (VS 2022 Build Tools with Windows SDK `fxc.exe`), CMake 3.21+, and the Vulkan SDK (`glslangValidator` / `spirv-val`, via `VULKAN_SDK` or `PATH`). Shaders are compiled automatically into `build\generated\` during the build (you can also set `FXC_PATH` if `fxc.exe` is in a non-standard location).

```powershell
# Run from the repository root:
cmake -S . -B build -A x64
cmake --build build --config Release --target ArcRT_Crysis2
```

Output: `build\crysis2\Release\version.dll`

| File | Purpose |
|------|---------|
| `src\dllmain.cpp` | Entry point, `version.dll` proxy exports, logging, RTX check patch |
| `src\CrysisRayQuery.cpp` | Vulkan hooks and ray query replacement |
| `..\common\VkAbi.h` | Shared x64 Vulkan C ABI definitions used by `CrysisRayQuery.cpp` |
| `src\D3D11ShaderOpt.cpp` | D3D11 shader hook (`ReflFilter`, `ReflShade`, `SvoDiffuseTrace`, `SvoDiffFilter`) |
| `src\SvoDiffFilterPass.cpp` | Two-pass PrepPS + SLM compute replacement for `SvoDiffFilter` |
| `src\shaders\Crysis2Remastered_RayQuery.comp` | Ray query compute shader (compiled to SPIR-V at build time) |
| `src\shaders\d3d11\*.hlsl` | D3D11 shader replacements (compiled to DXBC at build time) |
| `..\common\build_shader.ps1` | Compiles and validates the Vulkan ray query shader |
| `tools\build_d3d_shaders.ps1` | Compiles the D3D11 HLSL shaders into embedded headers |

## Disclaimer

- **Use at your own risk.** This mod is provided "as is", without warranty of any kind. The author is not responsible for any damage, crashes, data loss, or other issues caused by using this mod. This is an unofficial project and is not affiliated with or endorsed by Crytek or Intel.
- **AI/LLM disclosure.** Large Language Models (LLMs) were used to assist in the development of this project, including reverse engineering, shader analysis and rewriting, code generation, and documentation.

## License

Licensed under the [MIT License](../LICENSE).
