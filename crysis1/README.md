# Crysis Remastered: ArcRT

Hardware ray tracing unlock, inline ray-query rewrite, and D3D11 shader optimizations for **Crysis Remastered**, tuned for **Intel Arc** (and probably compatible with AMD and other hardware-RT GPUs, but untested).

## Performance (Intel Arc B580, 2560×1440 Native, Driver `32.0.101.9261`)

Measured with CapFrameX on a Ryzen 7 5800X3D + Intel Arc B580, 2560×1440 native fullscreen, **Can It Run Crysis** (`sys_spec_Full=6`), Ray Tracing on **Can It Run Crysis** (`sys_spec_RayTracing=6`) with Experimental RT Boost Mode enabled, and **SMAA 1X** (`r_AntialiasingMode=1`). Built-in GPU benchmark (`island\benchmark_gpu`), Loops 2–4 (~6,000 identical frames after Loop 1 warm-up):

| Mode | Avg FPS | 1% Low (P1) | 1% Low Avg | 0.2% Low (P0.2) | Gain vs Original |
|------|--------:|------------:|-----------:|----------------:|------------------|
| Original ray tracing pipeline | 42.0 | 34.5 | 33.7 | 33.2 | 1.00× |
| Default (Exact) | **54.6** | **45.3** | **43.8** | **43.4** | **+30.0%** (+31.3% P1) |
| Fast Mode (`ARCRT_FAST_MODE=1`) | **59.0** | **48.8** | **47.3** | **46.9** | **+40.5%** (+41.5% P1) |

The "Original" row was measured without the mod installed, using `r_AllowNonRTXHWRT=1` in `Engine\Config\pc.cfg`, which is required to enable hardware-accelerated ray tracing on non-NVIDIA GPUs.

## Visual Parity

Default mode preserves exact image quality (the 10× diff below is black across static geometry, RT reflections, and GI; residual diff is live wind-animated palm foliage and ocean waves):

![Crysis Remastered IQ Comparison](../docs/images/crysis1_iq.jpg)
Full-res 2560×1440: [Original RT](../docs/images/crysis1_original.jpg) | [ArcRT Exact](../docs/images/crysis1_exact.jpg) | [ArcRT Fast Mode](../docs/images/crysis1_fast.jpg)

## Install

1. Copy `version.dll` into `Crysis Remastered\Bin64\`.
2. In game, turn on **Ray Tracing** and enable **Experimental RT Boost Mode**.

To verify it is working, load a level and open `Bin64\ArcRT.log`. You should see these lines:
- `RT device gate patched`
- `vkCreateDevice with VK_KHR_ray_query -> 0`
- `game RT pipeline recognized, ray query replacement active`
- `first ray query dispatch`

To uninstall, delete `version.dll` and `ArcRT.log` from `Bin64\`.

## Options

Set as Steam **Launch Options** or environment variables:

| Option | Effect |
|--------|--------|
| `ARCRT_FAST_MODE=1` | Enables optional fast mode: fewer filter taps on rough reflections/GI, accelerated far-field diffuse trace (exact near-field AO), and 16-step pre-BVH SSR while keeping glossy/water reflections intact (off by default) |
| `ARCRT_RAYQUERY=0` | Keeps hardware RT unlocked, runs the game's original Vulkan RT pipeline |
| `ARCRT_D3D11_OPT=0` | Disables the optimized D3D11 reflection and GI shaders |
| `ARCRT_SSR_STEPS=N` | Overrides pre-BVH SSR march step cap (`32` default, `16` fast, `0` disables SSR) |
| `ARCRT_SUBGROUP_SIZE=N` | Overrides compute subgroup size (`-1` auto = `16` on Intel Arc via `VK_EXT_subgroup_size_control`, `0` = driver default) |

## Compatibility

Tested on Steam build 8139684.

- The RTX check is located by pattern matching. If a future game update changes it, the log reports `RT device gate not found` and the game behaves as unmodded (`r_AllowNonRTXHWRT=1` in `Engine\Config\pc.cfg` still works).
- The ray query and D3D11 shader replacements only activate when the game's shaders match the exact versions they were built for; otherwise the game falls back to its original shaders automatically.
- Only tested on Intel Arc. Unlocking the RTX check should also let AMD GPUs use hardware ray tracing, though performance there is untested.
- **12 GB / 8 GB GPUs (VRAM tip):** In `Engine\Config\CVarGroups\sys_spec_Texture.cfg`, **Texture Quality = Very High (`[4]`)** sets `r_TexturesStreamPoolSize = 8192` (8 GB), whereas **High (`[default]`)** and **Can It Run Crysis (`[6]`, which inherits `[default]`)** use `5120` MB. On ≤12 GB GPUs alongside Ray Tracing, **Can It Run Crysis** textures actually use a safer 5 GB streaming pool than **Very High** and avoid VRAM spillover into system RAM.

## Building

Requires MSVC (VS 2022 Build Tools with Windows SDK `fxc.exe`), CMake 3.21+, and the Vulkan SDK (`glslangValidator` / `spirv-val`, via `VULKAN_SDK` or `PATH`). Shaders are compiled automatically into `build\generated\` during the build (you can also set `FXC_PATH` if `fxc.exe` is in a non-standard location).

```powershell
# Run from the repository root:
cmake -S . -B build -A x64
cmake --build build --config Release --target ArcRT_Crysis1
```

Output: `build\crysis1\Release\version.dll`

| File | Purpose |
|------|---------|
| `src\dllmain.cpp` | Entry point, `version.dll` proxy exports, logging, RTX check patch |
| `src\CrysisRayQuery.cpp` | Vulkan hooks and ray query replacement |
| `..\common\VkAbi.h` | Shared x64 Vulkan C ABI definitions used by `CrysisRayQuery.cpp` |
| `src\D3D11ShaderOpt.cpp` | D3D11 shader hook (`ReflFilter`, `ReflShade`, `SvoDiffuseTrace`, `SvoDiffFilter`) |
| `src\ReflTileCullPass.cpp` | 8×8 empty-tile culling pass for `ReflShade` / `ReflFilter` |
| `src\SvoDiffFilterPass.cpp` | Two-pass PrepPS + SLM compute replacement for `SvoDiffFilter` |
| `src\shaders\CrysisRemastered_RayQuery.comp` | Ray query compute shader (compiled to SPIR-V at build time) |
| `src\shaders\d3d11\*.hlsl` | D3D11 shader replacements (compiled to DXBC at build time) |
| `..\common\build_shader.ps1` | Compiles and validates the Vulkan ray query shader |
| `tools\build_d3d_shaders.ps1` | Compiles the D3D11 HLSL shaders into embedded headers |

## Disclaimer

- **Use at your own risk.** This mod is provided "as is", without warranty of any kind. The author is not responsible for any damage, crashes, data loss, or other issues caused by using this mod. This is an unofficial project and is not affiliated with or endorsed by Crytek or Intel.
- **AI/LLM disclosure.** Large Language Models (LLMs) were used to assist in the development of this project, including reverse engineering, shader analysis and rewriting, code generation, and documentation.

## License

Licensed under the [MIT License](../LICENSE).
