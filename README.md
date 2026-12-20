# ArcRT: Crysis Remastered Trilogy

Hardware ray tracing unlock, inline ray-query rewrite, and D3D11 shader optimizations for **Crysis Remastered**, **Crysis 2 Remastered**, and **Crysis 3 Remastered**, tuned for **Intel Arc** (and probably compatible with AMD and other hardware-RT GPUs, but untested).

1. **Unlocks hardware ray tracing on non-NVIDIA GPUs.** Patches the `r_AllowNonRTXHWRT` device gate in memory (equivalent to `r_AllowNonRTXHWRT=1` in C1 or `=2` in C2/C3, with no `pc.cfg` edits) and suppresses the incompatibility/driver warning dialogs.
2. **Replaces the Vulkan RT pipeline with inline ray queries (`GL_EXT_ray_query`).** Inspired by Quake II RTX, where inline ray queries can outperform ray-tracing pipelines on Intel Arc and some AMD GPUs. Merges each game's single-bounce, 4-stage RT reflection pipeline into a single compute shader tuned for Intel Arc (auto-pinned SIMD16, `16×8` workgroups with `4×4` tile swizzling, `gl_RayFlagsSkipAABBsKHR`).
3. **Optimizes the heaviest D3D11 shaders.** Drop-in DXBC replacements for each game's RT reflection, SVOGI (C1/C2), lighting, shadow, volumetric fog, TAA, SSDO, and SSR (C3) passes.
4. **Optional Fast Mode (`ARCRT_FAST_MODE=1`).** Extra FPS with lighter rough-surface filtering and 16-step pre-BVH SSR while keeping sharp glossy/water reflections intact.

## Performance (Intel Arc B580, 2560×1440 Native, Driver `32.0.101.9261`)

Measured with CapFrameX (Ryzen 7 5800X3D + Intel Arc B580):

| Game | Benchmark | Original RT | Default (Exact) | Fast Mode (`ARCRT_FAST_MODE=1`) | Gain vs Original |
|------|-----------|------------:|----------------:|----------------------------------:|------------------|
| **Crysis Remastered** | `island\benchmark_gpu` (Loops 2–4, Max + SMAA) | 42.0 FPS (P1 34.5) | **54.6 FPS** (P1 45.3) | **59.0 FPS** (P1 48.8) | **+30.0%** / **+40.5%** |
| **Crysis 2 Remastered** | `BatteryPark\bench2.tmd` (VH RT) | 14.5 FPS (P1 12.8) | **53.6 FPS** (P1 41.6) | **58.4 FPS** (P1 43.0) | **3.70×** / **4.03×** |
| **Crysis 3 Remastered** | `Fields\rt_fields` (VH RT, Loop 2) | 36.9 FPS (P1 31.8) | **44.0 FPS** (P1 38.1) | **48.9 FPS** (P1 42.1) | **+19.2%** / **+32.5%** |
| **Crysis 3 Remastered** | `Canyon\rt_canyon` (VH RT, Loop 2) | 35.5 FPS (P1 29.3) | **43.3 FPS** (P1 35.8) | **48.1 FPS** (P1 40.3) | **+22.0%** / **+35.5%** |

See per-game documentation for detailed pass breakdowns, compatibility notes, and VRAM tips:
- [crysis1/README.md](crysis1/README.md)
- [crysis2/README.md](crysis2/README.md)
- [crysis3/README.md](crysis3/README.md)

## Visual Parity (Original RT vs ArcRT)

Default mode is engineered for **bit-exact parity** (`0 raw bit diffs` / `≤ 1 ULP` FMA rounding on static GPU shader harnesses). In live timedemo captures, the 10× amplified diff images below remain black across static geometry, RT reflections, shadows, and GI. The only visible residual is non-deterministic per-run animation (wind-blown foliage, ocean waves, smoke particles, and pulsing HUD elements):

### Crysis Remastered (`island`)
![Crysis Remastered IQ Comparison](docs/images/crysis1_iq.jpg)
Full-res 2560×1440: [Original RT](docs/images/crysis1_original.jpg) | [ArcRT Exact](docs/images/crysis1_exact.jpg) | [ArcRT Fast Mode](docs/images/crysis1_fast.jpg)

### Crysis 2 Remastered (`BatteryPark`)
![Crysis 2 Remastered IQ Comparison](docs/images/crysis2_iq.jpg)
Full-res 2560×1440: [Original RT](docs/images/crysis2_original.jpg) | [ArcRT Exact](docs/images/crysis2_exact.jpg) | [ArcRT Fast Mode](docs/images/crysis2_fast.jpg)

### Crysis 3 Remastered (`Fields`: Outdoor RT, Volumetric Fog & Foliage)
![Crysis 3 Remastered Fields IQ Comparison](docs/images/crysis3_iq.jpg)
Full-res 2560×1440: [Original RT](docs/images/crysis3_original.jpg) | [ArcRT Exact](docs/images/crysis3_exact.jpg) | [ArcRT Fast Mode](docs/images/crysis3_fast.jpg)

### Crysis 3 Remastered (`Jailbreak`: Indoor Glass & Screen RT Reflections)
![Crysis 3 Remastered Jailbreak IQ Comparison](docs/images/crysis3_reflections_iq.jpg)
Full-res 2560×1440: [Original RT](docs/images/crysis3_reflections_original.jpg) | [ArcRT Exact](docs/images/crysis3_reflections_exact.jpg) | [ArcRT Fast Mode](docs/images/crysis3_reflections_fast.jpg)

## Install

Copy the matching `version.dll` into that game's `Bin64\` folder:
- `Crysis Remastered\Bin64\version.dll` (turn on **Ray Tracing** + **Experimental RT Boost Mode**)
- `Crysis2Remastered\Bin64\version.dll` (turn on **Ray Tracing**)
- `Crysis3Remastered\Bin64\version.dll` (turn on **Ray Tracing**; recommended launch option: `+r_VkDxSyncMethod 1`)

To verify it is working, load a level and open `Bin64\ArcRT.log`. You should see these lines:
- `RT device gate patched` (hardware RT unlocked)
- `vkCreateDevice with VK_KHR_ray_query -> 0` (Vulkan ray query enabled on your GPU)
- `game RT pipeline recognized, ray query replacement active` (game RT shaders matched)
- `first ray query dispatch` (inline ray-query shader is actively rendering reflections)
- D3D11 shader replacement lines (e.g. `D3D11 shader replacement armed` / `D3D11 shader replaced`)

To uninstall, delete `version.dll` and `ArcRT.log`.

## Options

Set as Steam **Launch Options** or environment variables:

| Option | Effect |
|--------|--------|
| `ARCRT_FAST_MODE=1` | Enables optional perceptual fast mode (off by default) |
| `ARCRT_RAYQUERY=0` | Keeps hardware RT unlocked, runs the original Vulkan RT pipeline |
| `ARCRT_D3D11_OPT=0` | Disables optimized D3D11 shader replacements |
| `ARCRT_SSR_STEPS=N` | Overrides pre-BVH SSR march steps (`32` default, `16` fast, `0` disables SSR) |
| `ARCRT_SUBGROUP_SIZE=N` | Overrides compute subgroup size (`-1` auto = `16` on Intel Arc, `0` = driver default) |

## Building

Requires MSVC (VS 2022 Build Tools with Windows SDK `fxc.exe`), CMake 3.21+, and the Vulkan SDK (`glslangValidator` / `spirv-val`, via `VULKAN_SDK` or `PATH`).

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
```

Outputs:
- `build\crysis1\Release\version.dll`
- `build\crysis2\Release\version.dll`
- `build\crysis3\Release\version.dll`

## Repository Layout

| Path | Purpose |
|------|---------|
| `docs/images/` | Original RT vs ArcRT Default vs Fast Mode visual parity comparisons |
| `common/` | Shared Vulkan C ABI (`VkAbi.h`) and SPIR-V shader builder (`build_shader.ps1`) |
| `crysis1/` | Crysis Remastered mod source, shaders, and tools |
| `crysis2/` | Crysis 2 Remastered mod source, shaders, and tools |
| `crysis3/` | Crysis 3 Remastered mod source, shaders, and tools |

## Disclaimer

- **Use at your own risk.** This mod is provided "as is", without warranty of any kind. The author is not responsible for any damage, crashes, data loss, or other issues caused by using this mod. This is an unofficial project and is not affiliated with or endorsed by Crytek or Intel.
- **AI/LLM disclosure.** Large Language Models (LLMs) were used to assist in the development of this project, including reverse engineering, shader analysis and rewriting, code generation, and documentation.

## License

Licensed under the [MIT License](LICENSE).
