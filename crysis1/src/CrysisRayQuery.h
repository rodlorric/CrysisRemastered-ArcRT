#pragma once

#include <windows.h>

// Crysis Remastered: replaces the game's Vulkan ray tracing pipeline dispatch (vkCmdTraceRaysKHR) with an
// equivalent ray query compute shader. Considerably faster on GPUs where inline ray tracing beats RT pipelines
// (e.g. Intel Arc). Only activates when the game's RT shaders match the ones the replacement was built from.
// ARCRT_RAYQUERY=0 in the launch options (or environment) disables it (keeps the original RT pipeline).
namespace crysis_rq
{
void Install(HMODULE exeModule);
} // namespace crysis_rq

// Writes "[HH:MM:SS.mmm] ArcRT: <msg>" to OutputDebugString and to Bin64\ArcRT.log (recreated each launch).
// Defined in dllmain.cpp.
void Log(const char* fmt, ...);

// Points the module's import table entry matching dllName + funcName at hook. Defined in dllmain.cpp.
bool HookIatByName(HMODULE module, const char* dllName, const char* funcName, void* hook, void** origOut);

// Reads an integer setting from the command line (Steam launch options), falling back to the environment.
// Defined in dllmain.cpp.
int SettingInt(const char* name, int fallback);
