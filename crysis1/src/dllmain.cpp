// ArcRT: standalone hardware ray tracing unlock and optimizer for Crysis Remastered on non-NVIDIA GPUs.
// Loaded by the game as Bin64\version.dll.
//  1. Patches the Vulkan RT compatible-device gate (equivalent to r_AllowNonRTXHWRT=1).
//  2. Replaces the game's Vulkan RT pipeline dispatch with a ray query compute shader (CrysisRayQuery.cpp).
//  3. Replaces the four heaviest D3D11 RT/SVO shaders with optimized equivalents (D3D11ShaderOpt.cpp).
#include <windows.h>

#include "CrysisRayQuery.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <iterator>

// ---- version.dll exports ----
// The game imports version.dll, so every export is forwarded to the real one by the loader (no code here).
// All 17 are needed: anything else in the process that loads version.dll gets this one.
#define FORWARD(name) __pragma(comment(linker, "/export:" #name "=C:\\Windows\\System32\\version." #name))
FORWARD(GetFileVersionInfoA)
FORWARD(GetFileVersionInfoByHandle)
FORWARD(GetFileVersionInfoExA)
FORWARD(GetFileVersionInfoExW)
FORWARD(GetFileVersionInfoSizeA)
FORWARD(GetFileVersionInfoSizeExA)
FORWARD(GetFileVersionInfoSizeExW)
FORWARD(GetFileVersionInfoSizeW)
FORWARD(GetFileVersionInfoW)
FORWARD(VerFindFileA)
FORWARD(VerFindFileW)
FORWARD(VerInstallFileA)
FORWARD(VerInstallFileW)
FORWARD(VerLanguageNameA)
FORWARD(VerLanguageNameW)
FORWARD(VerQueryValueA)
FORWARD(VerQueryValueW)

// ---- log ----
namespace
{
SRWLOCK logLock = SRWLOCK_INIT;
HANDLE logFile = INVALID_HANDLE_VALUE;
} // namespace

void Log(const char* fmt, ...)
{
    char buf[512];
    SYSTEMTIME t;
    GetLocalTime(&t);
    int prefix = snprintf(buf, sizeof(buf), "[%02u:%02u:%02u.%03u] ArcRT: ", t.wHour, t.wMinute,
                          t.wSecond, t.wMilliseconds);
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf + prefix, sizeof(buf) - prefix - 2, fmt, args);
    va_end(args);
    strcat(buf, "\n");

    OutputDebugStringA(buf);

    AcquireSRWLockExclusive(&logLock);

    if (logFile != INVALID_HANDLE_VALUE)
    {
        DWORD written;
        WriteFile(logFile, buf, DWORD(strlen(buf)), &written, nullptr);
    }

    ReleaseSRWLockExclusive(&logLock);
}

// ---- import table hook ----
bool HookIatByName(HMODULE module, const char* dllName, const char* funcName, void* hook, void** origOut)
{
    auto base = reinterpret_cast<uint8_t*>(module);
    auto nt = reinterpret_cast<IMAGE_NT_HEADERS*>(base + reinterpret_cast<IMAGE_DOS_HEADER*>(base)->e_lfanew);
    auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (dir.VirtualAddress == 0)
        return false;

    for (auto desc = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); desc->Name != 0; desc++)
    {
        const char* modName = reinterpret_cast<const char*>(base + desc->Name);
        if (_stricmp(modName, dllName) != 0)
            continue;

        auto origThunk = reinterpret_cast<IMAGE_THUNK_DATA*>(
            base + (desc->OriginalFirstThunk != 0 ? desc->OriginalFirstThunk : desc->FirstThunk));
        auto iatThunk = reinterpret_cast<void**>(base + desc->FirstThunk);

        for (; origThunk->u1.AddressOfData != 0; origThunk++, iatThunk++)
        {
            if (IMAGE_SNAP_BY_ORDINAL(origThunk->u1.Ordinal))
                continue;
            auto ibn = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + origThunk->u1.AddressOfData);
            if (strcmp(reinterpret_cast<const char*>(ibn->Name), funcName) != 0)
                continue;

            DWORD old;
            if (!VirtualProtect(iatThunk, sizeof(void*), PAGE_READWRITE, &old))
                return false;
            if (origOut != nullptr)
                *origOut = *iatThunk;
            InterlockedExchangePointer(iatThunk, hook);
            VirtualProtect(iatThunk, sizeof(void*), old, &old);
            return true;
        }
    }

    return false;
}

int SettingInt(const char* name, int fallback)
{
    const char* cmd = GetCommandLineA();
    const size_t len = strlen(name);
    for (const char* p = cmd; *p; ++p)
        if (_strnicmp(p, name, len) == 0 && p[len] == '=' && (p == cmd || p[-1] == ' ' || p[-1] == '-' || p[-1] == '"'))
            return atoi(p + len + 1);
    char v[16] = {};
    const DWORD n = GetEnvironmentVariableA(name, v, sizeof(v));
    return (n > 0 && n < sizeof(v)) ? atoi(v) : fallback;
}

namespace
{
// ---- RT device gate ----
// Vulkan HW RT compatible-device check. Its 4th argument (r_AllowNonRTXHWRT) is spilled to [rsp+30h]; when set,
// the "RTX"/"QUADRO" device name checks and the NVIDIA driver version check are skipped. The required Vulkan
// extensions are still checked. Patch: movzx esi, byte ptr [rsp+30h] -> mov esi, 1
constexpr uint8_t kGatePattern[] = { 0x8B, 0x7C, 0x24, 0x34, 0x0F, 0xB6, 0x74,
                                     0x24, 0x30, 0x40, 0x84, 0xF6, 0x0F, 0x85 };
constexpr size_t kGateOffset = 4;
constexpr uint8_t kGatePatch[] = { 0xBE, 0x01, 0x00, 0x00, 0x00 };

bool Readable(const MEMORY_BASIC_INFORMATION& mbi)
{
    constexpr DWORD kRead = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
                            PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    return mbi.State == MEM_COMMIT && (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0 &&
           (mbi.Protect & kRead) != 0;
}

// Searches the exe's executable sections. The code is decrypted at runtime, so pages can be unreadable for a
// while: scan each contiguous run of readable pages.
uint8_t* FindGate(HMODULE exe)
{
    auto base = reinterpret_cast<uint8_t*>(exe);
    auto nt = reinterpret_cast<IMAGE_NT_HEADERS*>(base + reinterpret_cast<IMAGE_DOS_HEADER*>(base)->e_lfanew);
    auto section = IMAGE_FIRST_SECTION(nt);

    for (WORD s = 0; s < nt->FileHeader.NumberOfSections; s++, section++)
    {
        if ((section->Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0)
            continue;

        uint8_t* p = base + section->VirtualAddress;
        uint8_t* end = p + section->Misc.VirtualSize;

        while (p < end)
        {
            MEMORY_BASIC_INFORMATION mbi;

            if (VirtualQuery(p, &mbi, sizeof(mbi)) == 0)
                break;

            uint8_t* runEnd = static_cast<uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;

            if (!Readable(mbi))
            {
                p = runEnd;
                continue;
            }

            // extend over following readable regions so matches across region boundaries are found
            while (runEnd < end && VirtualQuery(runEnd, &mbi, sizeof(mbi)) != 0 && Readable(mbi))
                runEnd = static_cast<uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;

            runEnd = runEnd < end ? runEnd : end;

            for (uint8_t* q = p; q + sizeof(kGatePattern) <= runEnd; q++)
            {
                if (memcmp(q, kGatePattern, sizeof(kGatePattern)) == 0)
                    return q + kGateOffset;
            }

            p = runEnd;
        }
    }

    return nullptr;
}

// The exe's code is encrypted on disk and decrypted shortly after start, but before the renderer initializes.
DWORD WINAPI GatePatchThread(LPVOID)
{
    HMODULE exe = GetModuleHandleW(nullptr);

    for (int i = 0; i < 6000; i++) // ~30 s
    {
        if (uint8_t* address = FindGate(exe))
        {
            DWORD old;
            bool ok = VirtualProtect(address, sizeof(kGatePatch), PAGE_EXECUTE_READWRITE, &old) != 0;

            if (ok)
            {
                memcpy(address, kGatePatch, sizeof(kGatePatch));
                VirtualProtect(address, sizeof(kGatePatch), old, &old);
                FlushInstructionCache(GetCurrentProcess(), address, sizeof(kGatePatch));
            }

            Log("RT device gate %s at %p (after ~%d ms)", ok ? "patched" : "patch FAILED", address, i * 5);
            return 0;
        }

        Sleep(5);
    }

    Log("RT device gate not found; non-NVIDIA GPUs need r_AllowNonRTXHWRT=1 in Engine\\Config\\pc.cfg");
    return 0;
}
} // namespace

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID)
{
    if (reason != DLL_PROCESS_ATTACH)
        return TRUE;

    DisableThreadLibraryCalls(module);

    // Only act inside the game; anywhere else this is just a forwarding version.dll.
    constexpr wchar_t kLogName[] = L"ArcRT.log";
    wchar_t path[MAX_PATH];
    DWORD len = GetModuleFileNameW(nullptr, path, MAX_PATH);
    wchar_t* slash = len > 0 && len < MAX_PATH ? wcsrchr(path, L'\\') : nullptr;

    if (slash == nullptr || _wcsicmp(slash + 1, L"CrysisRemastered.exe") != 0 ||
        static_cast<size_t>((slash - path) + 1) + std::size(kLogName) > MAX_PATH)
        return TRUE;

    wcscpy(slash + 1, kLogName);
    logFile = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS,
                          FILE_ATTRIBUTE_NORMAL, nullptr);

    Log("loaded");
    crysis_rq::Install(GetModuleHandleW(nullptr));

    if (HANDLE thread = CreateThread(nullptr, 0, GatePatchThread, nullptr, 0, nullptr))
        CloseHandle(thread);

    return TRUE;
}
