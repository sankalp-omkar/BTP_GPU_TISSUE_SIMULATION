/******************************************************************************
 * TearingProfile.h — GENERIC PROFILING REGISTRY (our code, no behavior change).
 *
 * The on-the-fly mechanism the STAGE-AUDIT debug mode prints: add a timing
 * section anywhere (CPU or the host side of GPU launchers) and the audit
 * summary + the teardown print list it automatically.
 *
 * Usage (anywhere in our code, host side):
 *   #include <Tearing/../../TearingProfile.h>   (or the include path already set)
 *
 *   TEARING_PROFILE_SCOPE("gpu.myKernel");            // RAII: times to the scope end
 *   // or manually:
 *   tearing_profile::add("cpu.myLoop", measuredMs);   // add an already-measured value
 *
 * Naming convention: prefix "gpu." / "cpu." for the comparison tables; the
 * audit summary prints every registered section (avg ms + count). Sections
 * self-register on first use (up to MAX_SECTIONS), so no central list needs
 * editing. Single-threaded per animation step — no synchronization inside.
 ******************************************************************************/
#pragma once

#include <cstdio>
#include <cstring>
#include <chrono>

namespace tearing_profile
{

constexpr int MAX_SECTIONS = 96;
constexpr int NAME_LEN     = 56;

struct Section
{
    char   name[NAME_LEN] = { 0 };
    double totalMs = 0.0;
    double maxMs   = 0.0;   // worst single invocation seen (per-call cost ceiling)
    double firstMs = -1.0;  // the FIRST invocation after reset - the one-time
                            // cost (cold caches, first-commit full re-derivation,
                            // lazy allocs); -1 = never called
    long   count   = 0;
};

inline Section* sections() { static Section s[MAX_SECTIONS]; return s; }
inline int&     sectionCount() { static int c = 0; return c; }

inline int findOrRegister(const char* name)
{
    Section* s = sections();
    const int n = sectionCount();
    for (int i = 0; i < n; ++i)
        if (strncmp(s[i].name, name, NAME_LEN) == 0) return i;
    if (n < MAX_SECTIONS)
    {
        strncpy(s[n].name, name, NAME_LEN - 1);
        s[n].name[NAME_LEN - 1] = '\0';
        sectionCount() = n + 1;
        return n;
    }
    return -1;   // registry full — silently drop (bump MAX_SECTIONS if needed)
}

inline void add(const char* name, double ms)
{
    const int i = findOrRegister(name);
    if (i >= 0)
    {
        Section& s = sections()[i];
        if (s.count == 0) s.firstMs = ms;   // the one-time (first-invocation) cost
        s.totalMs += ms;
        if (ms > s.maxMs) s.maxMs = ms;
        ++s.count;
    }
}

inline void reset()
{
    Section* s = sections();
    for (int i = 0; i < sectionCount(); ++i) { s[i].totalMs = 0.0; s[i].maxMs = 0.0; s[i].firstMs = -1.0; s[i].count = 0; }
}

inline void printAll(long frames)
{
    const int n = sectionCount();
    if (n == 0) return;
    printf("\n[TEARING-PROFILE] %d registered sections (first | avg | WORST | calls | total ms) -\n", n);
    printf("[TEARING-PROFILE]   first = ONE-TIME cost (the first invocation after scene load: cold\n");
    printf("[TEARING-PROFILE]   caches, lazy allocs, first-commit re-derivation); avg/worst = steady state.\n");
    printf("[TEARING-PROFILE]   these are OUR ENGINE's pipeline costs (cpu.* = our host glue,\n");
    printf("[TEARING-PROFILE]   gpu.* = our device stages); the official plugin's stages are in the table above\n");
    for (int i = 0; i < n; ++i)
    {
        const Section& s = sections()[i];
        printf("[TEARING-PROFILE]   %-44s first %9.4f | avg %9.4f | worst %9.4f ms | calls %7ld | total %10.3f ms\n",
               s.name, s.firstMs, s.count > 0 ? s.totalMs / (double)s.count : 0.0, s.maxMs, s.count, s.totalMs);
    }
    (void)frames;
    fflush(stdout);
}

// RAII scope: times from construction to the end of the enclosing scope.
struct Scope
{
    const char* _name;
    std::chrono::steady_clock::time_point _t0;
    explicit Scope(const char* name)
        : _name(name), _t0(std::chrono::steady_clock::now()) {}
    ~Scope()
    {
        add(_name, std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - _t0).count());
    }
};

} // namespace tearing_profile

#define TEARING_PROFILE_CONCAT_INNER(a, b) a##b
#define TEARING_PROFILE_CONCAT(a, b)       TEARING_PROFILE_CONCAT_INNER(a, b)
#define TEARING_PROFILE_SCOPE(name) \
    ::tearing_profile::Scope TEARING_PROFILE_CONCAT(_tearingProfileScope_, __LINE__)(name)
