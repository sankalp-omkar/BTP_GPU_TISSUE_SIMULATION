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
#include <cstdlib>   // [PER-TEAR DUMP] getenv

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

inline bool& tearWindowOpen();   // defined below (tear-frame ledger section)
inline void  addStaged(const char* name, double ms);   // defined below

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
    // TEAR-FRAME LEDGER: while a tear-frame staging window is open, every
    // pipeline row is also captured into the window's shadow (merged into the
    // tear ledger iff the frame's tear commits a split - endTearFrame)
    if (tearWindowOpen()) addStaged(name, ms);
}

inline void resetTearLedger();   // defined below (tear-frame ledger section)

inline void reset()
{
    Section* s = sections();
    for (int i = 0; i < sectionCount(); ++i) { s[i].totalMs = 0.0; s[i].maxMs = 0.0; s[i].firstMs = -1.0; s[i].count = 0; }
    resetTearLedger();
}

// ============================================================================
// TEAR-FRAME LEDGER - the same sections, accumulated ONLY while a tear-frame
// staging window is open. A window opens when a frame's detection produced a
// candidate (the pick is about to run) and is closed at the end of that
// frame's AnimateEnd: COMMITTED (merged into this ledger + one tearFrame
// counter) iff the frame actually moved the split total (a committed split -
// the definition of a tear frame), otherwise DISCARDED (gate refusals,
// stage-11 refusals and other non-committing candidate frames leave no
// trace). Detection rows (stress/threshold/vertexScores) run BEFORE the pick,
// so at window open the engine SEEDS them from the buffers' retained values
// via addTearSeed() (main-ledger adds for them already happened in the
// detection launcher).
// ============================================================================

constexpr int TEAR_MAX_SECTIONS = 96;

inline Section* tearSections() { static Section s[TEAR_MAX_SECTIONS]; return s; }
inline int&     tearSectionCount() { static int c = 0; return c; }
inline bool&    tearWindowOpen() { static bool o = false; return o; }
inline long&    tearFrames() { static long n = 0; return n; }   // committed tear frames

inline int tearFindOrRegister(const char* name)
{
    Section* s = tearSections();
    const int n = tearSectionCount();
    for (int i = 0; i < n; ++i)
        if (strncmp(s[i].name, name, NAME_LEN) == 0) return i;
    if (n < TEAR_MAX_SECTIONS)
    {
        strncpy(s[n].name, name, NAME_LEN - 1);
        s[n].name[NAME_LEN - 1] = '\0';
        tearSectionCount() = n + 1;
        return n;
    }
    return -1;
}

inline Section* tearShadow() { static Section s[TEAR_MAX_SECTIONS]; return s; }
inline int&     tearShadowCount() { static int c = 0; return c; }

inline void beginTearFrame()
{
    if (!tearWindowOpen())
    {
        tearWindowOpen() = true;
        // a fresh window starts with an EMPTY staging area: zero the SHADOW
        // (NOT the tear ledger - the ledger keeps previously committed tear
        // frames' data until resetTearLedger). Zeroing every slot (not just
        // the first tearShadowCount) also clears stale totals of rows that a
        // prior window staged at indexes this window may not revisit.
        Section* s = tearShadow();
        for (int i = 0; i < TEAR_MAX_SECTIONS; ++i)
            { s[i].totalMs = 0.0; s[i].maxMs = 0.0; s[i].firstMs = -1.0; s[i].count = 0; }
        tearShadowCount() = 0;
    }
}

// Close the window. The window's rows accumulate into the SHADOW ledger
// (addStaged); commit merges the shadow into the real tear ledger and counts
// the frame, abort drops the shadow (gate refusals and other non-committing
// candidate frames leave no trace).

inline void endTearFrame(bool committed)
{
    if (!tearWindowOpen()) return;
    tearWindowOpen() = false;
    if (!committed) { tearShadowCount() = 0; return; }   // discard the shadow
    // [PER-TEAR DUMP] env SOFA_TEARING_TEARFRAME_DUMP=1: one block per
    // committed tear frame, the frame's OWN per-section times (the staging
    // shadow, exactly what is about to merge into the ledger) - so the WARM
    // tear frames (2nd+ tear onward) can be separated from the cold first
    // one stage by stage. Pure host printf - no behavior change.
    {
        static int dumpEnv = -1;
        if (dumpEnv < 0)
        {
            const char* e = getenv("SOFA_TEARING_TEARFRAME_DUMP");
            dumpEnv = (e && e[0] == '1') ? 1 : 0;
        }
        if (dumpEnv)
        {
            const long f = tearFrames() + 1;   // this tear's 1-based ordinal
            for (int i = 0; i < tearShadowCount(); ++i)
            {
                const Section& sh = tearShadow()[i];
                printf("[TEAR-FRAME-DUMP] tear %ld %-44s %9.4f %7ld\n",
                       f, sh.name, sh.totalMs, sh.count);
            }
            printf("[TEAR-FRAME-DUMP] tear %ld END\n", f);
            fflush(stdout);
        }
    }
    // merge the shadow into the tear ledger
    for (int i = 0; i < tearShadowCount(); ++i)
    {
        const Section& sh = tearShadow()[i];
        Section& dst = tearSections()[tearFindOrRegister(sh.name)];
        if (dst.count == 0) dst.firstMs = sh.firstMs;
        dst.totalMs += sh.totalMs;
        if (sh.maxMs > dst.maxMs) dst.maxMs = sh.maxMs;
        dst.count += sh.count;
    }
    tearShadowCount() = 0;
    ++tearFrames();
}

// staging add: while the window is open, add() lands here (shadow only)
inline void addStaged(const char* name, double ms)
{
    if (tearShadowCount() >= TEAR_MAX_SECTIONS) return;
    Section* s = tearShadow();
    int i = -1;
    for (int k = 0; k < tearShadowCount(); ++k)
        if (strncmp(s[k].name, name, NAME_LEN) == 0) { i = k; break; }
    if (i < 0)
    {
        i = tearShadowCount();
        strncpy(s[i].name, name, NAME_LEN - 1);
        s[i].name[NAME_LEN - 1] = '\0';
        tearShadowCount() = i + 1;
    }
    if (s[i].count == 0) s[i].firstMs = ms;
    s[i].totalMs += ms;
    if (ms > s[i].maxMs) s[i].maxMs = ms;
    ++s[i].count;
}

// seed: a staging-only add for stages measured BEFORE the window opened
// (their main-ledger add already happened in the detection launcher)
inline void addTearSeed(const char* name, double ms)
{
    if (tearWindowOpen()) addStaged(name, ms);
}

// staging-exempt add: a frame-level row that must never appear in the
// tear-frame ledger even while the window is open
inline void addNoStaging(const char* name, double ms)
{
    const int i = findOrRegister(name);
    if (i >= 0)
    {
        Section& s = sections()[i];
        if (s.count == 0) s.firstMs = ms;
        s.totalMs += ms;
        if (ms > s.maxMs) s.maxMs = ms;
        ++s.count;
    }
}

inline void resetTearLedger()
{
    tearSectionCount() = 0;
    tearShadowCount() = 0;
    tearWindowOpen() = false;
    tearFrames() = 0;
}

inline void printTearAll()
{
    const int n = tearSectionCount();
    printf("\n[TEAR-FRAME-PROFILE] %d sections measured ONLY on tear frames (frames whose tear committed a split) -\n",
           n);
    printf("[TEAR-FRAME-PROFILE]   committed tear frames: %ld | avg = per-invocation mean on those frames,\n", tearFrames());
    printf("[TEAR-FRAME-PROFILE]   worst = worst single invocation on those frames; stress/threshold/scores are\n");
    printf("[TEAR-FRAME-PROFILE]   seeded from the detection buffers of the tear frames themselves.\n");
    if (n == 0) { fflush(stdout); return; }
    for (int i = 0; i < n; ++i)
    {
        const Section& s = tearSections()[i];
        printf("[TEAR-FRAME-PROFILE]   %-44s avg %9.4f | worst %9.4f ms | calls %7ld | total %10.3f ms\n",
               s.name, s.count > 0 ? s.totalMs / (double)s.count : 0.0, s.maxMs, s.count, s.totalMs);
    }
    fflush(stdout);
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
