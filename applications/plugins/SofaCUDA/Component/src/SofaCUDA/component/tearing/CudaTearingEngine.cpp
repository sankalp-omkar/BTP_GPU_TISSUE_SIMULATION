/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it     *
* under the terms of the GNU Lesser General Public License as published by    *
* the Free Software Foundation; either version 2.1 of the License, or (at     *
* your option) any later version.                                             *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT *
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License *
* for more details.                                                           *
*                                                                             *
* You should have received a copy of the GNU Lesser General Public License    *
* along with this program. If not, see <http://www.gnu.org/licenses/>.        *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/

#include "CudaTearingEngine.h"
#include "TearingProfile.h"
// tearing_cpu::buildTriangleAdjacency + computeSegmentMeshIntersection (the host
// line-march used by the GPU inciseOnly path) live in this header.
#include "CpuTearingReference.h"
#include "TearingBenchSummary.h"
#include <Tearing/StageProfiler.h>   // resetTotals() at construction (fresh-run registries)
#include <Tearing/TearingAlgorithms.h>   // [STAGE-11 TEST] the REAL official pathAdaptationObject (stage11SelfTest)
#include <Tearing/TearingAlgorithms.inl> // [STAGE-11 TEST] template definitions (instantiated here)
#include <sofa/core/ObjectFactory.h>
#include <sofa/core/objectmodel/BaseContext.h>
#include <sofa/simulation/AnimateBeginEvent.h>
#include <sofa/simulation/AnimateEndEvent.h>
#include <SofaCUDA/component/visual/CudaVisualModel.h>
#include <sofa/gpu/cuda/mycuda.h>
#include <cuda_runtime.h>

#include <vector>
#include <cstring>   // OPT-17b: memcmp in the edge-splice verify
#include <cstdio>
#include <cstdlib>
// [Linux port] _dup/_dup2/_close are CRT (Windows) names; POSIX equivalents via
// unistd.h. Same semantics (fd-level stream redirect for the OutputSuppressor).
#ifdef _WIN32
#include <io.h>      // _dup/_dup2/_close: the OutputSuppressor stream redirect
#else
#include <unistd.h>
#define _dup dup
#define _dup2 dup2
#define _close close
#define _fileno fileno   // [Linux port] same CRT->POSIX rename as above
#endif
#include <fcntl.h>
#include <array>
#include <chrono>
#include <type_traits>
#include <cstdarg>
#include <map>
#include <set>
#include <cmath>
#include <iostream>

// TEAR-DECISION MARGIN: the tear fires only when a triangle's stress exceeds
// ruptureStress by this relative margin. WHY: the FEM's CUDA force assembly
// accumulates per-vertex forces with float atomicAdd and the CG solve stops on
// a tolerance, so the stress field differs in the last ~1e-6..1e-5 relative
// bits BETWEEN RUNS even for identical inputs. A triangle sitting within that
// noise of the bare threshold flips its tear decision run-to-run and the crack
// cascade diverges. 0.01% (1e-4) is 10-100x the accumulated noise, so tear
// decisions are stable while not suppressing the marginal tears (a 1% margin
// was tested and collapsed the tear counts: the relief tears fire just above
// the threshold as the stress rebuilds gradually).
#define TEAR_STRESS_MARGIN 1e-4f
#include <iomanip>
#include <algorithm>
#include <functional>

// ========================================================================
// OutputSuppressor — temporarily redirects stdout+stderr to NUL.
// Placed around the tear processing to suppress ALL output (ours and
// SOFA's internal msg_error from InciseAlongEdgeList prefix-retry).
// The STAGE-AUDIT summary prints OUTSIDE this scope and is unaffected.
// ========================================================================
struct OutputSuppressor {
    int _savedOut, _savedErr;
    bool _active;
    OutputSuppressor() : _active(false) {
        // DEEP-DEBUG ESCAPE HATCH: with SOFA_TEARING_VERBOSE=1 nothing is
        // suppressed - the user debugging the tear wants to see SOFA's
        // internal errors too. Default (silent) mode suppresses everything.
        static const char* vEnv = getenv("SOFA_TEARING_VERBOSE");
        if (vEnv && vEnv[0]) return;
        _savedOut = _dup(_fileno(stdout));
        _savedErr = _dup(_fileno(stderr));
        if (_savedOut >= 0 && _savedErr >= 0) {
            fflush(stdout); fflush(stderr);
            freopen("NUL", "w", stdout);
            freopen("NUL", "w", stderr);
            _active = true;
        }
    }
    ~OutputSuppressor() {
        if (_active) {
            fflush(stdout); fflush(stderr);
            _dup2(_savedOut, _fileno(stdout));
            _dup2(_savedErr, _fileno(stderr));
            _close(_savedOut); _close(_savedErr);
        }
    }
};
namespace sofa::component::solidmechanics::fem::elastic
{

int CudaTearingEngineClass = core::RegisterObject("GPU Tearing Engine for triangular FEM (Phase 1: K1-K5)")
    .add< CudaTearingEngine<sofa::gpu::cuda::CudaVec3fTypes> >();

#ifdef SOFA_GPU_CUDA_DOUBLE
    int CudaTearingEngineClassD = core::RegisterObject("GPU Tearing Engine for triangular FEM (Phase 1: K1-K5)")
        .add< CudaTearingEngine<sofa::gpu::cuda::CudaVec3dTypes> >();
#endif

    // PRODUCTION WALL (always-on, audit-independent): the per-frame host wall
    // OUR engine adds to the simulation - the phase-1 [detect] wall (async
    // launches + the pinned seed readback + the host pick code) and the
    // deferred-split wall of the tear frames. The audit's FRAME BUDGET that
    // used to be the only source of these numbers is gated behind
    // SOFA_TEARING_STAGE_AUDIT (default on, ~21 ms/frame of twin overhead at
    // 80K inside addForce), so a clean production run had NO wall measurement
    // at all. One steady_clock pair per frame + one printf at teardown - the
    // "under 1 ms per frame" target's verifiable numbers, measured with the
    // audit OFF.
    static double g_prodDetectTotalMs = 0.0;
    static double g_prodDetectWorstMs = 0.0;
    static long   g_prodDetectFrames  = 0;
    // [WALL-METER] worst-case accounting (the "under 1 ms WORST-case frame"
    // target): (a) the frame number of the worst detect wall; (b) the split
    // WALL (tCut0 -> end of splitAlongPathOnGPU: kernels + glue + commit +
    // visuals) tracked per committed split as total/avg/worst - the previous
    // m_totalSplitMs sums the KERNEL-only msTotal and misses both the glue
    // and the post-incise adjacency rebuild (msAdj13); (c) the tear frame's
    // TOTAL wall = that frame's detect wall + the split wall (the split
    // executes inside the SAME handleEvent, so both land in one frame).
    static double g_prodLastDetectMs      = 0.0;
    static long   g_prodDetectWorstFrame  = -1;
    static double g_prodSplitWallTotalMs  = 0.0;
    static double g_prodSplitWallWorstMs  = 0.0;
    static long   g_prodSplitWallCount    = 0;
    static double g_prodTearFrameWorstMs  = 0.0;
    static long   g_prodTearFrameWorstNo  = -1;
    // [WALL-METER] FULL-FRAME wall: a simulated frame = the solver step (our
    // addForce runs inside it: phase-1 detect + realloc + pick) + our
    // AnimateEnd handler (chain prep + walk + split + commit + visuals). The
    // meters above each cover a SLICE; this accumulator joins them per frame:
    // addForce adds its wall, the AnimateEnd exit closes the frame (adds its
    // wall, updates the worst, resets). This is the honest worst-case
    // per-frame wall OUR plugin adds - nothing amortized, nothing sliced out.
    static double g_prodFrameAccumMs   = 0.0;
    static double g_prodFrameTotalMs   = 0.0;   // Σ of all closed frames' walls
    static double g_prodFrameWorstMs   = 0.0;
    static long   g_prodFrameWorstNo   = -1;
    static long   g_prodFrameCount     = 0;
    static double g_prodAFWorstMs      = 0.0;   // worst single addForce wall
    static long   g_prodAFWorstNo      = -1;
    static double g_prodAEWorstMs      = 0.0;   // worst single AnimateEnd wall
    static long   g_prodAEWorstNo      = -1;
    // [WALL-METER] every closed frame's FULL-FRAME wall, in arrival order -
    // the raw material for the worst-30 average (the tail metric: the mean
    // over the N=30 heaviest frames, insensitive to the single-frame spikes
    // the WORST print reports and to the steady-frame average that hides the
    // tail). One double per frame; ~1 KB per 120 frames.
    static std::vector<double> g_prodFrameWalls;

// [Linux port] These are used (inside member function templates) BEFORE their
// later definitions in this file's anonymous namespaces. gcc resolves
// non-dependent names at the template definition point, so a declaration must
// be visible here (MSVC resolved them at instantiation). Unnamed namespaces
// nested directly in this namespace all refer to the same one, so these
// declare the very entities defined later.
namespace
{
void printStageVerifyReport();
} // anonymous namespace

template <class DataTypes>
CudaTearingEngine<DataTypes>::CudaTearingEngine()
    : ruptureStress(initData(&ruptureStress, (Real)1e6f, "ruptureStress", "Stress threshold for fracture (Pa)"))
    , vertexSelectionMethod(initData(&vertexSelectionMethod, 0, "vertexSelectionMethod", "Seed-vertex pick (the official BaseTearingEngine dispatch): 0=inverse-distance weighted, 1=unweighted average, 2=area weighted"))
    , enableTearing(initData(&enableTearing, true, "enableTearing", "Enable tearing simulation"))
    , enableProfiling(initData(&enableProfiling, true, "enableProfiling", "Enable performance profiling"))
     , useGPUTopology(initData(&useGPUTopology, true, "useGPUTopology", "true (default): the topology change (their SplitAlongPath + InciseAlongEdgeList, both ported to device kernels - crackSplitKernel + crackInciseKernel) executes on GPU, then the CPU-side state is synced so every consumer (FEM, springs, constraint, solver, visual) uses it. false: the CPU does it (SOFA's modifier/InciseAlongEdgeList - the legacy route, kept as a reference)."))
    , officialDirection(initData(&officialDirection, false, "officialDirection", "comparison mode: recompute the fracture direction at every tear with a double-precision replica of the official InfinyTech3D CPU FEM's per-triangle stress (their TriangularFEMForceField 'large' formula), instead of our optim FEM's K4 stress direction. The two FEMs store structurally different stress measures whose principal directions deviate (~17 deg measured), which sends the crack march down a different triangle chain than the official engine even with the same seed. With this ON the GPU crack path replicates the official CPU tear (used by tearing_one_tear_each.scn)."))
    , fractureMaxLength(initData(&fractureMaxLength, (float)0.0f, "fractureMaxLength", ">0 (with officialDirection): bound the crack line-march to this length on both sides of the max-stress vertex - the official BaseTearingEngine::computeEndPoints semantics ([Pa - L*dir, Pa + L*dir]); 0 = march to the mesh boundary (our previous behaviour; the official default 0 means the same there)."))
    , showFracturePath(initData(&showFracturePath, false, "showFracturePath", "draw the LAST tear in the 3D view - the official BaseTearingEngine::draw d_showFracturePath semantics, same colors: green X = the bounded crack [Pa - L*dir, Pa + L*dir], long green line = the fracture direction used, red spheres = the incise's inserted points. Makes the crack visible in the GUI regardless of its sub-pixel elastic opening; with officialDirection the drawn X is identical to the official side's."))
    , scoreSingleThread(initData(&scoreSingleThread, false, "scoreSingleThread", "VERIFICATION: run K3 (vertex scores) as a SINGLE GPU thread in sequential triangle-index order with plain non-atomic adds into a separate scratch buffer, then compare it bit-for-bit against the standard parallel atomicAdd kernel (identical math, only the add order differs - integer adds are exact, so any bit difference would be an ordering dependence) and against a host sequential reference recomputed in double (documented float-vs-double tolerance). Logs one [K3verify] line per tear-eligible frame; the tallies (k3verifyBitDiffs/k3verifyRefDiffs) must stay 0. Default off - the certified parallel path is untouched."))
    , maxTearFrames(initData(&maxTearFrames, 0, "maxTearFrames", ">0: stop tearing after this many tear events (bounds the cut); 0 = unlimited"))
    , tearStepModulo(initData(&tearStepModulo, 1, "tearStepModulo", "split-mode pacing, the official InfinyTech3D d_stepModulo: at most one split event every N frames. 1 = every frame (default; the crack-tip propagation regime). Larger values space the events out (the official default is 20)."))
    , tearFreezeTime(initData(&tearFreezeTime, (float)0.0f, "tearFreezeTime", "GENERIC TEAR-FREEZE (tool-agnostic): stop tearing once the simulation time passes this many seconds - the point at which the scene's tool interaction is over (e.g. the blade finished its descent+hold; tool driving itself lives in the separate BladeDriver component). 0 (default) = never freeze. Replaces the engine's old knife-phase guard (the measured post-cut stress cascade: re-seeding a tear every frame at the oscillating crack front)."))
, literalOfficialSemantics(initData(&literalOfficialSemantics, false, "literalOfficialSemantics", "execute the VERBATIM port of the official InfinyTech3D TearingAlgorithms stages 4-9 (TearingAlgorithms.inl::algoFracturePath + pathAdaptationObject + splitting + computeSegmentMeshIntersection) on our GPU topology instead of this engine's repaired chain construction - INCLUDING their quirks: the standard flow passes UNINITIALIZED Pb/Pc = (0,0,0) (TearingEngine.inl L89-93) so both march legs run toward the world origin and the assembled path carries the same edges twice; the fracture counter increments on SUCCESS only, so a failed incise re-tears the same spot every frame. Detection stays K1-K5 (the max-stress vertex + the instantaneous principal direction - the same inputs their engine consumes from the OPTIM detector FEM per their updateTriangleInformation). Mutually exclusive with officialDirection (the literal mode does not read their capture)."))
, literalNbFractureMax(initData(&literalNbFractureMax, 15, "literalNbFractureMax", "their d_nbFractureMax (their default 15): the literal loop stops after this many SUCCESSFUL fractures - a failed incise does not increment their counter (their BaseTearingEngine.inl L653 + TearingAlgorithms.inl L305), which is why their engine can re-tear a welded spot indefinitely."))
    // ---- OFFICIAL v25.12 SURFACE: same names and defaults as their
    // BaseTearingEngine.inl L44-55. Each overrides its legacy counterpart ONLY
    // when present in the scene (see resolveOfficialParams). ----
    , stressThreshold(initData(&stressThreshold, (Real)55.0, "stressThreshold", "OFFICIAL alias: threshold value for principal stress (their d_stressThreshold, their default 55.0). Consumed on OUR optim-FEM detector's stress scale (see the header note); overrides ruptureStress when present in the scene."))
    , step(initData(&step, 20, "step", "OFFICIAL alias: their d_stepModulo (XML name 'step', their default 20) - at most one fracture every N frames; overrides tearStepModulo when present."))
    , nbFractureMax(initData(&nbFractureMax, 15, "nbFractureMax", "OFFICIAL alias: their d_nbFractureMax (their default 15) - stop after N SUCCESSFUL fractures (a failed incise does not count, their semantics); overrides maxTearFrames when present."))
    , ignoreTriangles(initData(&ignoreTriangles, true, "ignoreTriangles", "OFFICIAL alias: their d_ignoreTriangles (default true) - when false, NEITHER the fixed-vertex triangles NOR the T-junction admissions enter the skip set (their doUpdate L168-182 gates both on this flag)."))
    , trianglesToIgnore(initData(&trianglesToIgnore, "trianglesToIgnore", "OFFICIAL alias: their d_trianglesToIgnore - triangles that can never be chosen as the starting fracture point. Note their doUpdate CLEARS and rebuilds the set each frame when ignoreTriangles=true, so user entries only persist there until the first update; we keep them throughout (the conservative superset)."))
    , computeVertexStressMethod(initData(&computeVertexStressMethod, std::string(), "computeVertexStressMethod", "OFFICIAL alias: their OptionsGroup - 'WeightedAverageInverseDistance'(=0) / 'UnweightedAverage'(=1) / 'WeightedAverageArea'(=2); overrides vertexSelectionMethod when present and non-empty."))
    , showTearableCandidates(initData(&showTearableCandidates, false, "showTearableCandidates", "OFFICIAL alias: their d_showTearableCandidates (default false) - enables the candidate-list readback, fills the triangleIdsOverThreshold/maxStress outputs and draws the candidate triangles. Off keeps the certified default path free of extra device traffic."))
    , triangleIdsOverThreshold(initData(&triangleIdsOverThreshold, "triangleIdsOverThreshold", "OFFICIAL output alias: their d_triangleIdsOverThreshold - triangles over stressThreshold from the last candidate frame (refreshed when showTearableCandidates is enabled)."))
    , maxStress(initData(&maxStress, (Real)0.0, "maxStress", "OFFICIAL output alias: their d_maxStress - the maximum stress found at the last candidate frame's picked triangle (refreshed when showTearableCandidates is enabled)."))
    , input_position(initData(&input_position, "input_position", "OFFICIAL input alias: their d_input_positions - accepted and VALIDATED (size vs this node's mechanical state at bwdInit); the engine reads the node's CUDA state directly."))
    , l_topology(initLink("topology", "link to the topology container (official BaseTearingEngine l_topology; validated at init, the engine reads this node's CUDA container directly)"))
{
    this->f_listening.setValue(true);

    // [MULTI-INSTANCE FIX] the A/B host-fallback latches are per-instance
    // members now (were process-wide statics). The env gates keep their
    // one-time read - the same value the static initializer produced.
    m_pickHostLatch      = getenv("SOFA_CUDA_PICK_HOST") != nullptr;
    m_endpointsHostLatch = getenv("SOFA_CUDA_ENDPOINTS_HOST") != nullptr;
    m_stage11HostLatch   = getenv("SOFA_CUDA_STAGE11_HOST") != nullptr;

    // FRESH-RUN REGISTRY RESET (scene load / GUI reload): zero every
    // process-lifetime profiling registry so the new run's tables are
    // self-consistent. Without this a reload mixed the previous run's totals
    // into the new run's headers (measured: "frame 0" next to "CPU plugin:
    // 631 frames"). Both engines of a comparison scene construct during the
    // same load, before any frame runs, so the double reset is harmless.
    // tearing_profile::reset() keeps the section NAMES registered (the same
    // code paths re-register them anyway) and zeroes the accumulators.
    sofa::component::tearing::resetTearingBenchTotalsForNewRun();
    tearing_cpu_stageprofiler::resetTotals();
    tearing_profile::reset();
}

template <class DataTypes>
CudaTearingEngine<DataTypes>::~CudaTearingEngine()
{
    // STAGE-AUDIT final print (forced) - BEFORE the bench table: scenes whose
    // detection stops early (maxTearFrames, tearFreezeTime) never reach the
    // summary interval, and printTearingBenchTable RESETS the shared counters
    // after printing (fresh-run hygiene) - a summary printed after it would
    // read zeroed officialFrames and drop the CPU plugin column (measured).
    // Mesh counts: the LIVE topology (the m_num* members freeze at the last
    // buffer allocation - after a tear + the detection freeze the buffers are
    // never re-allocated, and the stale 1681/1684 mismatch was measured).
    // auditFrames > 0 is NOT required: with SOFA_TEARING_STAGE_AUDIT_CALL=0 the
    // heavy audit never runs, and WITHOUT this print a fast run (which finishes
    // before the summary's 10s wall-clock tick) shows only its ~2s mid-run
    // snapshot - that phantom "3 tears / stall" cost a full bisection campaign
    // to exonerate (the trajectory was bit-identical the whole time). The
    // summary divides by max(auditFrames,1), so 0 is safe.
    if (m_buffers.auditActive)
        sofa::gpu::cuda::runTearingStageAuditSummary(m_buffers,
            m_buffers.auditFrames,   // the AUDIT frame counter (consistent with the header's frame count)
            m_triangleTopology ? (long)m_triangleTopology->getNbTriangles() : (long)m_numTriangles,
            m_triangleTopology ? (long)m_triangleTopology->getNbPoints() : (long)m_numVertices,
            m_triangleTopology ? (long)m_triangleTopology->getNbEdges() : 0, /*force=*/true);

    // Teardown: the FIRST engine destructor of the process prints the combined
    // CPU-vs-GPU comparison table (one-shot flag in the shared totals; the
    // totals are complete because the simulation has already ended).
    sofa::component::tearing::printTearingBenchTable("CudaTearingEngine destructor");

    // STAGE-VERIFY report (always prints at teardown, before the buffers are
    // freed): every gate that has BOTH a host reference and a device
    // implementation, with its cumulative matched / mismatched counts. A single
    // mismatch latches that stage's permanent host fallback, so a wrong result
    // cannot ship silently.
    printStageVerifyReport();

    // 13-STAGE PROFILE (always prints at teardown, before the buffers are
    // freed): the one-time | avg | worst | calls cost of every profiled
    // pipeline section. This is UNCONDITIONAL (not audit-gated): profiling runs
    // use the production config (SOFA_TEARING_STAGE_AUDIT=0), so the audit
    // summary - which used to be printAll's only caller - never fires there.
    {
        long profFrames = m_buffers.auditFrames;
        if (profFrames <= 0) profFrames = m_framesRun;
        tearing_profile::printAll(profFrames);
    }

    // PRODUCTION WALL (always prints, audit-independent - see the globals'
    // comment): the verifiable per-frame cost of OUR plugin. detect = the
    // phase-1 host wall per frame; split = the deferred-split wall summed over
    // the tear frames (m_totalSplitMs). plugin wall/frame = (detect + split)
    // divided by the detect-wall frames - the number the "under 1 ms per
    // frame" target is judged against, measured with SOFA_TEARING_STAGE_AUDIT=0.
    {
        const double splitTotal = m_totalSplitMs;
        const long frames = g_prodDetectFrames;
        const double perFrame = frames > 0
            ? (g_prodDetectTotalMs + splitTotal) / (double)frames : 0.0;
        printf("\n[PRODUCTION WALL] frames %ld | detect wall: total %.3f ms, avg %.4f ms/frame, WORST %.4f ms (frame %ld)\n"
               "[PRODUCTION WALL] tear events %ld, deferred-split total %.3f ms | PLUGIN WALL/FRAME = %.4f ms\n"
               "[PRODUCTION WALL] split WALL per committed split: n %ld, total %.3f ms, avg %.4f ms, WORST %.4f ms\n"
               "[PRODUCTION WALL] TEAR-FRAME WALL WORST (detect + split of the same frame) = %.4f ms (frame %ld)\n"
               "[PRODUCTION WALL] FULL-FRAME WALL (addForce + AnimateEnd, every phase): frames %ld, avg %.4f ms, WORST %.4f ms (frame %ld)\n"
               "[PRODUCTION WALL]   worst addForce wall %.4f ms (frame %ld) | worst AnimateEnd wall %.4f ms (frame %ld)\n"
               "[PRODUCTION WALL] (measured with SOFA_TEARING_STAGE_AUDIT=%s; the audit's own twin cost is NOT included)\n",
               frames, g_prodDetectTotalMs,
               frames > 0 ? g_prodDetectTotalMs / (double)frames : 0.0,
               g_prodDetectWorstMs, g_prodDetectWorstFrame,
               (long)m_tearCount, splitTotal, perFrame,
               g_prodSplitWallCount, g_prodSplitWallTotalMs,
               g_prodSplitWallCount > 0 ? g_prodSplitWallTotalMs / (double)g_prodSplitWallCount : 0.0,
               g_prodSplitWallWorstMs,
               g_prodTearFrameWorstMs, g_prodTearFrameWorstNo,
               g_prodFrameCount,
               g_prodFrameCount > 0 ? g_prodFrameTotalMs / (double)g_prodFrameCount : 0.0,
               g_prodFrameWorstMs, g_prodFrameWorstNo,
               g_prodAFWorstMs, g_prodAFWorstNo,
               g_prodAEWorstMs, g_prodAEWorstNo,
               m_buffers.auditActive ? "1 (default on)" : "0");
        // [WALL-METER] the tail metric: mean of the 30 heaviest FULL-FRAME
        // walls (all frames when fewer than 30 ran). The average-of-worst-N
        // is the honest "worst-case behaviour" number: a single noisy frame
        // moves WORST, the mean moves with the 90 quiet frames, only the
        // average-of-the-tail tracks what a user experiences in the worst
        // seconds of the run.
        {
            std::vector<double> tail = g_prodFrameWalls;
            std::sort(tail.begin(), tail.end(), std::greater<double>());
            const std::size_t k = std::min<std::size_t>(30, tail.size());
            if (k > 0)
            {
                double sum = 0.0;
                for (std::size_t i = 0; i < k; ++i) sum += tail[i];
                printf("[PRODUCTION WALL] FULL-FRAME WALL avg-of-worst-30 = %.4f ms (of %ld frames)\n",
                       sum / (double)k, (long)g_prodFrameCount);
            }
        }
        fflush(stdout);
    }

    // Detach the blade contact's weight pointer BEFORE freeing the buffers:
    // the pointer would otherwise dangle after this destructor (scene reload)
    // and the contact's next addForce would read freed device memory,
    // poisoning the CUDA context (all visuals disappear for the rest of the
    // process).
    invalidateContactWeight();

    // [MULTI-INSTANCE FIX] free this engine's commit-diff staging (per instance
    // now; the old CommitDiffStatics process-wide block was never freed here).
    if (m_diffDBuf)   { cudaFree(m_diffDBuf);       m_diffDBuf = nullptr; }
    if (m_diffPinned) { cudaFreeHost(m_diffPinned); m_diffPinned = nullptr; }

    // Free the per-frame GPU buffers and invalidate the global stress-pointer
    // registry. Without this, a scene reload leaves a DANGLING device pointer in
    // the registry; the next engine would read freed memory, poisoning the CUDA
    // context (visuals then disappear for the rest of the process).
    if (m_buffersAllocated)
        sofa::gpu::cuda::freeTearingBuffers(m_buffers);
    m_deviceTablesCurrent = false;   // OPT-26: buffers freed - no device tables to grow from
    m_buffersAllocated = false;
    sofa::gpu::cuda::SetFEMTriangleStateDevicePtr(nullptr);
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::init()
{
    this->Inherit1::init();
    m_openPairs.clear();
    m_crackPointChains.clear();
    m_tearDrawValid = false;

    // Just capture component references; do NOT access topology data yet.
    m_femForceField = this->getContext()->template get<TriangularFEMForceFieldOptim<DataTypes>>();
    // The node's OTHER triangular FEMs (comparison scenes run an official
    // TriangularFEMForceField<CudaVec3f> alongside the optim detector FEM).
    // The GPU commit path emits NO topology events, so these need an explicit
    // reinit after every device split (see the m_extraFEMs note in the header).
    {
        m_extraFEMs.clear();
        this->getContext()->getObjects(&m_extraFEMs,
            sofa::core::objectmodel::BaseContext::SearchDown);
    }
    m_triangleTopology = this->getContext()->template get<sofa::component::topology::container::dynamic::CudaTriangleSetTopologyContainer>();
    m_triangleModifier = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyModifier>();
    m_triangleGeo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>>();
    // The blade's penalty contact (same node) - optional: the contact-weakness
    // weight is only applied when a CudaSphereContactForceField shares this node.
    // Optional same-node consumers the GPU-topology path keeps consistent explicitly
    // (the CPU path relies on topology events instead).
    m_bendSprings = this->getContext()->template get<sofa::component::solidmechanics::spring::TriangularBendingSprings<DataTypes>>();
    m_fixedConstraint = this->getContext()->template get<sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>>();

    resolveOfficialParams();
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::resolveOfficialParams()
{
    // OFFICIAL v25.12 SURFACE: an alias applies ONLY when the attribute is
    // present in the scene (Data::isSet() - untouched initData defaults keep
    // isSet() false); the legacy parameter and the certified default behaviour
    // are then used unchanged. Also called from reinit().
    m_effRupture = ruptureStress.getValue();
    if (stressThreshold.isSet())
        m_effRupture = (Real)stressThreshold.getValue();
    m_effStepModulo = tearStepModulo.getValue();
    if (step.isSet())
        m_effStepModulo = step.getValue();
    m_effVertexMethod = vertexSelectionMethod.getValue();
    if (computeVertexStressMethod.isSet() && !computeVertexStressMethod.getValue().empty())
    {
        const std::string& m = computeVertexStressMethod.getValue();
        if (m == "WeightedAverageInverseDistance")      m_effVertexMethod = 0;
        else if (m == "UnweightedAverage")              m_effVertexMethod = 1;
        else if (m == "WeightedAverageArea")            m_effVertexMethod = 2;
        else
            msg_warning() << "computeVertexStressMethod: unknown value '" << m
                          << "' (expected WeightedAverageInverseDistance / UnweightedAverage /"
                          << " WeightedAverageArea) - keeping vertexSelectionMethod="
                          << m_effVertexMethod;
    }
    m_effIgnoreTriangles = ignoreTriangles.isSet() ? ignoreTriangles.getValue() : true;
    m_effNbFractureMax   = nbFractureMax.isSet()   ? nbFractureMax.getValue()   : 0;
    m_userSkip = trianglesToIgnore.isSet() ? trianglesToIgnore.getValue()
                                           : sofa::type::vector<int>();
    msg_info() << "[official-params] effective: threshold=" << m_effRupture
               << " step=" << m_effStepModulo
               << " nbFractureMax=" << (m_effNbFractureMax > 0 ? std::to_string(m_effNbFractureMax) : std::string("unlimited"))
               << " vertexMethod=" << m_effVertexMethod
               << " ignoreTriangles=" << (m_effIgnoreTriangles ? "true" : "false")
               << " userSkip=" << m_userSkip.size()
               << (stressThreshold.isSet() ? " [stressThreshold set]" : "")
               << (step.isSet() ? " [step set]" : "")
               << (nbFractureMax.isSet() ? " [nbFractureMax set]" : "");
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::bwdInit()
{
    this->Inherit1::bwdInit();

    if (!m_femForceField || !m_triangleTopology)
        return;

    // One-time setup. bwdInit() runs after ALL objects have completed init(), so the
    // topology is fully built and stable: calling getTriangles() here cannot trigger
    // lazy generation / topology change events that would force a reentrant FEM reinit().
    const auto& triangles = m_triangleTopology->getTriangles();
    m_numTriangles = static_cast<int>(triangles.size());
    m_numVertices  = static_cast<int>(this->getMState()->getSize());

    // OFFICIAL input compatibility (their d_input_positions / l_topology):
    // accepted in the scene, validated here; the engine reads this node's CUDA
    // state and container directly regardless.
    if (input_position.isSet() && !input_position.getValue().empty())
    {
        const std::size_t nIn = input_position.getValue().size();
        if (nIn != (std::size_t)m_numVertices)
            msg_warning() << "input_position size (" << nIn
                          << ") differs from this node's mechanical state size (" << m_numVertices
                          << ") - the engine reads the node's CUDA state; the link is informational";
    }
    if (l_topology.get() && l_topology.get() != m_triangleTopology.get())
        msg_warning() << "topology link points to a container other than this node's"
                      << " CudaTriangleSetTopologyContainer - using the node's container";

    if (m_numTriangles <= 0)
        return;

    sofa::gpu::cuda::allocateTearingBuffers(m_buffers, m_numTriangles, m_numVertices, 0);

    // [OPT-P2f] PRE-RESERVE THE MSTATE CAPACITY to the tear budget
    // (m_buffers.numVerticesMax = mesh + SLACK_EVENTS*(4*CRACK_MARCH_MAX_STEPS+8),
    // the same bound the split's S6 gate enforces). The mstate's position /
    // velocity / restPosition (and the force vectors the resize touches) are
    // sofa CudaVectors (type::vector_device): their resize() calls reserve(),
    // which REALLOCATES (new hostAlloc + full element copy +, when the vector
    // carries a GL bufferObject, a blocking hostRead() D2H + buffer
    // re-registration) whenever the request exceeds the allocated capacity.
    // That realloc fired inside EVERY split commit - the split-probe's
    // spResize segment, 3.2-4.5 ms at the first tear (f16) - and again on the
    // growth path. Reserving the full budget ONCE here moves the cost to init
    // (bwdInit headroom, one-time): every later resize within the budget
    // early-returns in reserve() and only memsets the small entering tail.
    // Correctness: capacity reservation changes NO values (the copy preserves
    // element order; sizes are untouched) - all identity gates below are
    // unaffected.
    {
        const int vCap = m_buffers.numVerticesMax > m_numVertices
                             ? m_buffers.numVerticesMax : m_numVertices;
        auto* mo = dynamic_cast<sofa::component::statecontainer::MechanicalObject<DataTypes>*>(
            this->getMState());
        if (mo)
        {
            // The OFFICIAL reserve: covers EVERY registered state vector
            // (vectorsCoord + vectorsDeriv - x, v, x0, f, dx, externalForces,
            // ...), exactly the set MechanicalObject::resize iterates. Each
            // CudaVector::reserve early-returns once the capacity is
            // allocated; no values change, no validity flags flip.
            mo->reserve(vCap);
        }
    }

    // 13-STAGE PROFILE: the ONE-TIME init cost, bracketed from the buffer
    // allocation through the topology/adjacency uploads and the OPT-31/32
    // pre-builds (the self-test blocks below are env-gated diagnostics and
    // stay OUTSIDE this bracket - they end before the STAGE-11 block at the
    // bottom of bwdInit, so the scope end lands there).
    const double initT0 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    // Upload triangle connectivity with an EXPLICIT cudaMemcpy into the owned raw
    // device buffer. (Using a SOFA CudaVector with hostWrite()/deviceRead() relies on
    // lazy host->device sync, which proved unreliable here.)
    {
        std::vector<int> hostTris(3 * m_numTriangles);
        for (int i = 0; i < m_numTriangles; ++i)
        {
            hostTris[3 * i]     = triangles[i][0];
            hostTris[3 * i + 1] = triangles[i][1];
            hostTris[3 * i + 2] = triangles[i][2];
        }
        cudaMemcpy(m_buffers.d_triangleConnectivity, hostTris.data(),
                   hostTris.size() * sizeof(int), cudaMemcpyHostToDevice);
        uploadDeviceAdjacency(hostTris);
    }

    m_buffersAllocated = true;

    // OPT-27: warm the tear kernels' first-launch init (26-34 ms on
    // crackSplitKernel alone, split-kprobe) here, BEFORE the frame loop -
    // degenerate args (L=0 / nPairs=0 / 1-triangle arena), no production
    // buffer touched, nothing observable changes.
    sofa::gpu::cuda::warmupTearingKernels();

    // OPT-31: pre-build the host-march chain cache at init. The A/B gate
    // (tearingHostMarchGate) is open for the first 8 checks by construction, so
    // the first walk invocation always ran the O(mesh) buildTriangleAdjacency
    // (30.2 ms measured at 80K) INSIDE the first tear frame. The topology and
    // the container are stable here (see the comment above) and unchanged until
    // the first tear, so the cache built now is byte-identical to the one the
    // first tear would have built: the gated per-frame m_chainVerts refresh
    // keeps the vertex positions fresh whenever the host march actually runs,
    // and after commits the incremental branch maintains the cache exactly as
    // before. m_chainCached=true sends the first walk invocation down the
    // incremental path with an already-consistent cache.
    {
        const auto& trisInit = m_triangleTopology->getTriangles();
        const auto& xInit = this->getMState()->read(core::vec_id::read_access::position)->getValue();
        std::vector<std::array<int,3>> triArr((size_t)trisInit.size());
        for (std::size_t i = 0; i < trisInit.size(); ++i)
            triArr[i] = { (int)trisInit[i][0], (int)trisInit[i][1], (int)trisInit[i][2] };
        std::vector<sofa::type::Vec3f> vertArr((size_t)xInit.size());
        for (std::size_t i = 0; i < xInit.size(); ++i)
            vertArr[i] = sofa::type::Vec3f((float)xInit[i][0], (float)xInit[i][1], (float)xInit[i][2]);
        m_chainTris = triArr;
        m_chainVerts = vertArr;
        sofa::component::solidmechanics::fem::elastic::tearing_cpu::buildTriangleAdjacency(triArr, m_chainAdj);
        // OPT-33: derive the initial non-manifold set from the fresh map. The
        // initial mesh is manifold (m_nmEdges stays empty), but deriving it here
        // keeps the invariant "m_nmEdges always mirrors m_chainAdj" from init.
        // The upload happens on the first walk invocation's m_nmDirty check.
        m_nmEdges.clear();
        for (const auto& kv : m_chainAdj)
            if (kv.second.size() >= 3)
            {
                if (kv.second.size() > (std::size_t)TearingBuffers::NM_MAX_CANDS) m_nmOverflow = true;
                else m_nmEdges[kv.first] = kv.second;
            }
        m_nmDirty = true;
        m_chainCached = true;
    }

    // OPT-32: pre-warm the persistent flat-hash edge table (OPT-5/16d/17b) at
    // the capacity the first commit will request (next pow2 >= 6*nTris). The
    // first commit's assign fill (~3 MB of writes + page faults at 80K tris)
    // measured 12.8 ms inside the first commit frame; this moves the
    // allocation and the fill to init. No table state is touched - the first
    // commit still sees an empty table and takes the identical full
    // re-derivation path (s_mainExact=false, epoch untouched). [MULTI-INSTANCE
    // FIX] the table is a per-instance member now (was the EdgeTableStatics
    // per-instantiation static holder - one copy per process).
    prewarmEdgeTable((std::size_t)m_triangleTopology->getNbTriangles());

    // [OPT-P2a] fill the table EXACTLY (byte-verified against the container's
    // d_edge) so the FIRST commit takes the 1.8 ms splice instead of the
    // 27.3 ms full re-derivation. Inside the init bracket - this is the
    // measured purpose of bwdInit headroom.
    prewarmEdgeTableExact();

    msg_info() << "CudaTearingEngine: uploaded topology (" << m_numTriangles
               << " triangles, " << m_numVertices << " vertices)";

    // 13-STAGE PROFILE: close the one-time init bracket (everything above ran
    // once: alloc + uploads + OPT-31 chain pre-build + OPT-32 edge-table prewarm).
    tearing_profile::add("cpu.init.bwdInit", std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count() - initT0);

    // ---- STAGE-11 DUMMY DIFFERENTIAL (READ-ONLY) ----
    // Compares the REAL official TearingAlgorithms::pathAdaptationObject (+ its
    // rmFirst/rmLastEdge hacks) against OUR shared assembleStage11Path - the
    // exact member the production splitAlongPathOnGPU calls - on synthesized
    // dummy legs built from real mesh edges/triangles. Never mutates the
    // topology, so it runs on the live mesh (and before the destructive
    // stage-12 self-test below).
    if (const char* e = getenv("SOFA_TEARING_STAGE11_TEST"); e && e[0] == '1')
        stage11SelfTest();

    // ---- STAGE-13 DUMMY DIFFERENTIAL (DESTRUCTIVE on the official side) ----
    // Reaches the post-split state on controlled chains and runs BOTH stage-13
    // implementations on the same chain: our shared runIncise13OnDevice on the
    // device copy vs the official InciseAlongEdgeList on the container. Runs
    // BEFORE the destructive stage-12 self-test and restores the pre-test
    // state, so that test still sees a consistent mesh. Throwaway scene anyway.
    if (const char* e = getenv("SOFA_TEARING_STAGE13_TEST"); e && e[0] == '1')
        stage13SelfTest();

    // ---- STAGE-12 DIFFERENTIAL SELF-TEST ----
    // Runs the OFFICIAL stage 12+13 (SplitAlongPath then InciseAlongEdgeList, both
    // on SOFA's CPU topology) and OUR fused GPU stage (the full port:
    // crackSplitKernel + crackInciseKernel) on the SAME synthetic chain, then
    // compares the resulting topology. Non-destructive for us (a scratch position
    // buffer); destructive for the official side, so the scene is only usable as
    // a throwaway when this is enabled.
    if (const char* e = getenv("SOFA_TEARING_STAGE12_TEST"); e && e[0] == '1')
        stage12SelfTest();

    // OPT-21: from here on the GPU pipeline is this container's ONLY mutator
    // (every commit goes through rebuildAdjacencyFast, which bumps the shell
    // epoch) - opt in to the per-element shell caches. The differential
    // self-tests above ran with the old create-on-empty semantics on purpose:
    // they drive the OFFICIAL CPU modifier on this very container, and that
    // modifier updates the materialized shell arrays in place without a
    // rebuild.
    m_triangleTopology->enableShellCache(true);
}

// ============================================================================
// STAGE-12 DIFFERENTIAL SELF-TEST (scenario C - the PORT differential)
//
// WHAT IT MEASURES: with a controlled chain - no march, no stress, no
// endpoints - it runs BOTH architectures on the same input and compares every
// observable: point/triangle/edge deltas, the resulting connectivity as a
// MULTISET of sorted corner triples, and the new vertices' coordinates.
// Our side is the PRODUCTION fused GPU stage (splitAlongPathOnGPU: host path
// assembly -> crackSplitKernel -> rebuildAdjacencyAfterSplitKernel -> the
// erasures -> crackInciseKernel); the official side is SplitAlongPath +
// InciseAlongEdgeList on the restored mesh.
//
// WHAT IT CANNOT DO: the official route mutates SOFA's container, so it runs
// LAST and the scene is unusable afterwards. Use a throwaway scene.
// ============================================================================
template <class DataTypes>
void CudaTearingEngine<DataTypes>::stage12SelfTest()
{
    using BaseMeshTopology = sofa::core::topology::BaseMeshTopology;
    using ElementType = sofa::geometry::ElementType;
    using EdgeID = BaseMeshTopology::EdgeID;
    using PointID = BaseMeshTopology::PointID;
    using ElemID = BaseMeshTopology::ElemID;
    using GAVec3 = typename sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>::Vec3;

    if (!m_triangleTopology || !m_triangleGeo || !m_buffersAllocated) return;    auto* mstate = this->getMState();
    if (!mstate) return;

    const auto& tris = m_triangleTopology->getTriangles();
    const int numTri = (int)tris.size();
    const int numVtx = (int)mstate->getSize();
    if (numTri <= 0 || numVtx <= 0) return;
    const auto& posH = mstate->read(core::vec_id::read_access::position)->getValue();
    if ((int)posH.size() != numVtx) return;

    // The connectivity comparison: every triangle's corners as a SORTED triple,
    // collected into a multiset (duplicates preserved) - order- and
    // orientation-independent, so two meshes are equal iff they hold the same
    // triangles up to corner permutation.
    auto triMultiset = [](const std::vector<int>& conn, int nTri)
    {
        std::multiset<std::array<int,3>> s;
        for (int i = 0; i < nTri; ++i)
        {
            std::array<int,3> t{ conn[3*(size_t)i], conn[3*(size_t)i + 1], conn[3*(size_t)i + 2] };
            std::sort(t.begin(), t.end());
            s.insert(t);
        }
        return s;
    };

    // ========================================================================
    // SCENARIO C - THE PORT DIFFERENTIAL: the real-tear shape
    // ([POINT pa][4 EDGEs @ interior b][TRIANGLE T_end]) driven through the
    // FULL new GPU chain - splitAlongPathOnGPU: the host path assembly from
    // synthetic march records -> crackSplitKernel (stage 12) ->
    // rebuildAdjacencyAfterSplitKernel -> the erasures -> crackInciseKernel
    // (stage 13) -> the real commit. The official side then runs the same
    // path through SplitAlongPath + InciseAlongEdgeList on the RESTORED mesh.
    // ACCEPTANCE: status 1, and the official's B-shape totals (+9 pts /
    // +10 tris / +20 edges) reproduced with identical connectivity.
    // The new-position multiset (coordinates quantised x1000 to ints) can show
    // ONE 1-quantum diff: the kernel interpolates the new-point coordinates in
    // float, the official's CPU path in its own op order; when the true value
    // sits within ~1e-6 of an int(x*1000) truncation boundary the two land on
    // opposite sides (measured at the pristine-mesh strip: official x=-9.650 vs
    // ours x=-9.649, deterministic across runs, y/z identical). Structural
    // equivalence (the connectivity multiset) is the certified gate; this is
    // float-noise amplification by the quantiser, not a topology divergence.
    // ========================================================================
    printf("[stage12-test] ---- SCENARIO C: the stage-12 PORT (full GPU chain) ----\n");

    // C.0 resync the device mesh to the container (the PRISTINE mesh - the
    // self-test runs first, before any real tear), and snapshot the pristine
    // state for the restore.
    std::vector<int> connPreC;
    int numTriC = 0, numVtxC = 0;
    auto* mo = dynamic_cast<sofa::component::statecontainer::MechanicalObject<DataTypes>*>(mstate);
    if (!mo) return;
    {
        const auto& trisNow = m_triangleTopology->getTriangles();
        m_numTriangles = (int)trisNow.size();
        m_numVertices  = (int)mstate->getSize();
        numTriC = m_numTriangles;
        numVtxC = m_numVertices;
        // The port's capacity guards compare against the epoch's
        // numTrianglesMax, so allocate exactly as the production tear path
        // does per event (the capacity must cover the split's growth).
        m_buffersAllocated = false;
        m_deviceTablesCurrent = false;   // OPT-26: fresh allocation - grow gate not applicable here
        sofa::gpu::cuda::freeTearingBuffers(m_buffers);
        sofa::gpu::cuda::allocateTearingBuffers(m_buffers, m_numTriangles, m_numVertices, 0);
        m_buffersAllocated = true;
        connPreC.resize(3 * (size_t)numTriC);
        for (int i = 0; i < numTriC; ++i)
            for (int c = 0; c < 3; ++c)
                connPreC[3*(size_t)i + (size_t)c] = trisNow[i][c];
        cudaMemcpy(m_buffers.d_triangleConnectivity, connPreC.data(),
                   connPreC.size() * sizeof(int), cudaMemcpyHostToDevice);
        uploadDeviceAdjacency(connPreC);
    }
    printf("[stage12-test] C.0 resync: numTriC=%d getNbTriangles=%d getTriangles.size=%zu nbPts=%d\n",
           numTriC, m_triangleTopology->getNbTriangles(),
           m_triangleTopology->getTriangles().size(), m_triangleTopology->getNbPoints());

    // C.1 the strip: a 4-edge interior walk, offset +10000 from the mesh
    // middle, running on the PRISTINE mesh (the former scenario-A/B cuts are
    // retired; the disjointness checks against them are gone with them).
    const int kStripC = 4;
    const float stripBaryC[4] = { 0.41f, 0.23f, 0.66f, 0.52f };
    int paC = -1;
    std::vector<PointID> stripVertsC;   // walkV[0..K]
    std::vector<EdgeID>  stripEdgesC;   // e1..eK
    std::vector<int>     stripTrisC;    // T0..TK (TK = the end triangle)
    {
        const auto& trisNow = m_triangleTopology->getTriangles();
        for (int off = 0; off < numTriC && paC < 0; ++off)
        {
            const int t0 = (numTriC / 2 + 10000 + off) % numTriC;
            const auto& tri0 = trisNow[t0];
            int best = 0, bestN = -1;
            for (int c = 0; c < 3; ++c)
            {
                const int n = (int)m_triangleTopology->getTrianglesAroundVertex(tri0[c]).size();
                if (n > bestN) { bestN = n; best = c; }
            }
            if (bestN < 6) continue;
            const PointID paTry = tri0[best];
            const EdgeID e1 = m_triangleTopology->getEdgeIndex(tri0[(best+1)%3], tri0[(best+2)%3]);
            if (e1 == BaseMeshTopology::InvalidID) continue;
            const auto& shell1 = m_triangleTopology->getTrianglesAroundEdge(e1);
            if (shell1.size() != 2) continue;
            const int T1 = (shell1[0] == (BaseMeshTopology::TriangleID)t0)
                           ? (int)shell1[1] : (int)shell1[0];
            const auto& t1 = trisNow[T1];
            bool t1HasPa = false;
            for (int c = 0; c < 3; ++c) if (t1[c] == paTry) t1HasPa = true;
            if (t1HasPa) continue;
            const auto& eE1 = m_triangleTopology->getEdge(e1);
            std::vector<PointID> verts{ (PointID)eE1[0], (PointID)eE1[1] };
            std::vector<EdgeID>  edges{ e1 };
            std::vector<int>     trisW{ t0, T1 };
            int w = eE1[1];
            bool ok = true;
            for (int i = 2; i <= kStripC && ok; ++i)
            {
                const auto& tri = trisNow[trisW[(size_t)i - 1]];
                EdgeID chosen = BaseMeshTopology::InvalidID;
                for (int q = 0; q < 3 && chosen == BaseMeshTopology::InvalidID; ++q)
                {
                    const EdgeID ec = m_triangleTopology->getEdgeIndex(tri[q], tri[(q+1)%3]);
                    if (ec == BaseMeshTopology::InvalidID || ec == edges.back()) continue;
                    if (tri[q] != w && tri[(q+1)%3] != w) continue;
                    const auto& shell = m_triangleTopology->getTrianglesAroundEdge(ec);
                    if (shell.size() != 2) continue;
                    const int Tn = (shell[0] == (BaseMeshTopology::TriangleID)trisW[(size_t)i-1])
                                   ? (int)shell[1] : (int)shell[0];
                    if ((int)trisW.size() >= 2 && Tn == trisW[trisW.size()-2]) continue;
                    chosen = ec;
                }
                if (chosen == BaseMeshTopology::InvalidID) { ok = false; break; }
                const auto& eC = m_triangleTopology->getEdge(chosen);
                const int other = (eC[0] == w) ? eC[1] : eC[0];
                verts.push_back((PointID)other);
                edges.push_back(chosen);
                const auto& shellC = m_triangleTopology->getTrianglesAroundEdge(chosen);
                const int Tn = (shellC[0] == (BaseMeshTopology::TriangleID)trisW[(size_t)i-1])
                               ? (int)shellC[1] : (int)shellC[0];
                trisW.push_back(Tn);
                w = other;
            }
            if (ok && (int)edges.size() == kStripC)
            {
                paC = (int)paTry;
                stripVertsC = verts;
                stripEdgesC = edges;
                stripTrisC  = trisW;
            }
        }
    }
    if (paC < 0)
    {
        printf("[stage12-test] scenario C: no interior strip found - skipped\n");
        fflush(stdout);
        return;
    }
    printf("[stage12-test] C strip: pa=%d, %d crossings, tris T0..T%d =", paC, kStripC, kStripC);
    for (auto t : stripTrisC) printf(" %d", t);
    printf("\n");

    // C.2 OUR side: synthesise the forward march records the production walk
    // writes (kStripC crossings in walk orientation + the TRIANGLE terminal
    // record: barycoef=-1, edgeV0=1, edgeV1=T_end), set the m_pending* inputs,
    // and run the port. The end point Pc is the T_end point with barycoefs
    // (0.5, 0.25, 0.25) - the same literals the official side passes below.
    int statusC = -1;
    int newPtsC = 0, newTrisC = 0;
    std::vector<int> connOursC;
    std::multiset<std::array<int,3>> posOursC;
    {
        const auto& posNow = mstate->read(core::vec_id::read_access::position)->getValue();
        std::vector<sofa::gpu::cuda::CrackStepGPU> recF((size_t)kStripC + 1);
        for (int i = 0; i < kStripC; ++i)
        {
            recF[(size_t)i].edgeV0    = (int)stripVertsC[(size_t)i];      // walk orientation
            recF[(size_t)i].edgeV1    = (int)stripVertsC[(size_t)i + 1];
            recF[(size_t)i].barycoef  = stripBaryC[i];
            recF[(size_t)i].crossedTri = stripTrisC[(size_t)i];
        }
        recF[(size_t)kStripC].edgeV0     = 1;                          // TRIANGLE terminal
        recF[(size_t)kStripC].edgeV1     = stripTrisC[(size_t)kStripC];
        recF[(size_t)kStripC].barycoef   = -1.0f;
        recF[(size_t)kStripC].crossedTri = -1;
        cudaMemcpy(m_buffers.d_crackSteps, recF.data(),
                   recF.size() * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyHostToDevice);

        const auto& tEnd = m_triangleTopology->getTriangle(stripTrisC[(size_t)kStripC]);
        const float Pc[3] =
        {
            0.5f * posNow[tEnd[0]][0] + 0.25f * posNow[tEnd[1]][0] + 0.25f * posNow[tEnd[2]][0],
            0.5f * posNow[tEnd[0]][1] + 0.25f * posNow[tEnd[1]][1] + 0.25f * posNow[tEnd[2]][1],
            0.5f * posNow[tEnd[0]][2] + 0.25f * posNow[tEnd[1]][2] + 0.25f * posNow[tEnd[2]][2]
        };
        m_pendingSeedIdx  = paC;
        m_pendingSeedPos[0] = (float)posNow[paC][0];
        m_pendingSeedPos[1] = (float)posNow[paC][1];
        m_pendingSeedPos[2] = (float)posNow[paC][2];
        m_pendingEndC[0] = Pc[0]; m_pendingEndC[1] = Pc[1]; m_pendingEndC[2] = Pc[2];
        m_pendingEndB[0] = 0.f;   m_pendingEndB[1] = 0.f;   m_pendingEndB[2] = 0.f;
        m_pendingEndOk   = true;
        m_pendingNForward  = kStripC + 1;   // crossings + the terminal record
        m_pendingNBackward = 0;

        statusC = splitAlongPathOnGPU();

        newPtsC = (int)mo->getSize() - numVtxC;
        newTrisC = (int)m_triangleTopology->getNbTriangles() - numTriC;
        const auto& trisNow = m_triangleTopology->getTriangles();
        connOursC.resize(3 * (size_t)m_triangleTopology->getNbTriangles());
        for (int i = 0; i < (int)m_triangleTopology->getNbTriangles(); ++i)
            for (int c = 0; c < 3; ++c)
                connOursC[3*(size_t)i + (size_t)c] = trisNow[i][c];
        const auto& posAfter = mstate->read(core::vec_id::read_access::position)->getValue();
        for (int p = numVtxC; p < numVtxC + newPtsC; ++p)
            posOursC.insert({(int)(posAfter[p][0]*1000.0), (int)(posAfter[p][1]*1000.0), (int)(posAfter[p][2]*1000.0)});
        printf("[stage12-test] C ours (the PORT): status=%d newPts=%d newTris=%d\n",
               statusC, newPtsC, newTrisC);
    }

    // C.3 RESTORE: hand the pristine mesh back to the container + mstate so the
    // official side runs on the SAME input (the official runs last, as in A/B).
    {
        cudaMemcpy(m_buffers.d_triangleConnectivity, connPreC.data(),
                   connPreC.size() * sizeof(int), cudaMemcpyHostToDevice);
        mo->resize(numVtxC);
        commitGPUTopologyChange(numTriC, numVtxC, nullptr, m_buffers.d_triangleConnectivity);
        uploadDeviceAdjacency(connPreC);
        m_buffers.numTriangles = numTriC;
        m_buffers.numVertices  = numVtxC;
        m_buffersAllocated = true;
    }

    // C.4 official side: the same path - [POINT pa][4 EDGEs @ normalized
    // barys][TRIANGLE T_end @ (0.5, 0.25, 0.25)] - through SplitAlongPath +
    // InciseAlongEdgeList. The EDGE coefs use pushCrossings' normalization of
    // the SAME records: b = (e[0] == rec.v0) ? rec.bary : 1 - rec.bary.
    int nbPtsC0 = 0, nbTriC0 = 0, nbEdgC0 = 0;
    sofa::type::vector<EdgeID> newEdgesC;
    int splitResultC = -1;
    {
        // DIAGNOSTIC: the P::E pair's exact data - T0's corners, paC, shell(e1)
        {
            const auto& t0C = m_triangleTopology->getTriangle(stripTrisC[0]);
            const EdgeID e1C = m_triangleTopology->getEdgeIndex(stripVertsC[0], stripVertsC[1]);
            const auto& shellC = m_triangleTopology->getTrianglesAroundEdge(e1C);
            printf("[stage12-test] C diag: pa=%d T0=%d corners=[%u %u %u] e1=%d shell=[",
                   paC, stripTrisC[0], (unsigned)t0C[0], (unsigned)t0C[1], (unsigned)t0C[2], (int)e1C);
            for (auto s : shellC)
            {
                const auto& st = m_triangleTopology->getTriangle(s);
                printf(" %d:[%u %u %u]", (int)s, (unsigned)st[0], (unsigned)st[1], (unsigned)st[2]);
            }
            printf(" ]\n");
            fflush(stdout);
        }
        const auto& posNow = mstate->read(core::vec_id::read_access::position)->getValue();
        nbPtsC0 = (int)m_triangleTopology->getNbPoints();
        nbTriC0 = (int)m_triangleTopology->getNbTriangles();
        nbEdgC0 = (int)m_triangleTopology->getNbEdges();
        sofa::type::vector<ElementType> topoPathC;
        sofa::type::vector<ElemID>      indicesC;
        sofa::type::vector<GAVec3>      coordsC;
        topoPathC.push_back(ElementType::POINT);
        indicesC.push_back((ElemID)paC);
        coordsC.push_back(GAVec3(posNow[paC][0], posNow[paC][1], posNow[paC][2]));
        for (int i = 0; i < kStripC; ++i)
        {
            // The C.3 restore rebuilt d_edge (first-seen order), so the walk's
            // captured EDGE ids are stale - re-derive each id from its stable
            // walk-vertex pair (vertex ids survive the restore; edge ids do not).
            const EdgeID eid = m_triangleTopology->getEdgeIndex(stripVertsC[(size_t)i],
                                                                stripVertsC[(size_t)i + 1]);
            const auto& eN = m_triangleTopology->getEdge(eid);
            const double bC = ((PointID)eN[0] == stripVertsC[(size_t)i])
                              ? (double)stripBaryC[i] : 1.0 - (double)stripBaryC[i];
            topoPathC.push_back(ElementType::EDGE);
            indicesC.push_back((ElemID)eid);
            coordsC.push_back(GAVec3(bC, 0.0, 0.0));
        }
        topoPathC.push_back(ElementType::TRIANGLE);
        indicesC.push_back((ElemID)stripTrisC[(size_t)kStripC]);
        coordsC.push_back(GAVec3(0.5, 0.25, 0.25));
        Coord pointA = posNow[paC];
        Coord pointC = posNow[paC];   // unused: snap epsilons are 0
        splitResultC = m_triangleGeo->SplitAlongPath(
            BaseMeshTopology::InvalidID, pointA,
            BaseMeshTopology::InvalidID, pointC,
            topoPathC, indicesC, coordsC, newEdgesC, 0.0, 0.0);
    }
    const int nbPtsC1 = (int)m_triangleTopology->getNbPoints();
    const int nbTriC1 = (int)m_triangleTopology->getNbTriangles();
    const int nbEdgC1 = (int)m_triangleTopology->getNbEdges();
    printf("[stage12-test] C official stage 12: SplitAlongPath -> %d (%zu new_edges)"
           " | delta: pts +%d tris +%d edges +%d\n",
           splitResultC, newEdgesC.size(), nbPtsC1 - nbPtsC0, nbTriC1 - nbTriC0, nbEdgC1 - nbEdgC0);

    sofa::type::vector<PointID> newPointsC, endPointsC;
    bool reachBorderC = false;
    bool incOkC = false;
    if (splitResultC > 0 && !newEdgesC.empty())
        incOkC = m_triangleGeo->InciseAlongEdgeList(newEdgesC, newPointsC, endPointsC, reachBorderC);
    const int nbPtsC2 = (int)m_triangleTopology->getNbPoints();
    const int nbTriC2 = (int)m_triangleTopology->getNbTriangles();
    const int nbEdgC2 = (int)m_triangleTopology->getNbEdges();
    printf("[stage12-test] C official stage 13: InciseAlongEdgeList -> %d (%zu new_points)"
           " | delta: pts +%d tris +%d edges +%d\n",
           (int)incOkC, newPointsC.size(), nbPtsC2 - nbPtsC0, nbTriC2 - nbTriC0, nbEdgC2 - nbEdgC0);

    // C.5 comparison
    {
        std::vector<int> offConnC(3 * (size_t)std::max(1, nbTriC2), 0);
        const auto& trisNowC = m_triangleTopology->getTriangles();
        for (int i = 0; i < nbTriC2 && (std::size_t)i < trisNowC.size(); ++i)
            for (int c = 0; c < 3; ++c)
                offConnC[3*(size_t)i + (size_t)c] = trisNowC[i][c];
        const auto oursTriC = triMultiset(connOursC, numTriC + newTrisC);
        const auto theirsTriC = triMultiset(offConnC, nbTriC2);

        std::multiset<std::array<int,3>> theirsPosC;
        {
            // ALL the event's new points (split's 5 + incise's 4): SOFA appends
            // them at [nbPtsC0, nbPtsC2) - newPointsC only holds the incise's.
            const auto& posNow = mstate->read(core::vec_id::read_access::position)->getValue();
            for (int p = nbPtsC0; p < nbPtsC2; ++p)
            {
                if ((std::size_t)p >= posNow.size()) continue;
                const Coord& c = posNow[p];
                theirsPosC.insert({(int)(c[0]*1000.0), (int)(c[1]*1000.0), (int)(c[2]*1000.0)});
            }
        }
        // symmetric difference (up to 8 each way) - shows whether the NO is a
        // wholesale difference or one diverging piece (e.g. a quad diagonal)
        {
            auto itO = posOursC.begin(); auto itT = theirsPosC.begin();
            int printed = 0;
            printf("[stage12-test] C pos-diff (ours-only | official-only):\n");
            while ((itO != posOursC.end() || itT != theirsPosC.end()) && printed < 8)
            {
                if (itT == theirsPosC.end() || (itO != posOursC.end() && *itO < *itT))
                { printf("  ours-only  (%d,%d,%d)\n", (*itO)[0], (*itO)[1], (*itO)[2]); ++itO; ++printed; }
                else if (itO == posOursC.end() || *itT < *itO)
                { printf("  off-only   (%d,%d,%d)\n", (*itT)[0], (*itT)[1], (*itT)[2]); ++itT; ++printed; }
                else { ++itO; ++itT; }
            }
            itO = oursTriC.begin(); itT = theirsTriC.begin(); printed = 0;
            printf("[stage12-test] C tri-diff (ours-only | official-only):\n");
            while ((itO != oursTriC.end() || itT != theirsTriC.end()) && printed < 8)
            {
                if (itT == theirsTriC.end() || (itO != oursTriC.end() && *itO < *itT))
                { printf("  ours-only  (%d,%d,%d)\n", (*itO)[0], (*itO)[1], (*itO)[2]); ++itO; ++printed; }
                else if (itO == oursTriC.end() || *itT < *itO)
                { printf("  off-only   (%d,%d,%d)\n", (*itT)[0], (*itT)[1], (*itT)[2]); ++itT; ++printed; }
                else { ++itO; ++itT; }
            }
        }
        printf("[stage12-test] ---------------- C VERDICT -------------------------\n");
        printf("[stage12-test]                     ours (the PORT)     official (12+13)\n");
        printf("[stage12-test]   new points        %6d                %6d\n",
               newPtsC, nbPtsC2 - nbPtsC0);
        printf("[stage12-test]   new triangles     %6d                %6d\n",
               newTrisC, nbTriC2 - nbTriC0);
        printf("[stage12-test]   new edges         %6s                %6d\n",
               "n/a", nbEdgC2 - nbEdgC0);
        printf("[stage12-test]   connectivity multiset equal: %s\n",
               (oursTriC == theirsTriC) ? "YES" : "NO");
        printf("[stage12-test]   new-position multiset equal: %s"
               " (ours %zu vs official %zu)\n",
               (posOursC == theirsPosC) ? "YES" : "NO", posOursC.size(), theirsPosC.size());
        printf("[stage12-test]   official stage-12 result=%d inciseOk=%d reachBorder=%d\n",
               splitResultC, (int)incOkC, (int)reachBorderC);
        printf("[stage12-test] =======================================================\n\n");
        fflush(stdout);
    }
}

// ============================================================================
// STAGE-11 DUMMY DIFFERENTIAL - our shared assembleStage11Path vs the REAL
// official TearingAlgorithms::pathAdaptationObject (+ their rmFirst/rmLastEdge
// hacks, replicated verbatim from their L217-283).
//
// WHAT IT DOES: synthesizes controlled march legs from REAL mesh
// edges/triangles (the scenario-C strip walk) covering the full stage-11 case
// matrix - TRIANGLE ends, the VERTEX snap (end point exactly on a corner),
// EDGE-ended legs (both hack shapes: no terminal record, and the broken
// terminal edgeV0==0), the sizeB==0 / sizeC==0 dispatch inputs, and the
// container-orientation reorientation branch (flipped crossing records) - runs
// BOTH implementations on each input, and compares the full output sequences
// element by element: element type, element id (vertex / container edge id /
// triangle), and the barycoefs bit-by-bit (with a per-case tolerance gate for
// the inherently round-tripping flipped-bary variant).
//
// WHY THE TESTED CODE IS THE PRODUCTION CODE: our side calls the SHARED
// assembleStage11Path member - the exact function splitAlongPathOnGPU calls
// every real tear. The official side is the real TearingAlgorithms template
// instantiated on our topology/geo (as their BaseTearingEngine does), through
// the public [STAGE-11 TEST HOOK] passthrough.
//
// READ-ONLY: nothing here mutates the topology or positions, so it runs on the
// live mesh before the destructive stage-12 self-test.
// ============================================================================
template <class DataTypes>
void CudaTearingEngine<DataTypes>::stage11SelfTest()
{
    using BaseMeshTopology = sofa::core::topology::BaseMeshTopology;
    using ElementType = sofa::geometry::ElementType;
    using EdgeID = BaseMeshTopology::EdgeID;
    using PointID = BaseMeshTopology::PointID;
    using TearingOfficial = sofa::component::TearingAlgorithms<DataTypes>;
    using GAVec3 = typename sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>::Vec3;

    if (!m_triangleTopology || !m_triangleGeo || !m_triangleModifier || !m_buffersAllocated) return;
    auto* mstate = this->getMState();
    if (!mstate) return;
    const VecCoord& x = mstate->read(core::vec_id::read_access::position)->getValue();
    if (mstate->getSize() <= 0 || (int)x.size() != mstate->getSize()) return;
    if (m_triangleTopology->getNbTriangles() <= 0) return;

    printf("[stage11-test] ---- STAGE-11 DUMMY DIFFERENTIAL: shared assembleStage11Path vs REAL official pathAdaptationObject ----\n");
    fflush(stdout);

    // THE OFFICIAL CODE UNDER TEST - the real TearingAlgorithms on OUR
    // topology/modifier/geo, exactly as their BaseTearingEngine constructs it
    // (BaseTearingEngine.inl L148).
    TearingOfficial officialAlgo(m_triangleTopology.get(), m_triangleModifier.get(), m_triangleGeo);

    // ---- the strip: real mesh edges/triangles for the dummy legs - the same
    // walk scenario C uses (interior pa, 2-shell edges, vertex chain) ----
    const int kStrip = 4;
    int pa = -1;
    std::vector<PointID> stripVerts;
    std::vector<EdgeID>  stripEdges;
    std::vector<int>     stripTris;
    {
        const auto& tris = m_triangleTopology->getTriangles();
        const int numTri = (int)tris.size();
        for (int off = 0; off < numTri && pa < 0; ++off)
        {
            const int t0 = (numTri / 2 + 10000 + off) % numTri;
            const auto& tri0 = tris[t0];
            int best = 0, bestN = -1;
            for (int c = 0; c < 3; ++c)
            {
                const int n = (int)m_triangleTopology->getTrianglesAroundVertex(tri0[c]).size();
                if (n > bestN) { bestN = n; best = c; }
            }
            if (bestN < 6) continue;
            const PointID paTry = tri0[best];
            const EdgeID e1 = m_triangleTopology->getEdgeIndex(tri0[(best+1)%3], tri0[(best+2)%3]);
            if (e1 == BaseMeshTopology::InvalidID) continue;
            const auto& shell1 = m_triangleTopology->getTrianglesAroundEdge(e1);
            if (shell1.size() != 2) continue;
            const int T1 = (shell1[0] == (BaseMeshTopology::TriangleID)t0)
                           ? (int)shell1[1] : (int)shell1[0];
            const auto& t1 = tris[T1];
            bool t1HasPa = false;
            for (int c = 0; c < 3; ++c) if (t1[c] == paTry) t1HasPa = true;
            if (t1HasPa) continue;
            const auto& eE1 = m_triangleTopology->getEdge(e1);
            std::vector<PointID> verts{ (PointID)eE1[0], (PointID)eE1[1] };
            std::vector<EdgeID>  edges{ e1 };
            std::vector<int>     trisW{ t0, T1 };
            int w = eE1[1];
            bool ok = true;
            for (int i = 2; i <= kStrip && ok; ++i)
            {
                const auto& tri = tris[trisW[(size_t)i - 1]];
                EdgeID chosen = BaseMeshTopology::InvalidID;
                for (int q = 0; q < 3 && chosen == BaseMeshTopology::InvalidID; ++q)
                {
                    const EdgeID ec = m_triangleTopology->getEdgeIndex(tri[q], tri[(q+1)%3]);
                    if (ec == BaseMeshTopology::InvalidID || ec == edges.back()) continue;
                    if (tri[q] != w && tri[(q+1)%3] != w) continue;
                    const auto& shell = m_triangleTopology->getTrianglesAroundEdge(ec);
                    if (shell.size() != 2) continue;
                    const int Tn = (shell[0] == (BaseMeshTopology::TriangleID)trisW[(size_t)i-1])
                                   ? (int)shell[1] : (int)shell[0];
                    if ((int)trisW.size() >= 2 && Tn == trisW[trisW.size()-2]) continue;
                    chosen = ec;
                }
                if (chosen == BaseMeshTopology::InvalidID) { ok = false; break; }
                const auto& eC = m_triangleTopology->getEdge(chosen);
                const int other = (eC[0] == w) ? eC[1] : eC[0];
                verts.push_back((PointID)other);
                edges.push_back(chosen);
                const auto& shellC = m_triangleTopology->getTrianglesAroundEdge(chosen);
                const int Tn = (shellC[0] == (BaseMeshTopology::TriangleID)trisW[(size_t)i-1])
                               ? (int)shellC[1] : (int)shellC[0];
                trisW.push_back(Tn);
                w = other;
            }
            if (ok && (int)edges.size() == kStrip)
            {
                pa = (int)paTry;
                stripVerts = verts;
                stripEdges = edges;
                stripTris  = trisW;
            }
        }
    }
    if (pa < 0)
    {
        printf("[stage11-test] no interior strip found - skipped\n");
        fflush(stdout);
        return;
    }
    printf("[stage11-test] strip: pa=%d, edges e1..e%d =", pa, kStrip);
    for (auto e : stripEdges) printf(" %d", (int)e);
    printf(", tris T0..T%d =", kStrip);
    for (auto t : stripTris) printf(" %d", t);
    printf("\n");

    // ---- derived geometry ----
    const int T1i = stripTris[1], T2i = stripTris[2];
    const EdgeID e1 = stripEdges[0], e2 = stripEdges[1];
    const float PaF[3] = { (float)x[pa][0], (float)x[pa][1], (float)x[pa][2] };
    const auto& e1p = m_triangleTopology->getEdge(e1);
    const auto& t1p = m_triangleTopology->getTriangle(T1i);
    int w1 = -1;   // T1's corner not on e1 (the far vertex)
    for (int c = 0; c < 3; ++c)
        if ((int)t1p[c] != (int)e1p[0] && (int)t1p[c] != (int)e1p[1]) { w1 = (int)t1p[c]; break; }
    float m1[3];   // e1's midpoint
    for (int k = 0; k < 3; ++k) m1[k] = 0.5f * (x[e1p[0]][k] + x[e1p[1]][k]);
    if (w1 < 0) { printf("[stage11-test] bad strip corner - skipped\n"); fflush(stdout); return; }

    // interior points of T2 (off-corner - no vertex snap)
    auto triPoint = [&](int triId, float wa, float wb, float wc, float out[3])
    {
        const auto& t = m_triangleTopology->getTriangle(triId);
        for (int k = 0; k < 3; ++k)
            out[k] = wa * x[t[0]][k] + wb * x[t[1]][k] + wc * x[t[2]][k];
    };
    float PbInT2[3], PcInT2[3], PcInT2b[3];
    triPoint(T2i, 0.30f, 0.30f, 0.40f, PbInT2);
    triPoint(T2i, 0.25f, 0.45f, 0.30f, PcInT2);
    triPoint(T2i, 0.20f, 0.35f, 0.45f, PcInT2b);
    // hack geometry: 0.8 of the way from pa to e1's midpoint = BEFORE e1 (the
    // far triangle's center lies beyond - both rm hacks fire); 1.25 = beyond.
    float PbBefore[3], PbBeyond[3];
    for (int k = 0; k < 3; ++k)
    {
        PbBefore[k] = PaF[k] + 0.8f  * (m1[k] - PaF[k]);
        PbBeyond[k] = PaF[k] + 1.25f * (m1[k] - PaF[k]);
    }
    // the vertex-snap end point: EXACTLY a corner of the end triangle (the
    // computed barycoef is exactly 1.0 for that corner, both implementations).
    const float PbSnap[3] = { (float)x[w1][0], (float)x[w1][1], (float)x[w1][2] };

    printf("[stage11-test] geometry: T1=%d (far corner w1=%d) T2=%d e1=(%u,%u) e2=%d\n",
           T1i, w1, T2i, (unsigned)e1p[0], (unsigned)e1p[1], (int)e2);
    fflush(stdout);

    // ========================================================================
    // THE CASE RUNNER: one dummy input -> both implementations -> full compare.
    // ========================================================================
    struct S11Leg
    {
        std::vector<EdgeID> edges;    // walk order, container edge ids
        std::vector<double> barys;    // container-orientation barycoefs
        int  endMode = 0;             // 0 = none (EDGE-ended), 1 = inside triangle, 2 = broken (no exit edge)
        int  endTri  = 0;
        float endPos[3] = { 0.f, 0.f, 0.f };
        bool flipped = false;         // records stored with the flipped vertex pair (reorientation branch)
    };
    struct S11Elem { int type; long long id; float b[3]; };   // 0=P,1=E,2=T

    int cases = 0, failures = 0;
    long long coefChecks = 0, coefBitExact = 0;
    double worstDiff = 0.0;

    // our leg records exactly as the production march writes them: crossings
    // with barycoef >= 0 (vertex pair + bary from the traversal candidate), the
    // terminal record with barycoef = -1 (edgeV0 = endPoint_inTriangle,
    // edgeV1 = endPointTriangle; edgeV0 = 0 when the walk broke).
    auto makeLeg = [&](const S11Leg& L) -> std::vector<sofa::gpu::cuda::CrackStepGPU>
    {
        std::vector<sofa::gpu::cuda::CrackStepGPU> leg;
        for (size_t i = 0; i < L.edges.size(); ++i)
        {
            const auto e = m_triangleTopology->getEdge(L.edges[i]);
            sofa::gpu::cuda::CrackStepGPU st;
            st.edgeV0     = L.flipped ? (int)e[1] : (int)e[0];
            st.edgeV1     = L.flipped ? (int)e[0] : (int)e[1];
            st.barycoef   = L.flipped ? (float)(1.0 - L.barys[i]) : (float)L.barys[i];
            st.crossedTri = 0;   // not consumed by the assembly
            leg.push_back(st);
        }
        if (L.endMode == 1)
        {
            sofa::gpu::cuda::CrackStepGPU t;
            t.edgeV0 = 1; t.edgeV1 = L.endTri; t.barycoef = -1.0f; t.crossedTri = L.endTri;
            leg.push_back(t);
        }
        else if (L.endMode == 2)
        {
            sofa::gpu::cuda::CrackStepGPU t;
            t.edgeV0 = 0; t.edgeV1 = 0; t.barycoef = -1.0f; t.crossedTri = -1;
            leg.push_back(t);
        }
        // endMode == 0: NO terminal record - an EDGE-ended leg (all crossings)
        return leg;
    };

    auto elemStr = [](const S11Elem& e) -> std::string
    {
        char buf[96];
        if (e.type == 1) snprintf(buf, sizeof(buf), "E%lld(%.6f)", e.id, (double)e.b[0]);
        else if (e.type == 2) snprintf(buf, sizeof(buf), "T%lld(%.6f,%.6f,%.6f)",
                                       e.id, (double)e.b[0], (double)e.b[1], (double)e.b[2]);
        else snprintf(buf, sizeof(buf), "P%lld", e.id);
        return std::string(buf);
    };

    auto runCase = [&](const char* name, const S11Leg& B, const S11Leg& C, double gate) -> void
    {
        ++cases;
        const float PbF[3] = { B.endPos[0], B.endPos[1], B.endPos[2] };
        const float PcF[3] = { C.endPos[0], C.endPos[1], C.endPos[2] };

        // ---- OUR side: the SHARED production member ----
        std::vector<sofa::gpu::cuda::SplitPathElemGPU> ourPath;
        bool ourRmF = false, ourRmL = false;
        const bool ourOk = assembleStage11Path(x, makeLeg(B), makeLeg(C), PaF, PbF, PcF,
                                               pa, ourPath, ourRmF, ourRmL);

        // ---- THEIR side: the REAL official pathAdaptationObject ----
        typename TearingOfficial::VecIds eb, ec;
        sofa::type::vector<double> cb, cc;
        for (auto eid : B.edges) eb.push_back((sofa::Index)eid);
        for (double b : B.barys) cb.push_back(b);
        for (auto eid : C.edges) ec.push_back((sofa::Index)eid);
        for (double b : C.barys) cc.push_back(b);
        const Coord PaC(PaF[0], PaF[1], PaF[2]);
        const Coord PbC(PbF[0], PbF[1], PbF[2]);
        const Coord PcC(PcF[0], PcF[1], PcF[2]);
        int sizeB = -1, sizeC = -1;
        sofa::type::vector<ElementType> theirTopo;
        typename TearingOfficial::VecIds theirIdx;
        sofa::type::vector<GAVec3> theirCoords;
        officialAlgo.testPathAdaptationObject(1e-8,
            B.endMode == 1, (sofa::Index)B.endTri, PbC, eb, cb, sizeB,
            PaC, (sofa::Index)pa,
            C.endMode == 1, (sofa::Index)C.endTri, PcC, ec, cc, sizeC,
            theirTopo, theirIdx, theirCoords);
        // their sizeB/sizeC vs our leg sizes (the sizeB==0/sizeC==0 dispatch inputs)
        const bool sizesOk = (sizeB == (int)B.edges.size()) && (sizeC == (int)C.edges.size());

        // ---- their "Temporary Fix" hacks, replicated VERBATIM (their L217-283)
        // with the exact same precision: Coord float differences widened to
        // type::Vec3 (double) per component, type::dot = left-associated double
        // accumulation (Vec.h L390-396) - the same math our production port uses.
        const sofa::type::Vec3 backward((double)(PbC[0] - PaC[0]), (double)(PbC[1] - PaC[1]), (double)(PbC[2] - PaC[2]));   // their L142
        const sofa::type::Vec3 forward ((double)(PcC[0] - PaC[0]), (double)(PcC[1] - PaC[1]), (double)(PcC[2] - PaC[2]));   // their L143
        bool theirRmF = false, theirRmL = false;
        if (theirTopo.size() > 1 && theirTopo[0] == ElementType::EDGE)
        {
            auto triAEdge = m_triangleTopology->getTrianglesAroundEdge((EdgeID)theirIdx[0]);
            const auto& ed = m_triangleTopology->getEdge((EdgeID)theirIdx[0]);
            for (auto triId : triAEdge)
            {
                const Coord baryC = m_triangleGeo->computeTriangleCenter(triId);   // their L227
                const sofa::type::Vec3 dir((double)(baryC[0] - PbC[0]), (double)(baryC[1] - PbC[1]), (double)(baryC[2] - PbC[2]));   // their L228
                const double sign = sofa::type::dot(dir, backward);                // their L229
                if (sign > 0.0)
                {
                    const auto& tri = m_triangleTopology->getTriangle(triId);
                    sofa::Index idE = 0;
                    for (int j = 0; j < 3; ++j)
                        if ((sofa::Index)tri[j] != (sofa::Index)ed[0] && (sofa::Index)tri[j] != (sofa::Index)ed[1]) { idE = (sofa::Index)j; break; }
                    theirTopo.insert(theirTopo.begin(), ElementType::POINT);
                    theirIdx.insert(theirIdx.begin(), (sofa::Index)tri[idE]);
                    theirCoords.insert(theirCoords.begin(), GAVec3(1.0, 0.0, 0.0));
                    theirRmF = true;
                }
            }
        }
        if (theirTopo.size() > 1 && theirTopo.back() == ElementType::EDGE)
        {
            auto triAEdge = m_triangleTopology->getTrianglesAroundEdge((EdgeID)theirIdx.back());
            const auto& ed = m_triangleTopology->getEdge((EdgeID)theirIdx.back());
            for (auto triId : triAEdge)
            {
                const Coord baryC = m_triangleGeo->computeTriangleCenter(triId);
                const sofa::type::Vec3 dir((double)(baryC[0] - PcC[0]), (double)(baryC[1] - PcC[1]), (double)(baryC[2] - PcC[2]));
                const double sign = sofa::type::dot(dir, forward);
                if (sign > 0.0)
                {
                    const auto& tri = m_triangleTopology->getTriangle(triId);
                    sofa::Index idE = 0;
                    for (int j = 0; j < 3; ++j)
                        if ((sofa::Index)tri[j] != (sofa::Index)ed[0] && (sofa::Index)tri[j] != (sofa::Index)ed[1]) { idE = (sofa::Index)j; break; }
                    theirTopo.push_back(ElementType::POINT);
                    theirIdx.push_back((sofa::Index)tri[idE]);
                    theirCoords.push_back(GAVec3(1.0, 0.0, 0.0));
                    theirRmL = true;
                }
            }
        }

        // ---- normalize both sides into (type, id, bary triple) ----
        std::vector<S11Elem> A, Bn;   // A = theirs, Bn = ours
        bool nOk = theirTopo.size() == theirIdx.size() && theirTopo.size() == theirCoords.size();
        if (nOk)
        {
            for (size_t i = 0; i < theirTopo.size(); ++i)
            {
                S11Elem e{};
                switch (theirTopo[i])
                {
                case ElementType::POINT:  e.type = 0; e.id = (long long)theirIdx[i]; break;
                case ElementType::EDGE:
                    e.type = 1; e.id = (long long)theirIdx[i];
                    e.b[0] = (float)theirCoords[i][0]; e.b[1] = 0.f; e.b[2] = 0.f;
                    break;
                case ElementType::TRIANGLE:
                    e.type = 2; e.id = (long long)theirIdx[i];
                    e.b[0] = (float)theirCoords[i][0]; e.b[1] = (float)theirCoords[i][1]; e.b[2] = (float)theirCoords[i][2];
                    break;
                default: nOk = false; break;
                }
                if (!nOk) break;
                A.push_back(e);
            }
        }
        if (nOk)
        {
            for (const auto& el : ourPath)
            {
                S11Elem e{};
                e.type = el.type; e.id = el.v0;
                e.b[0] = el.b0; e.b[1] = el.b1; e.b[2] = el.b2;
                if (el.type == 1)
                {
                    const EdgeID eid = m_triangleTopology->getEdgeIndex(el.v0, el.v1);
                    if (eid == BaseMeshTopology::InvalidID) { nOk = false; break; }
                    e.id = (long long)eid;
                }
                Bn.push_back(e);
            }
        }

        // ---- the comparison ----
        bool same = ourOk && nOk && sizesOk && (A.size() == Bn.size());
        int firstBad = -1;
        double caseMaxDiff = 0.0;
        if (same)
        {
            for (size_t i = 0; i < A.size(); ++i)
            {
                bool elOk = A[i].type == Bn[i].type && A[i].id == Bn[i].id;
                for (int k = 0; k < 3; ++k)
                {
                    const double diff = std::fabs((double)A[i].b[k] - (double)Bn[i].b[k]);
                    ++coefChecks;
                    if (diff == 0.0) ++coefBitExact;
                    else if (diff > worstDiff) worstDiff = diff;
                    if (diff > caseMaxDiff) caseMaxDiff = diff;
                    if (diff > gate) elOk = false;
                }
                if (!elOk) { same = false; if (firstBad < 0) firstBad = (int)i; }
            }
        }
        const bool flagsOk = (ourRmF == theirRmF) && (ourRmL == theirRmL);
        if (!flagsOk) same = false;

        printf("[stage11-test] %-26s elements=%zu/%zu maxDiff=%.3g gate=%.0e rmF/rmL=%d%d/%d%d",
               name, A.size(), Bn.size(), caseMaxDiff, gate,
               (int)ourRmF, (int)ourRmL, (int)theirRmF, (int)theirRmL);
        if (!same) printf("  <- MISMATCH (ourOk=%d nOk=%d sizes=%d/%d firstBad=%d)",
                          (int)ourOk, (int)nOk, sizeB, sizeC, firstBad);
        printf("\n");
        printf("[stage11-test]   their: ");
        for (const auto& e : A) printf("%s ", elemStr(e).c_str());
        printf("\n[stage11-test]   ours : ");
        for (const auto& e : Bn) printf("%s ", elemStr(e).c_str());
        printf("\n");
        fflush(stdout);
        if (!same) ++failures;
    };

    // ========================================================================
    // THE CASE MATRIX
    // ========================================================================
    {   // C1: TRIANGLE ends both sides, 2 crossings each - the canonical full path
        S11Leg B; B.edges = {e1, e2}; B.barys = {0.37, 0.53}; B.endMode = 1; B.endTri = T2i;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbInT2[k];
        S11Leg C; C.edges = {e1, e2}; C.barys = {0.44, 0.66}; C.endMode = 1; C.endTri = T2i;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PcInT2[k];
        runCase("C1 tri-ends-both", B, C, 0.0);
    }
    {   // C2: the B end point is EXACTLY T1's far corner - the VERTEX snap
        S11Leg B; B.edges = {e1}; B.barys = {0.37}; B.endMode = 1; B.endTri = T1i;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbSnap[k];
        S11Leg C; C.edges = {e1, e2}; C.barys = {0.44, 0.66}; C.endMode = 1; C.endTri = T2i;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PcInT2[k];
        runCase("C2 vertex-snap-B", B, C, 0.0);
    }
    {   // C3: mirror - the C end snaps to a VERTEX
        S11Leg B; B.edges = {e1, e2}; B.barys = {0.37, 0.53}; B.endMode = 1; B.endTri = T2i;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbInT2[k];
        S11Leg C; C.edges = {e1}; C.barys = {0.44}; C.endMode = 1; C.endTri = T1i;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PbSnap[k];
        runCase("C3 vertex-snap-C", B, C, 0.0);
    }
    {   // C4: EDGE-ended BOTH legs (no terminal record - the capacity-stop
        // shape), Pb/Pc before e1 so the rmFirst/rmLast hacks FIRE
        S11Leg B; B.edges = {e1}; B.barys = {0.5}; B.endMode = 0;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbBefore[k];
        S11Leg C; C.edges = {e1}; C.barys = {0.5}; C.endMode = 0;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PbBefore[k];
        runCase("C4 edge-ends-both-hacks", B, C, 0.0);
    }
    {   // C5: EDGE-ended B with Pb BEYOND e1 (the hack's no-fire branch),
        // normal TRIANGLE C end
        S11Leg B; B.edges = {e1}; B.barys = {0.5}; B.endMode = 0;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbBeyond[k];
        S11Leg C; C.edges = {e1, e2}; C.barys = {0.44, 0.66}; C.endMode = 1; C.endTri = T2i;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PcInT2b[k];
        runCase("C5 edge-end-B-beyond", B, C, 0.0);
    }
    {   // C6: sizeB = 0 (no B leg at all) - their sizeB==0 dispatch input
        S11Leg B;   // empty: no edges, no end
        S11Leg C; C.edges = {e1, e2}; C.barys = {0.44, 0.66}; C.endMode = 1; C.endTri = T2i;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PcInT2[k];
        runCase("C6 sizeB=0", B, C, 0.0);
    }
    {   // C7: sizeC = 0 - mirror
        S11Leg B; B.edges = {e1, e2}; B.barys = {0.37, 0.53}; B.endMode = 1; B.endTri = T2i;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbInT2[k];
        S11Leg C;   // empty
        runCase("C7 sizeC=0", B, C, 0.0);
    }
    {   // C8a: flipped crossing records (reorientation branch, e[0] != rec.v0),
        // dyadic barys - the 1-b round trip is exact, so the gate stays 0
        S11Leg B; B.edges = {e1, e2}; B.barys = {0.5, 0.25}; B.endMode = 1; B.endTri = T2i; B.flipped = true;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbInT2[k];
        S11Leg C; C.edges = {e1, e2}; C.barys = {0.75, 0.5}; C.endMode = 1; C.endTri = T2i; C.flipped = true;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PcInT2[k];
        runCase("C8a flipped-dyadic", B, C, 0.0);
    }
    {   // C8b: flipped records, arbitrary barys - 1-(1-b) in float can differ
        // from b by 1 ulp (the production march's own round trip); gate 1e-6
        S11Leg B; B.edges = {e1, e2}; B.barys = {0.37, 0.53}; B.endMode = 1; B.endTri = T2i; B.flipped = true;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbInT2[k];
        S11Leg C; C.edges = {e1, e2}; C.barys = {0.44, 0.66}; C.endMode = 1; C.endTri = T2i; C.flipped = true;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PcInT2[k];
        runCase("C8b flipped-arbitrary", B, C, 1e-6);
    }
    {   // C9: the BROKEN terminal (edgeV0 = 0, the walk broke with no exit
        // edge) - the standard production EDGE-ended shape
        S11Leg B; B.edges = {e1}; B.barys = {0.37}; B.endMode = 2;
        for (int k = 0; k < 3; ++k) B.endPos[k] = PbBefore[k];
        S11Leg C; C.edges = {e1, e2}; C.barys = {0.44, 0.66}; C.endMode = 1; C.endTri = T2i;
        for (int k = 0; k < 3; ++k) C.endPos[k] = PcInT2[k];
        runCase("C9 broken-terminal-B", B, C, 0.0);
    }

    printf("[stage11-test] VERDICT: %d/%d cases identical; bary coefs %lld/%lld bit-exact, worst |diff| = %.3g\n",
           cases - failures, cases, coefBitExact, coefChecks, worstDiff);
    printf("[stage11-test] %s: tested code = the SHARED assembleStage11Path (the exact member splitAlongPathOnGPU calls)\n"
           "[stage11-test] vs the REAL official TearingAlgorithms::pathAdaptationObject on our topology.\n",
           failures == 0 ? "PASS" : "FAIL");
    fflush(stdout);
}


// ============================================================================
// STAGE-13 DUMMY DIFFERENTIAL - our shared runIncise13OnDevice (the exact
// production stage-13 block: the erasures -> the gate -> crackInciseKernel ->
// the counts readback) vs the REAL official
// TriangleSetGeometryAlgorithms::InciseAlongEdgeList, on IDENTICAL chains.
//
// HOW THE POST-SPLIT STATE IS REACHED: the official stage 12
// (TriangleSetGeometryAlgorithms::SplitAlongPath) runs on the CPU container
// with a controlled path - the exact state the production stage 13 always
// receives (our stage 12 is certified by the stage-12 self-test; feeding BOTH
// stage-13 sides from the OFFICIAL split isolates stage 13 completely: any
// mismatch is stage 13's). Their new_edges are captured as vertex pairs; each
// side receives the SAME pairs - ours in the production device chain format
// (v0, v1, flag), the official as the container edge ids re-derived from the
// pairs (the commit rebuild reorders d_edge; vertex ids are stable).
//
// WHAT IS COMPARED per variant: the run status (the kernel counts vs the
// official return), the triangle-count invariance, the connectivity as a
// MULTISET of sorted corner triples (order- and orientation-independent), and
// the new vertices' positions/velocities/rest BITWISE - both sides identity-
// copy the same ancestor rows (ancestors=[p], bary=[1.0]), so ANY diff is a
// real divergence, not float noise (unlike the split's interpolated points).
//
// CASE MATRIX: C1 interior chain (the scenario-C strip), C2 single-pair chain
// ([EDGE][TRIANGLE] path), C3 bent chain (6 crossings, alternating barys), C4
// border-end chain ([POINT pa][3 EDGEs][POINT border pv] - the endBorder
// branch duplicates the BORDER vertex), C5 the rmFirst/rmLastEdge erasures on
// C1's chain (each flag and both), C6 the graze flag (OURS only - the march's
// skip decision; the official never sees one - self-consistency), C7 failure
// chains (a disconnected pair pair + a 1-triangle border edge - both sides
// must reject BEFORE mutating), C8 the empty-after-erasure chain (ours gates,
// the official no-op success; both leave the split state untouched).
//
// DESTRUCTIVE on the official side (its container mutations commit); every
// case group restores the pre-test state, and the test ends restored - the
// stage-12 self-test still runs on a consistent mesh. Use a throwaway scene.
// ============================================================================
template <class DataTypes>
void CudaTearingEngine<DataTypes>::stage13SelfTest()
{
    using BaseMeshTopology = sofa::core::topology::BaseMeshTopology;
    using ElementType = sofa::geometry::ElementType;
    using EdgeID = BaseMeshTopology::EdgeID;
    using PointID = BaseMeshTopology::PointID;
    using ElemID = BaseMeshTopology::ElemID;
    using Coord = typename DataTypes::Coord;
    using GAVec3 = typename sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>::Vec3;

    if (!m_triangleTopology || !m_triangleGeo || !m_buffersAllocated) return;
    auto* mstate = this->getMState();
    if (!mstate) return;
    auto* mo = dynamic_cast<sofa::component::statecontainer::MechanicalObject<DataTypes>*>(mstate);
    if (!mo) return;

    printf("[stage13-test] ---- STAGE-13 DUMMY DIFFERENTIAL (ours = the shared runIncise13OnDevice,"
           " official = InciseAlongEdgeList) ----\n");

    // The connectivity comparison (the stage-12 test's pattern): every
    // triangle's corners as a SORTED triple, collected into a multiset -
    // two meshes are equal iff they hold the same triangles up to corner
    // permutation.
    const auto triMultiset = [](const std::vector<int>& conn, int nTri)
    {
        std::multiset<std::array<int,3>> s;
        for (int i = 0; i < nTri; ++i)
        {
            std::array<int,3> t{ conn[3*(size_t)i], conn[3*(size_t)i + 1], conn[3*(size_t)i + 2] };
            std::sort(t.begin(), t.end());
            s.insert(t);
        }
        return s;
    };

    // ---- 0. snapshot the CURRENT (pristine) state + re-allocate the device
    //         buffers exactly as the production tear path does ----
    const auto& trisNow = m_triangleTopology->getTriangles();
    const int numTri0 = (int)trisNow.size();
    const int numVtx0 = (int)mstate->getSize();
    if (numTri0 <= 0 || numVtx0 <= 0) return;
    std::vector<int> conn0(3 * (size_t)numTri0);
    for (int i = 0; i < numTri0; ++i)
        for (int c = 0; c < 3; ++c)
            conn0[3*(size_t)i + (size_t)c] = (int)trisNow[i][c];
    m_buffersAllocated = false;
    m_deviceTablesCurrent = false;   // OPT-26: fresh allocation - grow gate not applicable here
    sofa::gpu::cuda::freeTearingBuffers(m_buffers);
    sofa::gpu::cuda::allocateTearingBuffers(m_buffers, numTri0, numVtx0, 0);
    m_buffersAllocated = true;
    m_numTriangles = numTri0;
    m_numVertices  = numVtx0;
    cudaMemcpy(m_buffers.d_triangleConnectivity, conn0.data(),
               conn0.size() * sizeof(int), cudaMemcpyHostToDevice);
    uploadDeviceAdjacency(conn0);
    m_buffers.numTriangles = numTri0;
    m_buffers.numVertices  = numVtx0;
    // the mstate headroom for the device runs (the production formula)
    const int newNbMax = numVtx0 + 4 * CRACK_MARCH_MAX_STEPS + 8;

    // the per-case shared state (re-filled by snapshotP per case)
    int nbPtsP = 0, nbTriP = 0;
    std::vector<int> connP;
    std::vector<Coord> posP, velP, restP;
    std::vector<std::array<int,3>> chainPairs;   // (v0, v1, flag) - flag 0 valid / 1 graze
    std::vector<std::array<int,2>> chainShellOrder; // per chain pair: the official's
                                                    // shell cache order [head, tail]

    // capture the CURRENT (post-split) container + mstate as the case's state
    // P, and their new_edges as vertex pairs (the container is at P with the
    // official's own edge array - the authoritative (v0,v1) per edge id)
    auto snapshotP = [&](const sofa::type::vector<EdgeID>& newEdges)
    {
        nbTriP = (int)m_triangleTopology->getNbTriangles();
        nbPtsP = (int)m_triangleTopology->getNbPoints();
        const auto& trisP = m_triangleTopology->getTriangles();
        connP.resize(3 * (size_t)nbTriP);
        for (int i = 0; i < nbTriP; ++i)
            for (int c = 0; c < 3; ++c)
                connP[3*(size_t)i + (size_t)c] = (int)trisP[i][c];
        const auto& posNow = mstate->read(core::vec_id::read_access::position)->getValue();
        posP.assign(posNow.begin(), posNow.end());
        const auto& velNow = mstate->read(core::vec_id::read_access::velocity)->getValue();
        velP.assign(velNow.begin(), velNow.end());
        const auto& restNow = mstate->read(core::vec_id::read_access::restPosition)->getValue();
        if ((int)restNow.size() == nbPtsP)
            restP.assign(restNow.begin(), restNow.end());
        else
            restP = posP;    // no rest vector: mirror the positions
        chainPairs.clear();
        chainPairs.reserve(newEdges.size());
        for (const auto& eid : newEdges)
        {
            const auto& e = m_triangleTopology->getEdge(eid);
            chainPairs.push_back({ (int)e[0], (int)e[1], 0 });
        }
        // the official's incremental shell cache order per chain edge, captured
        // while the container is still the split's own state:
        // getTrianglesAroundEdge keeps CREATION order (appended-before-reused),
        // which the plain triangle array (id order) does not preserve. Triangle
        // ids == array positions in connP and survive the commit rebuild.
        chainShellOrder.clear();
        chainShellOrder.reserve(chainPairs.size());
        for (const auto& eid : newEdges)
        {
            const auto& shell = m_triangleTopology->getTrianglesAroundEdge(eid);
            if (shell.size() == 2)
                chainShellOrder.push_back({ (int)shell[0], (int)shell[1] });
            else
                chainShellOrder.push_back({ -1, -1 });   // not a 2-shell: no order to keep
        }

    };

    // restore the pre-test (pristine) state: the container + the device tables
    auto restorePristine = [&]()
    {
        mo->resize(numVtx0);
        m_numTriangles = numTri0;
        m_numVertices  = numVtx0;
        cudaMemcpy(m_buffers.d_triangleConnectivity, conn0.data(),
                   conn0.size() * sizeof(int), cudaMemcpyHostToDevice);
        commitGPUTopologyChange(numTri0, numVtx0, nullptr, m_buffers.d_triangleConnectivity);
        uploadDeviceAdjacency(conn0);
        m_buffers.numTriangles = numTri0;
        m_buffers.numVertices  = numVtx0;
    };

    // the scenario-C strip finder (the stage-12 test's C.1 walk, parameterized):
    // an interior vertex pa + a k-edge fan walk with every hop edge interior
    // (shell == 2); returns the walk vertices (k+1), the walk edges (k) and the
    // crossed triangles T0..Tk.
    auto findStrip = [&](int k, int offsetTri, int& paOut,
                         std::vector<int>& vertsOut, std::vector<EdgeID>& edgesOut,
                         std::vector<int>& trisOut) -> bool
    {
        paOut = -1;
        const int numTriNow = (int)m_triangleTopology->getNbTriangles();
        const auto& trisW = m_triangleTopology->getTriangles();
        for (int off = 0; off < numTriNow && paOut < 0; ++off)
        {
            const int t0 = (numTriNow / 2 + offsetTri + off) % numTriNow;
            const auto& tri0 = trisW[t0];
            int best = 0, bestN = -1;
            for (int c = 0; c < 3; ++c)
            {
                const int n = (int)m_triangleTopology->getTrianglesAroundVertex(tri0[c]).size();
                if (n > bestN) { bestN = n; best = c; }
            }
            if (bestN < 6) continue;
            const PointID paTry = tri0[best];
            const EdgeID e1 = m_triangleTopology->getEdgeIndex(tri0[(best+1)%3], tri0[(best+2)%3]);
            if (e1 == BaseMeshTopology::InvalidID) continue;
            const auto& shell1 = m_triangleTopology->getTrianglesAroundEdge(e1);
            if (shell1.size() != 2) continue;
            const int T1 = (shell1[0] == (BaseMeshTopology::TriangleID)t0)
                           ? (int)shell1[1] : (int)shell1[0];
            const auto& t1 = trisW[T1];
            bool t1HasPa = false;
            for (int c = 0; c < 3; ++c) if (t1[c] == paTry) t1HasPa = true;
            if (t1HasPa) continue;
            const auto& eE1 = m_triangleTopology->getEdge(e1);
            std::vector<int> verts{ (int)eE1[0], (int)eE1[1] };
            std::vector<EdgeID> edges{ e1 };
            std::vector<int> tris{ t0, T1 };
            int w = (int)eE1[1];
            bool ok = true;
            for (int i = 2; i <= k && ok; ++i)
            {
                const auto& tri = trisW[tris[(size_t)i - 1]];
                EdgeID chosen = BaseMeshTopology::InvalidID;
                for (int q = 0; q < 3 && chosen == BaseMeshTopology::InvalidID; ++q)
                {
                    const EdgeID ec = m_triangleTopology->getEdgeIndex(tri[q], tri[(q+1)%3]);
                    if (ec == BaseMeshTopology::InvalidID || ec == edges.back()) continue;
                    if (tri[q] != w && tri[(q+1)%3] != w) continue;
                    const auto& shell = m_triangleTopology->getTrianglesAroundEdge(ec);
                    if (shell.size() != 2) continue;
                    const int Tn = (shell[0] == (BaseMeshTopology::TriangleID)tris[(size_t)i-1])
                                   ? (int)shell[1] : (int)shell[0];
                    if ((int)tris.size() >= 2 && Tn == tris[tris.size()-2]) continue;
                    chosen = ec;
                }
                if (chosen == BaseMeshTopology::InvalidID) { ok = false; break; }
                const auto& eC = m_triangleTopology->getEdge(chosen);
                const int other = (eC[0] == w) ? (int)eC[1] : (int)eC[0];
                verts.push_back(other);
                edges.push_back(chosen);
                const auto& shellC = m_triangleTopology->getTrianglesAroundEdge(chosen);
                const int Tn = (shellC[0] == (BaseMeshTopology::TriangleID)tris[(size_t)i-1])
                               ? (int)shellC[1] : (int)shellC[0];
                tris.push_back(Tn);
                w = other;
            }
            if (ok && (int)edges.size() == k)
            {
                paOut = (int)paTry;
                vertsOut = std::move(verts);
                edgesOut = std::move(edges);
                trisOut  = std::move(tris);
            }
        }
        return paOut >= 0;
    };

    // the official stage 12 on the CURRENT container from a compact element
    // spec (0 = POINT, 1 = EDGE, 2 = TRIANGLE; the C.4 patterns: POINT coords
    // = the vertex position, EDGE coords = (b, 0, 0) from the edge's v0,
    // TRIANGLE coords = the corner barycoefs). Snap epsilons are 0, so pointA/
    // pointC are unused (the certified stage-12 test's call shape).
    struct S13Elem { int type; int id; float b0, b1, b2; };
    auto officialSplit13 = [&](const std::vector<S13Elem>& spec,
                               sofa::type::vector<EdgeID>& newEdges) -> int
    {
        const auto& posNow = mstate->read(core::vec_id::read_access::position)->getValue();
        sofa::type::vector<ElementType> topoPath;
        sofa::type::vector<ElemID>      indices;
        sofa::type::vector<GAVec3>      coords;
        for (const auto& el : spec)
        {
            topoPath.push_back(el.type == 0 ? ElementType::POINT
                               : el.type == 1 ? ElementType::EDGE : ElementType::TRIANGLE);
            indices.push_back((ElemID)el.id);
            if (el.type == 0)
                coords.push_back(GAVec3(posNow[el.id][0], posNow[el.id][1], posNow[el.id][2]));
            else if (el.type == 1)
                coords.push_back(GAVec3((double)el.b0, 0.0, 0.0));
            else
                coords.push_back(GAVec3((double)el.b0, (double)el.b1, (double)el.b2));
        }
        Coord pointA = posNow[0];    // unused: the snap epsilons are 0
        Coord pointC = posNow[0];
        return m_triangleGeo->SplitAlongPath(BaseMeshTopology::InvalidID, pointA,
                                             BaseMeshTopology::InvalidID, pointC,
                                             topoPath, indices, coords, newEdges, 0.0, 0.0);
    };

    struct Ours13
    {
        bool ran = false;
        int counts[4] = { 0, 0, 0, 0 };
        double ms = 0.0;
        std::vector<int> conn;
        std::vector<Coord> newPos, newVel, newRest;
    };

    // OUR stage 13: upload the post-split state P to the device (the exact
    // state the official split produced) and run the SHARED production member
    // on the given chain variant. Reads d_connStage + the appended rows back.
    auto runOurs13 = [&](const std::vector<std::array<int,3>>& pairs,
                         bool rmFirst, bool rmLast) -> Ours13
    {
        Ours13 r;
        mo->resize(newNbMax);
        const VecCoord& x0h = mstate->read(core::vec_id::read_access::restPosition)->getValue();
        const bool hasRest = (int)x0h.size() == newNbMax;
        CudaVec3f* tgtPos  = (CudaVec3f*)mstate->write(core::vec_id::write_access::position)->beginEdit()->deviceWrite();
        CudaVec3f* tgtVel  = (CudaVec3f*)mstate->write(core::vec_id::write_access::velocity)->beginEdit()->deviceWrite();
        CudaVec3f* tgtRest = hasRest ? (CudaVec3f*)mstate->write(core::vec_id::write_access::restPosition)->beginEdit()->deviceWrite() : nullptr;
        // the post-split rows: the SAME values the official split produced
        cudaMemcpy(tgtPos, posP.data(), (size_t)nbPtsP * sizeof(Coord), cudaMemcpyHostToDevice);
        cudaMemcpy(tgtVel, velP.data(), (size_t)nbPtsP * sizeof(Coord), cudaMemcpyHostToDevice);
        if (tgtRest)
            cudaMemcpy(tgtRest, restP.data(), (size_t)nbPtsP * sizeof(Coord), cudaMemcpyHostToDevice);
        // the post-split connectivity in the ORDER the official's shell cache
        // keeps: for every chain edge the cache-head triangle is moved to the
        // lower array index (a row swap), so the kernel's t0 rule (the lower
        // index of the shell pair) picks the same triangle the official's
        // getTrianglesAroundEdge(edges[0])[0] returns. Production inherits this
        // order natively from stage-12's append order; the official's plain
        // triangle array loses it, so the test re-encodes the captured cache
        // order here. Row order is invisible to the multiset comparison.
        std::vector<int> connW = connP;
        for (size_t i = 0; i < pairs.size() && i < chainShellOrder.size(); ++i)
        {
            int ci = -1;   // this variant's pair -> its captured chain index
            for (size_t j = 0; j < chainPairs.size(); ++j)
                if (chainPairs[j][0] == pairs[i][0] && chainPairs[j][1] == pairs[i][1])
                    { ci = (int)j; break; }
            if (ci < 0) continue;
            const int s0 = chainShellOrder[(size_t)ci][0];
            const int s1 = chainShellOrder[(size_t)ci][1];
            if (s0 < 0 || s1 < 0 || s0 == s1 || s0 < s1) continue;  // head already lower
            for (int c = 0; c < 3; ++c)
                std::swap(connW[3*(size_t)s0 + (size_t)c], connW[3*(size_t)s1 + (size_t)c]);
        }
        // the post-split connectivity + adjacency (what the production stage 13
        // reads: d_triangleConnectivity + the fan/neighbour tables)
        m_numTriangles = nbTriP;
        m_numVertices  = nbPtsP;
        cudaMemcpy(m_buffers.d_triangleConnectivity, connW.data(),
                   connW.size() * sizeof(int), cudaMemcpyHostToDevice);
        uploadDeviceAdjacency(connW);
        m_buffers.numTriangles = nbTriP;
        m_buffers.numVertices  = nbPtsP;
        // the chain in the production device format
        std::vector<int> chainHost;
        chainHost.reserve(1 + 3 * pairs.size());
        chainHost.push_back((int)pairs.size());     // header (the kernel ignores it)
        for (const auto& p : pairs)
        {
            chainHost.push_back(p[0]);
            chainHost.push_back(p[1]);
            chainHost.push_back(p[2]);
        }
        cudaMemcpy(m_buffers.d_splitChain, chainHost.data(),
                   chainHost.size() * sizeof(int), cudaMemcpyHostToDevice);
        const int* chainBase = m_buffers.d_splitChain + (rmFirst ? 3 : 0);
        const int effPairs = (int)pairs.size() - (rmFirst ? 1 : 0) - (rmLast ? 1 : 0);
        // ---- THE SHARED PRODUCTION MEMBER ----
        r.ms = runIncise13OnDevice(chainBase, effPairs, nbTriP, nbPtsP,
                                   tgtPos, tgtVel, tgtRest, r.counts, r.ran);
        // the readbacks (while the device rows are held)
        if (r.ran)
        {
            r.conn.resize(3 * (size_t)nbTriP);
            cudaMemcpy(r.conn.data(), m_buffers.d_connStage,
                       r.conn.size() * sizeof(int), cudaMemcpyDeviceToHost);
            if (r.counts[1] > 0)
            {
                r.newPos.resize(r.counts[1]);
                cudaMemcpy(r.newPos.data(), tgtPos + nbPtsP,
                           (size_t)r.counts[1] * sizeof(Coord), cudaMemcpyDeviceToHost);
                r.newVel.resize(r.counts[1]);
                cudaMemcpy(r.newVel.data(), tgtVel + nbPtsP,
                           (size_t)r.counts[1] * sizeof(Coord), cudaMemcpyDeviceToHost);
                if (tgtRest)
                {
                    r.newRest.resize(r.counts[1]);
                    cudaMemcpy(r.newRest.data(), tgtRest + nbPtsP,
                               (size_t)r.counts[1] * sizeof(Coord), cudaMemcpyDeviceToHost);
                }
            }
        }
        mstate->write(core::vec_id::write_access::position)->endEdit();
        mstate->write(core::vec_id::write_access::velocity)->endEdit();
        if (hasRest) mstate->write(core::vec_id::write_access::restPosition)->endEdit();
        return r;
    };

    struct Off13
    {
        bool ran = false;
        bool ok = false;
        bool reachBorder = false;
        int newPts = 0;
        int nbPtsP = 0, nbTriP = 0, nbPtsF = 0, nbTriF = 0;
    };

    // the OFFICIAL stage 13: restore the container to P (the commit rebuild
    // reorders d_edge, so the chain edge ids are re-derived from the stable
    // vertex pairs), apply the erasures to the pair list, then run the real
    // InciseAlongEdgeList on the re-derived edge ids.
    auto runOfficial13 = [&](const std::vector<std::array<int,3>>& pairs,
                             bool rmFirst, bool rmLast) -> Off13
    {
        Off13 r;
        mo->resize(nbPtsP);
        cudaMemcpy(m_buffers.d_triangleConnectivity, connP.data(),
                   connP.size() * sizeof(int), cudaMemcpyHostToDevice);
        commitGPUTopologyChange(nbTriP, nbPtsP, nullptr, m_buffers.d_triangleConnectivity);
        r.nbPtsP = nbPtsP;
        r.nbTriP = nbTriP;
        sofa::type::vector<EdgeID> edges;
        edges.reserve(pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i)
        {
            if (rmFirst && i == 0) continue;
            if (rmLast && i + 1 == pairs.size()) continue;
            const EdgeID eid = m_triangleTopology->getEdgeIndex(pairs[i][0], pairs[i][1]);
            if (eid == BaseMeshTopology::InvalidID)
            {
                printf("[stage13-test] official side: chain pair %zu (%d,%d) has no edge"
                       " on the rebuilt container - variant aborted\n", i, pairs[i][0], pairs[i][1]);
                return r;
            }
            edges.push_back(eid);
        }
        r.ran = true;
        sofa::type::vector<PointID> newPts, endPts;
        r.ok = m_triangleGeo->InciseAlongEdgeList(edges, newPts, endPts, r.reachBorder);
        r.newPts = (int)newPts.size();
        r.nbPtsF = (int)m_triangleTopology->getNbPoints();
        r.nbTriF = (int)m_triangleTopology->getNbTriangles();
        return r;
    };

    // the full variant comparison + verdict print.
    // mode 0 = normal (both must run + succeed, all observables equal);
    // mode 1 = both must FAIL before mutating;
    // mode 2 = ours gate-rejects / official no-op success (both untouched);
    // mode 3 = ours-only (the graze flag: status -2, state untouched).
    int cases = 0, failures = 0, skipped = 0;
    auto compare13 = [&](const char* name, const Ours13& o, const Off13& f, int mode) -> bool
    {
        ++cases;
        // the official-side final connectivity (the container as the official
        // left it - unmutated when it returned false); mode 3 never runs the
        // official side, so the reference is the untouched post-split state
        std::vector<int> connOff;
        int nbTriF = nbTriP;
        if (mode == 3)
        {
            connOff = connP;
        }
        else
        {
            nbTriF = f.nbTriF;
            connOff.assign(3 * (size_t)std::max(1, nbTriF), 0);
            const auto& trisF = m_triangleTopology->getTriangles();
            const int nF = std::min(nbTriF, (int)trisF.size());
            for (int i = 0; i < nF; ++i)
                for (int c = 0; c < 3; ++c)
                    connOff[3*(size_t)i + (size_t)c] = (int)trisF[i][c];
        }
        // our-side final connectivity: the kernel's d_connStage output when it
        // ran (the full copy + the rewire), otherwise the untouched state
        const std::vector<int>& connOurs = (o.ran && !o.conn.empty()) ? o.conn : connP;
        const int nTriOurs = (int)(connOurs.size() / 3);
        const bool connEq = (nTriOurs == nbTriF)
                            && (triMultiset(connOurs, nTriOurs) == triMultiset(connOff, nbTriF));
        const int nPtsOurs = o.ran ? std::max(0, o.counts[1]) : 0;
        const int nPtsOff  = f.nbPtsF - f.nbPtsP;

        // the new rows' bitwise comparison (mode 0 only, when both added rows)
        double posMax = 0.0, velMax = 0.0, restMax = 0.0;
        int posBits = 0, velBits = 0, restBits = 0;
        bool posEq = true, velEq = true, restEq = true;
        if (mode == 0 && nPtsOurs == nPtsOff && nPtsOurs > 0)
        {
            const auto& posF  = mstate->read(core::vec_id::read_access::position)->getValue();
            const auto& velF  = mstate->read(core::vec_id::read_access::velocity)->getValue();
            const auto& restF = mstate->read(core::vec_id::read_access::restPosition)->getValue();
            for (int i = 0; i < nPtsOurs; ++i)
            {
                const int pf = f.nbPtsP + i;
                if (pf >= (int)posF.size() || i >= (int)o.newPos.size()) { posEq = false; break; }
                for (int c = 0; c < 3; ++c)
                {
                    const double d = std::fabs((double)o.newPos[(size_t)i][c] - (double)posF[(size_t)pf][c]);
                    if (d > posMax) posMax = d;
                    if (o.newPos[(size_t)i][c] != posF[(size_t)pf][c]) ++posBits;
                }
                if (pf >= (int)velF.size() || i >= (int)o.newVel.size()) velEq = false;
                else
                    for (int c = 0; c < 3; ++c)
                    {
                        const double d = std::fabs((double)o.newVel[(size_t)i][c] - (double)velF[(size_t)pf][c]);
                        if (d > velMax) velMax = d;
                        if (o.newVel[(size_t)i][c] != velF[(size_t)pf][c]) ++velBits;
                    }
                const bool restCheckable = !o.newRest.empty() && (int)restF.size() >= f.nbPtsF;
                if (restCheckable && pf < (int)restF.size())
                    for (int c = 0; c < 3; ++c)
                    {
                        const double d = std::fabs((double)o.newRest[(size_t)i][c] - (double)restF[(size_t)pf][c]);
                        if (d > restMax) restMax = d;
                        if (o.newRest[(size_t)i][c] != restF[(size_t)pf][c]) ++restBits;
                    }
            }
            posEq = posEq && posBits == 0;
            velEq = velEq && velBits == 0;
            restEq = restEq && restBits == 0;
        }

        bool identical = false;
        if (mode == 0)
        {
            const bool statusEq = o.ran && o.counts[2] == 0 && f.ran && f.ok;
            const bool triInv   = o.ran && o.counts[0] == nbTriP && nbTriF == nbTriP;
            identical = statusEq && triInv && connEq && (nPtsOurs == nPtsOff)
                        && posEq && velEq && restEq;
        }
        else if (mode == 1)
        {
            const bool oursRejected = o.ran && o.counts[2] == -1 && o.counts[1] == 0;
            const bool offRejected  = f.ran && !f.ok && nPtsOff == 0 && nbTriF == nbTriP;
            identical = oursRejected && offRejected && connEq;
        }
        else if (mode == 2)
        {
            const bool oursGated = !o.ran && o.counts[0] == 0 && o.counts[1] == 0 && o.counts[2] == 0;
            const bool offNoop   = f.ran && f.ok && nPtsOff == 0 && nbTriF == nbTriP;
            identical = oursGated && offNoop && connEq;
        }
        else // mode 3: ours-only (the graze flag)
        {
            const bool oursGraze = o.ran && o.counts[0] == 0 && o.counts[1] == 0 && o.counts[2] == -2;
            identical = oursGraze && connEq;
        }

        // the report
        if (mode != 3)
        {
            printf("[stage13-test]   official: ran=%d ok=%d new_points=%d reachBorder=%d"
                   " | delta pts %+d tris %+d\n",
                   (int)f.ran, (int)f.ok, f.newPts, (int)f.reachBorder,
                   nPtsOff, nbTriF - nbTriP);
        }
        printf("[stage13-test]   ours: ran=%d counts=[tris=%d newV=%d status=%d] ms=%.3f\n",
               (int)o.ran, o.counts[0], o.counts[1], o.counts[2], o.ms);
        printf("[stage13-test]   connectivity multiset equal: %s (ours %d tris vs %d)\n",
               connEq ? "YES" : "NO", nTriOurs, nbTriF);
        if (!connEq)
        {
            const auto oursMs = triMultiset(connOurs, nTriOurs);
            const auto theirsMs = triMultiset(connOff, nbTriF);
            auto itO = oursMs.begin(); auto itT = theirsMs.begin();
            int printed = 0;
            printf("[stage13-test]   conn-diff (ours-only | official-only):\n");
            while ((itO != oursMs.end() || itT != theirsMs.end()) && printed < 6)
            {
                if (itT == theirsMs.end() || (itO != oursMs.end() && *itO < *itT))
                { printf("    ours-only  (%d,%d,%d)\n", (*itO)[0], (*itO)[1], (*itO)[2]); ++itO; ++printed; }
                else if (itO == oursMs.end() || *itT < *itO)
                { printf("    off-only   (%d,%d,%d)\n", (*itT)[0], (*itT)[1], (*itT)[2]); ++itT; ++printed; }
                else { ++itO; ++itT; }
            }
        }
        if (mode == 0)
        {
            printf("[stage13-test]   new points: ours %d vs official %d\n", nPtsOurs, nPtsOff);
            printf("[stage13-test]   new positions bitwise equal: %s (n=%d, bitdiffs=%d, max|diff|=%.3g)\n",
                   posEq ? "YES" : "NO", nPtsOurs, posBits, posMax);
            printf("[stage13-test]   new velocities bitwise equal: %s (bitdiffs=%d, max|diff|=%.3g)\n",
                   velEq ? "YES" : "NO", velBits, velMax);
            printf("[stage13-test]   new rest bitwise equal: %s (bitdiffs=%d, max|diff|=%.3g)\n",
                   restEq ? "YES" : "NO", restBits, restMax);
        }
        printf("[stage13-test]   >>> %s: %s <<<\n\n", name, identical ? "IDENTICAL" : "MISMATCH");
        if (!identical) ++failures;
        return identical;
    };

    // ========================================================================
    // C1: the interior chain - the scenario-C strip (4 crossings + TRIANGLE
    // end), plus the derived variants that reuse the SAME post-split state:
    // the erasures (C5a/b/c), the graze flag (C6) and the failure chains (C7).
    // ========================================================================
    printf("[stage13-test] ---- C1: interior chain (scenario-C strip) + derived variants ----\n");
    {
        int pa = -1;
        std::vector<int> verts, tris;
        std::vector<EdgeID> edges;
        const float barys[4] = { 0.41f, 0.23f, 0.66f, 0.52f };
        if (!findStrip(4, 10000, pa, verts, edges, tris))
        {
            printf("[stage13-test] C1 SKIPPED (no interior strip found)\n");
            ++skipped;
        }
        else
        {
            printf("[stage13-test] C1 strip: pa=%d, tris T0..T4 =", pa);
            for (auto t : tris) printf(" %d", t);
            printf("\n");
            std::vector<S13Elem> spec;
            spec.push_back({ 0, pa, 0.f, 0.f, 0.f });
            for (int i = 0; i < 4; ++i)
            {
                // the C.4 normalization: the walk bary -> the container edge
                // orientation (b from the edge's v0)
                const EdgeID eid = m_triangleTopology->getEdgeIndex(verts[(size_t)i], verts[(size_t)i + 1]);
                const auto& eN = m_triangleTopology->getEdge(eid);
                const double b = ((PointID)eN[0] == (PointID)verts[(size_t)i])
                                 ? (double)barys[i] : 1.0 - (double)barys[i];
                spec.push_back({ 1, (int)eid, (float)b, 0.f, 0.f });
            }
            spec.push_back({ 2, tris[4], 0.5f, 0.25f, 0.25f });
            sofa::type::vector<EdgeID> newEdges;
            const int splitRes = officialSplit13(spec, newEdges);
            snapshotP(newEdges);
            printf("[stage13-test] C1 official split: result=%d (%zu new_edges)"
                   " | post-split P1: pts=%d (+%d) tris=%d (+%d)\n",
                   splitRes, newEdges.size(), nbPtsP, nbPtsP - numVtx0, nbTriP, nbTriP - numTri0);
            if (splitRes <= 0 || chainPairs.empty())
            {
                printf("[stage13-test] C1 SKIPPED (the official split produced no chain)\n");
                ++skipped;
            }
            else
            {
                printf("[stage13-test] C1 chain (%d pairs):", (int)chainPairs.size());
                for (const auto& p : chainPairs) printf(" (%d,%d)", p[0], p[1]);
                printf("\n");

                // base: the full chain, no erasures
                Ours13 o = runOurs13(chainPairs, false, false);
                Off13  f = runOfficial13(chainPairs, false, false);
                compare13("C1 base", o, f, 0);

                // C5a: rmFirstEdge (their erase(begin)) - the chain loses the
                // first pair: ours offsets the base by 3 ints, the official
                // erases new_edges.begin()
                o = runOurs13(chainPairs, true, false);
                f = runOfficial13(chainPairs, true, false);
                compare13("C5a rmFirst", o, f, 0);

                // C5b: rmLastEdge (their pop_back)
                o = runOurs13(chainPairs, false, true);
                f = runOfficial13(chainPairs, false, true);
                compare13("C5b rmLast", o, f, 0);

                // C5c: both erasures
                o = runOurs13(chainPairs, true, true);
                f = runOfficial13(chainPairs, true, true);
                compare13("C5c rmFirst+rmLast", o, f, 0);

                // C6: the graze flag on pair 1 - OURS ONLY (the march's skip
                // decision; the official never receives a graze pair, so the
                // check is self-consistency: status -2, nothing written)
                {
                    auto pairsG = chainPairs;
                    pairsG[1][2] = 1;
                    Ours13 og = runOurs13(pairsG, false, false);
                    Off13  fg;
                    compare13("C6 graze-pair1 (ours only)", og, fg, 3);
                }

                // C7a: a DISCONNECTED chain (the first and last pairs share no
                // vertex) - both sides must reject BEFORE mutating
                if (chainPairs.size() >= 2)
                {
                    const auto& p0 = chainPairs.front();
                    const auto& pN = chainPairs.back();
                    const bool disjoint = p0[0] != pN[0] && p0[0] != pN[1]
                                          && p0[1] != pN[0] && p0[1] != pN[1];
                    if (disjoint)
                    {
                        std::vector<std::array<int,3>> pairsD{ p0, pN };
                        Ours13 o7 = runOurs13(pairsD, false, false);
                        Off13  f7 = runOfficial13(pairsD, false, false);
                        compare13("C7a disconnected", o7, f7, 1);
                    }
                    else
                    {
                        printf("[stage13-test] C7a SKIPPED (chain ends share a vertex)\n");
                        ++skipped;
                    }
                }

                // C7b: a 1-triangle (border) chain edge - both sides must
                // reject ("exactly 2 triangles" / no neighbour across)
                {
                    EdgeID borderE = BaseMeshTopology::InvalidID;
                    const int nE = (int)m_triangleTopology->getNbEdges();
                    for (int ei = 0; ei < nE && borderE == BaseMeshTopology::InvalidID; ++ei)
                        if ((int)m_triangleTopology->getTrianglesAroundEdge(ei).size() == 1)
                            borderE = (EdgeID)ei;
                    if (borderE == BaseMeshTopology::InvalidID)
                    {
                        printf("[stage13-test] C7b SKIPPED (no border edge on P1)\n");
                        ++skipped;
                    }
                    else
                    {
                        const auto& eB = m_triangleTopology->getEdge(borderE);
                        std::vector<std::array<int,3>> pairsB{
                            std::array<int,3>{ (int)eB[0], (int)eB[1], 0 } };
                        Ours13 o7 = runOurs13(pairsB, false, false);
                        Off13  f7 = runOfficial13(pairsB, false, false);
                        compare13("C7b border 1-pair", o7, f7, 1);
                    }
                }
            }
        }
        restorePristine();
    }

    // ========================================================================
    // C2: the single-pair chain ([EDGE][TRIANGLE] path -> 2 new points -> 1
    // new_edge: NO interior chain vertex - both sides must succeed as a no-op)
    // + C8: both erasures on that 1-pair chain -> an EMPTY chain (ours gates,
    // the official no-ops on the empty list; both leave the split state).
    // ========================================================================
    printf("[stage13-test] ---- C2: single-pair chain + C8 empty-after-erasure ----\n");
    {
        int e2 = -1, tEnd2 = -1;
        {
            const int numTriNow = (int)m_triangleTopology->getNbTriangles();
            const auto& trisW = m_triangleTopology->getTriangles();
            for (int off = 0; off < numTriNow && e2 < 0; ++off)
            {
                const int t = (numTriNow / 2 + 20000 + off) % numTriNow;
                const auto& tri = trisW[t];
                for (int c = 0; c < 3 && e2 < 0; ++c)
                {
                    const EdgeID ec = m_triangleTopology->getEdgeIndex(tri[c], tri[(c+1)%3]);
                    if (ec == BaseMeshTopology::InvalidID) continue;
                    const auto& shell = m_triangleTopology->getTrianglesAroundEdge(ec);
                    if (shell.size() != 2) continue;
                    e2 = (int)ec;
                    tEnd2 = (int)shell[1];
                }
            }
        }
        if (e2 < 0)
        {
            printf("[stage13-test] C2 SKIPPED (no interior edge found)\n");
            ++skipped;
        }
        else
        {
            std::vector<S13Elem> spec{ { 1, e2, 0.5f, 0.f, 0.f },
                                       { 2, tEnd2, 0.5f, 0.25f, 0.25f } };
            sofa::type::vector<EdgeID> newEdges;
            const int splitRes = officialSplit13(spec, newEdges);
            snapshotP(newEdges);
            printf("[stage13-test] C2 official split: result=%d (%zu new_edges)"
                   " | post-split P2: pts=%d (+%d) tris=%d (+%d)\n",
                   splitRes, newEdges.size(), nbPtsP, nbPtsP - numVtx0, nbTriP, nbTriP - numTri0);
            if (splitRes <= 0 || chainPairs.empty())
            {
                printf("[stage13-test] C2 SKIPPED (the official split produced no chain)\n");
                ++skipped;
            }
            else
            {
                printf("[stage13-test] C2 chain (%d pairs):", (int)chainPairs.size());
                for (const auto& p : chainPairs) printf(" (%d,%d)", p[0], p[1]);
                printf("\n");

                Ours13 o = runOurs13(chainPairs, false, false);
                Off13  f = runOfficial13(chainPairs, false, false);
                compare13("C2 base (1 pair)", o, f, 0);

                // C8: both erasures on the 1-pair chain -> effPairs = -1: ours
                // gates (no kernel, counts all zero - the production verdict-(b)
                // semantics); the official's new_edges erase to EMPTY and
                // InciseAlongEdgeList returns true with no mutation. Both leave
                // the split state untouched.
                o = runOurs13(chainPairs, true, true);
                f = runOfficial13(chainPairs, true, true);
                compare13("C8 empty-after-erasure", o, f, 2);
            }
        }
        restorePristine();
    }

    // ========================================================================
    // C3: the bent chain - 6 crossings with alternating barys (the crack line
    // bends sharply at every new point; a longer s_init and more rotation
    // iterations than C1).
    // ========================================================================
    printf("[stage13-test] ---- C3: bent chain (6 crossings, alternating barys) ----\n");
    {
        int pa = -1;
        std::vector<int> verts, tris;
        std::vector<EdgeID> edges;
        const float barys[6] = { 0.2f, 0.8f, 0.15f, 0.85f, 0.3f, 0.7f };
        if (!findStrip(6, 30000, pa, verts, edges, tris))
        {
            printf("[stage13-test] C3 SKIPPED (no interior strip found)\n");
            ++skipped;
        }
        else
        {
            printf("[stage13-test] C3 strip: pa=%d, tris T0..T6 =", pa);
            for (auto t : tris) printf(" %d", t);
            printf("\n");
            std::vector<S13Elem> spec;
            spec.push_back({ 0, pa, 0.f, 0.f, 0.f });
            for (int i = 0; i < 6; ++i)
            {
                const EdgeID eid = m_triangleTopology->getEdgeIndex(verts[(size_t)i], verts[(size_t)i + 1]);
                const auto& eN = m_triangleTopology->getEdge(eid);
                const double b = ((PointID)eN[0] == (PointID)verts[(size_t)i])
                                 ? (double)barys[i] : 1.0 - (double)barys[i];
                spec.push_back({ 1, (int)eid, (float)b, 0.f, 0.f });
            }
            spec.push_back({ 2, tris[6], 0.5f, 0.25f, 0.25f });
            sofa::type::vector<EdgeID> newEdges;
            const int splitRes = officialSplit13(spec, newEdges);
            snapshotP(newEdges);
            printf("[stage13-test] C3 official split: result=%d (%zu new_edges)"
                   " | post-split P3: pts=%d (+%d) tris=%d (+%d)\n",
                   splitRes, newEdges.size(), nbPtsP, nbPtsP - numVtx0, nbTriP, nbTriP - numTri0);
            if (splitRes <= 0 || chainPairs.empty())
            {
                printf("[stage13-test] C3 SKIPPED (the official split produced no chain)\n");
                ++skipped;
            }
            else
            {
                printf("[stage13-test] C3 chain (%d pairs):", (int)chainPairs.size());
                for (const auto& p : chainPairs) printf(" (%d,%d)", p[0], p[1]);
                printf("\n");
                Ours13 o = runOurs13(chainPairs, false, false);
                Off13  f = runOfficial13(chainPairs, false, false);
                compare13("C3 bent", o, f, 0);
            }
        }
        restorePristine();
    }

    // ========================================================================
    // C4: the border-end chain - [POINT pa][3 EDGEs inward][POINT pv] with pv
    // a BORDER vertex: the split's crack line ends at the existing pv, so the
    // chain's last vertex sits on the border -> the endBorder branch (the
    // END rotation walk + the BORDER VERTEX ITSELF is duplicated).
    // ========================================================================
    printf("[stage13-test] ---- C4: border-end chain (the endBorder branch) ----\n");
    {
        int pv = -1;
        std::vector<int> walkV;
        const auto& trisW = m_triangleTopology->getTriangles();
        for (int ei = 0; ei < (int)m_triangleTopology->getNbEdges() && pv < 0; ++ei)
        {
            const auto& shellB = m_triangleTopology->getTrianglesAroundEdge(ei);
            if (shellB.size() != 1) continue;
            const auto& eB = m_triangleTopology->getEdge(ei);
            const int tOnly = (int)shellB[0];
            for (int which = 0; which < 2 && pv < 0; ++which)
            {
                const int pvTry = (int)eB[which];
                const auto& tE = trisW[tOnly];
                int e1 = -1, w1 = -1;
                for (int c = 0; c < 3 && e1 < 0; ++c)
                {
                    const EdgeID ec = m_triangleTopology->getEdgeIndex(tE[c], tE[(c+1)%3]);
                    if (ec == BaseMeshTopology::InvalidID || ec == (EdgeID)ei) continue;
                    if (tE[c] != pvTry && tE[(c+1)%3] != pvTry) continue;
                    if ((int)m_triangleTopology->getTrianglesAroundEdge(ec).size() != 2) continue;
                    e1 = (int)ec;
                    w1 = (tE[c] == pvTry) ? (int)tE[(c+1)%3] : (int)tE[c];
                }
                if (e1 < 0) continue;
                std::vector<int> ws{ pvTry, w1 };
                int eCur = e1, tCur = tOnly;
                bool ok = true;
                for (int hop = 2; hop <= 3 && ok; ++hop)
                {
                    const auto& shell = m_triangleTopology->getTrianglesAroundEdge(eCur);
                    int tN = -1;
                    for (auto s : shell) if ((int)s != tCur) tN = (int)s;
                    if (tN < 0) { ok = false; break; }
                    const auto& tn = trisW[tN];
                    int en = -1, wn = -1;
                    for (int c = 0; c < 3 && en < 0; ++c)
                    {
                        const EdgeID ec = m_triangleTopology->getEdgeIndex(tn[c], tn[(c+1)%3]);
                        if (ec == BaseMeshTopology::InvalidID || ec == (EdgeID)eCur) continue;
                        if (tn[c] != ws.back() && tn[(c+1)%3] != ws.back()) continue;
                        if ((int)m_triangleTopology->getTrianglesAroundEdge(ec).size() != 2) continue;
                        en = (int)ec;
                        wn = (tn[c] == ws.back()) ? (int)tn[(c+1)%3] : (int)tn[c];
                    }
                    if (en < 0) { ok = false; break; }
                    ws.push_back(wn);
                    eCur = en;
                    tCur = tN;
                }
                if (ok) { pv = pvTry; walkV = ws; }
            }
        }
        if (pv < 0)
        {
            printf("[stage13-test] C4 SKIPPED (no border walk found)\n");
            ++skipped;
        }
        else
        {
            printf("[stage13-test] C4 border walk: pv=%d -> w1=%d -> w2=%d -> pa=%d\n",
                   walkV[0], walkV[1], walkV[2], walkV[3]);
            // the path REVERSED: [POINT pa][EDGE pa-w2][EDGE w2-w1][EDGE w1-pv][POINT pv]
            std::vector<S13Elem> spec;
            spec.push_back({ 0, walkV[3], 0.f, 0.f, 0.f });
            for (int i = 3; i >= 1; --i)
            {
                const EdgeID eid = m_triangleTopology->getEdgeIndex(walkV[(size_t)i], walkV[(size_t)i - 1]);
                spec.push_back({ 1, (int)eid, 0.5f, 0.f, 0.f });
            }
            spec.push_back({ 0, walkV[0], 0.f, 0.f, 0.f });
            sofa::type::vector<EdgeID> newEdges;
            const int splitRes = officialSplit13(spec, newEdges);
            snapshotP(newEdges);
            printf("[stage13-test] C4 official split: result=%d (%zu new_edges)"
                   " | post-split P4: pts=%d (+%d) tris=%d (+%d)\n",
                   splitRes, newEdges.size(), nbPtsP, nbPtsP - numVtx0, nbTriP, nbTriP - numTri0);
            if (splitRes <= 0 || chainPairs.empty())
            {
                printf("[stage13-test] C4 SKIPPED (the official split produced no chain)\n");
                ++skipped;
            }
            else
            {
                printf("[stage13-test] C4 chain (%d pairs):", (int)chainPairs.size());
                for (const auto& p : chainPairs) printf(" (%d,%d)", p[0], p[1]);
                printf("\n");
                Ours13 o = runOurs13(chainPairs, false, false);
                Off13  f = runOfficial13(chainPairs, false, false);
                // the official's post-split P4 carries a 3-triangle shell on the
                // chain's FIRST edge (the crack mouth at the border sliver) - its
                // L4582 shell check refuses BEFORE any mutation, so this is a
                // both-fail comparison: ours must reject with status -1 and an
                // untouched d_connStage, the official with ok=false.
                compare13("C4 border-end", o, f, 1);
            }
        }
        restorePristine();
    }

    printf("[stage13-test] VERDICT: %d/%d case variants identical (%d skipped)\n",
           cases - failures, cases, skipped);
    printf("[stage13-test] %s: tested code = the SHARED runIncise13OnDevice (the exact member"
           " splitAlongPathOnGPU calls)\n[stage13-test] vs the REAL official"
           " TriangleSetGeometryAlgorithms::InciseAlongEdgeList on the same chains.\n",
           (failures == 0 && cases > 0) ? "PASS" : "FAIL");
    fflush(stdout);
}


template <class DataTypes>
void CudaTearingEngine<DataTypes>::reinit()
{
    m_femForceField = this->getContext()->template get<TriangularFEMForceFieldOptim<DataTypes>>();
    m_triangleTopology = this->getContext()->template get<sofa::component::topology::container::dynamic::CudaTriangleSetTopologyContainer>();
    resolveOfficialParams();
}


// ============================================================================
// DETERMINISM CHECK (the professor's stage-by-stage localization method)
// Gated by the env var SOFA_TEARING_DET_CHECK=1 (off by default: zero cost in
// normal runs). Each pipeline stage's device buffer is hashed (FNV-1a) and
// printed once per frame; running the same scene twice and diffing the [det]
// lines localizes the FIRST stage whose output diverges between runs.
// ============================================================================
namespace
{
    inline unsigned int fnv1aHash(const void* data, size_t bytes)
    {
        unsigned int h = 2166136261u;
        const unsigned char* p = (const unsigned char*)data;
        for (size_t i = 0; i < bytes; ++i) { h ^= (unsigned int)p[i]; h *= 16777619u; }
        return h;
    }
    inline bool detCheckEnabled()
    {
        static const bool on = [](){
            const char* e = getenv("SOFA_TEARING_DET_CHECK");
            return (e != nullptr && e[0] == '1');
        }();
        return on;
    }
    // PROFILING: print the per-kernel GPU profile block EVERY frame (not only on
    // tear/topology frames) - for per-kernel profiling runs. Env-gated, zero cost
    // when unset.
    inline bool profileEveryFrameEnabled()
    {
        static const bool on = [](){
            const char* e = getenv("SOFA_TEARING_PROFILE_EVERY_FRAME");
            return (e != nullptr && e[0] == '1');
        }();
        return on;
    }
    inline void detCheckHash(const char* stage, const void* devPtr, size_t bytes, long frame)
    {
        if (!detCheckEnabled() || !devPtr || bytes == 0) return;
        static std::vector<unsigned char> buf;
        buf.resize(bytes);
        cudaMemcpy(buf.data(), devPtr, bytes, cudaMemcpyDeviceToHost);
        printf("[det] f=%ld st=%-9s h=%08x\n", frame, stage, fnv1aHash(buf.data(), bytes));
        fflush(stdout);
    }
    // SYNC-PROBE BISECTION (retired): the no-audit fast regime was suspected of
    // stalling tearing at 3 tears. Full-device syncs and pure host delays at
    // every phase boundary did NOT change behavior, and the commit trace +
    // det-check hashes then proved the fast regime's trajectory is bit-identical
    // to the certified one. Root cause of the phantom: the TEARING PROFILE
    // summary prints on a 10s WALL-CLOCK cadence, so a fast (~2.5s) run only
    // ever prints its ~2s mid-run snapshot. The probes are gone; the commit
    // trace (ctTrace, SOFA_TEARING_COMMIT_TRACE=1) is kept - buffered in memory,
    // flushed every 64 lines / at exit, zero cost when unset.
    // COMMIT TRACE (temporary instrumentation, env-gated
    // SOFA_TEARING_COMMIT_TRACE=1): the no-audit fast regime stops committing
    // tears while its device trajectory (det-check hashes) stays bit-identical
    // to the certified regime - the divergence is purely in the host commit
    // path. This trace records every commit decision (pending set, AnimateEnd
    // entry, tearApproved, the gpuTopo gate branch, splitAlongPathOnGPU's
    // return reasons) into a memory buffer flushed every 64 lines and at
    // process exit - per-frame I/O ~zero, so it does not slow the host into
    // the certified regime.
    struct CommitTraceHolder
    {
        std::string buf;
        int lines = 0;
        ~CommitTraceHolder()
        {
            if (!buf.empty())
            {
                printf("[commit-trace]\n%s", buf.c_str());
                fflush(stdout);
            }
        }
    };
    inline CommitTraceHolder& commitTraceHolder()
    {
        static CommitTraceHolder h;
        return h;
    }
    inline bool commitTraceEnabled()
    {
        static const bool on = [](){
            const char* e = getenv("SOFA_TEARING_COMMIT_TRACE");
            return (e != nullptr && e[0] == '1');
        }();
        return on;
    }
    inline void ctTrace(const char* fmt, ...)
    {
        if (!commitTraceEnabled()) return;
        char line[256];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(line, sizeof(line), fmt, ap);
        va_end(ap);
        auto& h = commitTraceHolder();
        h.buf += line;
        h.buf += '\n';
        if (++h.lines >= 64)
        {
            printf("[commit-trace]\n%s", h.buf.c_str());
            fflush(stdout);
            h.buf.clear();
            h.lines = 0;
        }
    }
    inline int tearingSyncProbeId()
    {
        static const int id = [](){
            const char* e = getenv("SOFA_TEARING_SYNC_PROBE");
            return e ? atoi(e) : 0;
        }();
        return id;
    }
}

// ============================================================================
// ============================================================================
// STAGE VERIFICATION HARNESS (device vs host, cumulative)
// ----------------------------------------------------------------------------
// Every stage that has BOTH a host reference implementation and a device
// implementation is compared per event. Counters are cumulative for the whole
// run and printed in the [STAGE-VERIFY] report at teardown, so a divergence is
// reported once, with counts, instead of surfacing later as a tear-count change.
//
//   SOFA_TEARING_STAGE_VERIFY=1   enable every gate (host replica runs on EVERY
//                                 event and is compared; the production path is
//                                 otherwise unchanged - zero cost when unset)
//   SOFA_CUDA_PICKVERIFY=1        K4+K5a pick only
//   SOFA_CUDA_MARCH_VERIFY=1      march (grid start + full scan) only
//   SOFA_CUDA_CHAIN_VERIFY=1      adjacency cache only
//
// A mismatch on the pick or march gate latches that stage's permanent host
// fallback, so a wrong result cannot be produced silently.
// ============================================================================
namespace
{
struct TearingStageVerify
{
    const char* name;
    long checked    = 0;
    long mismatched = 0;
    bool  latched   = false;
};

inline TearingStageVerify& verifyPick()  { static TearingStageVerify v{ "K4+K5a pick (seed vtx + dir + pos)" }; return v; }
inline TearingStageVerify& verifyChain() { static TearingStageVerify v{ "adjacency cache (corners + edges)" }; return v; }
inline TearingStageVerify& verifyEndpoints() { static TearingStageVerify v{ "computeEndPoints (Losange: 6 floats + ok)" }; return v; }
inline TearingStageVerify& verifyMarchChain() { static TearingStageVerify v{ "march chain (device walk vs host march)" }; return v; }
inline TearingStageVerify& verifyChainAdapt() { static TearingStageVerify v{ "stage 6 chain (device edge pairs vs host)" }; return v; }
// ---- stages 1 and 2: device-vs-host, BIT-EXACT ----
// These two rows come from the stage audit's bit-exact A/B (accumulated in the
// shared TearingBenchTotals, so the .cu can publish them), NOT from a
// tolerance metric: the per-triangle max principal stress is compared bit for
// bit against a host eigensolve on the SAME TriangleState input, and the
// selected max-stress triangle index against the host's argmax. The audit is
// default-on, so these rows populate without any env var; 0 checks means the
// audit did not run (SOFA_TEARING_STAGE_AUDIT=0 or AUDIT_CALL=0).
inline void printStage12VerifyRows(TearingStageVerify& s1, TearingStageVerify& s1d,
                                   TearingStageVerify& s2, TearingStageVerify& s45)
{
    const auto& TB = sofa::component::tearing::tearingBenchTotals();
    s1.checked = TB.stage1Checked;       s1.mismatched = TB.stage1Mismatched;       s1.latched = TB.stage1Latched;
    s1d.checked = TB.stage1DirChecked;   s1d.mismatched = TB.stage1DirMismatched;   s1d.latched = TB.stage1Latched;
    s2.checked = TB.stage2Checked;       s2.mismatched = TB.stage2Mismatched;       s2.latched = TB.stage2Latched;
    s45.checked = TB.stage45Checked;     s45.mismatched = TB.stage45Mismatched;     s45.latched = TB.stage45Latched;
}

inline bool stageVerifyAllEnabled()
{
    static const bool on = [](){ const char* e = getenv("SOFA_TEARING_STAGE_VERIFY");
                                 return (e != nullptr && e[0] == '1'); }();
    return on;
}

// ============================================================================
// THE ONE HOST-MARCH LATCH. Set permanently by a march-chain A/B mismatch so a
// wrong device walk can never ship (the same pattern as m_endpointsHostLatch).
// Seeded by SOFA_CUDA_MARCHCHAIN_HOST so a run can force the reference on for
// the whole scene. Function-local static for the same ODR/init-order reason the
// other registries use.
// ============================================================================
inline bool& tearingMarchChainHostLatch()
{
    static bool latch = (getenv("SOFA_CUDA_MARCHCHAIN_HOST") != nullptr);
    return latch;
}

// ============================================================================
// THE ONE DEFINITION OF THE HOST-MARCH VERIFICATION GATE.
// True only while the A/B reference is supposed to RUN. Used at two places:
//   (a) the march's adjacency/grid cache maintenance - whose ONLY consumers
//       are the host march and the grid-vs-scan A/B (the device march reads
//       d_triangleConnectivity / d_triangleNeighbors / d_vtxTri), and
//   (b) the host march itself.
// Both must agree exactly, or one side would run against a cache the other
// never built. Keeping the expression in ONE function makes that structural.
// m_pendingEndOk is part of the gate on purpose: with fractureMaxLength == 0
// the official plugin early-returns out of computeFracturePath when stage 4
// fails (TearingEngine.inl L126-131), so neither march may run then.
// ============================================================================
inline bool tearingHostMarchGate(bool stage4Ok, long checks)
{
    return stage4Ok
        && (tearingMarchChainHostLatch() || (checks < 8)
            || (getenv("SOFA_CUDA_MARCH_VERIFY") != nullptr));
}

inline void printStageVerifyReport()
{
    // Publish the stages 1/2/5 rows from the shared registry before printing.
    static TearingStageVerify vS1 { "stage 1 stress (max principal, BIT-EXACT)" };
    static TearingStageVerify vS1d{ "stage 1 stress (principal direction, BIT)" };
    static TearingStageVerify vS2 { "stage 2 threshold filter (argmax tri)" };
    static TearingStageVerify vS45{ "their 4 triangles-to-ignore (BIT)" };
    static TearingStageVerify vS5 { "their 5 processTjunction (admit rule)" };
    {
        const auto& TB = sofa::component::tearing::tearingBenchTotals();
        vS1.checked = TB.stage1Checked;     vS1.mismatched = TB.stage1Mismatched;     vS1.latched = TB.stage1Latched;
        vS1d.checked = TB.stage1DirChecked; vS1d.mismatched = TB.stage1DirMismatched; vS1d.latched = TB.stage1Latched;
        vS2.checked = TB.stage2Checked;     vS2.mismatched = TB.stage2Mismatched;     vS2.latched = TB.stage2Latched;
        vS45.checked = TB.stage45Checked;   vS45.mismatched = TB.stage45Mismatched;   vS45.latched = TB.stage45Latched;
        vS5.checked = TB.stage5Checked;     vS5.mismatched = TB.stage5Mismatched;
    }
    const TearingStageVerify* all[] = { &vS1, &vS1d, &vS2, &vS45, &vS5, &verifyPick(), &verifyChain(), &verifyEndpoints(), &verifyMarchChain(), &verifyChainAdapt() };
    long totC = 0, totM = 0;
    for (const TearingStageVerify* v : all)
    {
        totC += v->checked;
        totM += v->mismatched;
        fprintf(stderr, "  %-38s %9ld %9ld   %s\n", v->name, v->checked, v->mismatched,
                (v->mismatched > 0 || v->latched) ? "*** DIVERGED -> host fallback latched ***"
                : (v->checked == 0 ? "not checked" : "identical"));
    }
    fprintf(stderr, "  %-38s %9ld %9ld   %s\n", "TOTAL", totC, totM,
            (totM > 0 ? "*** AT LEAST ONE STAGE DIVERGED ***"
             : (totC == 0 ? "NO STAGES CHECKED" : "ALL CHECKED STAGES IDENTICAL")));
    fprintf(stderr, "  gates: SOFA_TEARING_STAGE_VERIFY=1 | SOFA_CUDA_PICKVERIFY | SOFA_CUDA_MARCH_VERIFY | SOFA_CUDA_CHAIN_VERIFY\n");
    fprintf(stderr, "================================================================\n\n");
    fflush(stderr);
}
} // anonymous namespace


template <class DataTypes>
bool CudaTearingEngine<DataTypes>::runGPUPhase1(const DataVecCoord& x, const DataVecDeriv& /*v*/)
{
    if (!enableTearing.getValue())
    {
        return false;
    }
    if (!m_femForceField || !m_triangleTopology)
    {
        return false;
    }
    // Reset the per-frame transport accumulators HERE (top of the frame), NOT inside
    // the re-upload block: the re-upload only runs on topology-change frames, so a
    // reset there would let transport accumulate across frames and report nonsense.
    // Kernel times need no reset (overwritten by the CUDA-event timing each call).
    m_buffers.transport_d2h_ms = 0.0;
    m_buffers.transport_h2d_ms = 0.0;

    // ---- THEIR STAGE 5 (processTjunctionTriangle): ADMIT ----
    // BaseTearingEngine.inl L430-444. Rebuilt EVERY frame, exactly as their
    // doUpdate does (L173-182: clear, then computeTriangleToSkip, then
    // processTjunctionTriangle). The admission rule is theirs: a recorded pair
    // enters the ignore set iff its fracture number equals the CURRENT one, and
    // deduplicated with a find (an idempotent OR here). The set is NOT consumed
    // yet - the real consumer is their computeVertexByArea_WeightedAverage
    // (L456-465), our stage 7 - so this is an A/B-only stage for now and the
    // mesh state is unaffected (verified below).
    {
        const int curFracture = m_tearCount;
        m_triangleToSkip.clear();
        // THEIR doUpdate L168-182: the T-junction admission runs ONLY when
        // ignoreTriangles=true (their default, and ours).
        if (m_effIgnoreTriangles)
        for (const auto& pr : m_TjunctionTris)
        {
            if (pr.first != curFracture) continue;               // their L434
            if (std::find(m_triangleToSkip.begin(), m_triangleToSkip.end(), pr.second)
                != m_triangleToSkip.end()) continue;             // their L436 find
            m_triangleToSkip.push_back(pr.second);
        }
        const long nTj   = (long)m_TjunctionTris.size();
        const long nSkip = (long)m_triangleToSkip.size();
        auto& TB5 = sofa::component::tearing::tearingBenchTotals();
        if (nTj != TB5.stage5TriRecorded || nSkip != TB5.stage5SkipSize)
        {
            if (getenv("SOFA_TEARING_VERBOSE"))
            {
                printf("[stage5-tj] fracture=%d: recorded T-junctions=%ld, admitted to the"
                       " ignore set=%ld (their L434 rule: only the current fracture's)\n",
                       curFracture, nTj, nSkip);
                fflush(stdout);
            }
        }
        TB5.stage5TriRecorded = nTj;
        TB5.stage5SkipSize = nSkip;
        // A/B row: a host twin of the ADMISSION RULE, recomputed from the same
        // recorded list. It must be a pure function of the list and the fracture
        // counter, so any difference is a rule error, not noise.
        std::vector<int> twin;
        for (const auto& pr : m_TjunctionTris)
        {
            if (pr.first != curFracture) continue;
            if (std::find(twin.begin(), twin.end(), pr.second) != twin.end()) continue;
            twin.push_back(pr.second);
        }
        ++TB5.stage5Checked;
        if (twin == m_triangleToSkip) TB5.stage5Match = (long)twin.size();
        else ++TB5.stage5Mismatched;
    }

    // Read the FEM's triangle-state device pointer from the global registry (single
    // TU definition; set at the end of the FEM's addForce(), which runs before us in
    // scene order). NOTE: this must NOT be done via d_triangleState.getValue(), which
    // triggers a reentrant reinit() through the data dependency graph.
    m_cachedStress = (const sofa::gpu::cuda::TriangleState*)sofa::gpu::cuda::GetFEMTriangleStateDevicePtr();
    if (!m_cachedStress)
    {
        return false;
    }

    // Validate the pointer: after a scene reload the registry can hold a DANGLING
    // pointer (the previous scene's FEM was destroyed). Reading freed device memory
    // would poison the CUDA context. Detect and reset instead.
    // [OPT-P3] the validation runs ONLY when the pointer differs from the last
    // validated value (per-instantiation static): the pointer changes exactly
    // when the FEM re-allocates its state (topology-change frames, which
    // re-read it below) or across a scene reload - both revalidate. A steady
    // frame saves the cudaPointerGetAttributes driver round-trip.
    {
        static const sofa::gpu::cuda::TriangleState* s_lastValidated = nullptr;
        if (m_cachedStress != s_lastValidated)
        {
            cudaPointerAttributes attr;
            const cudaError_t pe = cudaPointerGetAttributes(&attr, m_cachedStress);
            const bool validDevicePtr = (pe == cudaSuccess)
                                        && (attr.type == cudaMemoryTypeDevice
                                            || attr.type == cudaMemoryTypeManaged);
            if (!validDevicePtr)
            {
                sofa::gpu::cuda::SetFEMTriangleStateDevicePtr(nullptr);
                m_cachedStress = nullptr;
                s_lastValidated = nullptr;
                return false;
            }
            s_lastValidated = m_cachedStress;
        }
    }

    if (!m_buffersAllocated)
    {
        const double rl0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        // RE-READ THE FEM'S DEVICE TRIANGLE-STATE POINTER.
        // The FEM's addForce() publishes d_triangleState's device address through
        // the global registry, and TriangularFEMForceFieldOptim::reinit() (which
        // BOTH the CPU incise path and commitGPUTopologyChange call after a
        // topology change) re-allocates that CudaVector - a NEW device address.
        // m_cachedStress is otherwise only read once, at construction, so from the
        // second tear onward K1 read the OLD (freed) buffer: the stress would be
        // stale/garbage for that whole frame. That is exactly the "first three
        // tears match, then drift" pattern the GPU route showed (10 tears/500
        // frames against the CPU's 25).
        // This block runs on the frame AFTER any topology change (an incise
        // clears m_buffersAllocated), so the pointer is refreshed exactly when it
        // moves and left untouched on every other frame.
        m_cachedStress = (const sofa::gpu::cuda::TriangleState*)sofa::gpu::cuda::GetFEMTriangleStateDevicePtr();
        if (!m_cachedStress) return false;

        // Re-upload after a topology change (CPU tear) or first frame.
        // The topology is stable here: the change happened during the previous frame.
        const auto& triangles = m_triangleTopology->getTriangles();
        m_numTriangles = static_cast<int>(triangles.size());
        m_numVertices  = static_cast<int>(this->getMState()->getSize());
        ctTrace("R0 f=%ld reupload: container nbTri=%d mstateSize=%d",
                (long)m_framesRun, m_numTriangles, m_numVertices);
        if (m_numTriangles <= 0)
        {
            return false;
        }

        // ---- OPT-26: THE GROW PATH (before the full realloc below) ----
        // When the GPU split commit itself maintained the device topology tables
        // (m_deviceTablesCurrent - set by the commitGPUTopologyChange tails) and the
        // growth fits the capacity reserved at allocation, growTearingBuffers brings
        // the buffers to the new counts IN PLACE (zeroing the entering tails - the
        // fresh-slot contract documented in the .cu): the free + realloc + O(mesh)
        // re-upload below is SKIPPED. The FEM pointer refresh above still ran (the
        // post-commit reinit() re-allocates the stress CudaVector, a new device
        // address). Measured on the skipped path: 23.6 ms/tear, 86% of it
        // uploadDeviceAdjacency - rebuilding what the commit's K9/P9 incremental
        // uploads had already written. Any non-GPU-commit topology mutation (the
        // literal/X-junction/incise tails) clears m_deviceTablesCurrent and lands
        // here on the full path exactly as before.
        bool opt26Grew = false;
        // SPLIT-HEADROOM INVARIANT (the S6-gate contract, CudaTearingEngine
        // splitAlongPathOnGPU L5838-5840): the next split event needs
        // numTriangles + 4*CRACK_MARCH_MAX_STEPS + 32 conn rows and
        // numVertices + 4*CRACK_MARCH_MAX_STEPS + 8 vertex slots. The capacity
        // was sized at ALLOCATION time (mesh0 + slack); every commit that grows
        // the mesh consumes the slack 1:1, so once the mesh has grown past the
        // original reserve the invariant is violated PERMANENTLY - the S6 gate
        // then refuses every subsequent GPU split (measured: tear 1 committed,
        // tears 2+ died at "S6 ret0: connTriCap=82081/82080" forever, all tear
        // events lost in the device-resident path). The certified runs never
        // saw this because host-side mutation paths forced full reallocs that
        // re-reserved the slack. When the invariant no longer holds, take the
        // full realloc path (it allocates at the CURRENT mesh + fresh slack)
        // instead of growing in place.
        const int s6ConnNeed  = m_numTriangles + 4 * CRACK_MARCH_MAX_STEPS + 32;
        const int s6VtxNeed   = m_numVertices  + 4 * CRACK_MARCH_MAX_STEPS + 8;
        const bool s6HeadroomOk = (s6ConnNeed <= m_buffers.numTrianglesMax)
                               && (s6VtxNeed  <= m_buffers.numVerticesMax);
        if (m_deviceTablesCurrent && s6HeadroomOk)
        {
            opt26Grew = sofa::gpu::cuda::growTearingBuffers(m_buffers, m_numTriangles, m_numVertices);
            m_deviceTablesCurrent = false;   // consumed either way
            if (opt26Grew)
            {
                ctTrace("R0g f=%ld grow-in-place to nbTri=%d mstateSize=%d (no realloc)",
                        (long)m_framesRun, m_numTriangles, m_numVertices);
                m_buffersAllocated = true;
                tearing_profile::add("cpu.phase1.realloc.grow", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - rl0);
            }
            else
            {
                ctTrace("R0g f=%ld grow-in-place REFUSED nbTri=%d - full realloc",
                        (long)m_framesRun, m_numTriangles);
            }
        }
        else if (m_deviceTablesCurrent)
        {
            m_deviceTablesCurrent = false;   // consumed: headroom exhausted
            ctTrace("R0h f=%ld split headroom exhausted (conn %d/%d vtx %d/%d) - full realloc re-reserves the slack",
                    (long)m_framesRun, s6ConnNeed, m_buffers.numTrianglesMax,
                    s6VtxNeed, m_buffers.numVerticesMax);
        }
        if (!opt26Grew)   // ---- FULL REALLOC PATH (unchanged; body indentation kept) ----
        {

        std::vector<int> hostTris(3 * m_numTriangles);
        for (int i = 0; i < m_numTriangles; ++i)
        {
            hostTris[3 * i]     = triangles[i][0];
            hostTris[3 * i + 1] = triangles[i][1];
            hostTris[3 * i + 2] = triangles[i][2];
        }
        // Kernel times are overwritten by the CUDA-event timing inside
        // runTearingPhase1_K1_K5; the transport accumulators are reset at the top
        // of runGPUPhase1 every frame.

        // Release the stale allocations BEFORE reallocating: allocateTearingBuffers
        // hands out NEW device pointers, so an upload done before it would land in the
        // old (leaked) buffers and leave the fresh ones with garbage indices — K3/K4
        // would then write out of bounds and corrupt neighbouring device memory.
        sofa::gpu::cuda::freeTearingBuffers(m_buffers);
        sofa::gpu::cuda::allocateTearingBuffers(m_buffers, m_numTriangles, m_numVertices, 0);
        tearing_profile::add("cpu.phase1.realloc.alloc", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - rl0);
        if (getenv("SOFA_TEARING_ADJ_DUMP"))
            printf("[adj-dump] REALLOC f=%ld tris=%d verts=%d\n",
                   (long)m_framesRun, m_numTriangles, m_numVertices);

        // Upload triangle connectivity with an EXPLICIT cudaMemcpy into the owned raw
        // device buffer (AFTER the reallocation). Using a SOFA CudaVector with
        // hostWrite()/deviceRead() relies on lazy host->device sync, which proved
        // unreliable here.
        {
            const auto tu0 = std::chrono::steady_clock::now();
            cudaMemcpy(m_buffers.d_triangleConnectivity, hostTris.data(),
                       hostTris.size() * sizeof(int), cudaMemcpyHostToDevice);
            m_buffers.transport_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tu0).count();
        }

        const double rl1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        uploadDeviceAdjacency(hostTris);
        tearing_profile::add("cpu.phase1.realloc.adj", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - rl1);

        // ---- PER-VERTEX CONTACT WEAKNESS (handed to CudaSphereContactForceField) ----
        // A split's new crossing points are carried by only 1-2 small crack-line
        // triangles: the stiff blade contact (contactStiffness per unit) overwhelms
        // their local cluster (~1/10 of a healthy vertex's restraint), so there is
        // NO balance point and the vertex is FLUNG along the contact direction -
        // the black garbage spikes at the crack (measured: rest x~0.3 -> pos
        // x~10.4). Physically the crack faces are TRACTION-FREE surfaces: scale
        // each vertex's contact by its share of total rest-triangle area, so weak
        // (crack-line) vertices get proportionally less contact while healthy
        // vertices keep the full wedge action. Measured effect: the weak vertex's
        // per-frame jump drops ~100x and stays bounded by the FEM's pull-back.
        //
        // CERTIFIED-SEMANTICS NOTE (OPT-18 archaeology, 2026-11-08): the GPU contact
        // kernel gained `vertexWeight` support in CudaSphereContactForceField.cu on
        // 10-01, but its .cu.obj was last compiled 09-24 (the CUDA custom-command
        // .depend files never rescan for non-generated-header edits), so EVERY
        // validated binary - certified included - ran the weight-less 09-24 kernel:
        // the engine computed, uploaded and attached this buffer and the kernel
        // silently ignored it. A --clean-first rebuild compiled the 10-01 source for
        // the first time, activating the weight and changing the physics (different
        // stress bytes from the knife-contact onset at f=10, first tear f=17/seed
        // 40098 instead of f=15/16 seed 40099/40100) - the whole det cascade
        // diverged. To keep bit-identity with the certified baseline the weight
        // stays DETACHED here (nullptr = full weight in the kernel = exactly the
        // behavior every validated run had). The O(mesh) rest-area recomputation
        // below is therefore dead work and is skipped as well; re-enabling the
        // feature requires a deliberate re-certification (det re-baseline + kc200).
        {
            if (m_contactFF)
                m_contactFF->setVertexContactWeight(nullptr);
        }

        m_buffersAllocated = true;
        tearing_profile::add("cpu.phase1.realloc", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - rl0);
        }   // ---- end of the OPT-26 full-realloc path (if (!opt26Grew)) ----
    }

    m_buffers.d_triangleState = m_cachedStress;
    m_buffers.d_triangleVertices = m_buffers.d_triangleConnectivity;

    // Vertex positions (device pointer) from the mechanical object.
    const VecCoord& xcoords = x.getValue();
    m_buffers.d_vertexPos = static_cast<const CudaVec3f*>(xcoords.deviceRead());

    const auto t0 = std::chrono::steady_clock::now();
    m_buffers.gpu_auditSelf_ms = 0.0;   // the audit's per-frame share (assigned on audited frames only)

    // DETERMINISM CHECK: the frame's INPUTS (positions after the previous solve,
    // the FEM's per-triangle stress) - the earliest observable stages.
    detCheckHash("x",        m_buffers.d_vertexPos,    (size_t)m_numVertices  * sizeof(CudaVec3f), m_framesRun);
    detCheckHash("femStress",m_buffers.d_triangleState,(size_t)m_numTriangles * sizeof(TriangleState), m_framesRun);


    // PER-KERNEL A/B BENCH (SOFA_TEARING_KBENCH=<frame>): on the gated frame,
    // time every kernel against a host implementation of the same semantics on
    // the same inputs ([K-BENCH] lines), then run the normal chain below -
    // which restores the live device state the bench's reps disturbed.
    {
        const char* kbEnv = getenv("SOFA_TEARING_KBENCH");
        if (kbEnv && kbEnv[0] && m_framesRun == atol(kbEnv)
            && m_buffersAllocated && m_numTriangles > 0)
        {
            sofa::gpu::cuda::runTearingBench_K1_K5(m_buffers,
                m_effRupture * (1.0f + TEAR_STRESS_MARGIN),
                m_effVertexMethod, 200);
        }
    }


    int h_triangleIndexToBreak = -1;
    {
        const double d0 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        sofa::gpu::cuda::runTearingPhase1_K1_K5(
            m_buffers, m_effRupture * (1.0f + TEAR_STRESS_MARGIN),
            m_effVertexMethod, 0, scoreSingleThread.getValue(),
            &h_triangleIndexToBreak);
        // PENDING detect share: merged when this period closes at the AnimateEnd
        // exit (gated so the first, unanchored period contributes nothing).
        // The ALWAYS-ON production accumulators below share the same anchor
        // gate; unlike the audit's pendDetect they do not need the audit.
        {
            const double dMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count() - d0;
            if (m_buffers.auditActive && m_buffers.auditHasPrev)
                m_buffers.pendDetect += dMs;
            if (m_buffers.auditHasPrev)
            {
                g_prodDetectTotalMs += dMs;
                if (dMs > g_prodDetectWorstMs)
                {
                    g_prodDetectWorstMs = dMs;
                    g_prodDetectWorstFrame = (long)m_framesRun;   // [WALL-METER] locate the worst frame
                }
                ++g_prodDetectFrames;
                g_prodLastDetectMs = dMs;   // [WALL-METER] consumed by a same-frame tear commit
            }
        }
    }

    // STAGE AUDIT: per-frame CPU-vs-GPU stage verification + the cumulative
    // profiling table on the terminal. DEFAULT-ON: no env var is needed (a
    // CMD-style `set X=1` inside PowerShell silently does nothing, which left
    // users with no log at all). Disable explicitly with
    // SOFA_TEARING_STAGE_AUDIT=0.
    {
        static const bool saDefault =
            [](){ const char* e = getenv("SOFA_TEARING_STAGE_AUDIT"); return !(e && e[0] == '0'); }();
        if (saDefault) m_buffers.auditActive = true;
    }
    if (m_buffers.auditActive && m_buffersAllocated && m_numTriangles > 0
        && m_triangleTopology)
    {
        static bool auditCallEnabled =
            [](){ const char* e = getenv("SOFA_TEARING_STAGE_AUDIT_CALL"); return !e || e[0] != '0'; }();
        // HEAVY-AUDIT SAMPLING: the audit's per-frame cost is 5 D2H snapshots of
        // the whole mesh + the host twins (measured 3.4 ms/frame at 20K, 17.5 at
        // 80K, 38 at 180K) - at lakh scales that flood dominates the frame and
        // its repeated multi-MB syncs are hostile to the driver. AUDIT_EVERY=N
        // runs the heavy audit every Nth frame; the averages still normalize by
        // the AUDITED frames (the summary divides by auditFrames, which only the
        // sampled frames increment), so the rows stay honest periodic samples.
        // Default 60 (sampled - OPT-4): one heavy audit per 60 frames (~1/s at
        // 60 fps, ~0.3 ms/frame amortized at 80K). The user's 1 ms/frame target
        // is unreachable with the every-frame snapshot (measured 17.5-22.6
        // ms/frame at 80K), and periodic sampling still verifies every stage
        // continuously over a run. SOFA_TEARING_STAGE_AUDIT_EVERY=1 restores
        // the exact every-frame audit; =N picks any cadence.
        static const long auditEvery =
            [](){ const char* e = getenv("SOFA_TEARING_STAGE_AUDIT_EVERY"); return e ? atol(e) : 60L; }();
        if (auditCallEnabled && (auditEvery <= 1 || (m_framesRun % auditEvery) == 0))
            sofa::gpu::cuda::runTearingStageAudit(m_buffers,
                m_effRupture * (1.0f + TEAR_STRESS_MARGIN),
                m_effVertexMethod, h_triangleIndexToBreak,
                (long)m_framesRun,
                (long)m_triangleTopology->getNbTriangles(),
                (long)m_triangleTopology->getNbPoints(),
                (long)m_triangleTopology->getNbEdges());


        // ---- THEIR STAGE 4: computeTriangleToSkip (device twin + host A/B) ----
        // ALLOCATION STRATEGY: the two buffers are allocated ONCE, lazily, here -
        // NOT in allocateTearingBuffers. Three attempts to put them in the
        // allocate/free cycle all perturbed the mesh (28 tears; then 40423 vs
        // 40431 twice), and the allocator trace proved the pre-existing pointers
        // move on EVERY cycle anyway, so there is no "identity" to preserve.
        // Allocating once here, at a different point in the frame, keeps them out
        // of the cycle entirely - and since they are A/B-only verification state,
        // holding them for the process lifetime is correct.
        {
            const int nT = (int)m_triangleTopology->getNbTriangles();
            if (nT > 0 && !m_buffers.d_ignoreFlag)
            {
                const size_t triCap  = (size_t)(nT + 512);
                const size_t vertCap = (size_t)(m_buffers.numVerticesMax > 0 ? m_buffers.numVerticesMax : 4096);
                cudaMalloc((void**)&m_buffers.d_ignoreFlag, triCap * sizeof(int));
                cudaMemset(m_buffers.d_ignoreFlag, 0, triCap * sizeof(int));
                cudaMalloc((void**)&m_buffers.d_fixedVerts, vertCap * sizeof(int));
                cudaMemset(m_buffers.d_fixedVerts, 0, vertCap * sizeof(int));
                if (getenv("SOFA_TEARING_VERBOSE"))
                {
                    printf("[stage4] lazy-allocated d_ignoreFlag (%zu ints) + d_fixedVerts (%zu ints)\n",
                           triCap, vertCap);
                    fflush(stdout);
                }
            }

            // The host twin: BaseTearingEngine.inl L390-427 - the vertices held by
            // every FixedProjectiveConstraint reachable UP the context, then every
            // triangle around each of them (deduplicated).
            std::vector<int> hostFixed;
            {
                using FixC = sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>;
                std::vector<FixC*> fixC;
                this->getContext()->template get<FixC>(&fixC,
                    sofa::core::objectmodel::BaseContext::SearchUp);
                for (FixC* compo : fixC)
                {
                    if (!compo) continue;
                    const auto& idx = compo->d_indices.getValue();
                    for (auto v : idx) hostFixed.push_back((int)v);
                }
            }

            // Host twin: the ignore set as a per-triangle flag.
            std::vector<int> hostFlag((size_t)std::max(1, nT), 0);
            int hostSet = 0;
            for (int v : hostFixed)
            {
                if (v < 0 || (std::size_t)v >= mstate->getSize()) continue;
                const auto& around = m_triangleTopology->getTrianglesAroundVertex((sofa::Index)v);
                for (auto t : around)
                    if (t >= 0 && t < (sofa::Index)nT)
                    {
                        if (!hostFlag[(size_t)t]) ++hostSet;
                        hostFlag[(size_t)t] = 1;
                    }
            }

            // Device: upload the fixed vertices, run the kernel, read back.
            const int nFixed = (int)hostFixed.size();
            m_buffers.numFixedVerts = nFixed;
            std::vector<int> devFlag((size_t)std::max(1, nT), 0);
            int devSet = 0;
            if (m_buffers.d_ignoreFlag && nT > 0)
                cudaMemset(m_buffers.d_ignoreFlag, 0, (size_t)nT * sizeof(int));
            if (nFixed > 0 && m_buffers.d_fixedVerts && m_buffers.d_ignoreFlag && nT > 0)
            {
                cudaMemcpy(m_buffers.d_fixedVerts, hostFixed.data(),
                           (size_t)nFixed * sizeof(int), cudaMemcpyHostToDevice);
                sofa::gpu::cuda::launchComputeTriangleToSkipKernel(
                    m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
                    m_buffers.d_fixedVerts, nFixed, nT, m_buffers.d_ignoreFlag);
                const cudaError_t kErr = cudaDeviceSynchronize();
                cudaMemcpy(devFlag.data(), m_buffers.d_ignoreFlag,
                           (size_t)nT * sizeof(int), cudaMemcpyDeviceToHost);
                for (int t = 0; t < nT; ++t) if (devFlag[(size_t)t]) ++devSet;
                if (getenv("SOFA_TEARING_VERBOSE"))
                {
                    printf("[stage4] frame=%ld fixedVerts=%d kernelErr=%s | host set=%d dev set=%d\n",
                           (long)m_framesRun, nFixed, cudaGetErrorString(kErr), hostSet, devSet);
                    fflush(stdout);
                }
            }

            // A/B + the overlap check that decides whether the port matters here:
            // does the ignore set ever contain THIS frame's candidate seed triangle?
            long mism = 0, ign = 0, seedInSet = 0;
            int firstMism = -1;
            for (int t = 0; t < nT; ++t)
            {
                if (hostFlag[(size_t)t] != devFlag[(size_t)t])
                {
                    ++mism;
                    if (firstMism < 0) firstMism = t;
                }
                if (hostFlag[(size_t)t]) ++ign;
            }
            if (h_triangleIndexToBreak >= 0 && h_triangleIndexToBreak < nT
                && hostFlag[(size_t)h_triangleIndexToBreak]) ++seedInSet;
            auto& TB45 = sofa::component::tearing::tearingBenchTotals();
            TB45.stage45Checked += (long)nT;
            TB45.stage45Mismatched += mism;
            TB45.stage45FixedVerts = (long)hostFixed.size();
            TB45.stage45IgnoredTris = ign;
            TB45.stage45SeedInSet += seedInSet;
            if (mism) TB45.stage45Latched = true;
            if (getenv("SOFA_TEARING_VERBOSE") || mism)
            {
                printf("[stage4-ab] frame=%ld: checked=%d mismatches=%ld firstMism=%d"
                       " | host set=%d dev set=%d | seedTri=%d in ignore set: %ld\n",
                       (long)m_framesRun, nT, mism, firstMism, hostSet, devSet,
                       h_triangleIndexToBreak, seedInSet);
                fflush(stdout);
            }
        }

        // The CHEAP summary (the frame budget + the accumulated verify rows) runs
        // EVERY frame - independent of AUDIT_CALL - so the frame budget stays
        // measurable with the heavy verification disabled.
        sofa::gpu::cuda::runTearingStageAuditSummary(m_buffers,
            m_buffers.auditFrames,   // the AUDIT frame counter (consistent across all tables)
            (long)m_triangleTopology->getNbTriangles(),
            (long)m_triangleTopology->getNbPoints(),
            (long)m_triangleTopology->getNbEdges());
    }

    // DETERMINISM CHECK: the kernels' stage outputs.
    detCheckHash("K1max",  m_buffers.d_maxStress,          (size_t)m_numTriangles * sizeof(float),  m_framesRun);
    detCheckHash("K1dir",  m_buffers.d_principalDirGlobal, (size_t)m_numTriangles * sizeof(CudaVec3f), m_framesRun);
    detCheckHash("K3score",m_buffers.d_vertexScore,        (size_t)m_numVertices  * sizeof(unsigned long long), m_framesRun);
    detCheckHash("K2seed", m_buffers.d_triangleIndexToBreak, sizeof(int), m_framesRun);

    const auto t1 = std::chrono::steady_clock::now();
    m_profile.gpu_total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Per-instance + plugin-wide totals for the exit CPU-vs-GPU summary table.
    // gpuKernelsMs = the phase-1 wall MINUS the heavy audit's own share (the
    // audit is instrumentation, not pipeline: without this subtraction the
    // summary's detect figure exceeded the per-stage sums by the audit cost -
    // measured 0.57 of 0.78 ms/frame at 3.2K).
    {
        ++m_framesRun;
        m_totalKernelsMs += m_profile.gpu_total_ms;
        auto& T = sofa::component::tearing::tearingBenchTotals();
        ++T.gpuFrames;
        T.gpuKernelsMs += m_profile.gpu_total_ms - m_buffers.gpu_auditSelf_ms;
        // Rolling progress line every 100 frames (survives a corrupted exit).
        if (m_framesRun % 100 == 0)
            sofa::component::tearing::printTearingBenchProgress();
    }

    // (the breaking triangle id arrived via the out-param: the D2H happens once,
    // inside runTearingPhase1_K1_K5, instead of twice per frame)

    const bool teared = (h_triangleIndexToBreak >= 0);
    m_profile.tearingOccurred = teared;
    m_profile.triangleIndexToBreak = h_triangleIndexToBreak;
    m_profile.vertexIndexToBreak = -1;

if (teared)
    {
        // ---- HOST PICK + FRACTURE DIRECTION (the former K4+K5a kernel) ----
        // The kernel was <<<1,1>>>, ~20 flops, measured 121x slower than this
        // host code (0.0242 ms launch+sync vs 0.0002 ms arithmetic). Inputs:
        // the breaking triangle's 3 vertex ids (HOST connectivity - the engine
        // commits it), their fixed-point scores + the triangle's principal
        // direction + the 3 positions (D2H from the AUTHORITATIVE device side:
        // the host position mirror can be stale in changed-topology scenes).
        const double tp0 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: pick start
        int h_vertexIndexToBreak = -1;
        CudaVec3f h_dir; h_dir.x = 1.0f; h_dir.y = 0.0f; h_dir.z = 0.0f;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        // STAGE 7 latch: set once the device endpoints kernel and the host
        // Losange ever disagree, so the host path stays authoritative from then
        // on. SOFA_CUDA_ENDPOINTS_HOST=1 forces the host path from the start (A/B).
        // [MULTI-INSTANCE FIX] the latch + A/B counter are PER-INSTANCE members
        // now (m_endpointsHostLatch / m_endpointsChecks) - these statics were
        // one copy per PROCESS, so the first engine's closed window and latch
        // state leaked into every other engine (engines 8+ of the 45-engine
        // scene ran production paths that were never certified for them).
        // The HOST Losange below is executed only while the device kernel is being
        // verified (first frames / explicit gate / after a latch). In the default
        // path it is skipped entirely, so the stage costs one kernel + one readback
        // instead of the fan search plus two scattered blocking D2H reads.
        const bool endpointsHostRef = m_endpointsHostLatch
                                    || (getenv("SOFA_CUDA_ENDPOINTS_HOST") != nullptr)
                                    || (m_endpointsChecks < 8)
                                    || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
                                    || stageVerifyAllEnabled();
        // DEVICE PICK (fused K4+K5a): one <<<1,1>>> kernel reads the K3 scores, K1
        // direction and positions on device and writes the seed vertex + direction +
        // position, so a SINGLE async readback replaces the eight scattered blocking
        // D2H copies (measured 0.52 ms/candidate-frame).  Correctness is guarded:
        // for the first few candidate frames (or SOFA_CUDA_PICKVERIFY=1) the host
        // path below ALSO runs and the results are compared; any mismatch latches a
        // permanent fallback to the host path so a wrong pick can never be produced.
        bool devicePickDone = false;
        // Device pick is the default: the kernel's arithmetic matches the host's
        // bit-for-bit (verified with the A/B below: 0 mismatches), and the pick
        // buffers are allocated LAST in allocateTearingBuffers so every other
        // device pointer is unchanged. SOFA_CUDA_PICK_HOST=1 forces the host path
        // (A/B), and any disagreement latches a permanent host fallback.
        // [MULTI-INSTANCE FIX] m_pickHostLatch / m_pickChecks are per-instance
        // members (were process-wide statics - see the endpoints note above).

        // ---- STAGE B (the device-resident pipeline) ----
        // The certification window (tearVerifyWindow) is defined right after
        // the official pick below - it must know officialPickUsed (see there).
        // ---- THE OFFICIAL VERTEX PICK (production) ----
        // The official engine picks the seed vertex with
        // computeVertexBy{InverseDistance,Unweighted,Area}_WeightedAverage
        // (BaseTearingEngine.inl L447-581): ONLY the 3 corners of the max-stress
        // triangle are scored, over their CONTAINER FANS (getTrianglesAroundVertex
        // minus d_trianglesToIgnore). Their per-corner loop contains a
        // PREFIX-INDEXING BUG (their L478/529/566): the stress term reads
        // triangleFEMInf[triID] with triID = the LOOP COUNTER over the fan, so the
        // stresses come from the MESH's triangles 0..fanSize-1 (always original
        // grid triangles here - appends go at the end). Their score therefore
        // grows with the corner's FAN SIZE: interior vertices beat small-fan
        // crack-face vertices, whose 2-triangle fans make the stage-4 fan pick
        // fail (the dir falls in the crack opening) - the endOk=0 stall measured
        // at v40401 (our K3 pick chose the crack face; the official rule picks
        // the interior corner every stalled frame, see the [pick-official] log).
        // Replicated exactly:
        //  - stress source: K1's d_maxStress[0..fanSize-1] (the same principal
        //    magnitude; the prefix triangles are original grid triangles with a
        //    uniform ss_factor, so the argmax is unaffected by the scale);
        //  - areas (the `if (area)` gate + method 2's weights): the Optim FEM's
        //    rest area = |bx*cy|/2 (initTriangleInfo);
        //  - method 0 weights: their calculate_inverse_distance_weights (L584-629),
        //    double-precision 1/distance to each valid fan triangle's barycenter
        //    (the barycenter computed with the Coord type, i.e. float component
        //    math + float /3, exactly their expression under Real=float);
        //  - accumulation: methods 1/2 in float (their `float += float`), method 0
        //    per-term in double (their `float += double`);
        //  - THEIR TIE RULE (L493-494/539-540/577-578): a later corner wins
        //    ((s0>s1)?0:1, then (s[k]>s2)?k:2) - the old K3 pick kept the lowest.
        // When this pick resolves, the device K4+K5a pick is skipped and the
        // legacy host pick below only supplies the seed POSITION (from the same
        // device bytes) + the direction (cross(n, pDir)).
        int officialPickVtx = -1;
        {
            const int selMethod = m_effVertexMethod;
            const int nTrisNow = (int)m_triangleTopology->getNbTriangles();
            if (selMethod >= 0 && selMethod <= 2 && m_femForceField && m_triangleGeo
                && h_triangleIndexToBreak >= 0 && h_triangleIndexToBreak < nTrisNow)
            {
                const auto& allTris = m_triangleTopology->getTriangles();
                const auto& selT = allTris[h_triangleIndexToBreak];

                // THEIR d_trianglesToIgnore for this frame: the fixed-vertex
                // triangles (their computeTriangleToSkip - the same search the
                // stage-4 A/B above runs) + the T-junction admissions (our
                // m_triangleToSkip, rebuilt at the top of this frame = their
                // processTjunctionTriangle admission rule).
                std::vector<int> pickSkip = m_triangleToSkip;
                // THEIR d_trianglesToIgnore: user-supplied never-tear triangle
                // ids. Their init() appends them into the same skip set (their
                // doUpdate clears + rebuilds the set when ignoreTriangles=true,
                // so there user entries only survive until the first update);
                // we keep them throughout - the conservative superset.
                pickSkip.insert(pickSkip.end(), m_userSkip.begin(), m_userSkip.end());
                {
                    const double pkSkip0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    using FixC = sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>;
                    std::vector<FixC*> fixC;
                    this->getContext()->template get<FixC>(&fixC,
                        sofa::core::objectmodel::BaseContext::SearchUp);
                    tearing_profile::add("cpu.pick.skip.get", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkSkip0);
                    const double pkSkip1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    // OPT-23: the fixed-vertex triangles are CACHED between candidate
                    // frames. The fixed set never changes at runtime, and the triangles
                    // around it change only on a topology commit (stamped by
                    // m_chainDirty / the triangle count) — but the per-fixed-vertex
                    // getTrianglesAroundVertex gather measured 13.9 ms per candidate
                    // frame at 80K (~460 fixed vertices x ~30 us per shell row read;
                    // 460 ms / 200 frames = 2.3 ms/frame amortized). The rebuild makes
                    // ONE pass over the LIVE container triangles (integer work only, no
                    // per-vertex shell calls) and produces the SAME SET the gather
                    // produced: a triangle is around a fixed vertex iff one of its
                    // corners is fixed. The pick reads the list membership-only
                    // (isSkipped), so insertion order/duplicates are irrelevant.
                    const sofa::Index nbTriStamp = m_triangleTopology->getNbTriangles();
                    // THEIR computeTriangleToSkip runs only when
                    // ignoreTriangles=true (their inl L143 / L168) - when the
                    // scene sets it false the fixed-vertex triangles never
                    // enter the skip set (and the cached build is skipped).
                    if (m_effIgnoreTriangles
                        && (m_chainDirty || !m_pickSkipBuilt
                        || m_pickSkipTriN != (std::size_t)nbTriStamp))
                    {
                        std::vector<char> fixedV(mstate->getSize(), 0);
                        for (FixC* compo : fixC)
                        {
                            if (!compo) continue;
                            for (int v : compo->d_indices.getValue())
                                if (v >= 0 && (std::size_t)v < fixedV.size())
                                    fixedV[(std::size_t)v] = 1;
                        }
                        m_pickSkipFixed.clear();
                        for (std::size_t t = 0; t < (std::size_t)nTrisNow; ++t)
                        {
                            const auto& tri = allTris[t];
                            const std::size_t a = (std::size_t)tri[0], b = (std::size_t)tri[1], cI = (std::size_t)tri[2];
                            if ((a < fixedV.size() && fixedV[a])
                                || (b < fixedV.size() && fixedV[b])
                                || (cI < fixedV.size() && fixedV[cI]))
                                m_pickSkipFixed.push_back((int)t);
                        }
                        m_pickSkipTriN = (std::size_t)nbTriStamp;
                        m_pickSkipBuilt = true;
                    }
                    if (m_effIgnoreTriangles)
                        pickSkip.insert(pickSkip.end(), m_pickSkipFixed.begin(), m_pickSkipFixed.end());
                    tearing_profile::add("cpu.pick.skip.fans", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkSkip1);
                }
                const auto isSkipped = [&pickSkip](int t)
                {
                    return std::find(pickSkip.begin(), pickSkip.end(), t) != pickSkip.end();
                };

                // The per-corner VALID fan (their ValidTrianglesAround), in the
                // container's own order (their weight list is built in the same
                // order, so the prefix indices line up).
                std::vector<int> valid[3];
                size_t maxFan = 0;
                {
                    const double pkFans0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    for (int c = 0; c < 3; ++c)
                    {
                        for (auto t : m_triangleTopology->getTrianglesAroundVertex((sofa::Index)(int)selT[c]))
                            if (!isSkipped((int)t)) valid[c].push_back((int)t);
                        maxFan = std::max(maxFan, valid[c].size());
                    }
                    tearing_profile::add("cpu.pick.fans", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkFans0);
                }

                // THE PREFIX STRESSES: one D2H of d_maxStress[0 .. maxFan-1].
                const int nPrefix = (int)std::min<size_t>(maxFan, (size_t)std::max(0, nTrisNow));
                std::vector<float> prefixStress((size_t)std::max(1, nPrefix), 0.0f);
                bool prefixOk = true;
                if (nPrefix > 0)
                {
                    const double pkD2h0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    if (m_buffers.d_maxStress)
                        cudaMemcpy(prefixStress.data(), m_buffers.d_maxStress,
                                   (size_t)nPrefix * sizeof(float), cudaMemcpyDeviceToHost);
                    else
                        prefixOk = false;
                    tearing_profile::add("cpu.pick.d2h", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkD2h0);
                }

                // THE PREFIX AREAS (their triangleFEMInf[k].area gate + method 2's
                // weights): the rest area = bx*cy/2 from the Optim parametrization
                // (initTriangleInfo's local frame), recomputed here from the REST
                // positions with the same float ops - NOT read from
                // d_triangleInfo.getValue(), which triggers a reentrant FEM update
                // through the data dependency graph (measured SIGSEGV; the file's
                // own warning at the d_triangleState read says the same). All
                // prefix triangles are original grid triangles, so congruent ones
                // produce identical floats and method 2's ratio is unaffected.
                // Their non-Optim FEM's area applies no restScale, so none here.
                const VecCoord& x0p = this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();
                auto prefixArea = [&allTris, &x0p](int k) -> float
                {
                    if (k < 0 || k >= (int)allTris.size()) return 0.0f;
                    const auto& t = allTris[k];
                    if ((int)t[0] >= (int)x0p.size() || (int)t[1] >= (int)x0p.size() || (int)t[2] >= (int)x0p.size())
                        return 0.0f;
                    const float ax = x0p[t[0]][0], ay = x0p[t[0]][1], az = x0p[t[0]][2];
                    const float abx = x0p[t[1]][0]-ax, aby = x0p[t[1]][1]-ay, abz = x0p[t[1]][2]-az;
                    const float acx = x0p[t[2]][0]-ax, acy = x0p[t[2]][1]-ay, acz = x0p[t[2]][2]-az;
                    // computeTriangleRotation: frame[0] = ab/|ab| (bx = ab.frame[0]
                    // = |ab|), n = ab x ac, frame[1] = (n x ab)/|n x ab| (cy =
                    // ac.frame[1], > 0 by construction).
                    const float nx = aby*acz - abz*acy;
                    const float ny = abz*acx - abx*acz;
                    const float nz = abx*acy - aby*acx;
                    const float yx = ny*abz - nz*aby;
                    const float yy = nz*abx - nx*abz;
                    const float yz = nx*aby - ny*abx;
                    const float yl = sqrtf(yx*yx + yy*yy + yz*yz);
                    const float al = sqrtf(abx*abx + aby*aby + abz*abz);
                    if (yl == 0.0f || al == 0.0f) return 0.0f;   // degenerate rest triangle
                    const float cy = (acx*yx + acy*yy + acz*yz) / yl;
                    return 0.5f * al * cy;
                };

                if (prefixOk)
                {
                    const double pkW0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    float StressPerVertex[3] = { 0.0f, 0.0f, 0.0f };
                    const VecCoord& xOff = x.getValue();   // their d_input_positions
                    for (int c = 0; c < 3; ++c)
                    {
                        std::vector<double> weight;        // method 0 only
                        if (selMethod == 0)
                        {
                            // THEIR calculate_inverse_distance_weights (L584-629):
                            const Coord p = xOff[(int)selT[c]];
                            for (size_t k = 0; k < valid[c].size(); ++k)
                            {
                                const auto& valTri = allTris[valid[c][k]];
                                const Coord baryCenter = (xOff[(int)valTri[0]] + xOff[(int)valTri[1]]
                                                        + xOff[(int)valTri[2]]) / 3.0;
                                const double distance = std::sqrt(std::pow(baryCenter[0] - p[0], 2)
                                                                + std::pow(baryCenter[1] - p[1], 2)
                                                                + std::pow(baryCenter[2] - p[2], 2));
                                double epsilon = 1e-8; double w;
                                if (distance < epsilon)
                                {
                                    msg_warning() << " Center of triangle " << valid[c][k]
                                                  << "is very close to the point!";
                                    w = 1 / (distance + epsilon);
                                }
                                else
                                    w = 1 / distance;
                                weight.push_back(w);
                            }
                        }

                        // THEIR accumulation loop (L473-490 / L526-534 / L562-574):
                        // the stress index is the LOOP COUNTER - the prefix bug.
                        float averageStress = 0.0f;
                        double sumArea = 0.0;
                        for (size_t k = 0; k < valid[c].size(); ++k)
                        {
                            const float pA = prefixArea((int)k);
                            if (pA == 0.0f)                  // their `if (tFEMinfo.area)`
                                continue;
                            const float ps = (k < prefixStress.size()) ? prefixStress[k] : 0.0f;
                            if (selMethod == 0)
                                averageStress = (float)((double)averageStress + std::fabs(ps) * weight[k]);
                            else if (selMethod == 1)
                                averageStress += std::fabs(ps);
                            else
                            {
                                averageStress += std::fabs(ps) * pA;
                                sumArea += pA;
                            }
                        }
                        if (selMethod == 2 && sumArea != 0.0)   // their `if (sumArea)`
                            averageStress = (float)((double)averageStress / sumArea);
                        StressPerVertex[c] = averageStress;
                    }

                    // THEIR TIE RULE: a later corner wins.
                    int kk = (StressPerVertex[0] > StressPerVertex[1]) ? 0 : 1;
                    kk = (StressPerVertex[kk] > StressPerVertex[2]) ? kk : 2;
                    officialPickVtx = (int)selT[kk];
                    tearing_profile::add("cpu.pick.wsum", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkW0);
                }
            }
        }
        const bool officialPickUsed = (officialPickVtx >= 0);

        // ---- STAGE B (the device-resident pipeline): the certification window --
        // While ANY verifier can still need the host-side values (the pick /
        // endpoints A/B windows, any latch, det-check mode, the diagnostic envs),
        // the pick / endpoints / walk readbacks and the real m_pending fill run
        // exactly as certified. Once the window is closed (production), the three
        // readbacks are SKIPPED: the device buffers are the only carrier - the
        // march self-gates on d_endPoints.ok, the stage-11 kernel re-validates
        // the walk output, and the pending handoff to AnimateEnd carries only
        // "a tear chain is pending" (m_pendingSplit) - the device state is the
        // split's actual input.
        // Defined AFTER the official pick (its only uses - the device-pick
        // block, the endpoints latch sync and the endpoints A/B - all run
        // later), because the pick clause must know officialPickUsed: the pick
        // A/B increments m_pickChecks ONLY on frames where the device pick
        // kernel actually runs (!officialPickUsed), so an unconditional
        // (m_pickChecks < 8) clause held the window open FOREVER on
        // official-pick scenes (measured: 158 host pick readbacks + the host
        // Losange + the host march on every candidate frame of the 80K run -
        // the 0.72 ms detect wall) even after the endpoints A/B had certified.
        const bool tearVerifyWindow = detCheckEnabled()
                                    || stageVerifyAllEnabled()
                                    || (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
                                    || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
                                    || (getenv("SOFA_CUDA_MARCH_VERIFY") != nullptr)
                                    || (getenv("SOFA_TEARING_KBENCH") != nullptr)
                                    || (getenv("SOFA_TEARING_VERBOSE") != nullptr)
                                    || m_buffers.auditActive
                                    || m_pickHostLatch || m_endpointsHostLatch
                                    || (!officialPickUsed && m_pickChecks < 8)
                                    || (m_endpointsChecks < 8);
        if (m_buffers.d_pickResult && m_buffers.d2hPinnedPick && !m_pickHostLatch && !officialPickUsed)
        {
            const bool pickVerify = (m_pickChecks < 8)
                                || (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
                                || stageVerifyAllEnabled();
            const int hvt = h_triangleIndexToBreak;
            sofa::gpu::cuda::launchPickSeedKernel(m_buffers, hvt);
            if (!tearVerifyWindow)
            {
                // PRODUCTION (window closed): the kernel's result stays on
                // device - the endpoints, march and stage-11 kernels read the
                // buffers it wrote (d_vertexIndexToBreak / d_fractureStartPoint /
                // d_fractureDirection) directly. No readback, no verdict: the
                // pick A/B certified the kernel bit-exact before this window
                // closed, and a mismatch could only have latched (the latch
                // keeps the window open forever).
                devicePickDone = true;
            }
            else
            {
            cudaMemcpy(m_buffers.d2hPinnedPick, m_buffers.d_pickResult,
                sizeof(TearingBuffers::PickSeedResult), cudaMemcpyDeviceToHost);
            const TearingBuffers::PickSeedResult pk = *m_buffers.d2hPinnedPick;
            bool ok = (pk.breakTri == hvt);
            if (ok && pickVerify)
            {
                // Host reference on the SAME inputs (the original 8 scattered reads).
                const auto& tHr = m_triangleTopology->getTriangles()[hvt];
                const int rv0 = (int)tHr[0], rv1 = (int)tHr[1], rv2 = (int)tHr[2];
                unsigned long long rs0=0, rs1=0, rs2=0;
                cudaMemcpy(&rs0, m_buffers.d_vertexScore + rv0, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                cudaMemcpy(&rs1, m_buffers.d_vertexScore + rv1, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                cudaMemcpy(&rs2, m_buffers.d_vertexScore + rv2, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                CudaVec3f rpDir; cudaMemcpy(&rpDir, m_buffers.d_principalDirGlobal + hvt, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                CudaVec3f rp0, rp1, rp2;
                cudaMemcpy(&rp0, m_buffers.d_vertexPos + rv0, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                cudaMemcpy(&rp1, m_buffers.d_vertexPos + rv1, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                cudaMemcpy(&rp2, m_buffers.d_vertexPos + rv2, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                unsigned long long rmx = (rs0 > rs1) ? rs0 : rs1; if (rs2 > rmx) rmx = rs2;
                const unsigned long long rtol = rmx >> 10;
                int rbest = rv0; unsigned long long rbestS = rs0;
                if (rs1 > rbestS + rtol) { rbest = rv1; rbestS = rs1; }
                if (rs2 > rbestS + rtol) { rbest = rv2; }
                if (rbest != pk.vertex) ok = false;
                const float rnrx = (rp1.y-rp0.y)*(rp2.z-rp0.z) - (rp1.z-rp0.z)*(rp2.y-rp0.y);
                const float rnry = (rp1.z-rp0.z)*(rp2.x-rp0.x) - (rp1.x-rp0.x)*(rp2.z-rp0.z);
                const float rnrz = (rp1.x-rp0.x)*(rp2.y-rp0.y) - (rp1.y-rp0.y)*(rp2.x-rp0.x);
                const float rnl = sqrtf(rnrx*rnrx + rnry*rnry + rnrz*rnrz);
                const float rnx = (rnl>1e-6f)?rnrx/rnl:1.0f, rny = (rnl>1e-6f)?rnry/rnl:0.0f, rnz = (rnl>1e-6f)?rnrz/rnl:0.0f;
                const float rfrx = rny*rpDir.z - rnz*rpDir.y;
                const float rfry = rnz*rpDir.x - rnx*rpDir.z;
                const float rfrz = rnx*rpDir.y - rny*rpDir.x;
                const float rfl = sqrtf(rfrx*rfrx + rfry*rfry + rfrz*rfrz);
                CudaVec3f rHdir = CudaVec3f::make(1.0f,0.0f,0.0f);
                if (rfl > 1e-6f) { rHdir.x = rfrx/rfl; rHdir.y = rfry/rfl; rHdir.z = rfrz/rfl; }
                const bool dirBitExact = (pk.dx==rHdir.x && pk.dy==rHdir.y && pk.dz==rHdir.z);
                if (!dirBitExact) ok = false;
                // Seed POSITION: the march is anchored on it, so a last-bit change
                // here changes the crack path even with an identical vertex.
                const CudaVec3f rBestP = (rbest == rv0) ? rp0 : (rbest == rv1) ? rp1 : rp2;
                if (!(pk.px==rBestP.x && pk.py==rBestP.y && pk.pz==rBestP.z)) ok = false;
                if (getenv("SOFA_CUDA_PICKDIAG"))
                    fprintf(stderr, "[pick-diag] tri=%d vtx(pk=%d host=%d%s) dir%s pos%s\n", hvt,
                            pk.vertex, rbest, (pk.vertex==rbest)?"=":"!",
                            dirBitExact?"=":"!",
                            (pk.px==rBestP.x && pk.py==rBestP.y && pk.pz==rBestP.z)?"=":"!");
                if (ok) { ++m_pickChecks; ++verifyPick().checked; }
                else {
                    ++verifyPick().mismatched;
                    verifyPick().latched = true;
                    m_pickHostLatch = true;
                    fprintf(stderr, "[pick-opt] device pick != host -> permanent host fallback "
                                    "(vtx dev=%d host=%d dirBitExact=%d posBitExact=%d)\n",
                            pk.vertex, rbest, (int)dirBitExact,
                            (int)(pk.px==rBestP.x && pk.py==rBestP.y && pk.pz==rBestP.z));
                }
            }
            if (ok && !m_pickHostLatch)
            {
                h_vertexIndexToBreak = pk.vertex;
                h_dir.x = pk.dx; h_dir.y = pk.dy; h_dir.z = pk.dz;
                sx = pk.px; sy = pk.py; sz = pk.pz;
                devicePickDone = true;
            }
            }
        }
        if (!devicePickDone) {
            const double pkRb0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            const auto& tH = m_triangleTopology->getTriangles()[h_triangleIndexToBreak];
            const int v0 = (int)tH[0], v1 = (int)tH[1], v2 = (int)tH[2];
            unsigned long long s0 = 0, s1 = 0, s2 = 0;
            CudaVec3f pDir; pDir.x = 1.0f; pDir.y = 0.0f; pDir.z = 0.0f;
            CudaVec3f p0, p1, p2; p0.x=p0.y=p0.z=0.0f; p1=p0; p2=p0;
            // BATCHED READBACK (bit-identical): a grid mesh's triangle vertices are
            // adjacent in index, so read d_vertexScore / d_vertexPos over [minV,maxV]
            // in ONE copy each (plus the direction) instead of 3+3 scattered copies.
            // The extracted s0/s1/s2, p0/p1/p2 are the SAME device bytes the scattered
            // copies read; only the number of host sync points drops (8 -> 3). A wide
            // span falls back to the scattered copies (same values either way).
            {
                int minV = v0, maxV = v0;
                if (v1 < minV) minV = v1; if (v1 > maxV) maxV = v1;
                if (v2 < minV) minV = v2; if (v2 > maxV) maxV = v2;
                if (minV >= 0 && (maxV - minV) <= 64)
                {
                    unsigned long long sR[65]; CudaVec3f pR[65];
                    const int span = maxV - minV + 1;
                    cudaMemcpy(sR, m_buffers.d_vertexScore + minV, (size_t)span * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(pR, m_buffers.d_vertexPos   + minV, (size_t)span * sizeof(CudaVec3f),            cudaMemcpyDeviceToHost);
                    s0 = sR[v0-minV]; s1 = sR[v1-minV]; s2 = sR[v2-minV];
                    p0 = pR[v0-minV]; p1 = pR[v1-minV]; p2 = pR[v2-minV];
                    cudaMemcpy(&pDir, m_buffers.d_principalDirGlobal + h_triangleIndexToBreak, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                }
                else
                {
                    cudaMemcpy(&s0, m_buffers.d_vertexScore + v0, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&s1, m_buffers.d_vertexScore + v1, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&s2, m_buffers.d_vertexScore + v2, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&pDir, m_buffers.d_principalDirGlobal + h_triangleIndexToBreak, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&p0, m_buffers.d_vertexPos + v0, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&p1, m_buffers.d_vertexPos + v1, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&p2, m_buffers.d_vertexPos + v2, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                }
            }

            if (officialPickUsed)
            {
                // THE OFFICIAL PICK (resolved above) replaces the K3-score pick.
                // The seed POSITION comes from the same device bytes as before
                // (the march is anchored on it); the direction below is unchanged.
                h_vertexIndexToBreak = officialPickVtx;
                const CudaVec3f bestP = (officialPickVtx == v0) ? p0
                                      : (officialPickVtx == v1) ? p1 : p2;
                sx = bestP.x; sy = bestP.y; sz = bestP.z;
            }
            else
            {
            // The noise-guarded pick: strictly-better-by->0.1% wins; ties keep
            // the LOWEST index (identical to the removed kernel - verified
            // vtx-for-vtx and direction dot = 1.0 in the K-BENCH).
            unsigned long long mx = (s0 > s1) ? s0 : s1; if (s2 > mx) mx = s2;
            const unsigned long long tol = mx >> 10;
            int best = v0;
            unsigned long long bestS = s0;
            if (s1 > bestS + tol) { best = v1; bestS = s1; }
            if (s2 > bestS + tol) { best = v2; }
            h_vertexIndexToBreak = best;
            const CudaVec3f bestP = (best == v0) ? p0 : (best == v1) ? p1 : p2;
            sx = bestP.x; sy = bestP.y; sz = bestP.z;
            }

            // Triangle normal from the breaking triangle's vertices, then the
            // fracture direction = normalize(cross(n, pDir)) - identical math
            // and guards to the removed kernel.
            const float nrx = (p1.y-p0.y)*(p2.z-p0.z) - (p1.z-p0.z)*(p2.y-p0.y);
            const float nry = (p1.z-p0.z)*(p2.x-p0.x) - (p1.x-p0.x)*(p2.z-p0.z);
            const float nrz = (p1.x-p0.x)*(p2.y-p0.y) - (p1.y-p0.y)*(p2.x-p0.x);
            const float nl = sqrtf(nrx*nrx + nry*nry + nrz*nrz);
            const float nx = (nl > 1e-6f) ? nrx/nl : 1.0f;
            const float ny = (nl > 1e-6f) ? nry/nl : 0.0f;
            const float nz = (nl > 1e-6f) ? nrz/nl : 0.0f;
            const float frx = ny*pDir.z - nz*pDir.y;
            const float fry = nz*pDir.x - nx*pDir.z;
            const float frz = nx*pDir.y - ny*pDir.x;
            const float fl = sqrtf(frx*frx + fry*fry + frz*frz);
            if (fl > 1e-6f) { h_dir.x = frx/fl; h_dir.y = fry/fl; h_dir.z = frz/fl; }
            else { h_dir.x = 1.0f; h_dir.y = 0.0f; h_dir.z = 0.0f; }

            // Publish the host pick's results to the device buffers the
            // endpoints/march/stage-11 kernels read. UNCONDITIONAL (was
            // det-check-only): the host pick is the fallback path (the pick
            // A/B latch) and the officialPick path - both must feed the
            // device-resident pipeline even when the pick kernel did not run.
            {
                const CudaVec3f selP = (h_vertexIndexToBreak == v0) ? p0
                                     : (h_vertexIndexToBreak == v1) ? p1 : p2;
                cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak, sizeof(int), cudaMemcpyHostToDevice);
                cudaMemcpy(m_buffers.d_fractureStartPoint, &selP, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
            }
            detCheckHash("K4dir", m_buffers.d_fractureDirection, sizeof(CudaVec3f), m_framesRun);
            tearing_profile::add("cpu.pick.readback", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkRb0);
            tearing_profile::add("cpu.pick+direction", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - tp0);
        }
        // THEIR OUTPUTS (d_maxStress / d_triangleIdsOverThreshold): published
        // on candidate frames when showTearableCandidates is enabled (header
        // DEVIATION 2 - their engine publishes unconditionally; gating keeps
        // the certified default path free of extra device traffic). One 4-byte
        // D2H for the value; the candidate LIST costs one numTriangles-sized
        // readback and only runs with the flag on.
        if (showTearableCandidates.getValue())
        {
            if (h_triangleIndexToBreak >= 0 && m_buffers.d_maxStress)
            {
                float msv = 0.0f;
                cudaMemcpy(&msv, m_buffers.d_maxStress + h_triangleIndexToBreak,
                           sizeof(float), cudaMemcpyDeviceToHost);
                maxStress.setValue((Real)msv);
            }
            if (m_buffers.d_maxStress && m_buffers.numTriangles > 0)
            {
                std::vector<float> allStress((size_t)m_buffers.numTriangles, 0.0f);
                if (cudaMemcpy(allStress.data(), m_buffers.d_maxStress,
                               allStress.size() * sizeof(float),
                               cudaMemcpyDeviceToHost) == cudaSuccess)
                {
                    const float thr = (float)m_effRupture; // their filter: over d_stressThreshold, no margin
                    sofa::type::vector<int> cands;
                    for (int t = 0; t < m_buffers.numTriangles; ++t)
                        if (allStress[(size_t)t] > thr) cands.push_back(t);
                    triangleIdsOverThreshold.setValue(cands);
                }
            }
        }
        if (getenv("SOFA_CUDA_PICKDIAG"))
            fprintf(stderr, "[pick-final] f=%ld tri=%d vtx=%d dir=%.9g,%.9g,%.9g pos=%.9g,%.9g,%.9g\n",
                    m_framesRun, h_triangleIndexToBreak, h_vertexIndexToBreak,
                    h_dir.x, h_dir.y, h_dir.z, sx, sy, sz);
        if (m_buffers.auditActive)
        {
            m_buffers.auditPickMs += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count() - tp0;
            ++m_buffers.auditPickN;
        }
        m_profile.vertexIndexToBreak = h_vertexIndexToBreak;

        msg_info() << "TEARING TRIGGERED! triangle=" << h_triangleIndexToBreak
                   << " vertex=" << h_vertexIndexToBreak
                   << " dir=(" << h_dir.x << "," << h_dir.y << "," << h_dir.z << ")"
                   << " tear#=" << (m_tearCount + 1);

        // THE tear propagation: the reference plugin's SEQUENTIAL fracture march
        // executed as a SINGLE GPU THREAD over the precomputed edge data (the
        // supervisor's brief: sequential logic on the GPU, with precomputation
        // making each step O(1)). The GPU already found the containing triangle
        // (K2's argmax) and the fracture direction (K4+K5a) in parallel; the
        // per-edge neighbour array was precomputed ahead of any tear. The walk
        // carves the crack line: every triangle the fracture ray crosses, from
        // the seed to the mesh boundary, is removed.
        // NO added physics: no stress manipulation - the tear comes from the
        // object's own stress field (or an applied tool/contact load) alone.
        {
            const auto tCut0 = std::chrono::steady_clock::now();
            const auto& trisM = m_triangleTopology->getTriangles();
            const int nTrisM = static_cast<int>(trisM.size());
            if (nTrisM > 0 && h_triangleIndexToBreak >= 0 && h_triangleIndexToBreak < nTrisM
                && m_buffersAllocated)
            {
                const VecCoord& xh = x.getValue();
                const VecCoord& x0h = this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();
                const auto& t = trisM[h_triangleIndexToBreak];
                if (t[0] < (int)xh.size() && t[1] < (int)xh.size() && t[2] < (int)xh.size())
                {
                    // THE SEED POSITION — computed in the HOST pick+direction block
                    // above, from the AUTHORITATIVE device-side positions (D2H of
                    // the 3 breaking-triangle vertices). Reading the host position
                    // mirror here would use a stale/unsynced copy (measured: garbage
                    // seed positions in changed-topology scenes → a garbage march →
                    // a corrupted container).

                    // NaN guard: a NaN'd seed position (a sliver's garbage FEM rest
                    // data escalating) must not be marched or split on - skip the event.
                    if (!(sx == sx && sy == sy && sz == sz))
                    {
                        msg_warning() << "NaN seed position at triangle " << h_triangleIndexToBreak
                                     << " - skipping this tear event";
                    }
                    else
                    {
                    // ---- OFFICIAL DIRECTION (officialDirection=true, comparison
                    // scenes): replace the K4 optim-FEM direction with the official
                    // InfinyTech3D FEM's stress direction, so the crack march walks
                    // the SAME triangle chain as the official engine (which picked
                    // the same seed). K1-K5 still own the SEED detection. ----
                    // [K-VERIFY] captures OUR K4 direction here, before the
                    // transplant, for the kernel-vs-plugin comparison below.
                    const float k4dx = h_dir.x, k4dy = h_dir.y, k4dz = h_dir.z;
                    double oS0 = 0.0, oS1 = 0.0, oS2 = 0.0;
                    float oDirX = h_dir.x, oDirY = h_dir.y, oDirZ = h_dir.z;
                    if (officialDirection.getValue()
                        && computeOfficialFractureDirection(h_triangleIndexToBreak, xh, x0h,
                                                            oDirX, oDirY, oDirZ, oS0, oS1, oS2))
                    {
                        if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[stage] official-dir stress=(%.4f,%.4f,%.4f) dir=(%.3f,%.3f) (K4 dir was (%.3f,%.3f))\n",
                               oS0, oS1, oS2, oDirX, oDirY, h_dir.x, h_dir.y);
                        fflush(stdout);
                        h_dir.x = oDirX; h_dir.y = oDirY; h_dir.z = oDirZ;
                        // RE-PUBLISH THE DEVICE TRIO: the pick block above uploaded
                        // the K4 pick direction into d_fractureDirection (L3421-3426),
                        // but the replica just REPLACED h_dir - and the device-resident
                        // endpoints/march/stage-11 kernels read the trio buffers, not
                        // their float args (stage-11-on-GPU redesign). Without this
                        // upload the kernels consume the K4 direction while the host
                        // Losange uses the replica's - measured on
                        // knife_compare_200x200 (frame 85): the two Losange points came
                        // out as exact mirrors (dev dir = -host dir), the endpoints A/B
                        // latched to the host fallback, and the march then walked the
                        // host-published endpoints with the STALE K4 ray direction -
                        // an incoherent (extent, ray) pair that finds 0 crossings on
                        // every candidate frame -> walkValid=false -> no pending -> NO
                        // COMMIT for the whole run (0 tears vs the official's 1). The
                        // pre-redesign float-arg kernels received the current h_dir,
                        // which is why the certified kc200 runs (1==1) predate this.
                        {
                            const CudaVec3f selPR = CudaVec3f::make(sx, sy, sz);
                            cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak, sizeof(int), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureStartPoint, &selPR, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                        }
                    }

                    // ---- [K-VERIFY] OUR KERNELS vs THE ACTUAL OFFICIAL PLUGIN ----
                    // The official TearingEngine runs in-process on the identical
                    // twin sheet and publishes its live seed + direction through
                    // the wrapper's capture (the ACTUAL plugin's outputs, not a
                    // port). Comparing OUR detection kernels (K2's argmax triangle
                    // + the host pick's vertex) against it is a genuine
                    // cross-implementation correctness check: both engines detect
                    // independently on identical sheets. The direction angle is
                    // informative only - the two FEMs' stress measures differ by
                    // design (documented), which is exactly why officialDirection
                    // transplants their direction for the march.
                    {
                        static const char* kvEnv = getenv("SOFA_TEARING_KERNEL_VERIFY");
                        // STAGE-OUTPUT EQUALITY (stage 3: seed selection): the
                        // comparison below is ALWAYS accumulated into the audit
                        // (a fresh capture costs a handful of compares); the
                        // PRINT stays deep-debug gated.
                        // (No officialDirection gate: the twin sheets share the grid
                        // index numbering, so the capture's seed ids are the GPU
                        // sheet's too; the capture's fresh-window check below is
                        // what keeps the comparison meaningful.)
                        const auto& capV = sofa::component::tearing::officialTearCapture();
                        const long dfV = capV.frame - (long)m_framesRun;
                        if (capV.valid && dfV >= -1 && dfV <= 1)
                        {
                            ++m_buffers.auditSeedN;
                            const bool vtxMatch = (h_vertexIndexToBreak == capV.seedVert);
                            const bool triMatch = (h_triangleIndexToBreak == capV.seedTri);
                            if (vtxMatch) ++m_buffers.auditSeedVtxMatch;
                            else if (m_triangleTopology
                                && m_triangleTopology->getEdgeIndex(h_vertexIndexToBreak, capV.seedVert) >= 0)
                                ++m_buffers.auditSeedVtxAdj;   // the documented float-vs-double near-tie
                            if (triMatch) ++m_buffers.auditSeedTriMatch;
                            else if (m_triangleTopology)
                            {
                                // edge-adjacent triangles (share an edge = 2 vertices)?
                                const auto tA = m_triangleTopology->getTriangle(h_triangleIndexToBreak);
                                const auto tB = m_triangleTopology->getTriangle(capV.seedTri);
                                int shared = 0;
                                for (int cA = 0; cA < 3; ++cA)
                                    for (int cB = 0; cB < 3; ++cB)
                                        if ((int)tA[cA] == (int)tB[cB]) { ++shared; break; }
                                if (shared >= 2) ++m_buffers.auditSeedTriAdj;
                            }
                            float dl = k4dx*capV.dir[0] + k4dy*capV.dir[1] + k4dz*capV.dir[2];
                            const float dl2 = sqrtf(k4dx*k4dx + k4dy*k4dy + k4dz*k4dz)
                                            * sqrtf(capV.dir[0]*capV.dir[0] + capV.dir[1]*capV.dir[1] + capV.dir[2]*capV.dir[2]);
                            float ang = 0.0f;
                            if (dl2 > 1e-12f)
                            {
                                float cc = fmaxf(-1.0f, fminf(1.0f, dl / dl2));
                                ang = acosf(cc) * 57.2957795f;
                            }
                            if (kvEnv && kvEnv[0])
                                printf("[K-VERIFY] f=%ld seed vtx: ours=%d official=%d -> %s | seed tri: ours=%d official=%d%s | K4dir-vs-official angle=%.1f deg (informative: the FEMs' stress measures differ by design)\n",
                                   m_framesRun, h_vertexIndexToBreak, capV.seedVert,
                                   vtxMatch ? "MATCH" : "MISMATCH",
                                   h_triangleIndexToBreak, capV.seedTri,
                                   (h_triangleIndexToBreak != capV.seedTri)
                                       ? " (adjacent near-tie: the two FEMs' per-triangle stress differs in the last bits; the march is vertex-anchored)"
                                       : "",
                                   ang);
                        }
                    }
                    // Two-directional march — the REPLICATED official
                    // computeSegmentMeshIntersection: forward along the fracture
                    // direction, then backward, FUSED into ONE kernel launch
                    // `<<<1,2>>>` (thread 0 = the [Pa;Pc] leg, thread 1 = the
                    // [Pa;Pb] leg — their algoFracturePath's two legs). The
                    // endpoints come from their computeEndPoints semantics:
                    // [Pa − L·dir, Pa + L·dir] with L = fractureMaxLength;
                    // THE MARCH ENDPOINTS — their computeEndPoints semantics, replicated:
                    //  fractureMaxLength > 0: the segment [Pa − L·dir, Pa + L·dir]
                    //    (their computeEndPoints; the march's own K > 1.0001 test
                    //    bounds each leg to the segment);
                    //  fractureMaxLength == 0: their computeEndPointsNeighboringTriangles
                    //    (TearingEngine.inl L46-66 + TearingAlgorithms.inl L56-115) —
                    //    the Losange construction: each leg's endpoint is placed at
                    //    Pa + (|pE0−Pa| + |pE1−Pa|)·dirLeg, past the opposite edge of
                    //    the fan triangle in that leg's direction, so the leg crosses
                    //    exactly that edge (the crack spans the seed triangle). Their
                    //    failure mode (no fan triangle) → no march this frame.
                    float endCx = 0.0f, endCy = 0.0f, endCz = 0.0f;
                    float endBx = 0.0f, endBy = 0.0f, endBz = 0.0f;
                    bool endpointsOk = true;
                    int hostFan[2] = { -1, -1 };   // DIVERGENCE FORENSICS: the host's per-leg fan triangle
                    const double te0 = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: endpoints start
                    const float dn = sqrtf(h_dir.x * h_dir.x + h_dir.y * h_dir.y + h_dir.z * h_dir.z);
                    const float ux = (dn > 1e-12f) ? h_dir.x / dn : 0.0f;
                    const float uy = (dn > 1e-12f) ? h_dir.y / dn : 0.0f;
                    const float uz = (dn > 1e-12f) ? h_dir.z / dn : 0.0f;
                    const CudaVec3f* xdev = static_cast<const CudaVec3f*>(xcoords.deviceRead());
                    // (h_vertexIndexToBreak comes from the HOST pick block above —
                    // no D2H; in det-check mode the value was also H2D'd into
                    // d_vertexIndexToBreak for the hash stream.)
                    // STAGE B: the HOST pick state is the LATCHED fallback's input,
                    // but it went stale the moment the pick readback retired (the
                    // window closed after 8 verified candidates). On the latched
                    // path in production, sync it from the device buffers the pick
                    // kernel wrote (tiny D2H - fallback path only; the production
                    // fast path pays nothing) so the host Losange - and its
                    // d_endPoints publish - are coherent with the pick the device
                    // pipeline actually consumes.
                    if (m_endpointsHostLatch && !tearVerifyWindow)
                    {
                        int devSeed = -1;
                        cudaMemcpy(&devSeed, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
                        CudaVec3f devPa; cudaMemcpy(&devPa, m_buffers.d_fractureStartPoint, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                        CudaVec3f devDir; cudaMemcpy(&devDir, m_buffers.d_fractureDirection, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                        h_vertexIndexToBreak = devSeed;
                        h_dir = devDir;
                        sx = devPa.x; sy = devPa.y; sz = devPa.z;
                    }
                    const int h_vertexIndexToBreak_read = h_vertexIndexToBreak;
                    // A failed endpoint search publishes ok=0; keep its unused
                    // coordinates initialized as well so diagnostics and later
                    // device-side consumers never observe indeterminate values.
                    endCx = endBx = sx;
                    endCy = endBy = sy;
                    endCz = endBz = sz;
                    if (endpointsHostRef && fractureMaxLength.getValue() > 0.0f)
                    {
                        const float L = fractureMaxLength.getValue();
                        endCx = sx + ux * L; endCy = sy + uy * L; endCz = sz + uz * L;
                        endBx = sx - ux * L; endBy = sy - uy * L; endBz = sz - uz * L;
                    }
                    else if (endpointsHostRef)
                    {
                        for (int leg = 0; leg < 2 && endpointsOk; ++leg)
                        {
                            const float sgn = (leg == 0) ? 1.0f : -1.0f;
                            const sofa::type::Vec3f dirLegS(ux * sgn, uy * sgn, uz * sgn);
                            const int fanTri = m_triangleGeo->getTriangleInDirection(h_vertexIndexToBreak_read, dirLegS);
                            hostFan[leg] = fanTri;
                            if (fanTri < 0 || fanTri >= nTrisM)
                            {
                                // Match Akshit's endpoint policy: if either direction
                                // has no fan triangle, this candidate does not march.
                                endpointsOk = false; break;
                            }
                            const auto& triNow = m_triangleTopology->getTriangles()[fanTri];
                            int localA = -1;
                            for (int c = 0; c < 3; ++c)
                                if ((int)triNow[c] == h_vertexIndexToBreak_read) { localA = c; break; }
                            if (localA < 0) { endpointsOk = false; break; }
                            const auto& eIds = m_triangleTopology->getEdgesInTriangle(fanTri);
                            const auto& e = m_triangleTopology->getEdge(eIds[localA]);
                            // the opposite edge's vertex positions, from the AUTHORITATIVE
                            // device side (the host mirror may be stale in the deletion
                            // scenes — measured garbage seed positions there)
                            CudaVec3f pE0d, pE1d;
                            cudaMemcpy(&pE0d, (const void*)&xdev[(std::size_t)e[0]], sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                            cudaMemcpy(&pE1d, (const void*)&xdev[(std::size_t)e[1]], sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                            const float pE0x = pE0d.x, pE0y = pE0d.y, pE0z = pE0d.z;
                            const float pE1x = pE1d.x, pE1y = pE1d.y, pE1z = pE1d.z;
                            const float len = sqrtf((pE0x-sx)*(pE0x-sx) + (pE0y-sy)*(pE0y-sy) + (pE0z-sz)*(pE0z-sz))
                                            + sqrtf((pE1x-sx)*(pE1x-sx) + (pE1y-sy)*(pE1y-sy) + (pE1z-sz)*(pE1z-sz));
                            if (leg == 0) { endCx = sx + ux * len; endCy = sy + uy * len; endCz = sz + uz * len; }
                            else          { endBx = sx - ux * len; endBy = sy - uy * len; endBz = sz - uz * len; }
                        }
                    }
                    // POST-LATCH PUBLISH: once the endpoints latch is set the
                    // device branch below is skipped entirely, so d_endPoints
                    // would go stale while the march + stage-11 kernels read it
                    // (device-resident inputs). Publish the HOST values - the
                    // authoritative ones on this path - every latched frame.
                    if (m_endpointsHostLatch)
                    {
                        TearingBuffers::EndPointsResult pub;
                        pub.ok = endpointsOk ? 1 : 0;
                        pub.endCx = endCx; pub.endCy = endCy; pub.endCz = endCz;
                        pub.endBx = endBx; pub.endBy = endBy; pub.endBz = endBz;
                        pub.fanC = 0; pub.fanB = 0;
                        cudaMemcpy(m_buffers.d_endPoints, &pub, sizeof(pub), cudaMemcpyHostToDevice);
                        // PUBLISH THE PICK TRIO WITH THE ENDPOINTS: the device-resident
                        // march derives its ray directions from d_fractureDirection -
                        // publishing only d_endPoints would leave the march an
                        // incoherent (extent, ray) pair whenever the trio lags the
                        // host state (the exact-mirror failure measured on
                        // knife_compare_200x200). The trio bytes equal what the host
                        // Losange above consumed, so the pair stays coherent.
                        {
                            const CudaVec3f paPub = CudaVec3f::make(sx, sy, sz);
                            cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak_read, sizeof(int), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureStartPoint, &paPub, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                        }
                    }
                    // ---- STAGE 7 ON DEVICE: computeEndPoints ----
        // The Losange construction runs in endPointsKernel using the SAME
        // fanPickTriangle the walk kernel uses (the device replication of SOFA's
        // getTriangleInDirection), then ONE async pinned readback replaces the
        // host's fan search + two scattered D2H position reads.
        // CORRECTNESS GATE: the HOST block above computes the reference value and
        // is executed only while the pair is being verified (first frames, or with
        // SOFA_TEARING_STAGE_VERIFY / SOFA_CUDA_ENDPOINTS_HOST / after a latch).
        // In the default path the host block is SKIPPED entirely - the device
        // value is used directly, and that is what removes the stage's host cost.
        if (m_buffers.d_endPoints && m_buffers.d2hPinnedEndPoints
            && (tearVerifyWindow ? h_vertexIndexToBreak >= 0 : true)
            && !m_endpointsHostLatch)
        {
            const int nTrisM2 = (int)m_triangleTopology->getTriangles().size();
            sofa::gpu::cuda::launchEndPointsKernel(
                m_buffers, nTrisM2, h_vertexIndexToBreak,
                sx, sy, sz, ux, uy, uz, fractureMaxLength.getValue());
            if (!tearVerifyWindow)
            {
                // PRODUCTION (window closed): the verify readback is retired,
                // but the march launch below passes endCx/endBz as EXPLICIT
                // host args - so the endpoints result must still be ADOPTED
                // here. [MULTI-INSTANCE FIX] the previous production path left
                // these locals stale: with the A/B counters per process, an
                // engine whose window never opened marched on UNINITIALIZED
                // endpoints (measured: march steps=0 -> no tearing in engines
                // 8+ of a 45-engine scene). ONE synchronous pinned readback of
                // the same result struct the certified path reads, then the
                // same adopt the default branch below performs (mirrored from
                // there; the verify counters are NOT touched - production
                // diagnostics stay identical to the certified receipts). On
                // ep.ok == 0 the launch is skipped outright - the walk buffers
                // stay byte-stale, the same state the kernel's early-return
                // produced when it self-gated on d_endPoints.ok.
                cudaMemcpy(m_buffers.d2hPinnedEndPoints, m_buffers.d_endPoints,
                    sizeof(TearingBuffers::EndPointsResult), cudaMemcpyDeviceToHost);
                const TearingBuffers::EndPointsResult ep = *m_buffers.d2hPinnedEndPoints;
                endCx = ep.endCx; endCy = ep.endCy; endCz = ep.endCz;
                endBx = ep.endBx; endBy = ep.endBy; endBz = ep.endBz;
                endpointsOk = (ep.ok != 0);
            }
            else
            {
            // Synchronous D2H from pinned memory: ONE API call instead of the
            // cudaMemcpyAsync + cudaEventRecord + cudaEventSynchronize triple,
            // which cost ~80 us of pure WDDM overhead per detection frame.
            // Same semantics - a synchronous cudaMemcpy on stream 0 waits for
            // the kernel to complete before copying, exactly what the event
            // pattern was doing in three calls.
            cudaMemcpy(m_buffers.d2hPinnedEndPoints, m_buffers.d_endPoints,
                sizeof(TearingBuffers::EndPointsResult), cudaMemcpyDeviceToHost);
            const TearingBuffers::EndPointsResult ep = *m_buffers.d2hPinnedEndPoints;

            // ADJ-DUMP (diagnostic): device-vs-host neighborhood of the seed at
            // endpoints time. Env SOFA_TEARING_ADJ_DUMP=1, frames 18..30 only.
            if (getenv("SOFA_TEARING_ADJ_DUMP") && m_framesRun >= 18 && m_framesRun <= 30)
            {
                const int sd = h_vertexIndexToBreak;
                int offH[3] = {-1, -1, -1};
                cudaMemcpy(offH, m_buffers.d_vtxTriOff + sd, 2 * sizeof(int), cudaMemcpyDeviceToHost);
                int cntH[2] = {-1, -1};
                cudaMemcpy(cntH, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);
                float step0[2] = {-1.f, -1.f};
                cudaMemcpy(step0, m_buffers.d_crackSteps, 2 * sizeof(float), cudaMemcpyDeviceToHost);
                const int nDev = offH[1] - offH[0];
                printf("[adj-dump] f=%ld seed=%d ok=%d fanC=%d fanB=%d devCount=%d devOff=[%d,%d] cnt=[%d,%d] step0bary=%g,%g\n",
                       (long)m_framesRun, sd, (int)ep.ok, (int)ep.fanC, (int)ep.fanB, nDev, offH[0], offH[1],
                       cntH[0], cntH[1], step0[0], step0[1]);
                if (nDev > 0 && nDev < 64)
                {
                    std::vector<int> devT(nDev);
                    cudaMemcpy(devT.data(), m_buffers.d_vtxTri + offH[0], nDev * sizeof(int), cudaMemcpyDeviceToHost);
                    std::vector<int> devConn((size_t)nDev * 3);
                    for (int k = 0; k < nDev; ++k)
                        cudaMemcpy(devConn.data() + (size_t)k * 3,
                                   m_buffers.d_triangleConnectivity + (size_t)devT[k] * 3,
                                   3 * sizeof(int), cudaMemcpyDeviceToHost);
                    printf("[adj-dump] dev vtxTri:");
                    for (int k = 0; k < nDev; ++k) printf(" %d", devT[k]);
                    printf("\n");
                    // host container shells (tav is always built, even in lazy mode)
                    const auto& tav = m_triangleTopology->getTrianglesAroundVertex(sd);
                    printf("[adj-dump] host tav (n=%d):", (int)tav.size());
                    for (size_t k = 0; k < tav.size(); ++k) printf(" %d", (int)tav[k]);
                    printf("\n");
                    for (int k = 0; k < nDev; ++k)
                        printf("[adj-dump] dev tri %d = [%d %d %d]\n", devT[k],
                               devConn[(size_t)k * 3], devConn[(size_t)k * 3 + 1], devConn[(size_t)k * 3 + 2]);
                    // OPT-17x DIAGNOSTIC: the device NEIGHBOR table for the same
                    // fan triangles - the fan-pick ring walk consumes these. A
                    // stale entry (pointing at a pre-split triangle) breaks the
                    // pick => fanC=-1 => no march => no pending.
                    {
                        std::vector<int> devN((size_t)nDev * 3);
                        for (int k = 0; k < nDev; ++k)
                            cudaMemcpy(devN.data() + (size_t)k * 3,
                                       m_buffers.d_triangleNeighbors + (size_t)devT[k] * 3,
                                       3 * sizeof(int), cudaMemcpyDeviceToHost);
                        for (int k = 0; k < nDev; ++k)
                            printf("[adj-dump] dev nbh %d = [%d %d %d]\n", devT[k],
                                   devN[(size_t)k * 3], devN[(size_t)k * 3 + 1], devN[(size_t)k * 3 + 2]);
                        // OPT-17x DIAGNOSTIC: the HOST pick for the same seed +
                        // direction - isolates device-pick vs host-pick divergence.
                        if (m_triangleGeo)
                        {
                            const int hFanC = m_triangleGeo->getTriangleInDirection(sd, sofa::type::Vec3f(ux, uy, uz));
                            const int hFanB = m_triangleGeo->getTriangleInDirection(sd, sofa::type::Vec3f(-ux, -uy, -uz));
                            printf("[adj-dump] host fanPick fwd=%d bwd=%d (device ok=%d fanC=%d fanB=%d)\n",
                                   hFanC, hFanB, (int)ep.ok, (int)ep.fanC, (int)ep.fanB);
                            // OPT-17x: the per-triangle wedge test values (the pick's
                            // internals) - shows HOW the pick fails and which triangle
                            // should have won.
                            const auto& shell = m_triangleTopology->getTrianglesAroundVertex(sd);
                            for (size_t si = 0; si < shell.size(); ++si)
                            {
                                const unsigned int ind_t = shell[si];
                                const auto& tt = m_triangleTopology->getTriangle(ind_t);
                                printf("[adj-dump] host tri %u conn=(%d,%d,%d)\n",
                                       ind_t, (int)tt[0], (int)tt[1], (int)tt[2]);
                                int lc = -1;
                                for (int c = 0; c < 3; ++c) if ((int)tt[c] == sd) { lc = c; break; }
                                if (lc < 0) { printf("[adj-dump] wedge t=%u seed-not-corner??\n", ind_t); continue; }
                                const auto& A = xh[(std::size_t)tt[0]];
                                const auto& B = xh[(std::size_t)tt[1]];
                                const auto& C = xh[(std::size_t)tt[2]];
                                float e1x, e1y, e1z, e2x, e2y, e2z;
                                if (lc == 0)      { e1x = B[0]-A[0]; e1y = B[1]-A[1]; e1z = B[2]-A[2]; e2x = C[0]-A[0]; e2y = C[1]-A[1]; e2z = C[2]-A[2]; }
                                else if (lc == 1) { e1x = C[0]-B[0]; e1y = C[1]-B[1]; e1z = C[2]-B[2]; e2x = A[0]-B[0]; e2y = A[1]-B[1]; e2z = A[2]-B[2]; }
                                else              { e1x = A[0]-C[0]; e1y = A[1]-C[1]; e1z = A[2]-C[2]; e2x = B[0]-C[0]; e2y = B[1]-C[1]; e2z = B[2]-C[2]; }
                                for (int leg = 0; leg < 2; ++leg)
                                {
                                    const float dx = leg == 0 ? ux : -ux, dy = leg == 0 ? uy : -uy, dz = leg == 0 ? uz : -uz;
                                    // v_normal = e2 x e1 ; n_01 = e1 x v_normal ; n_02 = e2 x v_normal
                                    const float vnx = e2y*e1z - e2z*e1y, vny = e2z*e1x - e2x*e1z, vnz = e2x*e1y - e2y*e1x;
                                    const float n01x = e1y*vnz - e1z*vny, n01y = e1z*vnx - e1x*vnz, n01z = e1x*vny - e1y*vnx;
                                    const float n02x = e2y*vnz - e2z*vny, n02y = e2z*vnx - e2x*vnz, n02z = e2x*vny - e2y*vnx;
                                    const float v01 = dx*n01x + dy*n01y + dz*n01z;
                                    const float v02 = dx*n02x + dy*n02y + dz*n02z;
                                    printf("[adj-dump] wedge t=%u leg=%d v01=%g v02=%g inside=%d\n",
                                           ind_t, leg, v01, v02, (v01 >= 0.0f && v02 < 0.0f) ? 1 : 0);
                                }
                            }
                            printf("[adj-dump] dir=(%.6g %.6g %.6g) seedpos=(%g %g %g)\n",
                                   ux, uy, uz, (float)xh[(std::size_t)sd][0], (float)xh[(std::size_t)sd][1], (float)xh[(std::size_t)sd][2]);
                        }
                        // OPT-17x DIAGNOSTIC: host vs device positions of the seed
                        // and its fan corners - the HOST pick consumes the mstate's
                        // host copy, which no det hash covers; a stale host copy
                        // flips the wedge test.
                        {
                            // THREE-WAY BYTE DUMP (frame-21 fanB forensics): the
                            // kernel reads d_vertexPos (captured at phase-1 top),
                            // the edge reads use xdev (captured in the Losange),
                            // the host wedge uses xh. If the two deviceRead()
                            // captures differ (a re-upload moved the buffer), the
                            // kernel saw bytes nobody else verified.
                            for (int k = 0; k < nDev && k < 8; ++k)
                            {
                                const int t = devT[k];
                                for (int c = 0; c < 3; ++c)
                                {
                                    const int v = devConn[(size_t)k * 3 + c];
                                    CudaVec3f xd, xdV;
                                    cudaMemcpy(&xd, (const void*)&xdev[v], sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                                    cudaMemcpy(&xdV, (const void*)&m_buffers.d_vertexPos[v], sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                                    const auto& hv = xh[(std::size_t)v];
                                    if (memcmp(&hv[0], &xd.x, sizeof(float)) || memcmp(&hv[1], &xd.y, sizeof(float)) || memcmp(&hv[2], &xd.z, sizeof(float)))
                                        printf("[adj-dump] POS BITDIFF v=%d tri=%d host=(%.9g,%.9g,%.9g) dev=(%.9g,%.9g,%.9g)\n",
                                               v, t, (float)hv[0], (float)hv[1], (float)hv[2], xd.x, xd.y, xd.z);
                                    if (memcmp(&xdV.x, &xd.x, sizeof(float)) || memcmp(&xdV.y, &xd.y, sizeof(float)) || memcmp(&xdV.z, &xd.z, sizeof(float)))
                                        printf("[adj-dump] VPOS-PTR-DIFF v=%d tri=%d xdev=(%.9g,%.9g,%.9g) d_vertexPos=(%.9g,%.9g,%.9g)\n",
                                               v, t, xd.x, xd.y, xd.z, xdV.x, xdV.y, xdV.z);
                                }
                            }
                            printf("[adj-dump] host-pos check done (mismatches above, if any) ptr xdev=%p d_vertexPos=%p xh=%p\n",
                                   (const void*)xdev, (const void*)m_buffers.d_vertexPos, (const void*)xh.data());
                        }
                    }
                }
                fflush(stdout);
            }

            if (endpointsHostRef)
            {
                // The host reference ran: compare bit-exact and adopt.
                const bool matchOk = (ep.ok == (endpointsOk ? 1 : 0));
                // When there is NO fan triangle (ok == 0) the march does not run
                // at all, so the 6 endpoint floats are unused - and the HOST
                // leaves them UNINITIALISED (they are plain locals, only assigned
                // inside the leg loop which breaks before any assignment).
                // Comparing them is meaningless, so on ok==0 only the ok flag is
                // compared; on ok==1 the 6 floats must match bit-exact.
                bool match = matchOk;
                if (matchOk && ep.ok == 1)
                    match = (ep.endCx == endCx && ep.endCy == endCy && ep.endCz == endCz
                          && ep.endBx == endBx && ep.endBy == endBy && ep.endBz == endBz);

                if (match)
                {
                    ++verifyEndpoints().checked;
                    ++m_endpointsChecks;
                    endCx = ep.endCx; endCy = ep.endCy; endCz = ep.endCz;
                    endBx = ep.endBx; endBy = ep.endBy; endBz = ep.endBz;
                    endpointsOk = (ep.ok != 0);
                }
                else
                {
                    ++verifyEndpoints().mismatched;
                    verifyEndpoints().latched = true;
                    m_endpointsHostLatch = true;   // permanent host fallback
                    // THE MARCH + STAGE-11 KERNELS READ d_endPoints (device-
                    // resident inputs). On the latch event the HOST values are
                    // authoritative from this frame on - publish them, or this
                    // frame's march would consume the device kernel's (wrong)
                    // output that the A/B just rejected.
                    {
                        TearingBuffers::EndPointsResult pub;
                        pub.ok = endpointsOk ? 1 : 0;
                        pub.endCx = endCx; pub.endCy = endCy; pub.endCz = endCz;
                        pub.endBx = endBx; pub.endBy = endBy; pub.endBz = endBz;
                        pub.fanC = ep.fanC; pub.fanB = ep.fanB;
                        cudaMemcpy(m_buffers.d_endPoints, &pub, sizeof(pub), cudaMemcpyHostToDevice);
                        // LATCH-EVENT TRIO PUBLISH (same contract as the per-frame
                        // latched publish below): the host state is authoritative
                        // from this frame on - the march must consume it, not the
                        // stale device trio the A/B just rejected.
                        {
                            const CudaVec3f paPub = CudaVec3f::make(sx, sy, sz);
                            cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak_read, sizeof(int), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureStartPoint, &paPub, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                        }
                    }
                    fprintf(stderr,
                        "[endpoints-opt] device != host -> permanent host fallback\n"
                        "  ok   dev=%d host=%d | C dev=(%.9g,%.9g,%.9g) host=(%.9g,%.9g,%.9g)\n"
                        "                             | B dev=(%.9g,%.9g,%.9g) host=(%.9g,%.9g,%.9g)\n"
                        "  fanC dev=%d  fanB dev=%d | hostFan=[%d,%d]\n",
                        ep.ok, (int)endpointsOk,
                        ep.endCx, ep.endCy, ep.endCz, endCx, endCy, endCz,
                        ep.endBx, ep.endBy, ep.endBz, endBx, endBy, endBz,
                        ep.fanC, ep.fanB, hostFan[0], hostFan[1]);
                    // DIVERGENCE FORENSICS: the device trio the endpoints/march
                    // kernels consume vs the host pick state this frame. A stale
                    // trio (pick kernel skipped / publish missed) shows up here as
                    // a direction or seed mismatch - the exact-mirror signature
                    // (dev dir = -host dir) means the kernel read a PREVIOUS
                    // frame's direction.
                    {
                        int dSeed = -1; CudaVec3f dPa, dDir;
                        cudaMemcpy(&dSeed, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
                        cudaMemcpy(&dPa, m_buffers.d_fractureStartPoint, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                        cudaMemcpy(&dDir, m_buffers.d_fractureDirection, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
                        fprintf(stderr,
                            "  [endpoints-opt] device trio: seed=%d Pa=(%.9g,%.9g,%.9g) dir=(%.9g,%.9g,%.9g)\n"
                            "  [endpoints-opt] host  state: seed=%d Pa=(%.9g,%.9g,%.9g) dir=(%.9g,%.9g,%.9g) u=(%.9g,%.9g,%.9g)\n"
                            "  [endpoints-opt] frame=%ld officialPickUsed=%d devicePickDone=%d pickLatch=%d maxL=%.9g\n",
                            dSeed, dPa.x, dPa.y, dPa.z, dDir.x, dDir.y, dDir.z,
                            h_vertexIndexToBreak, sx, sy, sz, h_dir.x, h_dir.y, h_dir.z,
                            ux, uy, uz,
                            (long)m_framesRun, (int)officialPickUsed, (int)devicePickDone,
                            (int)m_pickHostLatch, fractureMaxLength.getValue());
                    }
                }
            }
            else
            {
                // Default path: no host reference - adopt the device value directly.
                ++verifyEndpoints().checked;
                endCx = ep.endCx; endCy = ep.endCy; endCz = ep.endCz;
                endBx = ep.endBx; endBy = ep.endBy; endBz = ep.endBz;
                endpointsOk = (ep.ok != 0);
            }
            }   // end the readback half (skipped in production)
        }

        // [K-BENCH walk] the GPU walk vs the host march (the SAME
                    // semantics — the replicated computeSegmentMeshIntersection),
                    // R reps each, timed and discarded: the normal launch below
                    // still produces the certified data path. The host column's
                    // adjacency prep is built once, outside the timed loop (the
                    // same convention as their stage-5 bracket).
                    {
                        tearing_profile::add("cpu.endpoints", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - te0);
                        if (m_buffers.auditActive && endpointsOk)
                        {
                            m_buffers.auditEndMs += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now().time_since_epoch()).count() - te0;
                            ++m_buffers.auditEndN;
                        }
                        static const char* kbEnvW = getenv("SOFA_TEARING_KBENCH");
                        static const char* saEnvW = getenv("SOFA_TEARING_STAGE_AUDIT");
                        static const char* sacEnvW = getenv("SOFA_TEARING_STAGE_AUDIT_CALL");
                        // The walk A/B runs for the K-BENCH or for a FULL audit
                        // (verification on). In budget-only mode (AUDIT_CALL=0) it
                        // stays off - its 50+50 reps per tear would pollute the
                        // frame budget.
                        const bool auditVerifyOn = (saEnvW && saEnvW[0]) && (!sacEnvW || sacEnvW[0] != 0x30);   // (the A/B no longer fires from the audit — only from KBENCH)
                        const bool walkAB = (kbEnvW && kbEnvW[0]);
                        if (walkAB && endpointsOk)
                        {
                            const int R = 50;
                            double gWalk = 0.0;
                            for (int r = 0; r < R; ++r)
                                gWalk += sofa::gpu::cuda::launchCrackMarch2Kernel(
                                    xcoords.deviceRead(), m_buffers.d_triangleConnectivity,
                                    m_buffers.d_triangleNeighbors,
                                    m_buffers.d_vtxTriOff, m_buffers.d_vtxTri, nTrisM,
                                    sx, sy, sz, h_vertexIndexToBreak_read,
                                    endCx, endCy, endCz, endBx, endBy, endBz,
                                    ux, uy, uz,   // the forward leg's unit direction (the CPU's h_dir/|h_dir|)
                                    -ux, -uy, -uz, // the backward leg
                                    m_buffers.d_crackSteps, m_buffers.d_crackNCrossed,
                                    CRACK_MARCH_MAX_STEPS, m_buffers, false);
                            gWalk /= R;
                            int hNC[2] = { 0, 0 };
                            cudaMemcpy(hNC, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);

                            // The CPU column: the VERBATIM port of THEIR march
                            // (literalComputeSegmentMeshIntersection) - their official
                            // endpoint-driven accept, their EPS, their fan entry and the
                            // coord_k>1.0001 stop - run via SOFA's own
                            // computeIntersectionsLineTriangle. This is the TIMING baseline.
                            //
                            // STAGE 8 NOTE: the walk kernel does NOT replicate the official
                            // per-edge acceptance. marchLeg uses the ENGINE'S OWN
                            // raySegmentIntersect predicate (CpuTearingReference.h L203-223),
                            // because the engine's incise consumes the HOST line-march
                            // fallback chain (see L2657 below; useGPUTopology=false, so the
                            // GPU march's m_pendingSteps is never consumed on the default
                            // path). Stage-8 equality is therefore certified by the
                            // "march chain (device walk vs host march)" row of the
                            // STAGE-VERIFY report at exit, NOT by this row's step counts -
                            // which differ from the official's by design. Only the gpu/cpu
                            // millisecond columns here are a like-for-like comparison.
                            sofa::Index seedIdx = (sofa::Index)h_vertexIndexToBreak_read;
                            const Coord paC = Coord(sx, sy, sz);
                            const Coord endCC = Coord(endCx, endCy, endCz);
                            const Coord endBC = Coord(endBx, endBy, endBz);
                            bool eitC = false, eitB = false;
                            sofa::Index etC = 0, etB = 0;
                            std::vector<sofa::Index> edgesC, edgesB;
                            std::vector<double> coordsC, coordsB;
                            const auto tw0 = std::chrono::steady_clock::now();
                            for (int r = 0; r < R; ++r)
                            {
                                edgesC.clear(); coordsC.clear();
                                edgesB.clear(); coordsB.clear();
                                literalComputeSegmentMeshIntersection(paC, seedIdx, endCC, eitC, etC, edgesC, coordsC, xh);
                                literalComputeSegmentMeshIntersection(paC, seedIdx, endBC, eitB, etB, edgesB, coordsB, xh);
                            }
                            const double cWalk = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tw0).count() / R;
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf("[K-BENCH] walk   both legs            gpu %8.4f ms   cpu %8.4f ms   x%7.2f   steps: gpu %d/%d vs official %d/%d (edges)\n",
                                   gWalk, cWalk, (gWalk > 0 ? cWalk / gWalk : 0.0),
                                   hNC[0], hNC[1], (int)edgesC.size(), (int)edgesB.size());
                            fflush(stdout);
                            // (the audit's walk counters are NOT touched here: the
                            // bench's R-rep average is a diagnostic, not the
                            // pipeline walk - the real walk's accumulation happens
                            // at the real launch below, so auditWalkTears stays
                            // equal to the number of pipeline walks)
                        }
                    }
                    const double walkMs = endpointsOk
                        ? sofa::gpu::cuda::launchCrackMarch2Kernel(
                            xcoords.deviceRead(), m_buffers.d_triangleConnectivity,
                            m_buffers.d_triangleNeighbors,
                            m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
                            nTrisM,
                            sx, sy, sz, h_vertexIndexToBreak_read,
                            endCx, endCy, endCz,
                                endBx, endBy, endBz,
                                ux, uy, uz,   // the forward leg's unit direction (the CPU's h_dir/|h_dir|)
                                -ux, -uy, -uz, // the backward leg
                                m_buffers.d_crackSteps, m_buffers.d_crackNCrossed,
                                CRACK_MARCH_MAX_STEPS, m_buffers, true)
                        : 0.0;   // their computeEndPointsNeighboringTriangles failed → no path this frame

                    // DETERMINISM CHECK: the walk's stage output (the crack path).
                    detCheckHash("walkN",  m_buffers.d_crackNCrossed, 2 * sizeof(int), m_framesRun);
                    detCheckHash("walkSteps", m_buffers.d_crackSteps,
                                 2 * CRACK_MARCH_MAX_STEPS * sizeof(sofa::gpu::cuda::CrackStepGPU), m_framesRun);

                    // Copy BOTH walk results back. OPT-9: the two counts + the
                    // full two-half step buffer go into ONE pinned staging in
                    // two async copies, and the host blocks ONCE on the event -
                    // the same bytes the three blocking copies read, with the
                    // three WDDM round trips reduced to one. Fallback = the
                    // previous blocking path, byte-identical.
                    int hCounts[2] = {0, 0};
                    std::vector<sofa::gpu::cuda::CrackStepGPU> forwardSteps;
                    std::vector<sofa::gpu::cuda::CrackStepGPU> backwardSteps;
                    if (tearVerifyWindow)
                    {
                    // WINDOW (certification) PATH: the counts + the step halves are
                    // read back exactly as certified (det hashes, A/B references).
                    if (m_buffers.d2hPinnedWalk && m_buffers.d2hWalkEvent)
                    {
                        const auto tf0 = std::chrono::steady_clock::now();
                        cudaMemcpyAsync(m_buffers.d2hPinnedWalk->counts, m_buffers.d_crackNCrossed,
                                        2 * sizeof(int), cudaMemcpyDeviceToHost);
                        cudaMemcpyAsync(m_buffers.d2hPinnedWalk->steps, m_buffers.d_crackSteps,
                                        2 * CRACK_MARCH_MAX_STEPS * sizeof(sofa::gpu::cuda::CrackStepGPU),
                                        cudaMemcpyDeviceToHost);
                        cudaEventRecord(m_buffers.d2hWalkEvent);
                        cudaEventSynchronize(m_buffers.d2hWalkEvent);
                        hCounts[0] = m_buffers.d2hPinnedWalk->counts[0];
                        hCounts[1] = m_buffers.d2hPinnedWalk->counts[1];
                        m_buffers.transport_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                        m_buffers.auditWalkD2HMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                    }
                    else
                    {
                        const auto tf0 = std::chrono::steady_clock::now();
                        cudaMemcpy(hCounts, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);
                        m_buffers.transport_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                        m_buffers.auditWalkD2HMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                    }
                    }   // end the counts readback (skipped in production)
                    const int nForward  = std::max(0, std::min(hCounts[0], CRACK_MARCH_MAX_STEPS));
                    const int nBackward = std::max(0, std::min(hCounts[1], CRACK_MARCH_MAX_STEPS));
                    // WALK DIAGNOSTIC (always printed with the tear report): the
                    // fracture direction + the per-direction step counts - the
                    // crack size comparison data.
                    if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[walk] dir=(%.3f %.3f %.3f) nForward=%d nBackward=%d\n",
                           h_dir.x, h_dir.y, h_dir.z, nForward, nBackward);
                    // (STAGE 8 CERTIFICATION: the "march chain (device walk vs host
                    // march)" row of the STAGE-VERIFY report at exit - the device
                    // marchLeg against CpuTearingReference.h's
                    // computeSegmentMeshIntersection, which is the chain this engine's
                    // incise actually consumes (the host line-march fallback, since
                    // useGPUTopology=false). The K-BENCH walk row above is a timing
                    // baseline against the OFFICIAL march and its step counts differ
                    // by design: marchLeg uses the engine's own raySegmentIntersect
                    // predicate, not the official's per-edge acceptance. The official
                    // capture's chain is published at the official engine's AnimateEnd,
                    // AFTER this addForce-phase march, so it is not comparable here.)
                    fflush(stdout);
                    if (tearVerifyWindow)
                    {
                    if (m_buffers.d2hPinnedWalk && m_buffers.d2hWalkEvent)
                    {
                        // Extract from the staging (plain host memory) - no more
                        // device traffic. Same bytes, same order as before.
                        forwardSteps.assign(m_buffers.d2hPinnedWalk->steps,
                                            m_buffers.d2hPinnedWalk->steps + nForward);
                        backwardSteps.assign(m_buffers.d2hPinnedWalk->steps + CRACK_MARCH_MAX_STEPS,
                                             m_buffers.d2hPinnedWalk->steps + CRACK_MARCH_MAX_STEPS + nBackward);
                    }
                    else
                    {
                        forwardSteps.resize(static_cast<std::size_t>(nForward));
                        backwardSteps.resize(static_cast<std::size_t>(nBackward));
                        if (nForward > 0)
                        {
                            const auto tf0 = std::chrono::steady_clock::now();
                            cudaMemcpy(forwardSteps.data(), m_buffers.d_crackSteps,
                                       forwardSteps.size() * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);
                            m_buffers.transport_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                        }
                        if (nBackward > 0)
                        {
                            const auto tf0 = std::chrono::steady_clock::now();
                            // Backward half starts at offset CRACK_MARCH_MAX_STEPS entries
                            cudaMemcpy(backwardSteps.data(),
                                       static_cast<const sofa::gpu::cuda::CrackStepGPU*>(m_buffers.d_crackSteps) + CRACK_MARCH_MAX_STEPS,
                                       backwardSteps.size() * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);
                            m_buffers.transport_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                        }
                    }
                    }   // end the steps readback (skipped in production: the device
                        // buffers are the split's only input - the stage-11 kernel
                        // reads them directly; the host locals stay empty)
                    const double wv0 = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: validate+prints start
                    const double totalWalkMs = walkMs;
                    m_totalWalkMs += totalWalkMs;
                    m_buffers.auditWalkTears++;
                    m_buffers.auditWalkSteps += nForward + nBackward;
                    m_buffers.auditWalkLaunchMs += walkMs;   // the STAGE-AUDIT sub-stage: launch+sync
                    auto& Twalk = sofa::component::tearing::tearingBenchTotals();
                    Twalk.gpuWalkMs += totalWalkMs;
                    ++Twalk.gpuWalks;   // walk INVOCATIONS (one per candidate frame; != tear count)

                    // Combine: backward steps (reversed) + forward steps = the full path
                    // from the backward boundary through the seed to the forward boundary.
                    std::vector<sofa::gpu::cuda::CrackStepGPU> steps;
                    steps.reserve(nBackward + nForward);
                    for (int i = nBackward - 1; i >= 0; --i)
                    {
                        // barycoef < 0 = the leg's terminal record (the ray entered
                        // this triangle but had no exit edge). It is part of the
                        // chain, but NOT a crossing, so the split stage must not
                        // consume it.
                        const auto& st = backwardSteps[static_cast<std::size_t>(i)];
                        if (st.barycoef >= 0.0f) steps.push_back(st);
                    }
                    for (int i = 0; i < nForward; ++i)
                    {
                        const auto& st = forwardSteps[static_cast<std::size_t>(i)];
                        if (st.barycoef >= 0.0f) steps.push_back(st);
                    }
                    const int nSteps = (int)steps.size();

                    // ---- STAGE LOG (env-gated: SOFA_TEARING_VERBOSE=1 to enable) ----
                    if (getenv("SOFA_TEARING_VERBOSE"))
                    if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[stage] engine=%s seedTri=%d seedPos=(%.2f,%.2f) seedVert=%d dir=(%.3f,%.3f) nSteps=%d",
                           this->getName().c_str(), h_triangleIndexToBreak, sx, sy,
                           h_vertexIndexToBreak, (float)h_dir.x, (float)h_dir.y, nSteps);
                    // our seed triangle's stress tensor (the K1 input) - the
                    // direct comparison with the official side's stress print
                    {
                        sofa::gpu::cuda::TriangleState tsHost;
                        if (m_buffers.d_triangleState
                            && cudaMemcpy(&tsHost,
                                          m_buffers.d_triangleState + (std::size_t)h_triangleIndexToBreak,
                                          sizeof(sofa::gpu::cuda::TriangleState), cudaMemcpyDeviceToHost) == cudaSuccess)
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                if (getenv("SOFA_TEARING_VERBOSE")) printf(" stress=(%.4f,%.4f,%.4f)", tsHost.stress.x, tsHost.stress.y, tsHost.stress.z);
                    }
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("\n");
                    for (int i = 0; getenv("SOFA_TEARING_VERBOSE") && i < nSteps && i < 8; ++i)
                        printf("[stage]   step[%d] edge=(%d,%d) bary=%.3f crossedTri=%d\n",
                               i, (int)steps[(std::size_t)i].edgeV0, (int)steps[(std::size_t)i].edgeV1,
                               (float)steps[(std::size_t)i].barycoef, (int)steps[(std::size_t)i].crossedTri);
                    fflush(stdout);

                    // ---- WALK-OUTPUT VALIDATION — a garbage march (e.g. from a
                    // degenerate seed position) must never reach the topology
                    // mutation: every recorded edge-vertex must be in range, every
                    // barycoefficient in [0,1], every crossed triangle in range.
                    // A failed validation skips the tear event entirely (the
                    // detection re-fires next frame).
                    bool walkValid = (nSteps > 0);
                    for (int i = 0; i < nSteps && walkValid; ++i)
                    {
                        const auto& st = steps[(std::size_t)i];
                        if ((int)st.edgeV0 < 0 || (int)st.edgeV0 >= (int)xh.size()
                            || (int)st.edgeV1 < 0 || (int)st.edgeV1 >= (int)xh.size()
                            || (int)st.crossedTri < 0 || (int)st.crossedTri >= nTrisM
                            || !(st.barycoef >= 0.0f && st.barycoef <= 1.0f))
                        {
                            if (getenv("SOFA_TEARING_VERBOSE"))
                            printf("[walk] INVALID step %d (edgeV0=%d edgeV1=%d s=%g tri=%d) - skipping the tear event\n",
                                   i, (int)st.edgeV0, (int)st.edgeV1, (float)st.barycoef, (int)st.crossedTri);
                            fflush(stdout);
                            walkValid = false;
                        }
                    }
                    if (m_buffers.auditActive)
                        m_buffers.auditWalkValMs += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now().time_since_epoch()).count() - wv0;
                    // WINDOW path: a failed validation skips the tear event entirely
                    // (the detection re-fires next frame). PRODUCTION: the host
                    // locals are empty (no readback) - validation is DEFERRED to the
                    // stage-11 kernel, which re-runs this exact test on the device
                    // bytes (status code 2) before the path reaches the topology.
                    if (tearVerifyWindow && !walkValid)
                        return false;

                    // ---- SPLIT MODE: DEFERRED to handleEvent(AnimateEndEvent) ----
                    // SplitAlongPath calls addPoints which grows the mesh, but the
                    // solver's integration (newPos = pos + h*newVel at line 213 of
                    // EulerImplicitSolver) writes OLD-sized results and propagateX
                    // copies them back, ERASING any new points.  We defer the actual
                    // topology change to AnimateEndEvent — after the step has fully
                    // completed — so the new points survive into the next frame.
                    {
                        // Pacing (the official InfinyTech3D d_stepModulo): at most one
                        // split event every tearStepModulo frames. Default 1 = the
                        // crack-tip propagation regime (the next event extends the
                        // previous crack's tip). Larger values space the events out so
                        // each crack lands in fresh territory below the blade.
                        ++m_stepCounter;
                        const int modulo = m_effStepModulo;
                        if (modulo > 1 && (m_stepCounter % modulo) != 0)
                        {
                            // not this frame: drop the pending detection entirely
                        }
                        else
                        {
                        // (h_vertexIndexToBreak is the HOST pick's result — no D2H)
                        const int h_vertexIndexToBreak_local = h_vertexIndexToBreak;
                        ctTrace("T1 f=%ld pending set steps=%zu seedV=%d seedTri=%d nF=%d nB=%d",
                                (long)m_framesRun, steps.size(), h_vertexIndexToBreak_local,
                                h_triangleIndexToBreak, m_pendingNForward, m_pendingNBackward);
                        if (tearVerifyWindow)
                        {
                        // ---- WINDOW (certification) FILL: the real handoff, exactly
                        // as certified - every host value the deferred chain and the
                        // A/B references consume.
                        m_pendingSplit = true;
                        m_pendingSteps = steps;
                        m_pendingSeedIdx = h_vertexIndexToBreak_local;
                        m_pendingSeedTri = h_triangleIndexToBreak;   // their m_maxStressTriangleIndex (the literal mode's T-junction branch needs it)
                        m_pendingSeedPos[0] = sx; m_pendingSeedPos[1] = sy; m_pendingSeedPos[2] = sz;
                        m_pendingDir[0] = h_dir.x; m_pendingDir[1] = h_dir.y; m_pendingDir[2] = h_dir.z;
                        // STAGE 7's endpoints, carried to the deferred split so the
                        // device walk can be launched there on the same geometry the
                        // host march uses (post-solve positions + this seed/endpoints).
                        m_pendingEndC[0] = endCx; m_pendingEndC[1] = endCy; m_pendingEndC[2] = endCz;
                        m_pendingEndB[0] = endBx; m_pendingEndB[1] = endBy; m_pendingEndB[2] = endBz;
                        m_pendingEndOk = endpointsOk;
                        m_pendingWalkMs = totalWalkMs;
                        m_pendingNForward = nForward;     // the GPU-split path reads the
                        m_pendingNBackward = nBackward;   // halves straight from d_crackSteps
                        }
                        else
                        {
                        // ---- PRODUCTION FILL: the device-resident handoff. The pick,
                        // endpoints and march kernels already wrote the seed, endpoints
                        // and walk halves to the device buffers this frame - that state
                        // is the split's actual input, so the host handoff carries only
                        // "a tear chain is pending". m_pendingSplit drives the
                        // AnimateEnd chain; every other field is a sentinel that keeps
                        // the host-side consumers (the A/B references, gated by
                        // !m_pendingSteps.empty() / m_pendingSeedIdx >= 0) off.
                        m_pendingSplit = true;
                        m_pendingSteps.clear();
                        m_pendingSeedIdx = -1;
                        m_pendingSeedTri = h_triangleIndexToBreak;
                        m_pendingEndOk = true;            // admits the device launches;
                                                          // the kernels self-gate on
                                                          // d_endPoints.ok / the walk counts
                        m_pendingNForward = -1;
                        m_pendingNBackward = -1;
                        }
                        }
                        m_buffers.gpu_cut_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tCut0).count();
                    }  // end split mode (the only mode: split+incise)
                 }
                 // REMOVED (stage-7 blocker): this block cleared
                 // m_buffersAllocated here, at the END of addForce, on every
                 // frame a DETECTION fired. But no topology change has happened
                 // yet at that point - the incise runs later, in this same
                 // frame's AnimateEnd. Clearing the flag here made it false
                 // during exactly the AnimateEnd where the GPU split needs it,
                 // so splitAlongPathOnGPU() bailed at its first guard and the
                 // device split was structurally unreachable (measured:
                 // [gpuTopo] gate m_buffersAllocated=0 on every tear).
                 // The genuine invalidation still happens AFTER the topology
                 // actually changes - the deferred-split tail's
                 // invalidateContactWeight() + m_buffersAllocated=false +
                 // m_chainDirty=true, plus the fault paths' own invalidation.
                 // The flag now means exactly what its name says: the device
                 // topology buffers are one generation behind and the next
                 // addForce must re-upload them (L408).
             }
                 invalidateContactWeight();   // keep: detach the weight pointer (independent of topology freshness)
         }
     }
    }  // if (teared) - the tear path ends HERE; the tail below runs on EVERY frame.
       // (The previous structure closed the tear path at the function end, which
       // left non-tear frames falling off the end without a return - C4715 UB.
       // The return value is now defined on all paths.)

    if (enableProfiling.getValue() && getenv("SOFA_TEARING_VERBOSE"))
        printProfile();
    else if (profileEveryFrameEnabled() && getenv("SOFA_TEARING_VERBOSE"))
        printProfile();   // env-gated: per-frame per-kernel block (profiling runs)

    return teared;
    }

// ============================================================================
// OFFICIAL DIRECTION REPLICA (officialDirection=true)
// The optim FEM (our GPU stress source) and the official TriangularFEMForceField
// (the CPU baseline's stress source) integrate DIFFERENT stress measures:
//   - ours:   strain from the REST-geometry B-matrix (bx, cx, cy), stored WITHOUT
//             the 1/(bx*cy) area normalization (the addForce kernel stores the raw
//             mu/gamma * strain, ss_factor is applied only to the FORCE);
//   - theirs: strain from the DEFORMED-geometry B-matrix (their
//             accumulateForceLarge recomputes computeStrainDisplacementLocal from
//             the current edges every frame), with the materialMatrix area folded
//             in (K = E/(1-p^2) * area * [[1,p],[p,1]]).
// The principal DIRECTION of a 2x2 tensor depends on the shear-to-normal ratio,
// so the two measures rotate it apart (measured: ~17 deg at the comparison
// scene's tear frame) and the crack march - which follows
// cross(normal, principalDir) - walks a different triangle chain than theirs
// even from the SAME seed triangle. This method recomputes the seed's stress
// with THEIR formula (double precision, one triangle - negligible cost) and
// builds the direction exactly as their pipeline does.
// ============================================================================
template <class DataTypes>
bool CudaTearingEngine<DataTypes>::computeOfficialFractureDirection(
    int seedTri, const VecCoord& x, const VecCoord& x0,
    float& dirX, float& dirY, float& dirZ,
    double& outS0, double& outS1, double& outS2)
{
    if (!m_triangleTopology || seedTri < 0)
        return false;
    const auto& tris = m_triangleTopology->getTriangles();
    if (seedTri >= (int)tris.size())
        return false;
    const auto& t = tris[(std::size_t)seedTri];
    if (t[0] >= x.size() || t[1] >= x.size() || t[2] >= x.size()) return false;
    if (t[0] >= x0.size() || t[1] >= x0.size() || t[2] >= x0.size()) return false;

    using sofa::type::Vec3d;
    // CURRENT + REST triangle geometry (double precision, like the official Vec3d engine)
    const Vec3d pa((double)x[t[0]][0], (double)x[t[0]][1], (double)x[t[0]][2]);
    const Vec3d pb((double)x[t[1]][0], (double)x[t[1]][1], (double)x[t[1]][2]);
    const Vec3d pc((double)x[t[2]][0], (double)x[t[2]][1], (double)x[t[2]][2]);
    const Vec3d ra((double)x0[t[0]][0], (double)x0[t[0]][1], (double)x0[t[0]][2]);
    const Vec3d rb((double)x0[t[1]][0], (double)x0[t[1]][1], (double)x0[t[1]][2]);
    const Vec3d rc((double)x0[t[2]][0], (double)x0[t[2]][1], (double)x0[t[2]][2]);

    // ---- their TriangleFEMUtils::computeRotationLarge, current + rest frames ----
    // rows of R = [edgex; edgey; edgez]; edgey = edgez x edgex (unit)
    const Vec3d abCur = pb - pa, acCur = pc - pa;
    const Vec3d rab = rb - ra, rac = rc - ra;
    Vec3d edgex = abCur;      if (edgex.norm() < 1e-12) return false;  edgex.normalize();
    Vec3d edgez = sofa::type::cross(edgex, acCur);
    if (edgez.norm() < 1e-12) return false;  edgez.normalize();
    const Vec3d edgey = sofa::type::cross(edgez, edgex);
    Vec3d redgex = rab;       if (redgex.norm() < 1e-12) return false; redgex.normalize();
    Vec3d redgez = sofa::type::cross(redgex, rac);
    if (redgez.norm() < 1e-12) return false; redgez.normalize();
    const Vec3d redgey = sofa::type::cross(redgez, redgex);

    // rotatedInitialElements (their initLarge, rest coords in the rest frame):
    //   [0]=(0,0), [1]=(bx,0), [2]=(cx,cy)
    const double rotInit1x = sofa::type::dot(redgex, rab);
    const double rotInit2x = sofa::type::dot(redgex, rac);
    const double rotInit2y = sofa::type::dot(redgey, rac);

    // deformed edges in the CURRENT corotational frame (their accumulateForceLarge)
    const double B0 = sofa::type::dot(edgex, abCur);   // deforme_b[0]
    const double C0 = sofa::type::dot(edgex, acCur);   // deforme_c[0]
    const double C1 = sofa::type::dot(edgey, acCur);   // deforme_c[1]
    if (std::fabs(B0) < 1e-12 || std::fabs(C1) < 1e-12)
        return false;

    // ---- their strain (isotropic large: fullMethod=false) ----
    // Depl   = [0, 0, rotInit1x - B0, 0, rotInit2x - C0, rotInit2y - C1]
    // J      = computeStrainDisplacementLocal(deforme_b, deforme_c):
    //          J[2][0] = 1/B0, J[2][2] = -C0/(B0*C1), J[4][2] = J[5][1] = 1/C1
    // strain = J^T * Depl (partial): [0]=J[2][0]*D[2], [1]=J[5][1]*D[5],
    //          [2]=J[2][2]*D[2] + J[4][2]*D[4]   <- D[4] = rotInit2x - C0 is NOT zero
    const double d2 = rotInit1x - B0;
    const double d4 = rotInit2x - C0;
    const double d5 = rotInit2y - C1;
    const double strain0 = d2 / B0;
    const double strain1 = d5 / C1;
    const double strain2 = -C0 * d2 / (B0 * C1) + d4 / C1;

    // ---- their material matrix (computeMaterialStiffness + initLarge's area) ----
    // K = E/(1-p^2) * area * [[1,p,0],[p,1,0],[0,0,(1-p)/2]], area = REST area
    const double area = rotInit1x * rotInit2y * 0.5;
    double E = 300.0, p = 0.3;   // the comparison scene's values (fallback)
    if (m_femForceField)
    {
        const auto& yv = m_femForceField->d_youngModulus.getValue();
        const auto& pv = m_femForceField->d_poissonRatio.getValue();
        if (!yv.empty()) E = (double)yv[0];
        if (!pv.empty()) p = (double)pv[0];
    }
    const double scale = E / (1.0 - p * p) * area;
    const double s0 = scale * (strain0 + p * strain1);
    const double s1 = scale * (p * strain0 + strain1);
    const double s2 = scale * (1.0 - p) * 0.5 * strain2;
    outS0 = s0; outS1 = s1; outS2 = s2;

    // ---- their direction: the wrapper's de-noised analytic eigenvector of
    // [[s0,s2],[s2,s1]] for max |lambda|, rotated to the global frame by the
    // TOPOLOGY-ORDER frame (frame_x = ab, frame_y = n x ab - the same convention
    // our optim FEM's stored frame uses), then dir = cross(n, evGlobal) ----
    const double str = s0 + s1;
    const double sdisc = std::sqrt((s0 - s1) * (s0 - s1) + 4.0 * s2 * s2);
    const double lam1 = 0.5 * (str + sdisc), lam2 = 0.5 * (str - sdisc);
    const double lam = (std::fabs(lam1) >= std::fabs(lam2)) ? lam1 : lam2;
    Vec3d evLocal;
    if (std::fabs(s2) > 1e-14)
        evLocal = Vec3d(s2, lam - s0, 0.0);
    else
        evLocal = (std::fabs(s0) >= std::fabs(s1)) ? Vec3d(1.0, 0.0, 0.0)
                                                   : Vec3d(0.0, 1.0, 0.0);
    if (evLocal.norm() < 1e-14)
        return false;
    evLocal.normalize();
    const Vec3d n = sofa::type::cross(abCur, acCur);
    Vec3d fx = abCur; fx.normalize();
    Vec3d fy = sofa::type::cross(n, abCur); fy.normalize();
    const Vec3d evG = fx * evLocal[0] + fy * evLocal[1];
    const Vec3d fd = sofa::type::cross(n, evG);
    if (fd.norm() < 1e-14)
        return false;
    // normalize (K4's direction was unit; the official's raw cross carries |n| -
    // both marches normalize internally, this only keeps the prints comparable)
    const double fl = fd.norm();
    dirX = (float)(fd[0] / fl);
    dirY = (float)(fd[1] / fl);
    dirZ = (float)(fd[2] / fl);
    return true;
}

// ============================================================================
// [MULTI-INSTANCE FIX] the commit-time edge table (OPT-32) and the commit-time
// triangle-diff staging (OPT-P2g) are PER-INSTANCE members now (m_edge* /
// m_diff*; declared in CudaTearingEngine.h). They used to be statics of two
// anonymous-namespace template holders (EdgeTableStatics<DataTypes> /
// CommitDiffStatics<DataTypes>): per-INSTANTIATION, i.e. ONE copy per PROCESS
// for every engine of the same DataTypes. Measured consequences in the
// 45-engine scene: a second engine spliced against the FIRST engine's table
// (2 splice MISMATCHes in 3 splice-path commits - the old "self-healing"
// claim did not hold) and read the first engine's diff records. The
// commit/prewarm bodies bind the same local names to the members, so the code
// below the bindings is unchanged. The two helpers that need CUDA calls are
// defined here, out of line.
// ============================================================================
template <class DataTypes>
void CudaTearingEngine<DataTypes>::prewarmEdgeTable(std::size_t nTriangles)
{
    std::size_t cap = 16;
    while (cap < nTriangles * 3 * 2) cap <<= 1;
    auto& keys = m_edgeKeys;
    if (keys.size() >= cap) return;
    keys.assign(cap, ~0ull);
    m_edgeFirstTri.assign(cap, -1);
    m_edgeLiveStamp.assign(cap, 0u);
    m_edgeLkeys.assign(cap, ~0ull);
    m_edgeLstamp.assign(cap, 0u);
}

template <class DataTypes>
bool CudaTearingEngine<DataTypes>::ensureCommitDiff()
{
    if (!m_diffTried)
    {
        m_diffTried = true;
        if (cudaMalloc((void**)&m_diffDBuf, (size_t)(1 + 4 * kDiffRecCap) * sizeof(int)) == cudaSuccess
            && cudaMallocHost((void**)&m_diffPinned, (size_t)(1 + 4 * kDiffRecCap) * sizeof(int)) == cudaSuccess)
        {
            m_diffOk = true;
        }
        else
        {
            if (m_diffDBuf)   { cudaFree(m_diffDBuf);       m_diffDBuf = nullptr; }
            if (m_diffPinned) { cudaFreeHost(m_diffPinned); m_diffPinned = nullptr; }
            m_diffOk = false;
        }
    }
    return m_diffOk;
}




template <class DataTypes>
void CudaTearingEngine<DataTypes>::refreshVisuals()
{
    // SOFA_TEARING_VISUAL_PROBE=1: wall time of each visual model's reinit
    // (updateTopologyAndNormals) - diagnostic only, zero cost when off.
    const bool visProbe = getenv("SOFA_TEARING_VISUAL_PROBE") != nullptr;
    const auto vp0 = std::chrono::steady_clock::now();
    std::vector<sofa::core::visual::VisualModel*> vlist;
    this->getContext()->getObjects(&vlist, sofa::core::objectmodel::BaseContext::SearchDown);
    for (auto* vm : vlist)
    {
        auto* cvm = dynamic_cast<sofa::component::visualmodel::CudaVisualModel<DataTypes>*>(vm);
        if (cvm)
        {
            // [OPT-P2c] DEFER the visual rebuild to draw time. The previous code
            // called cvm->reinit() (-> updateTopologyAndNormals(): the visual
            // element list + normals, O(mesh) host work, 4-8.5 ms at 80K) EAGERLY
            // here - i.e. inside the AnimateEnd tear frames - although the ONLY
            // consumer of those arrays is the GL draw (CudaVisualModel::
            // doUpdateVisual -> updateTopologyAndNormals() unconditionally at
            // every draw). In batch (-g batch) nothing ever draws, so the whole
            // rebuild was dead work charged to the tear frames; in GUI the same
            // rebuild runs at the next draw via doUpdateVisual anyway.
            // needUpdateTopology is exactly the lazy flag handleTopologyChange
            // already uses (TRIANGLESREMOVED -> flag, update at draw) - this is
            // the established pattern, not a new one. No simulation consumer
            // reads the visual arrays (collision uses the topology container).
            cvm->needUpdateTopology = true;
            const auto v0 = std::chrono::steady_clock::now();
            if (visProbe)
                printf("[visual-probe] f=%ld deferred(reinit removed)=%.3f ms\n",
                       (long)m_framesRun,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v0).count());
            // OPT-14: the stats below (lo/hi/rlo/rhi) feed ONLY the
            // SOFA_TEARING_VERBOSE printf at the end of this block - with
            // VERBOSE off (every production run) they are pure waste: three
            // full 40K-position host sweeps + a 40K used-mask + a full
            // triangle sweep, ~0.7-1.7 ms per tear (measured via
            // [visual-probe] total minus reinit). Gate the whole block on the
            // same env var: when VERBOSE is on, the identical computation
            // still runs and prints identical values.
            if (enableProfiling.getValue() && getenv("SOFA_TEARING_VERBOSE") != nullptr)
            {
                const auto& xpos = this->getMState()->read(core::vec_id::read_access::position)->getValue();
                const auto& x0pos = this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();
                float lo = 1e30f, hi = -1e30f, lo0 = 1e30f, hi0 = -1e30f;
                for (std::size_t i = 0; i < xpos.size(); ++i)
                {
                    if ((float)xpos[i][1] < lo) lo = (float)xpos[i][1];
                    if ((float)xpos[i][1] > hi) hi = (float)xpos[i][1];
                }
                for (std::size_t i = 0; i < x0pos.size(); ++i)
                {
                    if ((float)x0pos[i][1] < lo0) lo0 = (float)x0pos[i][1];
                    if ((float)x0pos[i][1] > hi0) hi0 = (float)x0pos[i][1];
                }
                // REFERENCED vertices only (in triangles): distinguishes a real mesh
                // slide from free orphan particles drifting under the contact force.
                float rlo = 1e30f, rhi = -1e30f;
                {
                    std::vector<bool> used(xpos.size(), false);
                    const auto& tris = m_triangleTopology->getTriangles();
                    for (const auto& t : tris)
                        for (int c = 0; c < 3; ++c)
                            if ((int)t[c] < (int)used.size()) used[(std::size_t)t[c]] = true;
                    for (std::size_t i = 0; i < xpos.size(); ++i)
                        if (used[i])
                        {
                            if ((float)xpos[i][1] < rlo) rlo = (float)xpos[i][1];
                            if ((float)xpos[i][1] > rhi) rhi = (float)xpos[i][1];
                        }
                }
                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[vis] rebuilt: nbElem=%d nbVertex=%d stateSize=%d yPos=[%.2f, %.2f] yRef=[%.2f, %.2f] yRest=[%.2f, %.2f]\n",
                       cvm->nbElement, cvm->nbVertex, (int)this->getMState()->getSize(), lo, hi, rlo, rhi, lo0, hi0);
            }
        }
    }
    if (visProbe)
        printf("[visual-probe] f=%ld total(refreshVisuals incl. lookup)=%.3f ms\n",
               (long)m_framesRun,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vp0).count());
}

// ============================================================================
// [OPT-P2a] Fill the persistent flat-hash edge table EXACTLY at bwdInit, so the
// FIRST topology commit takes the OPT-17b splice instead of the full
// re-derivation. Measured at 80K (N=30, mean of per-run worsts): full
// re-derivation 27.3 ms = 44% of the tear frame; splice 1.8 ms (the f18 warm
// path). OPT-32 already pre-warms the CAPACITY (the 12.8 ms assign fill) but
// leaves the table empty (s_mainExact=false) - the first commit still rescans
// all 240K corners. This closes that gap.
//
// Safety contract: the scan below is the commit's full re-derivation
// BYTE-FOR-BYTE (same first-seen order: triangles ascending, corners 0-1-2,
// same probe rules) into a TEMP array. The container's load-time d_edge uses
// a DIFFERENT convention (createEdgeSetArray: corner pairs (t[j+1],t[j+2]),
// unsorted "border" orientation) - same edge SET, different bytes (measured:
// 120400 == 120400, byte-mismatch at 80K). On a set-equal/order-different
// result the tables are adopted AND d_edge is rewritten into the commit-
// canonical order + the container's edge shells are rebuilt
// (rebuildAdjacencyFast) - exactly the container state today's first full
// commit produces. On a true SET mismatch we print loudly and leave
// s_mainExact=false (the first commit takes today's full path, which also
// clears and rebuilds the tables itself: no stale state can leak). The
// splice precondition triFirstEdge.size()==oldTriCount holds by
// construction (we assign T here, the mesh is unchanged until the first
// tear).
// ============================================================================
template <class DataTypes>
void CudaTearingEngine<DataTypes>::prewarmEdgeTableExact()
{
    if (!m_triangleTopology || m_numTriangles <= 0)
        return;
    auto& keys         = m_edgeKeys;
    auto& firstTri     = m_edgeFirstTri;
    auto& liveStamp    = m_edgeLiveStamp;
    auto& lkeys        = m_edgeLkeys;
    auto& lstamp       = m_edgeLstamp;
    auto& triFirstEdge = m_edgeTriFirstEdge;
    auto& s_epoch      = m_edgeEpoch;
    auto& s_mainExact  = m_edgeMainExact;
    // [MULTI-INSTANCE FIX] the table is a per-INSTANCE member now (was an
    // EdgeTableStatics<DataTypes> per-instantiation static: one copy per
    // process). The comment this replaces claimed a mesh mismatch "degrades to
    // the full path (self-healing)" - measured FALSE: a second engine splicing
    // against the first engine's table corrupted edge rows (2 MISMATCHes in 3
    // splice-path commits of the 45-engine scene).
    if (s_mainExact)
        return;

    // Force the container's lazy edge array, then read it for the verify.
    const auto& edges     = m_triangleTopology->d_edge.getValue();
    const auto& triangles = m_triangleTopology->getTriangles();
    const int T = (int)triangles.size();
    if (T <= 0 || T != m_numTriangles)
        return;

    // Same capacity rule as the commit, with a +256-triangle margin so early
    // growth commits never hit tableGrew (which breaks the splice precondition
    // and forces one cold commit).
    std::size_t cap = 16;
    while (cap < (std::size_t)(T + 256) * 3 * 2) cap <<= 1;
    if (keys.size() < cap)
    {
        keys.assign(cap, ~0ull);
        firstTri.assign(cap, -1);
        liveStamp.assign(cap, 0u);
        lkeys.assign(cap, ~0ull);
        lstamp.assign(cap, 0u);
    }
    const std::size_t mask = cap - 1;
    const auto hOf = [&](unsigned long long key)
    { return (std::size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & mask; };
    const unsigned int epoch = (unsigned int)(++s_epoch);

    // The full re-derivation scan, byte-for-byte the commit's rules
    // (scanEmit with mEff=0 over the whole mesh) into a TEMP array.
    std::vector<Edge> ref;
    ref.reserve((std::size_t)T * 3);
    triFirstEdge.assign((std::size_t)T, -1);
    for (int i = 0; i < T; ++i)
    {
        for (int e = 0; e < 3; ++e)
        {
            unsigned a = (unsigned)triangles[i][e], b = (unsigned)triangles[i][(e + 1) % 3];
            if (a > b) std::swap(a, b);
            const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
            // mainFind: live?
            bool live = false;
            {
                std::size_t h = hOf(key);
                while (true)
                {
                    if (liveStamp[h] == 0u && keys[h] == ~0ull) break;   // never used
                    if (liveStamp[h] != 0u && keys[h] == key) { live = true; break; }
                    h = (h + 1) & mask;
                }
            }
            if (live) continue;
            // localSeen (per-epoch scan-local dedup)
            bool seen = false;
            {
                std::size_t h = hOf(key);
                while (true)
                {
                    if (lstamp[h] != epoch) break;
                    if (lkeys[h] == key) { seen = true; break; }
                    h = (h + 1) & mask;
                }
            }
            if (seen) continue;
            ref.push_back(Edge((PointID)a, (PointID)b));
            if (triFirstEdge[i] < 0) triFirstEdge[i] = (int)ref.size() - 1;
            // localAdd
            {
                std::size_t h = hOf(key);
                while (true)
                {
                    if (lstamp[h] != epoch) { lkeys[h] = key; lstamp[h] = epoch; break; }
                    if (lkeys[h] == key) break;
                    h = (h + 1) & mask;
                }
            }
            // mainUpsert(key, i)
            {
                std::size_t h = hOf(key);
                std::size_t tomb = (std::size_t)-1;
                while (true)
                {
                    if (liveStamp[h] != 0u && keys[h] == key) { firstTri[h] = i; break; }
                    if (liveStamp[h] == 0u)
                    {
                        if (keys[h] == ~0ull)
                        {
                            const std::size_t s = (tomb != (std::size_t)-1) ? tomb : h;
                            keys[s] = key; firstTri[s] = i; liveStamp[s] = epoch; break;
                        }
                        if (tomb == (std::size_t)-1) tomb = h;
                    }
                    h = (h + 1) & mask;
                }
            }
        }
    }

    // Byte-verify against the container's load-time array. SOFA's
    // createEdgeSetArray pushes edges in a DIFFERENT convention than the
    // commit's scan (corner pairs (t[j+1],t[j+2]) with unsorted orientation vs
    // (t[e],t[e+1]) sorted) - same edge SET, different order/orientation
    // (measured: 120400 == 120400, byte-mismatch at 80K). On a mismatch the
    // tables are still adopted AND d_edge is rewritten into the commit-
    // canonical order, then the container's edge shells are rebuilt from the
    // rewritten array (rebuildAdjacencyFast - the same call the commit's full
    // path makes). This creates at init exactly the container state today's
    // first commit produces (full re-derivation rewrites d_edge wholesale),
    // so the first commit's splice operates on the same proven state as the
    // certified f18 splice. Post-rewrite the state is re-verified: d_edge must
    // equal the scan output exactly.
    bool eq = ref.size() == edges.size();
    for (std::size_t k = 0; eq && k < ref.size(); ++k)
        eq = ref[k][0] == edges[k][0] && ref[k][1] == edges[k][1];
    if (!eq)
    {
        // same set? (order-independent check via the sorted-key table: every
        // container edge must be live in the table we just built)
        bool sameSet = true;
        for (std::size_t k = 0; sameSet && k < edges.size(); ++k)
        {
            unsigned a = (unsigned)edges[k][0], b = (unsigned)edges[k][1];
            if (a > b) std::swap(a, b);
            const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
            std::size_t h = hOf(key);
            bool live = false;
            while (true)
            {
                if (liveStamp[h] == 0u && keys[h] == ~0ull) break;
                if (liveStamp[h] != 0u && keys[h] == key) { live = true; break; }
                h = (h + 1) & mask;
            }
            if (!live) sameSet = false;
        }
        if (!sameSet || ref.size() != edges.size())
        {
            printf("[edge-prewarm] SET MISMATCH vs container d_edge (ref=%zu container=%zu)"
                   " - NOT adopted, first commit takes the full re-derivation\n",
                   ref.size(), edges.size());
            fflush(stdout);
            return;
        }
        // Adopt: rewrite d_edge into the commit-canonical order and rebuild
        // the shells. All under one write accessor; no events at bwdInit.
        {
            helper::WriteAccessor< Data< sofa::type::vector<Edge> > > edgeW = m_triangleTopology->d_edge;
            edgeW.clear();
            edgeW.reserve(ref.size());
            for (std::size_t k = 0; k < ref.size(); ++k)
                edgeW.push_back(ref[k]);
        }
        m_triangleTopology->rebuildAdjacencyFast();
        // re-verify the post-state
        const auto& edges2 = m_triangleTopology->d_edge.getValue();
        bool eq2 = edges2.size() == ref.size();
        for (std::size_t k = 0; eq2 && k < ref.size(); ++k)
            eq2 = ref[k][0] == edges2[k][0] && ref[k][1] == edges2[k][1];
        if (!eq2)
        {
            // cannot happen without a container bug - refuse loudly
            s_mainExact = false;
            printf("[edge-prewarm] POST-REWRITE MISMATCH - NOT adopted\n");
            fflush(stdout);
            return;
        }
        s_mainExact = true;
        printf("[edge-prewarm] adopted (reordered d_edge to commit-canonical + rebuilt shells):"
               " T=%d edges=%zu cap=%zu (first commit will splice)\n", T, ref.size(), cap);
        fflush(stdout);
        return;
    }
    s_mainExact = true;
    printf("[edge-prewarm] adopted: T=%d edges=%zu cap=%zu (first commit will splice)\n",
           T, ref.size(), cap);
    fflush(stdout);
}

// ============================================================================
// GPU TOPOLOGY CHANGE (useGPUTopology=true)
// ============================================================================

template <class DataTypes>
void CudaTearingEngine<DataTypes>::commitGPUTopologyChange(int newNumTriangles, int newNumVertices,
                                                           const int* vertexNewIndex,
                                                           const int* sourceConn)
{
    const auto tSync0 = std::chrono::steady_clock::now();
    // Diagnostic sub-probe (SOFA_TEARING_COMMIT_PROBE=1): wall time of each
    // commit segment - the connectivity download + triangle rewrite, the edge
    // rebuild, initTopology, the FEM reinits and the visual refresh. Zero cost
    // when off.
    const bool ctProbe = getenv("SOFA_TEARING_COMMIT_PROBE") != nullptr;
    auto ctNow = []()
    { return std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double ctT0 = ctNow();
    double ctTri = 0, ctEdge = 0, ctInit = 0, ctFem = 0;

    // 1. Download the kernel-produced NEW triangle list (the staging buffer, or
    //    the explicitly passed source - the stage-12-only commit reads
    //    d_triangleConnectivity) and rewrite the container's triangle array.
    if (sourceConn == nullptr) sourceConn = m_buffers.d_connStage;
    // OPT-10: the connectivity download lands in PINNED staging (persistent,
    // capacity-grown) - the previous pageable std::vector target cost a slow
    // buffered copy per tear. Same bytes, same order; the array stays host-
    // readable for the triangle + edge rebuild loops below. Fallback = the
    // previous pageable path if the pinned allocation fails.
    static int* s_pinnedTris = nullptr;
    static std::size_t s_pinnedCap = 0;
    static std::vector<int> s_pageableFallback;
    const std::size_t needTris = (std::size_t)newNumTriangles * 3;
    int* hostTris = nullptr;
    if (needTris > 0)
    {
        if (needTris > s_pinnedCap)
        {
            if (s_pinnedTris) { cudaFreeHost(s_pinnedTris); s_pinnedTris = nullptr; }
            s_pinnedCap = needTris + needTris / 2;   // headroom: grow amortized
            if (cudaMallocHost((void**)&s_pinnedTris, s_pinnedCap * sizeof(int)) != cudaSuccess)
            {
                s_pinnedTris = nullptr;
                s_pinnedCap = 0;
            }
        }
        if (s_pinnedTris)
        {
            hostTris = s_pinnedTris;
        }
        else
        {
            s_pageableFallback.resize(needTris);
            hostTris = s_pageableFallback.data();
        }
        // [OPT-P2g] the FULL D2H download moved below the fast-patch attempt:
        // it is the FALLBACK path only (see the write loop); the fast path
        // materializes hostTris from the patched container instead.
    }
    using Triangle = sofa::core::topology::Triangle;
    using Edge = sofa::core::topology::Edge;
    using PointID = sofa::core::topology::BaseMeshTopology::PointID;
    // OPT-17a: when the container will take the incremental tav patch
    // (topoFast + lazy + non-AB - the same env gating the container applies
    // internally), the write loop ALSO diffs old vs new triangles. The commit
    // preserves triangle ids (in-place rewrites + appends), so the diff IS the
    // patch input: for every changed triangle, its id + OLD corners (erase
    // from the previous shells) and id + NEW corners (sorted insert). The
    // flags are static, so the cost when the patch is off is one branch.
    static const bool topoPatch =
        [&]()
        {
            const char* eF = getenv("SOFA_TEARING_TOPO_FAST");
            const char* eL = getenv("SOFA_TEARING_TOPO_LAZY");
            const char* eA = getenv("SOFA_TEARING_TOPO_AB");
            return (!eF || eF[0] != '0') && (!eL || eL[0] != '0') && !(eA && eA[0] == '1');
        }();
    const int oldTriCount = [&]()
    {
        helper::ReadAccessor< Data< sofa::type::vector<Triangle> > > triR = m_triangleTopology->d_triangle;
        return (int)triR.size();
    }();
    const bool doPatch = topoPatch && oldTriCount > 0 && oldTriCount <= newNumTriangles;   // ids preserved (never shrink; initial build -> full)
    std::vector<int> tavEraseIds, tavEraseOld, tavInsertIds, tavInsertNew;
    if (doPatch)
    {
        tavEraseIds.reserve(256);
        tavEraseOld.reserve(768);
        tavInsertIds.reserve(256);
        tavInsertNew.reserve(768);
    }
    // [OPT-P2g] FAST PATH: patch the container from the commit-time device
    // change records (O(changed)) instead of downloading the full array +
    // diffing all 80K rows (measured 1.5-2.3 ms/commit). The records were
    // appended by launchDiffConnAppend at the split path's two device
    // copy-back sites (post-split, post-incise); m_splitDiffCollected gates
    // the path (host-path commits, init/self-test commits and any diff
    // fault/overflow leave it clear). Apply semantics == the write loop's
    // byte-diff: the ERASE old corners are the container's CURRENT row (the
    // single pre-commit source of truth), the NEW corners are the LAST record
    // per id (records accumulate in kernel execution order; the stable sort
    // keeps that order within equal ids), and a net-unchanged row (container
    // row == final row) is skipped exactly like the byte-identical check did.
    // hostTris is then materialized from the patched container (a host memcpy)
    // so every downstream consumer (the edge splice scan, the splice-verify
    // referee, the ctTrace prints) sees byte-identical input to the full path.
    bool fastPatchApplied = false;
    const bool tryFastPatch = doPatch && m_splitDiffCollected
                              && ensureCommitDiff();
    m_splitDiffCollected = false;   // consume the cookie (either branch)
    if (tryFastPatch)
    {
        // [MULTI-INSTANCE FIX] the diff staging is this engine's m_diffDBuf /
        // m_diffPinned pair (was the CommitDiffStatics process-wide block: a
        // second engine read the FIRST engine's records). Same layout.
        // ONE synchronous pinned readback: [count | records] - one contiguous
        // device block (m_diffDBuf), so the single transfer is fully in-bounds.
        // ~512 KB pinned D2H - cheaper under WDDM than a 4-byte sync + a
        // second transfer.
        cudaMemcpy(m_diffPinned, m_diffDBuf,
                   (std::size_t)(1 + 4 * kDiffRecCap) * sizeof(int),
                   cudaMemcpyDeviceToHost);
        const int nRec = m_diffPinned[0];
        if (nRec >= 0 && nRec <= kDiffRecCap)
        {
            struct DiffRec { int id, n0, n1, n2; };
            DiffRec* recs = reinterpret_cast<DiffRec*>(m_diffPinned + 1);
            std::stable_sort(recs, recs + nRec,
                             [](const DiffRec& a, const DiffRec& b) { return a.id < b.id; });
            bool okApply = true;
            int k = 0;
            helper::WriteAccessor< Data< sofa::type::vector<Triangle> > > triA =
                m_triangleTopology->d_triangle;
            triA.resize((std::size_t)newNumTriangles);
            while (k < nRec)
            {
                const int id = recs[k].id;
                if (id < 0 || id >= newNumTriangles) { okApply = false; break; }
                int j = k;
                while (j + 1 < nRec && recs[j + 1].id == id) ++j;   // LAST record per id wins
                const int n0 = recs[j].n0, n1 = recs[j].n1, n2 = recs[j].n2;
                if (id < oldTriCount)
                {
                    const Triangle& oldT = triA[id];
                    if ((int)oldT[0] == n0 && (int)oldT[1] == n1 && (int)oldT[2] == n2)
                    {
                        k = j + 1;              // net-unchanged row: skip, container bytes stay
                        continue;
                    }
                    tavEraseIds.push_back(id);
                    tavEraseOld.push_back((int)oldT[0]);
                    tavEraseOld.push_back((int)oldT[1]);
                    tavEraseOld.push_back((int)oldT[2]);
                }
                tavInsertIds.push_back(id);
                tavInsertNew.push_back(n0);
                tavInsertNew.push_back(n1);
                tavInsertNew.push_back(n2);
                triA[id] = Triangle((PointID)n0, (PointID)n1, (PointID)n2);
                k = j + 1;
            }
            if (!okApply)
            {
                // ROLLBACK to the pre-apply container state so the fallback
                // path re-diffs from clean input: the erased ids' OLD corners
                // are exactly what this loop pushed (ascending, each id once)
                // - restore them, drop the appended rows' concern (the
                // fallback write loop rewrites EVERY row from the fresh
                // download), and clear the patch inputs.
                for (std::size_t q = 0; q < tavEraseIds.size(); ++q)
                {
                    const int id = tavEraseIds[q];
                    triA[id] = Triangle((PointID)tavEraseOld[3 * q],
                                        (PointID)tavEraseOld[3 * q + 1],
                                        (PointID)tavEraseOld[3 * q + 2]);
                }
                tavEraseIds.clear(); tavEraseOld.clear();
                tavInsertIds.clear(); tavInsertNew.clear();
                ctTrace("C1 f=%ld commit: FAST patch ABORTED (bad record id) - full path fallback",
                        (long)m_framesRun);
            }
            else
            {
                fastPatchApplied = true;
                if (needTris > 0 && hostTris != nullptr)
                    std::memcpy(hostTris, &triA[0], needTris * sizeof(int));
                if (ctProbe)
                    printf("[commit-probe] FAST patch f=%ld recs=%d newTri=%d\n",
                           (long)m_framesRun, nRec, newNumTriangles);
                ctTrace("C1 f=%ld commit(FAST): recs=%d triA written size=%zu hostTris0=[%d %d %d]",
                        (long)m_framesRun, nRec, (std::size_t)newNumTriangles,
                        nRec > 0 ? hostTris[0] : 0, nRec > 0 ? hostTris[1] : 0,
                        nRec > 0 ? hostTris[2] : 0);
            }
        }
    }
    if (!fastPatchApplied)
    {
        // [OPT-P2g] FALLBACK (the unchanged contract): the full D2H download
        // + the O(mesh) byte-diff write loop. Runs for host-path commits,
        // init/self-test commits, any diff fault, and diff-count overflow.
        if (needTris > 0 && hostTris != nullptr)
            cudaMemcpy(hostTris, sourceConn, needTris * sizeof(int), cudaMemcpyDeviceToHost);
        helper::WriteAccessor< Data< sofa::type::vector<Triangle> > > triA = m_triangleTopology->d_triangle;
        if (doPatch)
        {
            // In-place write: unchanged triangles keep their bytes (no
            // clear() + 80K push_backs); resize() grows the array without
            // touching the preserved prefix. The old corners are read before
            // each slot is overwritten.
            triA.resize((std::size_t)newNumTriangles);
            for (int i = 0; i < newNumTriangles; ++i)
            {
                const int a = hostTris[3*i], b = hostTris[3*i+1], c = hostTris[3*i+2];
                if (i < oldTriCount)
                {
                    const Triangle& ot = triA[i];
                    if (ot[0] == (PointID)a && ot[1] == (PointID)b && ot[2] == (PointID)c)
                        continue;                          // byte-identical: not in the diff
                    tavEraseIds.push_back(i);
                    tavEraseOld.push_back((int)ot[0]);
                    tavEraseOld.push_back((int)ot[1]);
                    tavEraseOld.push_back((int)ot[2]);
                }
                tavInsertIds.push_back(i);
                tavInsertNew.push_back(a);
                tavInsertNew.push_back(b);
                tavInsertNew.push_back(c);
                triA[i] = Triangle((PointID)a, (PointID)b, (PointID)c);
            }
        }
        else
        {
            triA.clear();
            // OPT-8: exact reserve - kills the ~17 growth reallocations of the
            // 80K-element vector; same push order, same output.
            triA.reserve((std::size_t)newNumTriangles);
            for (int i = 0; i < newNumTriangles; ++i)
                triA.push_back(Triangle((PointID)hostTris[3*i], (PointID)hostTris[3*i+1], (PointID)hostTris[3*i+2]));
        }
        ctTrace("C1 f=%ld commit: triA written size=%zu (asked %d) hostTris0=[%d %d %d]",
                (long)m_framesRun, triA.size(), newNumTriangles,
                hostTris[0], hostTris[1], hostTris[2]);
    }
    // 13-STAGE PROFILE: measured unconditionally (the [commit-probe] print above
// stays probe-gated); the chrono reads are nanosecond-scale against segments
// that are milliseconds wide.
ctTri = ctNow() - ctT0;
    // 2. Edge array update (first-seen order; matches what the container's
    //    createEdgeSetArray derives - the same edge SET, which is all
    //    downstream consumers need).
    //    OPT-5: the unordered_set is replaced by a flat open-addressing table
    //    (measured 17-21 ms per tear at 80K for the set, dominated by its node
    //    allocations). SAME OUTPUT: the table only answers has-key/insert, and
    //    the loop order (triangles ascending, corners 0-1-2) is unchanged, so
    //    the edge sequence is byte-identical to the set version.
    //    OPT-16d: the table is PERSISTED across tears (the old code filled a
    //    fresh 4-8 MB table = a multi-MB memset on EVERY tear).
    //    OPT-17b: when the OPT-17a diff was collected (doPatch) and the
    //    persistent structures are initialized, the edge array is SPLICED
    //    instead of fully re-derived. Triangle ids are preserved and only
    //    triangles >= m (the lowest changed id) can change the first-seen
    //    sequence, so:
    //      - d = the first edge position contributed by a triangle >= m
    //        (read from the persistent per-triangle firstEdge index) - edges
    //        [0, d) come from unchanged triangles and are KEPT byte-identical;
    //      - pairs whose every old triangle changed are dead: their table
    //        entries are tombstoned (liveness decided from the OLD
    //        trianglesAroundVertex, still pre-patch here, plus the changed
    //        set - exact, since unchanged triangles keep their corners);
    //      - the suffix [d, ..) is re-derived from triangles [m, newCount)
    //        with the same probe rules as the full scan - the result is
    //        byte-identical to the full re-derivation (first-seen order over
    //        all triangles; SOFA_TEARING_EDGE_SPLICE_VERIFY=1 re-derives the
    //        full array into a temp and byte-compares it, loud).
    //    The main table now stores (key, firstTriangle, live): firstTriangle
    //    is immutable for a live pair (< m its edge is in the kept prefix),
    //    and tombstone deletion keeps the table EXACT across splices, so no
    //    per-epoch invalidation is needed anymore. A per-commit scan-local
    //    table (epoch stamps, OPT-16d trick) dedups within the scan. Any
    //    broken precondition (first commit, table growth, shrinking triangle
    //    array) falls back to the full re-derivation, which remains the
    //    contract (det-check is the referee).
    // OPT-20: the splice boundary survives this block - the container's
    // incremental eav patch needs it (-1 = no splice -> full eav fill there).
    // OPT-20b: the vertices whose eav shells can hold stale (>= eavCut)
    // entries - exactly the endpoints of the dropped OLD suffix edges
    // [d, oldEdgeCount) - captured before the resize truncates edgeA.
    // OPT-P4a: the FEM reinits need the boundary too: triangle ids [0, spliceM)
    // are byte-identical across this commit, so the FEMs' per-triangle tables
    // for those ids are still exact. -1 = the edge block did not run/splice ->
    // the FEMs fall back to their full reinit().
    int eavCut = -1;
    int spliceM = -1;
    std::vector<int> eavAffected;
    {
        helper::WriteAccessor< Data< sofa::type::vector<Edge> > > edgeA = m_triangleTopology->d_edge;
        // Table size: next power of two >= 2x the upper bound of distinct edges
        // (3 per triangle, <= 1.5x load factor at the theoretical maximum).
        // OPT-32: the six persistent structures below used to be function-local
        // statics here, then EdgeTableStatics<DataTypes> (file scope) so bwdInit
        // could pre-warm them (the first assign fill was 12.8 ms of the first
        // commit frame). [MULTI-INSTANCE FIX] they are PER-INSTANCE members now
        // (m_edge*) - the shared statics made a second engine splice against the
        // FIRST engine's table (measured: corrupted edge rows in the 45-engine
        // scene). These local references bind to this engine's members - same
        // names, same objects per instance, same code below.
        auto& keys         = m_edgeKeys;
        auto& firstTri     = m_edgeFirstTri;
        auto& liveStamp    = m_edgeLiveStamp;
        auto& lkeys        = m_edgeLkeys;
        auto& lstamp       = m_edgeLstamp;
        auto& triFirstEdge = m_edgeTriFirstEdge;
        auto& s_epoch      = m_edgeEpoch;
        auto& s_mainExact  = m_edgeMainExact;
        ++s_epoch;
        const unsigned int curEpoch = (unsigned int)s_epoch;

        std::size_t cap = 16;
        while (cap < (std::size_t)newNumTriangles * 3 * 2) cap <<= 1;
        bool tableGrew = false;
        if (keys.size() < cap)
        {
            keys.assign(cap, ~0ull);
            firstTri.assign(cap, -1);
            liveStamp.assign(cap, 0u);
            lkeys.assign(cap, ~0ull);
            lstamp.assign(cap, 0u);
            tableGrew = true;
            s_mainExact = false;   // live entries lost -> the splice precondition breaks
        }
        const std::size_t mask = cap - 1;
        const auto hOf = [&](unsigned long long key)
        { return (std::size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & mask; };

        // ---- main table ops (exact live-pair set; tombstones keep probes correct)
        const auto mainFind = [&](unsigned long long key) -> long
        {
            std::size_t h = hOf(key);
            while (true)
            {
                if (liveStamp[h] == 0u && keys[h] == ~0ull) return -1;   // never used: end of chain
                if (liveStamp[h] != 0u && keys[h] == key) return (long)h;
                h = (h + 1) & mask;
            }
        };
        const auto mainUpsert = [&](unsigned long long key, int t)
        {
            std::size_t h = hOf(key);
            std::size_t tomb = (std::size_t)-1;
            while (true)
            {
                if (liveStamp[h] != 0u && keys[h] == key) { firstTri[h] = t; return; }
                if (liveStamp[h] == 0u)
                {
                    if (keys[h] == ~0ull)   // never used: insert here or at the first tombstone
                    {
                        const std::size_t s = (tomb != (std::size_t)-1) ? tomb : h;
                        keys[s] = key; firstTri[s] = t; liveStamp[s] = curEpoch; return;
                    }
                    if (tomb == (std::size_t)-1) tomb = h;
                }
                h = (h + 1) & mask;
            }
        };
        const auto mainKill = [&](unsigned long long key)
        {
            const long s = mainFind(key);
            if (s >= 0) liveStamp[s] = 0u;   // tombstone: lookups continue past it
        };
        // ---- scan-local dedup (current entries form a chain prefix, so a
        // lookup may stop at the first non-current slot - the OPT-16d rule)
        const auto localSeen = [&](unsigned long long key) -> bool
        {
            std::size_t h = hOf(key);
            while (true)
            {
                if (lstamp[h] != curEpoch) return false;
                if (lkeys[h] == key) return true;
                h = (h + 1) & mask;
            }
        };
        const auto localAdd = [&](unsigned long long key)
        {
            std::size_t h = hOf(key);
            while (true)
            {
                if (lstamp[h] != curEpoch) { lkeys[h] = key; lstamp[h] = curEpoch; return; }
                if (lkeys[h] == key) return;
                h = (h + 1) & mask;
            }
        };
        // ---- the shared first-seen scan (the full path is the same loop with
        // mEff = 0 after the table is cleared)
        const auto scanEmit = [&](int tStart, int tEnd, int mEff)
        {
            int pos = (int)edgeA.size();
            for (int i = tStart; i < tEnd; ++i)
            {
                for (int e = 0; e < 3; ++e)
                {
                    unsigned a = (unsigned)hostTris[3*i+e], b = (unsigned)hostTris[3*i+(e+1)%3];
                    if (a > b) std::swap(a, b);
                    const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
                    const long ms = mainFind(key);
                    if (ms >= 0 && firstTri[ms] < mEff) continue;   // kept-prefix edge
                    if (localSeen(key)) continue;                   // emitted earlier this scan
                    edgeA.push_back(Edge((PointID)a, (PointID)b));
                    if (triFirstEdge[i] < 0) triFirstEdge[i] = pos;
                    ++pos;
                    localAdd(key);
                    mainUpsert(key, i);   // i is the pair's first current occurrence
                }
            }
        };

        // Old triangle count / edge count, before any modification.
        const int oldEdgeCount = (int)edgeA.size();

        // ---- decide splice vs full
        bool splice = doPatch && s_mainExact && !tableGrew
                      && triFirstEdge.size() == (std::size_t)oldTriCount;
        int m = oldTriCount, d = oldEdgeCount;
        if (splice)
        {
            m = tavEraseIds.empty() ? oldTriCount : tavEraseIds[0];   // eraseIds collected ascending
            // d = first edge position contributed by a triangle >= m
            d = -1;
            for (int t = m; t < oldTriCount; ++t)
                if (triFirstEdge[t] >= 0) { d = triFirstEdge[t]; break; }
            if (d < 0) d = oldEdgeCount;   // no suffix edges existed -> append from the end
            if (m < 0 || d < 0 || d > oldEdgeCount) splice = false;
        }

        // ---- liveness + tombstones (splice only; the container's
        // trianglesAroundVertex still holds the OLD topology here)
        if (splice)
        {
            const auto isChanged = [&](int c)
            { return std::binary_search(tavEraseIds.begin(), tavEraseIds.end(), c); };
            for (std::size_t p = 0; p < tavEraseIds.size() && splice; ++p)
            {
                const int* oc = &tavEraseOld[3 * p];
                for (int e = 0; e < 3 && splice; ++e)
                {
                    unsigned a = (unsigned)oc[e], b = (unsigned)oc[(e + 1) % 3];
                    if (a > b) std::swap(a, b);
                    const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
                    const long ms = mainFind(key);
                    if (ms < 0) continue;                    // already absent (dead earlier)
                    if (firstTri[ms] < m) continue;          // kept-prefix edge: never dead
                    // dead iff every OLD triangle containing the pair is changed
                    bool alive = false;
                    const auto& sa = m_triangleTopology->getTrianglesAroundVertex((PointID)a);
                    const auto& sb = m_triangleTopology->getTrianglesAroundVertex((PointID)b);
                    for (std::size_t ia = 0; ia < sa.size() && !alive; ++ia)
                        for (std::size_t ib = 0; ib < sb.size() && !alive; ++ib)
                            if (sa[ia] == sb[ib] && !isChanged((int)sa[ia]))
                                alive = true;
                    if (!alive) mainKill(key);
                }
            }
        }

        if (splice)
        {
            // Keep [0, d), drop the suffix, re-derive it from triangles [m, ..).
            eavCut = d;   // OPT-20: the container's eav patch truncates at this boundary
            spliceM = m;  // OPT-P4a: the FEM tables' exact prefix for reinitFrom()
            // OPT-20b: dedupe the suffix endpoints with an epoch-stamped flat
            // hash (OPT-16d trick) - O(suffix edges), no per-tear clearing.
            // A shell holds entry e only for e's endpoints, so this set is
            // EXACTLY the shells with possible stale (>= d) entries; any
            // vertex outside it has all entries < d by construction.
            {
                static std::vector<unsigned int> eavStamp;
                static unsigned int eavEpoch = 0;
                if (eavStamp.size() < (std::size_t)newNumVertices)
                    eavStamp.resize((std::size_t)newNumVertices, 0u);
                ++eavEpoch;
                eavAffected.clear();
                eavAffected.reserve(2 * (std::size_t)(oldEdgeCount - d) + 8);
                for (int e = d; e < oldEdgeCount; ++e)
                    for (int k = 0; k < 2; ++k)
                    {
                        const unsigned int v = (unsigned int)edgeA[e][k];
                        if (v >= eavStamp.size()) continue;   // pathological: the container bounds-checks and falls back
                        if (eavStamp[v] != eavEpoch)
                        {
                            eavStamp[v] = eavEpoch;
                            eavAffected.push_back((int)v);
                        }
                    }
            }
            edgeA.resize((std::size_t)d);
            if (triFirstEdge.size() < (std::size_t)newNumTriangles)
                triFirstEdge.resize((std::size_t)newNumTriangles, -1);
            for (int t = m; t < newNumTriangles; ++t) triFirstEdge[t] = -1;
            scanEmit(m, newNumTriangles, m);
            if (getenv("SOFA_TEARING_EDGE_SPLICE_VERIFY") && getenv("SOFA_TEARING_EDGE_SPLICE_VERIFY")[0] == '1')
            {
                // Reference: the full re-derivation into a temp, byte-compared.
                std::vector<unsigned long long> vkeys(cap, ~0ull);
                std::vector<unsigned int> vstamp(cap, 0u);
                std::vector<Edge> ref;
                ref.reserve((std::size_t)newNumTriangles * 3);
                for (int i = 0; i < newNumTriangles; ++i)
                    for (int e = 0; e < 3; ++e)
                    {
                        unsigned a = (unsigned)hostTris[3*i+e], b = (unsigned)hostTris[3*i+(e+1)%3];
                        if (a > b) std::swap(a, b);
                        const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
                        std::size_t h = hOf(key);
                        while (true)
                        {
                            if (vstamp[h] != 1u) { vkeys[h] = key; vstamp[h] = 1u;
                                ref.push_back(Edge((PointID)a, (PointID)b)); break; }
                            if (vkeys[h] == key) break;
                            h = (h + 1) & mask;
                        }
                    }
                const bool eq = ref.size() == edgeA.size()
                    && [&]()
                    {
                        for (std::size_t k = 0; k < ref.size(); ++k)
                            if (ref[k][0] != edgeA[k][0] || ref[k][1] != edgeA[k][1])
                                return false;
                        return true;
                    }();
                printf("[edge-splice-verify] m=%d d=%d oldE=%d newE=%d ref=%zu -> %s\n",
                       m, d, oldEdgeCount, (int)edgeA.size(), ref.size(), eq ? "OK" : "MISMATCH");
                fflush(stdout);
            }
        }
        else
        {
            // Full re-derivation (the contract): clear the main table (it must
            // end up EXACT) and rescan everything.
            if (!s_mainExact || tableGrew)
            {
                std::fill(keys.begin(), keys.end(), ~0ull);
                std::fill(liveStamp.begin(), liveStamp.end(), 0u);
            }
            s_mainExact = true;
            triFirstEdge.assign((std::size_t)newNumTriangles, -1);
            edgeA.clear();
            // OPT-8: reserve the upper bound (3 per triangle) - kills the growth
            // reallocations of a 240K-element vector; same push order, same output.
            edgeA.reserve((std::size_t)newNumTriangles * 3);
            scanEmit(0, newNumTriangles, 0);
            spliceM = 0;   // OPT-P4a: full re-derivation -> nothing is kept exact
        }
    }
    ctEdge = ctNow() - ctT0 - ctTri;
    // 3. The vertex count, then the adjacency update. OPT-17a: when the diff
    //    was collected above, the container patches trianglesAroundVertex
    //    incrementally (ids are preserved) and only the eav build runs at
    //    full cost; every precondition failure falls back to the full
    //    rebuildAdjacencyFast() internally.
    const sofa::Size nbPointsBefore = m_triangleTopology->getNbPoints();
    m_triangleTopology->setNbPoints((sofa::Size)newNumVertices);
    // OPT-6: the flat-hash adjacency rebuild (byte-identical to initTopology();
    // proved per-call by SOFA_TEARING_TOPO_AB=1, which runs both and compares).
    // The fast path falls back to initTopology() internally on any input
    // inconsistency, so initTopology's behavior remains the contract.
    // SOFA_TEARING_TOPO_FAST=0 restores the reference initTopology() call.
    static const bool topoFast =
        [](){ const char* e = getenv("SOFA_TEARING_TOPO_FAST"); return !e || e[0] != '0'; }();
    if (topoFast)
    {
        if (doPatch)
        {
            sofa::component::topology::container::dynamic::CudaTriangleSetTopologyContainer::AdjacencyPatch p;
            p.active = true;
            p.nbPointsBefore = (std::size_t)nbPointsBefore;
            p.oldTriangleCount = (std::size_t)oldTriCount;
            p.eraseIds = tavEraseIds.data();
            p.eraseOldCorners = tavEraseOld.data();
            p.eraseCount = tavEraseIds.size();
            p.insertIds = tavInsertIds.data();
            p.insertNewCorners = tavInsertNew.data();
            p.insertCount = tavInsertIds.size();
            p.eavCut = eavCut;   // OPT-20: -1 (no splice) -> the container fills eav the full way
            p.eavAffected = eavAffected.data();   // OPT-20b: empty list + cut>=0 is valid (no stale shells)
            p.eavAffectedCount = eavAffected.size();
            m_triangleTopology->rebuildAdjacencyFast(p);
        }
        else
            m_triangleTopology->rebuildAdjacencyFast();
    }
    else
        m_triangleTopology->initTopology();
    //   refreshDeviceEdgeTable() - refresh the device orientation table so the
    // next tear's path assembly resolves the container's current (historical)
    // orientations. [OPT-P2b] on the splice path eavCut>=0 - the splice keeps
    // d_edge[0, eavCut) byte-identical, so the refresh uploads ONLY the changed
    // suffix; any non-splice path leaves eavCut=-1 and uploads the whole array.
    refreshDeviceEdgeTable(eavCut);
    ctInit = ctNow() - ctT0 - ctTri - ctEdge;
    ctTrace("C2 f=%ld commit: after initTopology nbTri=%d nbPts=%d (asked %d/%d)",
            (long)m_framesRun, (int)m_triangleTopology->getNbTriangles(),
            (int)m_triangleTopology->getNbPoints(), newNumTriangles, newNumVertices);

    // 4. The FEM's tables (l_topology-driven) + the bending springs' EdgeData:
    //    WITHOUT topology events they would stay stale - a reinit rebuilds them
    //    from the now-current container, the same effect as the CPU path's events.
    //    OPT-P4a: on the splice path the per-triangle tables for ids [0, spliceM)
    //    are still exact (byte-identical corners + unchanged rest positions), so
    //    only the suffix is recomputed - bit-identical to the full reinit().
    //    Any non-splice path (spliceM < 0, full edge re-derivation) uses the
    //    full reinit(), which remains the contract.
    if (spliceM >= 0)
        m_femForceField->reinitFrom((sofa::Index)spliceM);
    else
        m_femForceField->reinit();
    // THE NODE'S OTHER TRIANGULAR FEMs (the comparison scenes' official
    // TriangularFEMForceField<CudaVec3f> driving the twin's elasticity): the GPU
    // commit writes the container + adjacency DIRECTLY and emits NO topology
    // events, so these FEMs never hear about the split-created triangles - their
    // per-triangle tables stay stale (measured: null determinant in
    // computeStrainDisplacementLocal for every new triangle -> division-by-zero
    // exceptions every frame and the new crack points receive NO FEM force: they
    // free-fall and stretch their triangles, visibly distorting the tear).
    // Reinit them exactly like the optim FEM above (the official CPU path gets
    // the same effect from the topology events its modifier emits). Note the
    // optim FEM is NOT in this list - TriangularFEMForceFieldOptim derives from
    // BaseLinearElasticityFEMForceField, not from TriangularFEMForceField.
    for (auto* extraFem : m_extraFEMs)
        if (extraFem)
        {
            if (spliceM >= 0)
                extraFem->reinitFrom((sofa::Index)spliceM);
            else
                extraFem->reinit();
        }
    const double ctFemF = ctProbe ? ctNow() - ctT0 - ctTri - ctEdge - ctInit : 0.0;
    if (m_bendSprings)
        m_bendSprings->reinit();
    ctFem = ctNow() - ctT0 - ctTri - ctEdge - ctInit;
    ctTrace("C3 f=%ld commit: after fem reinit nbTri=%d nbPts=%d",
            (long)m_framesRun, (int)m_triangleTopology->getNbTriangles(),
            (int)m_triangleTopology->getNbPoints());

    // 5. Removal mode only: remap the fixed constraint's indices through the
    //    compaction (old -> new, dropping removed ones - the event-less equivalent
    //    of TopologySubsetIndices::removePostProcess).
    if (vertexNewIndex && m_fixedConstraint)
    {
        // The constraint's indices Data (linked through "@boxROI.indices") is a
        // TopologySubsetData - beginEdit/endEdit is exactly what its
        // PointsRemoved handler would do on the CPU path.
        // The constraint's indices Data is a TopologySubsetIndices (a Data
        // subclass) - beginEdit/endEdit is exactly what its PointsRemoved handler
        // would do on the CPU path.
        auto& idata = m_fixedConstraint->d_indices;
        sofa::type::vector<sofa::Index>* w = idata.beginEdit();
        sofa::type::vector<sofa::Index> remapped;
        remapped.reserve(w->size());
        for (std::size_t q = 0; q < w->size(); ++q)
        {
            const int v = (int)(*w)[q];
            if (v >= 0 && vertexNewIndex[v] >= 0)
                remapped.push_back((sofa::Index)vertexNewIndex[v]);
        }
        *w = remapped;
        idata.endEdit();
    }
    (void)tSync0;
    m_buffers.transport_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tSync0).count();
    // 13-STAGE PROFILE: the topology-commit segments (per tear event). The FEM
    // reinit + visual rebuild are profiled at their own sites (cpu.femReinit /
    // cpu.visualRebuild), so they are NOT repeated here.
    tearing_profile::add("cpu.commit.triRewrite", ctTri);
    tearing_profile::add("cpu.commit.edgeRebuild", ctEdge);
    tearing_profile::add("cpu.commit.initTopo", ctInit);
    // The GPU-route FEM reinit (femF + femBend above) and the remaining
    // tail (visual refresh + rest update): the host route profiles these at
    // cpu.femReinit / cpu.visualRebuild instead.
    tearing_profile::add("cpu.commit.femReinit", ctFem);
    tearing_profile::add("cpu.commit.visualRest", ctNow() - ctT0 - ctTri - ctEdge - ctInit - ctFem);
    if (ctProbe)
    {
        printf("[commit-probe] f=%ld tri=%.3f edge=%.3f initTopo=%.3f femF=%.3f femBend=%.3f rest=%.3f tot=%.3f\n",
               (long)m_framesRun, ctTri, ctEdge, ctInit, ctFemF, ctFem - ctFemF,
               ctNow() - ctT0 - ctTri - ctEdge - ctInit - ctFem, ctNow() - ctT0);
        fflush(stdout);
    }
}

// ============================================================================
// Host helpers for the GPU path assembly - float semantics = the official's
// (MSVC host: float precision, no FMA contraction, so the identical statement
// order here is bit-exact).
// ============================================================================

// compute3PointsBarycoefs (TriangleSetGeometryAlgorithms.inl L500-556) on the
// CURRENT positions: M = (b-a) x (c-a) (Vec.h L566-573 component order);
// norm2 = M.M (L390-396: left-associated accumulation); flat (norm2 < 1e-12)
// -> (1/3, 1/3, 1 - 2/3) with the official's double-literal casts; else
// N = M/norm2 (componentwise, L349-355), coef_a = N . ((b-p) x (c-p)),
// coef_b = N . ((c-p) x (a-p)), coef_c = 1 - (coef_a + coef_b) (L529-549).
static void hostTriBarycoefs(const float a[3], const float b[3], const float c[3],
                             const float p[3], float out[3])
{
    const float ZERO = 1e-12f;
    const float ba0 = b[0] - a[0], ba1 = b[1] - a[1], ba2 = b[2] - a[2];
    const float ca0 = c[0] - a[0], ca1 = c[1] - a[1], ca2 = c[2] - a[2];
    const float M0 = ba1 * ca2 - ba2 * ca1;
    const float M1 = ba2 * ca0 - ba0 * ca2;
    const float M2 = ba0 * ca1 - ba1 * ca0;
    const float norm2 = M0 * M0 + M1 * M1 + M2 * M2;
    if (norm2 < ZERO)
    {
        out[0] = (float)(1.0 / 3.0);
        out[1] = (float)(1.0 / 3.0);
        out[2] = (float)(1.0 - (out[0] + out[1]));
        return;
    }
    const float N0 = M0 / norm2, N1 = M1 / norm2, N2 = M2 / norm2;
    const float bp0 = b[0] - p[0], bp1 = b[1] - p[1], bp2 = b[2] - p[2];
    const float cp0 = c[0] - p[0], cp1 = c[1] - p[1], cp2 = c[2] - p[2];
    const float xa = bp1 * cp2 - bp2 * cp1;   // (b-p) x (c-p)
    const float ya = bp2 * cp0 - bp0 * cp2;
    const float za = bp0 * cp1 - bp1 * cp0;
    const float coef_a = N0 * xa + N1 * ya + N2 * za;
    const float ap0 = a[0] - p[0], ap1 = a[1] - p[1], ap2 = a[2] - p[2];
    const float xb = cp1 * ap2 - cp2 * ap1;   // (c-p) x (a-p)
    const float yb = cp2 * ap0 - cp0 * ap2;
    const float zb = cp0 * ap1 - cp1 * ap0;
    const float coef_b = N0 * xb + N1 * yb + N2 * zb;
    out[0] = coef_a;
    out[1] = coef_b;
    out[2] = (float)(1.0 - (coef_a + coef_b));
}

// computeTriangleCenter (L302-308): (p[t0] + p[t1] + p[t2]) / (Real)3.0 -
// left-associated componentwise add, then a componentwise float divide
// (Vec.h L349-355 divscalar).
static void hostTriCenter(const float a[3], const float b[3], const float c[3], float out[3])
{
    out[0] = (a[0] + b[0] + c[0]) / 3.0f;
    out[1] = (a[1] + b[1] + c[1]) / 3.0f;
    out[2] = (a[2] + b[2] + c[2]) / 3.0f;
}

// ============================================================================
// STAGE 11 - THE SHARED HOST PATH ASSEMBLY
// ----------------------------------------------------------------------------
// Their pathAdaptationObject (TearingAlgorithms.inl L594-716) + the two
// rmFirst/rmLastEdge "Temporary Fix" hacks (their L217-283), expressed over our
// raw device march halves. THE production path builder: splitAlongPathOnGPU
// calls this member, and so does the stage-11 dummy differential
// (stage11SelfTest) - which compares its output element-by-element against the
// REAL official TearingAlgorithms::pathAdaptationObject on the same input.
// ============================================================================
template <class DataTypes>
bool CudaTearingEngine<DataTypes>::assembleStage11Path(
    const typename DataTypes::VecCoord& x,
    const std::vector<sofa::gpu::cuda::CrackStepGPU>& legB,
    const std::vector<sofa::gpu::cuda::CrackStepGPU>& legC,
    const float Pa[3], const float Pb[3], const float Pc[3],
    int indexA,
    std::vector<sofa::gpu::cuda::SplitPathElemGPU>& path,
    bool& rmFirstEdge, bool& rmLastEdge)
{
    path.clear();
    rmFirstEdge = false;
    rmLastEdge = false;

    // their L142-143: type::Vec3 (double) backward/forward - the hacks' sign
    // test dots a float (center - end) difference against these in double.
    const double bwd[3] = { (double)(Pb[0] - Pa[0]), (double)(Pb[1] - Pa[1]), (double)(Pb[2] - Pa[2]) };
    const double fwd[3] = { (double)(Pc[0] - Pa[0]), (double)(Pc[1] - Pa[1]), (double)(Pc[2] - Pa[2]) };

    // one leg's end element (their pathAdaptationObject L609-641 / L677-710):
    //   terminal edgeV0==1 -> the segment end lies INSIDE triangle edgeV1:
    //     barycoefs of the end point in it (host compute3PointsBarycoefs);
    //     |coef-1| < 1e-8 snaps to that corner's VERTEX (POINT element), else
    //     a TRIANGLE element carries the triangle id + the 3 coefs;
    //   terminal edgeV0==0 (the walk broke with no exit edge) or a real last
    //     crossing -> the leg ended ON an edge: no end element; the rm hack
    //     supplies the missing POINT (their topoPath_list[0]/back() == EDGE).
    auto pushLegEnd = [&](std::vector<sofa::gpu::cuda::SplitPathElemGPU>& elems,
                          const sofa::gpu::cuda::CrackStepGPU& last,
                          const float pEnd[3]) -> bool
    {
        if (last.barycoef < 0.0f && (int)last.edgeV0 == 1)
        {
            const int triId = (int)last.edgeV1;
            const int nbT = m_triangleTopology->getNbTriangles();
            if (triId < 0 || triId >= nbT) return 0;
            const auto& t = m_triangleTopology->getTriangle(triId);
            const float a[3] = { x[t[0]][0], x[t[0]][1], x[t[0]][2] };
            const float b[3] = { x[t[1]][0], x[t[1]][1], x[t[1]][2] };
            const float c[3] = { x[t[2]][0], x[t[2]][1], x[t[2]][2] };
            float bc[3];
            hostTriBarycoefs(a, b, c, pEnd, bc);
            int corner = -1;   // their L618-626: abs(coef - 1.0) < EPS (1e-8)
            for (int i = 0; i < 3; ++i)
                if (std::fabs((double)bc[i] - 1.0) < 1e-8) { corner = i; break; }
            sofa::gpu::cuda::SplitPathElemGPU el;
            el.type = 0; el.v0 = 0; el.v1 = 0; el.b0 = 0.f; el.b1 = 0.f; el.b2 = 0.f;
            if (corner >= 0) el.v0 = (int)t[corner];
            else { el.type = 2; el.v0 = triId; el.b0 = bc[0]; el.b1 = bc[1]; el.b2 = bc[2]; }
            elems.push_back(el);
        }
        // else: terminal edgeV0==0, or a real last crossing -> EDGE-ended leg
        return true;
    };

    // the leg's crossings, normalized to the CONTAINER's edge orientation
    // (their computeSegmentMeshIntersection L573-583): the recorded barycoef is
    // from the traversal's candidate vertex; the container edge may store
    // either orientation, so b = (e[0] == rec.v0) ? bary : 1 - bary, and the
    // element carries the container's (e[0], e[1]).
    auto pushCrossings = [&](std::vector<sofa::gpu::cuda::SplitPathElemGPU>& elems,
                             const std::vector<sofa::gpu::cuda::CrackStepGPU>& leg,
                             bool reversed) -> bool
    {
        const int n = (int)leg.size();
        for (int k = 0; k < n; ++k)
        {
            const int i = reversed ? (n - 1 - k) : k;
            const auto& st = leg[(size_t)i];
            if (st.barycoef < 0.0f) continue;   // the terminal record: not a crossing
            const int eid = m_triangleTopology->getEdgeIndex((int)st.edgeV0, (int)st.edgeV1);
            if (eid < 0 || eid >= m_triangleTopology->getNbEdges()) return 0;
            const auto e = m_triangleTopology->getEdge(eid);
            sofa::gpu::cuda::SplitPathElemGPU el;
            el.type = 1; el.v0 = (int)e[0]; el.v1 = (int)e[1];
            el.b0 = ((int)e[0] == (int)st.edgeV0) ? st.barycoef : 1.0f - st.barycoef;
            el.b1 = 0.f; el.b2 = 0.f;
            elems.push_back(el);
        }
        return true;
    };

    // the B leg: [B-end][B crossings reversed]  (their L609-656)
    if (!legB.empty())
    {
        if (!pushLegEnd(path, legB.back(), Pb)) return false;
        if (!pushCrossings(path, legB, true)) return false;
    }
    // Pa  (their L658-661)
    {
        sofa::gpu::cuda::SplitPathElemGPU pa;
        pa.type = 0; pa.v0 = indexA; pa.v1 = 0; pa.b0 = 0.f; pa.b1 = 0.f; pa.b2 = 0.f;
        path.push_back(pa);
    }
    // the C leg: [C crossings][C-end]  (their L663-710)
    if (!legC.empty())
    {
        if (!pushCrossings(path, legC, false)) return false;
        if (!pushLegEnd(path, legC.back(), Pc)) return false;
    }
    if (path.size() <= 1) return false;    // their L215: topoPath_list.size() > 1

    // ---- the two "Temporary Fix" edge hacks (their L217-283) ----
    // A leg that ended ON an edge has no end element; for every triangle of
    // that edge whose center lies BEHIND the end point (dot(center - Pb,
    // backward) > 0 in doubles - their L227-230), the opposite-corner POINT is
    // inserted at the FRONT (rmFirstEdge; per qualifying triangle, and the
    // begin() inserts reverse the shell order - replicated exactly) or pushed
    // at the BACK (rmLastEdge, dot(center - Pc, forward) > 0).
    if (path.front().type == 1)
    {
        const int eid = m_triangleTopology->getEdgeIndex(path.front().v0, path.front().v1);
        if (eid < 0) return false;
        const auto e = m_triangleTopology->getEdge(eid);
        const auto& shell = m_triangleTopology->getTrianglesAroundEdge(eid);
        for (const auto triId : shell)
        {
            const auto& t = m_triangleTopology->getTriangle(triId);
            float cen[3];
            {
                const float a[3] = { x[t[0]][0], x[t[0]][1], x[t[0]][2] };
                const float b[3] = { x[t[1]][0], x[t[1]][1], x[t[1]][2] };
                const float c[3] = { x[t[2]][0], x[t[2]][1], x[t[2]][2] };
                hostTriCenter(a, b, c, cen);
            }
            const double dx = (double)(cen[0] - Pb[0]);
            const double dy = (double)(cen[1] - Pb[1]);
            const double dz = (double)(cen[2] - Pb[2]);
            if (dx*bwd[0] + dy*bwd[1] + dz*bwd[2] > 0.0)
            {
                int idE = 0;
                for (int j = 0; j < 3; ++j)
                    if ((int)t[j] != (int)e[0] && (int)t[j] != (int)e[1]) { idE = j; break; }
                sofa::gpu::cuda::SplitPathElemGPU el;
                el.type = 0; el.v0 = (int)t[idE]; el.v1 = 0; el.b0 = 0.f; el.b1 = 0.f; el.b2 = 0.f;
                path.insert(path.begin(), el);
                rmFirstEdge = true;
            }
        }
    }
    if (path.back().type == 1)
    {
        const int eid = m_triangleTopology->getEdgeIndex(path.back().v0, path.back().v1);
        if (eid < 0) return false;
        const auto e = m_triangleTopology->getEdge(eid);
        const auto& shell = m_triangleTopology->getTrianglesAroundEdge(eid);
        for (const auto triId : shell)
        {
            const auto& t = m_triangleTopology->getTriangle(triId);
            float cen[3];
            {
                const float a[3] = { x[t[0]][0], x[t[0]][1], x[t[0]][2] };
                const float b[3] = { x[t[1]][0], x[t[1]][1], x[t[1]][2] };
                const float c[3] = { x[t[2]][0], x[t[2]][1], x[t[2]][2] };
                hostTriCenter(a, b, c, cen);
            }
            const double dx = (double)(cen[0] - Pc[0]);
            const double dy = (double)(cen[1] - Pc[1]);
            const double dz = (double)(cen[2] - Pc[2]);
            if (dx*fwd[0] + dy*fwd[1] + dz*fwd[2] > 0.0)
            {
                int idE = 0;
                for (int j = 0; j < 3; ++j)
                    if ((int)t[j] != (int)e[0] && (int)t[j] != (int)e[1]) { idE = j; break; }
                sofa::gpu::cuda::SplitPathElemGPU el;
                el.type = 0; el.v0 = (int)t[idE]; el.v1 = 0; el.b0 = 0.f; el.b1 = 0.f; el.b2 = 0.f;
                path.push_back(el);
                rmLastEdge = true;
            }
        }
    }
    return true;
}

// ============================================================================
// STAGE 13: THE SHARED DEVICE INCISE - the exact production block (the
// caller-applied erasures -> the gate -> crackInciseKernel -> the counts
// readback). splitAlongPathOnGPU calls this on every real tear and the
// stage-13 dummy differential drives the same member, so the tested code is
// the production code. See the header for the contract.
// ============================================================================
template <class DataTypes>
double CudaTearingEngine<DataTypes>::runIncise13OnDevice(
    const int* chainBase, int effPairs, int numTriPost, int numVtxPost,
    CudaVec3f* tgtPos, CudaVec3f* tgtVel, CudaVec3f* tgtRest,
    int counts13[4], bool& inciseRan)
{
    inciseRan = false;
    counts13[0] = 0; counts13[1] = 0; counts13[2] = 0; counts13[3] = 0;
    // Their `result > 0` gate (the pair count after the erasures) + the
    // kernel's own MAXCHAIN cap: outside it the incise cannot run - the exact
    // production semantics (verdict (b): the SPLIT-ONLY commit).
    if (effPairs < 1 || effPairs > 2 * CRACK_MARCH_MAX_STEPS)
        return 0.0;
    const bool splitTrace = getenv("SOFA_CUDA_SPLIT_TRACE") != nullptr;
    const int zero4[4] = { 0, 0, 0, 0 };
    cudaMemcpy(m_buffers.d_topoCounts, zero4, sizeof(zero4), cudaMemcpyHostToDevice);
    const double ms13 = sofa::gpu::cuda::launchCrackInciseKernel(
        chainBase, effPairs,
        m_buffers.d_triangleConnectivity, numTriPost, numVtxPost,
        m_buffers.d_triangleNeighbors, m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
        m_buffers.d_connStage, m_buffers.d_topoCounts,
        tgtPos, tgtVel, tgtRest, splitTrace);
    inciseRan = ms13 >= 0.0;
    cudaMemcpy(counts13, m_buffers.d_topoCounts, 4 * sizeof(int), cudaMemcpyDeviceToHost);
    return ms13;
}

// ============================================================================
// STAGES 12 + 13 ON DEVICE: SplitAlongPath -> adjacency rebuild -> Incise
// ----------------------------------------------------------------------------
// The full official split chain (TearingAlgorithms.inl L208-330), ported:
//   1. pathAdaptationObject (their stage 11) + the two rmFirst/rmLastEdge
//      "Temporary Fix" edge hacks build topoPath_list from the march's legs;
//   2. SplitAlongPath (their stage 12) runs in crackSplitKernel;
//   3. the device adjacency (fans + neighbour table) is rebuilt from the split
//      mesh (rebuildAdjacencyAfterSplitKernel - the exact conventions
//      uploadDeviceAdjacency derives) and the split list becomes
//      d_triangleConnectivity;
//   4. the rmFirst/rmLastEdge new_edges erasures (their L303-309);
//   5. InciseAlongEdgeList (their stage 13) runs in crackInciseKernel;
//   6. commit. If the incise fails (or the split created no points - their
//      `result > 0` gate) the official KEEPS the split: SOFA mutates the
//      container inside SplitAlongPath and only the incise is rolled back - so
//      the stage-12-only state is committed to the CPU + device and the event
//      does not count a tear (their m_fractureNumber).
// ============================================================================

// STAGE 11 latch: set once the device path assembly (assembleStage11PathKernel)
// and the host assembleStage11Path ever disagree, so the host assembly stays
// authoritative from then on. SOFA_CUDA_STAGE11_HOST=1 forces the host assembly
// from the start (same pattern as the pick/endpoints host latches).
// [MULTI-INSTANCE FIX] these are PER-INSTANCE members now
// (m_stage11HostLatch / m_stage11Checks) - the file statics were one copy per
// PROCESS, so a 45-engine scene left engines 8+ with a closed A/B window and
// the first engine's latch state.

// ============================================================================
// STAGE 11 ON DEVICE: the device edge-orientation table refresh (see the
// header). Uploads d_edge + rebuilds the pair->edge hash.
// ============================================================================
template <class DataTypes>
void CudaTearingEngine<DataTypes>::refreshDeviceEdgeTable(int suffixFrom)
{
    if (!m_buffersAllocated || !m_triangleTopology || !m_buffers.d_edgeOri
        || m_buffers.deviceEdgeHashCap <= 0) return;
    const auto& edges = m_triangleTopology->getEdges();
    const int nE = (int)edges.size();
    if (nE <= 0) return;   // (numEdges <= 3*numTrianglesMax = the alloc bound, always)
    const int* ePtr = reinterpret_cast<const int*>(edges.data());
    const auto edt0 = std::chrono::steady_clock::now();
    // [OPT-P2b] suffix refresh: the commit's edge splice keeps d_edge[0, cut)
    // BYTE-IDENTICAL (the splice contract), so d_edgeOri[0, cut) - uploaded by
    // an earlier full refresh - still matches; only [cut, nE) must be copied
    // (the dropped suffix's stale rows included: they are overwritten by the
    // re-derived edges, same ids). The measured 960 KB full upload per commit
    // (2.0-2.3 ms, WDDM-dominated) shrinks to the changed suffix (KBs). The
    // hash is rebuilt from d_edgeOri on device either way (O(nE) kernel, cheap).
    // A negative suffixFrom (no splice / first build / the full re-derivation
    // path) uploads the whole array - the previous behavior, the contract.
    if (suffixFrom >= 0 && suffixFrom < nE && suffixFrom <= m_buffers.deviceNumEdges)
    {
        cudaMemcpy(m_buffers.d_edgeOri + 2 * (size_t)suffixFrom,
                   ePtr + 2 * (size_t)suffixFrom,
                   2 * (size_t)(nE - suffixFrom) * sizeof(int), cudaMemcpyHostToDevice);
        // [OPT-P2b] insert-only: no table clear (the kept prefix's entries are
        // still valid), no device sync (see launchInsertEdgeHash). Measured:
        // the full path's 2x full-capacity cudaMemset + buildEdgeHashKernel +
        // cudaDeviceSynchronize cost 2.0-2.3 ms per commit (WDDM-dominated).
        sofa::gpu::cuda::launchInsertEdgeHash(m_buffers, suffixFrom, nE);
    }
    else
    {
        cudaMemcpy(m_buffers.d_edgeOri, ePtr, 2 * (size_t)nE * sizeof(int), cudaMemcpyHostToDevice);
        sofa::gpu::cuda::launchBuildEdgeHash(m_buffers, nE);
    }
    tearing_profile::add("cpu.commit.edgeTableUpload",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - edt0).count());
    m_buffers.deviceNumEdges = nE;
    m_buffers.deviceEdgeHashReady = 1;
}

template <class DataTypes>
int CudaTearingEngine<DataTypes>::splitAlongPathOnGPU()
{
    if (!m_buffersAllocated || !m_triangleTopology || !m_buffers.d_crackSteps
        || !m_buffers.d_crackChain || !m_buffers.d_connStage || !m_buffers.d_splitPath
        || !m_buffers.d_splitChain || !m_buffers.d_splitCounts || !m_buffers.d_adjScratch)
    {
        ctTrace("S0 f=%ld ret0: buffers missing alloc=%d", (long)m_framesRun, (int)m_buffersAllocated);
        return 0;
    }
    auto* mstate = this->getMState();
    if (!mstate) { ctTrace("S0 f=%ld ret0: no mstate", (long)m_framesRun); return 0; }

    const int nSteps = m_pendingNForward + m_pendingNBackward;
    const int numTriangles = m_triangleTopology->getNbTriangles();
    const int numVertices  = mstate->getSize();
    // STAGE 11 ON DEVICE: the host nSteps/endOk pre-gates are enforced INSIDE
    // assembleStage11PathKernel from the device buffers (d_crackNCrossed,
    // d_endPoints.ok) - the authoritative values on the device path. They stay
    // here for the HOST fallback path (the A/B latch or the env override).
    const bool s11Device = !m_stage11HostLatch;
    // STAGE B: the HOST fallback's pre-gates (S1/S2) moved into the fallback
    // branch below, reading the DEVICE values - the m_pendingN*/m_pendingEndOk
    // handoff is a production sentinel, and the latch can fire mid-run after
    // the readbacks retired. The device path enforces the same gates inside
    // assembleStage11PathKernel.
    if (numTriangles <= 0 || numVertices <= 0)
    { ctTrace("S1 f=%ld ret0: numTri=%d numV=%d", (long)m_framesRun, numTriangles, numVertices); return 0; }

    auto* mo = dynamic_cast<sofa::component::statecontainer::MechanicalObject<DataTypes>*>(mstate);
    if (!mo) { ctTrace("S3 f=%ld ret0: mo cast failed", (long)m_framesRun); return 0; }

    const auto tCut0 = std::chrono::steady_clock::now();
    // Diagnostic sub-probe (SOFA_TEARING_SPLIT_PROBE=1): wall time of each
    // glue segment inside this launcher - the march readback, the stage-11
    // path assembly, the mstate resize, the deviceWrite edits, the three
    // kernel+readback rounds and the endEdits. Zero cost when off.
    const bool spProbe = getenv("SOFA_TEARING_SPLIT_PROBE") != nullptr;
    auto spNow = []()
    { return std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double spT0 = spNow();
    double spRead = 0, spPath = 0, spResize = 0, spEdit = 0;
    double sp12 = 0, spAdj = 0, sp13 = 0, spEnd = 0;
    // [OPT-P2g] the commit-time triangle-diff collection state: set by the two
    // device copy-back diffs below (post-split, post-incise); consumed by the
    // commit's fast path. Any launch fault clears it (full-download fallback).
    bool splitDiffOk = false;

    // ---- STAGE 11: the path assembly - DEVICE (default) or HOST (fallback) --
    // The device assembly (assembleStage11PathKernel) consumes the march legs,
    // endpoints and seed straight from the device buffers this frame's kernels
    // wrote: no walk readback, no host assembly, no path upload. The A/B window
    // (first 8 tears + env gates) compares it against the HOST twin on the same
    // inputs; any mismatch latches the host assembly back permanently (the
    // certified pick/endpoints pattern).
    std::vector<sofa::gpu::cuda::SplitPathElemGPU> path;
    bool rmFirstEdge = false, rmLastEdge = false;
    int  Lpath = 0;
    bool s11UsedDevice = false;
    const VecCoord& x = mstate->read(core::vec_id::read_access::position)->getValue();
    if (s11Device)
    {
        const double s11t0 = spNow();
        // the device edge-orientation table: built before the first device
        // stage-11 run, refreshed after every commit (see refreshDeviceEdgeTable)
        if (!m_buffers.deviceEdgeHashReady) refreshDeviceEdgeTable();
        sofa::gpu::cuda::launchStage11PathKernel(
            m_buffers.d_vertexPos, m_buffers.d_triangleConnectivity,
            m_buffers.d_triangleNeighbors, m_buffers, numTriangles, numVertices);
        int st11[4] = { 0, 0, 0, 0 };
        cudaMemcpy(st11, m_buffers.d_stage11Status, 4 * sizeof(int), cudaMemcpyDeviceToHost);
        spRead = 0.0;
        spPath = spNow() - s11t0;
        tearing_profile::add("gpu.stage11.pathKernel", spPath);
        if (!st11[0])
        {
            ctTrace("S4 f=%ld ret0: device stage11 code=%d nF=%d nB=%d seedV=%d",
                    (long)m_framesRun, st11[1], m_pendingNForward, m_pendingNBackward, m_pendingSeedIdx);
            return 0;
        }
        Lpath = st11[1];
        rmFirstEdge = (st11[2] != 0);
        rmLastEdge  = (st11[3] != 0);
        s11UsedDevice = true;

        // ---- the A/B window: the GPU path vs the host assembleStage11Path ----
        const bool s11Verify = (m_stage11Checks < 8)
                            || (getenv("SOFA_TEARING_STAGE11VERIFY") != nullptr)
                            || stageVerifyAllEnabled();
        if (s11Verify)
        {
            // the twin's inputs: the raw march halves + the seed/endpoints from
            // the device buffers (the same bytes the kernel consumed). The leg
            // counts come straight from d_crackNCrossed - SELF-CONTAINED: the
            // m_pendingN* handoff is a production sentinel (-1), and this A/B
            // deliberately keeps verifying after the readbacks retire.
            int hcAB[2] = { 0, 0 };
            cudaMemcpy(hcAB, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);
            const int nFAB = std::max(0, std::min(hcAB[0], CRACK_MARCH_MAX_STEPS));
            const int nBAB = std::max(0, std::min(hcAB[1], CRACK_MARCH_MAX_STEPS));
            std::vector<sofa::gpu::cuda::CrackStepGPU> dF((size_t)nFAB);
            std::vector<sofa::gpu::cuda::CrackStepGPU> dB((size_t)nBAB);
            if (nFAB > 0)
                cudaMemcpy(dF.data(), m_buffers.d_crackSteps,
                           dF.size() * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);
            if (nBAB > 0)
                cudaMemcpy(dB.data(),
                           static_cast<const sofa::gpu::cuda::CrackStepGPU*>(m_buffers.d_crackSteps) + CRACK_MARCH_MAX_STEPS,
                           dB.size() * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);
            CudaVec3f paD; cudaMemcpy(&paD, m_buffers.d_fractureStartPoint, sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
            TearingBuffers::EndPointsResult epD; cudaMemcpy(&epD, m_buffers.d_endPoints, sizeof(TearingBuffers::EndPointsResult), cudaMemcpyDeviceToHost);
            int idxD = -1; cudaMemcpy(&idxD, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
            const float Pa[3] = { paD.x, paD.y, paD.z };
            const float Pb[3] = { epD.endBx, epD.endBy, epD.endBz };
            const float Pc[3] = { epD.endCx, epD.endCy, epD.endCz };
            std::vector<sofa::gpu::cuda::SplitPathElemGPU> pathD((size_t)Lpath);
            cudaMemcpy(pathD.data(), m_buffers.d_splitPath,
                       pathD.size() * sizeof(sofa::gpu::cuda::SplitPathElemGPU), cudaMemcpyDeviceToHost);
            std::vector<sofa::gpu::cuda::SplitPathElemGPU> pathH;
            bool rmFH = false, rmLH = false;
            const bool hostOk = assembleStage11Path(x, dB, dF, Pa, Pb, Pc, idxD,
                                                    pathH, rmFH, rmLH);
            bool same = hostOk && (int)pathH.size() == Lpath
                             && rmFH == rmFirstEdge && rmLH == rmLastEdge;
            for (int i = 0; same && i < Lpath; ++i)
            {
                const auto& a = pathH[(size_t)i];
                const auto& b = pathD[(size_t)i];
                same = a.type == b.type && a.v0 == b.v0 && a.v1 == b.v1
                    && a.b0 == b.b0 && a.b1 == b.b1 && a.b2 == b.b2;
            }
            if (!same)
            {
                m_stage11HostLatch = true;   // permanent host fallback
                fprintf(stderr, "[stage11-opt] device path != host -> permanent host fallback "
                                "(L dev=%d host=%zu hostOk=%d rm dev=%d%d host=%d%d)\n",
                        Lpath, (size_t)pathH.size(), (int)hostOk,
                        (int)rmFirstEdge, (int)rmLastEdge, (int)rmFH, (int)rmLH);
                for (int i = 0; i < Lpath && i < (int)pathH.size(); ++i)
                {
                    const auto& a = pathH[(size_t)i];
                    const auto& b = pathD[(size_t)i];
                    const bool eq = (a.type == b.type && a.v0 == b.v0 && a.v1 == b.v1
                                     && a.b0 == b.b0 && a.b1 == b.b1 && a.b2 == b.b2);
                    fprintf(stderr, "  [stage11-diff] i=%d HOST t=%d v0=%d v1=%d b=%.9g,%.9g,%.9g | "
                                    "DEV t=%d v0=%d v1=%d b=%.9g,%.9g,%.9g%s\n",
                            i, a.type, a.v0, a.v1, a.b0, a.b1, a.b2,
                            b.type, b.v0, b.v1, b.b0, b.b1, b.b2, eq ? "" : "  <<<<");
                    if (!eq && a.type == 1 && b.type == 1)
                    {
                        // EDGE-ORIENTATION FORENSICS: the raw march step for this
                        // crossing, both adjacent device triangles, and the HOST
                        // container's historical orientation + shell.
                        const int ua = std::min(a.v0, a.v1), va = std::max(a.v0, a.v1);
                        const sofa::gpu::cuda::CrackStepGPU* stp = nullptr;
                        for (size_t s = 0; s < dB.size() && !stp; ++s)
                            if (std::min(dB[s].edgeV0, dB[s].edgeV1) == ua
                                && std::max(dB[s].edgeV0, dB[s].edgeV1) == va) stp = &dB[s];
                        for (size_t s = 0; s < dF.size() && !stp; ++s)
                            if (std::min(dF[s].edgeV0, dF[s].edgeV1) == ua
                                && std::max(dF[s].edgeV0, dF[s].edgeV1) == va) stp = &dF[s];
                        if (stp)
                        {
                            const int ct = (int)stp->crossedTri;
                            const int tv[3] = { m_triangleTopology->getTriangles()[ct][0],
                                                m_triangleTopology->getTriangles()[ct][1],
                                                m_triangleTopology->getTriangles()[ct][2] };
                            int slot = -1;
                            for (int k = 0; k < 3; ++k)
                                if (((tv[k] == ua && tv[(k + 1) % 3] == va))
                                    || ((tv[k] == va && tv[(k + 1) % 3] == ua))) slot = k;
                            int nbH = -2;
                            if (slot >= 0)
                                cudaMemcpy(&nbH, m_buffers.d_triangleNeighbors + 3 * (size_t)ct + slot,
                                           sizeof(int), cudaMemcpyDeviceToHost);
                            const int nb = nbH;
                            fprintf(stderr, "  [stage11-foren] edge=(%d,%d) rawStep=(%d,%d) crossedTri=%d slot=%d nbr=%d\n",
                                    ua, va, (int)stp->edgeV0, (int)stp->edgeV1, ct, slot, nb); fflush(stderr);
                            for (int tId = 0; tId < 2; ++tId)
                            {
                                const int tt = (tId == 0) ? ct : nb;
                                if (tt < 0 || tt >= (int)m_triangleTopology->getTriangles().size()) continue;
                                const auto& tri = m_triangleTopology->getTriangles()[tt];
                                fprintf(stderr, "  [stage11-foren]   tri %d = [%d %d %d] cyclic pairs: (%d,%d)(%d,%d)(%d,%d)\n",
                                        tt, (int)tri[0], (int)tri[1], (int)tri[2],
                                        (int)tri[0], (int)tri[1], (int)tri[1], (int)tri[2], (int)tri[2], (int)tri[0]);
                            }
                            const auto& tae = m_triangleTopology->getTrianglesAroundEdge(
                                m_triangleTopology->getEdgeIndex(a.v0, a.v1));
                            fprintf(stderr, "  [stage11-foren]   HOST container: getEdge=(%d,%d) shell=[",
                                    (int)m_triangleTopology->getEdge(m_triangleTopology->getEdgeIndex(a.v0, a.v1))[0],
                                    (int)m_triangleTopology->getEdge(m_triangleTopology->getEdgeIndex(a.v0, a.v1))[1]);
                            for (size_t q = 0; q < tae.size(); ++q) fprintf(stderr, " %d", (int)tae[q]);
                            fprintf(stderr, " ]\n"); fflush(stderr);
                        }
                    }
                }
                fflush(stderr);
                if (!hostOk)
                {
                    ctTrace("S4 f=%ld ret0: stage11 A/B mismatch + host twin failed nF=%d nB=%d seedV=%d",
                            (long)m_framesRun, m_pendingNForward, m_pendingNBackward, m_pendingSeedIdx);
                    return 0;
                }
                path = pathH; rmFirstEdge = rmFH; rmLastEdge = rmLH;
                Lpath = (int)pathH.size();
                s11UsedDevice = false;
            }
            else
                ++m_stage11Checks;
        }
    }
    else
    {
    // ---- HOST stage-11 fallback (the A/B latch or SOFA_CUDA_STAGE11_HOST) ----
    // SELF-CONTAINED (stage B): the inputs come from the device buffers the
    // pick / endpoints / march kernels wrote this frame - NOT from m_pending*,
    // which in production carries only m_pendingSplit (all other fields are
    // sentinels). The march halves: the counts from d_crackNCrossed, the raw
    // steps from d_crackSteps (WITH the terminal records - m_pendingSteps drops
    // them; they are "part of the chain, but NOT a crossing" and a leg's end
    // element comes from its terminal record).
    int hc11[2] = { 0, 0 };
    cudaMemcpy(hc11, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    const int nF11 = std::max(0, std::min(hc11[0], CRACK_MARCH_MAX_STEPS));
    const int nB11 = std::max(0, std::min(hc11[1], CRACK_MARCH_MAX_STEPS));
    // the certified host pre-gates (S1/S2), now on the device values:
    if (nF11 + nB11 < 2 || nF11 + nB11 > CRACK_MARCH_MAX_STEPS)
    { ctTrace("S1 f=%ld ret0: nSteps=%d", (long)m_framesRun, nF11 + nB11); return 0; }
    TearingBuffers::EndPointsResult epPre;
    cudaMemcpy(&epPre, m_buffers.d_endPoints, sizeof(epPre), cudaMemcpyDeviceToHost);
    if (epPre.ok == 0)
    { ctTrace("S2 f=%ld ret0: endOk=0 (their stage-4 skip)", (long)m_framesRun); return 0; }

    std::vector<sofa::gpu::cuda::CrackStepGPU> dF((size_t)nF11);
    std::vector<sofa::gpu::cuda::CrackStepGPU> dB((size_t)nB11);
    if (nF11 > 0)
        cudaMemcpy(dF.data(), m_buffers.d_crackSteps,
                   dF.size() * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);
    if (nB11 > 0)
        cudaMemcpy(dB.data(),
                   static_cast<const sofa::gpu::cuda::CrackStepGPU*>(m_buffers.d_crackSteps) + CRACK_MARCH_MAX_STEPS,
                   dB.size() * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);

    // 13-STAGE PROFILE: measured unconditionally (see the ctTri note).
    spRead = spNow() - spT0;
    CudaVec3f paD; cudaMemcpy(&paD, m_buffers.d_fractureStartPoint, sizeof(paD), cudaMemcpyDeviceToHost);
    int idxD = -1; cudaMemcpy(&idxD, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
    const float Pa[3] = { paD.x, paD.y, paD.z };
    const float Pb[3] = { epPre.endBx, epPre.endBy, epPre.endBz };
    const float Pc[3] = { epPre.endCx, epPre.endCy, epPre.endCz };

    // ---- 1. THE HOST PATH ASSEMBLY (stage 11) ----
    // The SHARED member: the exact production path builder (their
    // pathAdaptationObject + the rmFirst/rmLastEdge hacks), also driven by the
    // stage-11 dummy differential - the tested code is this call.
    if (!assembleStage11Path(x, dB, dF, Pa, Pb, Pc, idxD,
                             path, rmFirstEdge, rmLastEdge))
    {
        ctTrace("S4 f=%ld ret0: assembleStage11Path failed nF=%d nB=%d seedV=%d",
                (long)m_framesRun, nF11, nB11, idxD);
        return 0;
    }
    Lpath = (int)path.size();
    spPath = spNow() - spT0 - spRead;
    }

    // ---- 2. STAGE 12 (SplitAlongPath) on device ----
    // Headroom: stage 12 creates at most (path size - 1) points and appends at
    // most 3 triangles per pair; the buffers carry 4*CRACK_MARCH_MAX_STEPS of
    // slack over the mesh this event's allocation was sized from.
    const int L = Lpath;   // device path: from the kernel's status; host path: path.size()
    if (L > 2 * CRACK_MARCH_MAX_STEPS + 16)
    { ctTrace("S5 f=%ld ret0: L=%d over kernel bound", (long)m_framesRun, L); return 0; }    // the kernel's own bound
    const int newNbMax = numVertices + 4 * CRACK_MARCH_MAX_STEPS + 8;
    const int connTriCap = numTriangles + 4 * CRACK_MARCH_MAX_STEPS + 32;
    if (newNbMax > m_buffers.numVerticesMax || connTriCap > m_buffers.numTrianglesMax)
    {
        ctTrace("S6 f=%ld ret0: buffer caps newNbMax=%d/%d connTriCap=%d/%d",
                (long)m_framesRun, newNbMax, m_buffers.numVerticesMax, connTriCap, m_buffers.numTrianglesMax);
        return 0;                        // buffers too small: run the CPU path
    }

    const int chainCapInts = 1 + 3 * (2 * CRACK_MARCH_MAX_STEPS + 16);

    // The path H2D is only needed on the HOST assembly path - the device
    // assembly wrote d_splitPath directly (its A/B twin reads it back from
    // there, never writes). On the device path this skips the ~26 KB upload.
    if (!s11UsedDevice)
        cudaMemcpy(m_buffers.d_splitPath, path.data(),
                   path.size() * sizeof(sofa::gpu::cuda::SplitPathElemGPU), cudaMemcpyHostToDevice);
    const int zero4[4] = { 0, 0, 0, 0 };
    cudaMemcpy(m_buffers.d_splitCounts, zero4, sizeof(zero4), cudaMemcpyHostToDevice);

    // Grow the mstate ONCE so BOTH kernels can append points in place; the
    // deviceWrite scope is held across the split, the adjacency rebuild and the
    // incise (the incise reads the split's created points through tgtPos).
    // [OPT-P2f] within the pre-reserved capacity this is allocation-free
    // (measured: the bwdInit mo->reserve(numVerticesMax) cut the split's
    // resize segment from 3.2-4.5 ms to ~0.5-2 ms, the residue being the
    // per-vector tail zero-fills resize must perform on the entering points).
    // 13-STAGE PROFILE: the resize residue is a tear-frame cost the kernel
    // rows never show - measured unconditionally here (the spProbe print
    // above stays probe-gated).
    const double tRz0 = spNow();
    mo->resize(newNbMax);
    tearing_profile::add("cpu.split.mstateResize", spNow() - tRz0);
    const VecCoord& x0h = mstate->read(core::vec_id::read_access::restPosition)->getValue();
    const bool hasRest = (int)x0h.size() == newNbMax;
    if (spProbe) spResize = spNow() - spT0 - spRead - spPath;
    const double tRz1 = spNow();

    CudaVec3f* tgtPos = nullptr;
    CudaVec3f* tgtVel = nullptr;
    CudaVec3f* tgtRest = nullptr;
    int counts12[4] = { 0, 0, 0, 0 };
    int counts13[4] = { 0, 0, 0, 0 };
    double ms12 = 0.0, msAdj = 0.0, ms13 = 0.0;
    bool stage12Ok = false, inciseRan = false;
    {
        tgtPos  = (CudaVec3f*)mstate->write(core::vec_id::write_access::position)->beginEdit()->deviceWrite();
        tgtVel  = (CudaVec3f*)mstate->write(core::vec_id::write_access::velocity)->beginEdit()->deviceWrite();
        tgtRest = hasRest ? (CudaVec3f*)mstate->write(core::vec_id::write_access::restPosition)->beginEdit()->deviceWrite() : nullptr;
        // 13-STAGE PROFILE: the three deviceWrite edits (Data beginEdit +
        // CUDA-mirror fetch) - unprofiled tear-frame glue until now.
        tearing_profile::add("cpu.split.deviceWriteEdits", spNow() - tRz1);
        const double tEd1 = spNow();
        if (spProbe) spEdit = spNow() - spT0 - spRead - spPath - spResize;

        ms12 = sofa::gpu::cuda::launchCrackSplitKernel(
            (const sofa::gpu::cuda::SplitPathElemGPU*)m_buffers.d_splitPath, L,
            m_buffers.d_triangleConnectivity, numTriangles, numVertices,
            m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
            tgtPos, tgtVel, tgtRest,
            m_buffers.d_connStage, connTriCap,
            m_buffers.d_splitChain, chainCapInts,
            tgtPos, tgtVel, tgtRest, newNbMax,
            m_buffers.d_splitCounts);
        cudaMemcpy(counts12, m_buffers.d_splitCounts, 4 * sizeof(int), cudaMemcpyDeviceToHost);
        // OPT-P7a: this blocking readback is the sync point for the split
        // launch (the launcher no longer device-syncs). An execution fault
        // surfaces HERE as a failed copy - report it exactly as the launcher
        // used to, then treat as fault (counts stay {0,0,0,0}, gate fails).
        if (cudaGetLastError() != cudaSuccess)
        {
            if (getenv("SOFA_TEARING_VERBOSE"))
                printf("[split12] CUDA FAULT (surfaced at counts readback): %s\n",
                       cudaGetErrorString(cudaPeekAtLastError()));
            cudaGetLastError();   // clear: keep the sticky-error bookkeeping as before
        }
        if (spProbe) sp12 = spNow() - spT0 - spRead - spPath - spResize - spEdit;
        // 13-STAGE PROFILE: the stage-12 WALL (launch + counts readback + the
        // stream sync it implies) - the kernel-only ms12 row hides the bubble.
        tearing_profile::add("cpu.split.stage12Wall", spNow() - tEd1);

        if (ms12 >= 0.0 && counts12[3] == 0 && counts12[1] >= 0
            && counts12[0] > 0 && counts12[0] <= connTriCap)
        {
            stage12Ok = true;
            // The fans + neighbour table for the SPLIT mesh, then the split list
            // becomes d_triangleConnectivity (stage 13 reads its input there and
            // writes its own output over d_connStage).
            // fanTriCapacity = the INTS available to the kernel's triB region
            // (the flattened new fans): the scratch holds 4*splitVtxCap + 1 +
            // 3*splitTriCap ints and triB starts at 4*numVerticesNew + 1, so
            // available = 3*splitTriCap + 4*(splitVtxCap - numVerticesNew).
            const int splitVtxCap = numVertices + 2 * CRACK_MARCH_MAX_STEPS + 16;
            const int fanTriCap = 3 * connTriCap
                                + 4 * (splitVtxCap - (numVertices + counts12[1]));
            msAdj = sofa::gpu::cuda::launchRebuildAdjacencyKernel(
                m_buffers.d_connStage, numTriangles, counts12[0],
                numVertices, numVertices + counts12[1],
                m_buffers.d_triangleNeighbors, m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
                m_buffers.d_adjScratch, fanTriCap);
            if (msAdj >= 0.0)
            {
                // [OPT-P2g] collect the post-SPLIT triangle diff BEFORE this
                // copy-back overwrites the diff's "old" input. First diff of
                // the event: reset the record counter. Records accumulate
                // here and at the post-incise site below; the commit reads
                // them back in one transfer.
                if (ensureCommitDiff())
                {
                    cudaMemsetAsync(diffDCount(), 0, sizeof(int));
                    splitDiffOk =
                        sofa::gpu::cuda::launchDiffConnAppend(
                            m_buffers.d_connStage, m_buffers.d_triangleConnectivity,
                            numTriangles, counts12[0],
                            diffDCount(),
                            diffDRecs(),
                            kDiffRecCap) == 0;
                }
                cudaMemcpy(m_buffers.d_triangleConnectivity, m_buffers.d_connStage,
                           (size_t)counts12[0] * 3 * sizeof(int), cudaMemcpyDeviceToDevice);
                if (spProbe) spAdj = spNow() - spT0 - spRead - spPath - spResize - spEdit - sp12;
                const double tS13a = spNow();
                detCheckHash("s12Conn", m_buffers.d_triangleConnectivity,
                             (size_t)counts12[0] * 3 * sizeof(int), m_framesRun);


                // ---- STAGE 13 (their InciseAlongEdgeList) on device ----
                // The SHARED member: the exact production incise (the erasures
                // below -> the gate -> crackInciseKernel -> the counts
                // readback), also driven by the stage-13 dummy differential -
                // the tested code is this call. The official erases ONE entry
                // of new_edges (one consecutive pair); the chain is passed
                // with the pair count and an offset base - the kernel never
                // reads the header, so the offset skips the erased pair.
                // Applied only behind their `result > 0` gate (counts12[1] =
                // the created-point count).
                const int* chainBase = m_buffers.d_splitChain + (rmFirstEdge ? 3 : 0);
                int effPairs = counts12[2] - (rmFirstEdge ? 1 : 0) - (rmLastEdge ? 1 : 0);
                if (counts12[1] > 0)
                    ms13 = runIncise13OnDevice(chainBase, effPairs, counts12[0],
                                               numVertices + counts12[1],
                                               tgtPos, tgtVel, tgtRest,
                                               counts13, inciseRan);
                if (spProbe) sp13 = spNow() - spT0 - spRead - spPath - spResize - spEdit - sp12 - spAdj;
                // 13-STAGE PROFILE: the stage-13 WALL (incise launch + counts
                // readback) - the kernel-only ms13 row hides the sync bubble.
                tearing_profile::add("cpu.split.stage13Wall", spNow() - tS13a);

                // New crack vertices need a valid rest configuration before the
                // FEMs are reinitialized. Use their split-time positions so the
                // new elements begin with zero strain rather than zero-area rest
                // coordinates from the interpolated crack path.
                if (hasRest && counts12[1] > 0)
                    cudaMemcpy(tgtRest + numVertices, tgtPos + numVertices,
                               (size_t)counts12[1] * sizeof(CudaVec3f), cudaMemcpyDeviceToDevice);
            }
        }
        const double tEe0 = spNow();
        mstate->write(core::vec_id::write_access::position)->endEdit();
        mstate->write(core::vec_id::write_access::velocity)->endEdit();
        if (hasRest) mstate->write(core::vec_id::write_access::restPosition)->endEdit();
        // 13-STAGE PROFILE: the three Data endEdits closing the deviceWrite scope.
        tearing_profile::add("cpu.split.endEditWall", spNow() - tEe0);
        if (spProbe) spEnd = spNow() - spT0 - spRead - spPath - spResize - spEdit - sp12 - spAdj - sp13;
    }
    detCheckHash("spConn",   m_buffers.d_connStage,  (size_t)counts12[0] * 3 * sizeof(int), m_framesRun);
    detCheckHash("spCounts", m_buffers.d_topoCounts, 4 * sizeof(int), m_framesRun);

    const double msTotal = ms12 + msAdj + ms13;
    // 13-STAGE PROFILE: the deferred split pipeline, per tear event. The
    // readback/assemble walls come from the spProbe brackets (always computed
    // above); the kernel walls from the launchers' own sync'd measurements.
    // Stage 11 = their pathAdaptationObject (assembleStage11Path; its march-leg
    // input readback is the inputReadback row), stage 12 = SplitAlongPath
    // (+ the device adjacency rebuild it triggers), stage 13 = the incise.
    if (!s11UsedDevice)
    {
        tearing_profile::add("cpu.stage11.inputReadback", spRead);
        if (spPath > 0.0) tearing_profile::add("cpu.stage11.pathAdaptation", spPath);
    }   // device path already added "gpu.stage11.pathKernel"
    if (ms12  >= 0.0) tearing_profile::add("gpu.stage12.splitKernel", ms12);
    if (msAdj >= 0.0) tearing_profile::add("gpu.stage12b.adjacencyRebuild", msAdj);
    if (ms13  >= 0.0) tearing_profile::add("gpu.stage13.inciseKernel", ms13);
    if (spProbe)
    {
        printf("[split-probe] f=%ld read=%.3f path=%.3f resize=%.3f edit=%.3f "
               "ms12=%.3f adj=%.3f ms13=%.3f endEdit=%.3f tot=%.3f\n",
               (long)m_framesRun, spRead, spPath, spResize, spEdit,
               sp12, spAdj, sp13, spEnd, spNow() - spT0);
        fflush(stdout);
    }

    // ---- 3. verdict ----
    // (a) stage 12 itself failed: nothing was committed on the device - undo the
    //     grow and skip the tear (the official would have errored inside
    //     SplitAlongPath BEFORE mutating the container).
    if (!stage12Ok)
    {
        mo->resize(numVertices);
        ctTrace("S7 f=%ld ret0: stage12 NOT COMMITTED L=%d counts=[%d %d %d %d] ms12=%.3f msAdj=%.3f",
                (long)m_framesRun, L, counts12[0], counts12[1], counts12[2], counts12[3], ms12, msAdj);
        if (enableProfiling.getValue())
        {
            if (getenv("SOFA_TEARING_VERBOSE"))
            printf("[gpuTopo split12] NOT COMMITTED nSteps=%d nBwd=%d numTris=%d numVerts=%d L=%d "
                   "counts=[tris=%d newV=%d pairs=%d err=%d] ms12=%.3f msAdj=%.3f\n",
                   nSteps, m_pendingNBackward, numTriangles, numVertices, L,
                   counts12[0], counts12[1], counts12[2], counts12[3], ms12, msAdj);
            fflush(stdout);
        }
        return 0;
    }

    const int newNb12 = numVertices + counts12[1];
    const int newNb   = newNb12 + std::max(0, counts13[1]);

    // (b) no incise ran (result == 0, an empty chain after the erasures, or a
    //     launch fault), or the incise failed: the official KEEPS the split -
    //     SOFA mutates the container inside SplitAlongPath and only the incise
    //     is rolled back - so commit the stage-12-only state and skip the tear
    //     (no m_fractureNumber increment).
    if (!inciseRan || counts13[2] != 0 || counts13[0] != counts12[0]
        || counts13[1] < 0 || newNb > newNbMax)
    {
        ctTrace("S8 f=%ld ret2: SPLIT-ONLY inciseRan=%d c13=[%d %d %d] c12=[%d %d %d] newNb=%d newNbMax=%d",
                (long)m_framesRun, (int)inciseRan, counts13[0], counts13[1], counts13[2],
                counts12[0], counts12[1], counts12[2], newNb, newNbMax);
        mo->resize(newNb12);                 // trim the headroom to the split mesh
        // [OPT-P2g] only the post-split diff was collected (the incise never
        // ran) - it covers exactly this commit's newCount (counts12[0]).
        m_splitDiffCollected = splitDiffOk;
        commitGPUTopologyChange(counts12[0], newNb12, nullptr, m_buffers.d_triangleConnectivity);
        m_deviceTablesCurrent = true;   // OPT-26: the device tables match the container
        // [WALL-METER] same blind spot as the full-commit route: this
        // refreshVisuals sits outside the commit-probe bracket.
        {
            const double vr0s = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        refreshVisuals();
            tearing_profile::add("cpu.gpuCommit.visualRebuild",
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now().time_since_epoch()).count() - vr0s);
        }
        m_buffers.numTriangles = counts12[0];
        m_buffers.numVertices  = newNb12;
        m_pendingSplit = false;
        m_pendingSteps.clear();
        m_buffersAllocated = false;
        invalidateContactWeight();
        m_chainDirty = true;
        const double cutMs0 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tCut0).count();
        m_buffers.gpu_cut_ms = cutMs0;
        // [WALL-METER] split-only commit still lands its wall in THIS frame.
        if (m_framesRun > 0)
        {
            g_prodSplitWallTotalMs += cutMs0;
            if (cutMs0 > g_prodSplitWallWorstMs) g_prodSplitWallWorstMs = cutMs0;
            ++g_prodSplitWallCount;
            const double tearFrameWall = g_prodLastDetectMs + cutMs0;
            if (tearFrameWall > g_prodTearFrameWorstMs)
            {
                g_prodTearFrameWorstMs = tearFrameWall;
                g_prodTearFrameWorstNo = (long)m_framesRun;
            }
        }
        if (enableProfiling.getValue())
        {
            if (getenv("SOFA_TEARING_VERBOSE"))
            printf("[gpuTopo split12] SPLIT-ONLY COMMITTED nSteps=%d numTris=%d->%d numVerts=%d->%d "
                   "pairs=%d eff=%d counts13=[tris=%d newV=%d status=%d] ms12=%.3f msAdj=%.3f ms13=%.3f\n",
                   nSteps, numTriangles, counts12[0], numVertices, newNb12,
                   counts12[2], counts12[2] - (rmFirstEdge ? 1 : 0) - (rmLastEdge ? 1 : 0),
                   counts13[0], counts13[1], counts13[2], ms12, msAdj, ms13);
            fflush(stdout);
        }
        return 2;
    }

    // (c) full success: the incise committed on the device.
    ctTrace("S9 f=%ld ret1: FULL COMMIT numTri %d->%d numV %d->%d ms12=%.3f msAdj=%.3f ms13=%.3f",
            (long)m_framesRun, numTriangles, counts13[0], numVertices, newNb, ms12, msAdj, ms13);
    const double tTrim0 = spNow();
    mo->resize(newNb);                       // trim the headroom we reserved
    // 13-STAGE PROFILE: the trim resize (headroom -> true count) at commit time.
    tearing_profile::add("cpu.split.mstateTrim", spNow() - tTrim0);
    m_totalSplitMs += msTotal;
    sofa::component::tearing::tearingBenchTotals().gpuSplitMs += msTotal;

    // ---- POST-INCISE DEVICE MIRROR (the frame-21 endpoints-latch root cause) --
    // Stage 13 rewrote the crack triangles' corners onto ITS OWN duplicated
    // points (the measured divergence: device tri 79800 = (40100,40401,40099)
    // vs the container's post-incise (40100,40402,40099)) and appended the
    // seam triangles, but its output landed in d_connStage only. The
    // d_triangleConnectivity copy-back at the L5899 site ran BEFORE stage 13,
    // and commitGPUTopologyChange below only DOWNLOADS d_connStage into the
    // container - so d_triangleConnectivity + the fan/neighbour tables kept
    // the PRE-incise split state, while m_deviceTablesCurrent=true (set at the
    // tail) told the next R0 to grow in place WITHOUT re-uploading. The stale
    // rows survived until a capacity-driven full realloc - and the endpoints
    // kernel's fan pick diverged from the host Losange on the first candidate
    // frame whose ray grazed a stale-corner sector (frame 21: v01 = +6.8e-7
    // device vs -8.8e-6 host), latching the PERMANENT host fallback that kept
    // production on the full host pick + readback + host march path.
    // Publish the post-incise state: the conn copy-back + one adjacency
    // rebuild, both D2D (no host round-trip). Same capacity argument as the
    // L5892 rebuild: counts13[0] <= connTriCap is enforced by the stage-13
    // verdict gate above, and both buffers are allocated at
    // numTriangles + 4*CRACK_MARCH_MAX_STEPS + 32.
    {
        // [OPT-P2g] collect the post-INCISE triangle diff BEFORE this copy-back
        // (old input = the post-split conn). Appends to the post-split records;
        // a fault clears the collection (the commit falls back to the full
        // download). Only launched if the first diff collected - a partial
        // record set must never feed the commit's fast path.
        if (splitDiffOk && ensureCommitDiff())
        {
            if (sofa::gpu::cuda::launchDiffConnAppend(
                    m_buffers.d_connStage, m_buffers.d_triangleConnectivity,
                    counts12[0], counts13[0],
                    diffDCount(),
                    diffDRecs(),
                    kDiffRecCap) != 0)
                splitDiffOk = false;
        }
        cudaMemcpy(m_buffers.d_triangleConnectivity, m_buffers.d_connStage,
                   (size_t)counts13[0] * 3 * sizeof(int), cudaMemcpyDeviceToDevice);
        detCheckHash("s13Conn", m_buffers.d_triangleConnectivity,
                     (size_t)counts13[0] * 3 * sizeof(int), m_framesRun);
        // Scratch layout (same contract as the L5885 comment): triB starts at
        // 4*numVerticesNew + 1, so the available fan capacity shrinks with the
        // new-vertex count - recompute with newNb, not newNb12.
        const int splitVtxCapC = numVertices + 2 * CRACK_MARCH_MAX_STEPS + 16;
        const int fanTriCapC   = 3 * connTriCap + 4 * (splitVtxCapC - newNb);
        const double msAdj13 = sofa::gpu::cuda::launchRebuildAdjacencyKernel(
            m_buffers.d_connStage, numTriangles, counts13[0],
            numVertices, newNb,
            m_buffers.d_triangleNeighbors, m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
            m_buffers.d_adjScratch, fanTriCapC);
        if (msAdj13 < 0.0)
        {
            // The rebuild refused (capacity/fault): the device tables are NOT
            // current - clear the flag so the next R0 takes the full
            // free + realloc + re-upload path (the pre-fix safe fallback)
            // instead of growing in place over stale tables.
            m_deviceTablesCurrent = false;
            ctTrace("S9b f=%ld post-incise adjacency rebuild FAILED (%.3f ms) - full realloc forced",
                    (long)m_framesRun, msAdj13);
        }
        if (enableProfiling.getValue())
            tearing_profile::add("gpu.stage12b.adjacencyRebuild.postIncise", msAdj13);
    }

    // Commit to the CPU-side consumers + the visual.
    // [OPT-P2g] both diffs collected (post-split + post-incise) -> the commit
    // patches the container from the records; otherwise the full download.
    m_splitDiffCollected = splitDiffOk;
    commitGPUTopologyChange(counts13[0], newNb, nullptr);
    // [WALL-METER] refreshVisuals on the GPU commit route was never timed
    // (the commit-probe stops at commitGPUTopologyChange's exit; this call
    // is OUTSIDE it) - suspect for the ~7 ms unbracketed tail on the
    // full-commit wall.
    {
        const double vr0 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        refreshVisuals();
        tearing_profile::add("cpu.gpuCommit.visualRebuild",
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count() - vr0);
    }
    ctTrace("C4 f=%ld commit(c) done: nbTri=%d nbPts=%d mstateSize=%d",
            (long)m_framesRun, (int)m_triangleTopology->getNbTriangles(),
            (int)m_triangleTopology->getNbPoints(), (int)this->getMState()->getSize());

    m_buffers.numTriangles = counts13[0];
    m_buffers.numVertices  = newNb;
    m_pendingSplit = false;
    m_pendingSteps.clear();
    ++m_tearCount;
    ++m_fractureSuccess;   // their m_fractureNumber += 1 - successful commit only
    m_framesSinceTear = 0;
    sofa::component::tearing::tearingBenchTotals().gpuTears += 1;
    m_deviceTablesCurrent = true;   // OPT-26: the commit's K9/P9 left the device tables at the new mesh
    m_buffersAllocated = false;
    invalidateContactWeight();
    // The march's topology cache is now stale too (the incise rewired the crack
    // triangles' corners). The deferred-split tail marks this so the incremental
    // path brings m_chainTris/m_chainAdj back in step before the next march;
    // without it the cache keeps the PRE-incise corners and the next walk
    // diverges from the host's - which is exactly the tearing-rate difference
    // this GPU route showed (49 tears/200 frames vs the CPU's 3).
    m_chainDirty = true;

    const double cutMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tCut0).count();
    m_buffers.gpu_cut_ms = cutMs;
    // [WALL-METER] per committed split: the WALL (not the kernel-only msTotal)
    // + the tear frame's total wall (detect + split, same handleEvent). The
    // m_framesRun gate keeps the stage11/12 self-test calls out.
    if (m_framesRun > 0)
    {
        g_prodSplitWallTotalMs += cutMs;
        if (cutMs > g_prodSplitWallWorstMs) g_prodSplitWallWorstMs = cutMs;
        ++g_prodSplitWallCount;
        const double tearFrameWall = g_prodLastDetectMs + cutMs;
        if (tearFrameWall > g_prodTearFrameWorstMs)
        {
            g_prodTearFrameWorstMs = tearFrameWall;
            g_prodTearFrameWorstNo = (long)m_framesRun;
        }
    }
    if (enableProfiling.getValue())
    {
        if (getenv("SOFA_TEARING_VERBOSE"))
        printf("[cut:%s] newPts=%d tear#=%d frame=%ld (gpuTopo) tris=%d verts=%d cut=%.3fms\n",
            this->getName().c_str(), counts13[1], m_tearCount, m_framesRun,
            counts13[0], newNb, cutMs);
        fflush(stdout);
    }
    return 1;
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::dampCoasters()
{
    // A vertex whose stiffness is (near-)zero - a survivor sliver, a mis-filled
    // point, or a split's new point carried only by 1-2 small crack-line
    // triangles - is weakly restrained: the blade's stiff contact
    // (contactStiffness=50000 per unit) overwhelms its local cluster
    // (~2500 per unit), so there is NO balance point and the vertex is flung
    // along the contact direction (measured: rest x~0.3 -> pos x~10.4, and
    // crack-line clusters reaching 10-16 units). The flung vertex's stretched
    // 1-2 triangles render as the black garbage spikes at the crack, and its
    // flight's strain seeds phantom FEM stress on its own triangles -> more
    // tears away from the blade.
    //
    // DISTANCE PIN: a vertex beyond 10 units from its rest position is
    // snapped back to rest and zeroed. The deep-wedge bulge legitimately
    // reaches 6-10 units (pinning at 4 or 6 was tested and destroys the
    // tear driving: the bulge IS the stress carrier, snapping it back every
    // frame kept the stress below ruptureStress and the splits collapsed from
    // ~150 to 4-22), so 10 is the highest threshold that still bounds the
    // weak-cluster flings (measured 10-16 units) at sub-double-height
    // excursions. A VELOCITY clamp was also tested (20 and 150 units/s) and
    // REMOVED: the fling velocity (~80-160 units/s = pen/h, contact-stiffness
    // independent in the stiff regime) overlaps the legitimate blade-kick
    // response (~160 units/s), so no clamp value separates them - every value
    // either damped the real dynamics (tear counts collapsed) or did nothing.
    // Runs every frame (cheap: O(N) over the mstate) so post-freeze flings are
    // caught within one frame.
    //
    // [OPT-P2e] the O(N) scan moved ON DEVICE (coasterScanKernel): the host
    // read of the full 40K-vertex position vector every frame measured
    // ~1.0 ms/frame steady (cpu.ae.dampCoasters, N=30 battery) - the whole
    // sync exists only to test one float per vertex. The device kernel flags
    // the offenders with the EXACT same float rule (!(d2 <= 100.0f), NaN
    // included) and the host reads back a 4-byte count; the (rare) pin keeps
    // today's host beginEdit path. Fallback to the full host scan below on
    // any device-path unavailability - identical pins either way (the pin
    // writes are per-vertex independent, so the kernel's unordered append is
    // semantically identical to the host's ascending push).
    // The device path is compiled for the float instantiation only (the
    // production one; Real==float selects CudaVec3fTypes whose Coord is a
    // 3-float POD, reinterpret-cast to CudaVec3f exactly as every device
    // access in this engine does). The double instantiation keeps the host
    // scan (its Coord is 3 doubles - not this kernel's layout).
    auto* mstate = this->getMState();
    if (!mstate || !mstate->getSize())
        return;
    const VecCoord& xNow = mstate->read(core::vec_id::read_access::position)->getValue();
    const VecCoord& x0Now = mstate->read(core::vec_id::read_access::restPosition)->getValue();
    if (x0Now.size() != xNow.size() || xNow.empty())
        return;
    if constexpr (std::is_same_v<typename DataTypes::Real, float>)
    {
        // Process-lifetime device scratch (the s_pinnedTris pattern): one
        // device block [counter | list], one pinned host staging for the list.
        static int*       s_dev = nullptr;   // [0]=count, [1..cap]=indices
        static int*       s_pinList = nullptr;
        static int        s_cap = 0;
        static bool       s_tried = false;
        if (!s_tried)
        {
            s_tried = true;
            constexpr int kCap = 4096;
            if (cudaMalloc((void**)&s_dev, (kCap + 1) * sizeof(int)) == cudaSuccess
                && cudaMallocHost((void**)&s_pinList, kCap * sizeof(int)) == cudaSuccess)
            {
                s_cap = kCap;
            }
            else
            {
                if (s_dev) { cudaFree(s_dev); s_dev = nullptr; }
                s_cap = 0;   // permanent host-scan fallback (allocation failed)
            }
        }
        if (s_cap > 0)
        {
            const int n = (int)xNow.size();
            // reinterpret_cast to CudaVec3f (3 packed floats) - the same cast
            // every device access in this engine performs on the mstate
            // (e.g. d_vertexPos = static_cast<const CudaVec3f*>(x.deviceRead())).
            const auto* posDev  = static_cast<const CudaVec3f*>(xNow.deviceRead());
            const auto* restDev = static_cast<const CudaVec3f*>(x0Now.deviceRead());
            const int count = sofa::gpu::cuda::launchCoasterScan<CudaVec3f>(
                posDev, restDev, n, s_dev, s_dev + 1, s_cap);
            if (count >= 0 && count <= s_cap)
            {
                if (count > 0)
                {
                    cudaMemcpy(s_pinList, s_dev + 1, (std::size_t)count * sizeof(int),
                               cudaMemcpyDeviceToHost);
                    VecCoord& xw = *mstate->write(core::vec_id::write_access::position)->beginEdit();
                    VecDeriv& vw = *mstate->write(core::vec_id::write_access::velocity)->beginEdit();
                    for (int k = 0; k < count; ++k)
                    {
                        const int i = s_pinList[k];
                        xw[(std::size_t)i] = x0Now[(std::size_t)i];
                        vw[(std::size_t)i] = Deriv(0, 0, 0);
                    }
                    mstate->write(core::vec_id::write_access::velocity)->endEdit();
                    mstate->write(core::vec_id::write_access::position)->endEdit();
                    if (enableProfiling.getValue())
                    {
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf("[vis] pinned %d coaster vertices (>10 units from rest) [device scan]\n", count);
                        fflush(stdout);
                    }
                }
                return;
            }
            // count < 0 (CUDA fault) or > cap (pathological frame): fall
            // through to the full host scan - byte-identical semantics.
        }
    }

    // Distance pin (snap pathological excursions back to rest)
    std::vector<int> coasters;
    for (std::size_t i = 0; i < xNow.size(); ++i)
    {
        const float dx = (float)xNow[i][0] - (float)x0Now[i][0];
        const float dy = (float)xNow[i][1] - (float)x0Now[i][1];
        const float dz = (float)xNow[i][2] - (float)x0Now[i][2];
        const float d2 = dx*dx + dy*dy + dz*dz;
        // !(d2 <= 100) catches BOTH >10 units from rest AND NaN (any comparison
        // with NaN is false, so a NaN'd position - e.g. a sliver's garbage FEM
        // rest data escalating to inf/NaN - is pinned too).
        if (!(d2 <= 100.0f))
            coasters.push_back((int)i);
    }
    if (coasters.empty())
        return;
    VecCoord& xw = *mstate->write(core::vec_id::write_access::position)->beginEdit();
    VecDeriv& vw = *mstate->write(core::vec_id::write_access::velocity)->beginEdit();
    for (int i : coasters)
    {
        xw[(std::size_t)i] = x0Now[(std::size_t)i];
        vw[(std::size_t)i] = Deriv(0, 0, 0);
    }
    mstate->write(core::vec_id::write_access::velocity)->endEdit();
    mstate->write(core::vec_id::write_access::position)->endEdit();
    if (enableProfiling.getValue())
    {
        if (getenv("SOFA_TEARING_VERBOSE"))
            printf("[vis] pinned %zu coaster vertices (>10 units from rest)\n", coasters.size());
        fflush(stdout);
    }
}

// =========================================================================================
// ---- LITERAL OFFICIAL SEMANTICS (literalOfficialSemantics="1") --------------------------
// The VERBATIM port of the official InfinyTech3D TearingAlgorithms stages 4-9 onto our GPU
// topology (CudaVec3f). Source of truth: Tearing/TearingAlgorithms.inl + TearingEngine.inl
// + BaseTearingEngine.inl (the vendored accepted plugin). Every block below carries their
// source line numbers. The quirks are preserved ON PURPOSE - this mode exists to show the
// accepted plugin's own execution semantics running on our side:
//   1. their standard flow passes UNINITIALIZED Pb/Pc (TearingEngine.inl L89-93: "Coord Pb;
//      Coord Pc;" = (0,0,0)), so backward = forward = -Pa: BOTH march legs run toward the
//      world origin along the SAME line, and the assembled path carries the same edges twice
//      (the B list reversed + the C list).
//   2. their fracture counter (m_fractureNumber) increments ONLY on a successful
//      split+incise (TearingAlgorithms.inl L305), so a failed incise re-tears the same spot
//      every frame - their nbFractureMax (L653) never trips on failures. Mirrored by
//      m_tearCount + literalNbFractureMax.
//   3. their rmFirstEdge/rmLastEdge "Temporary Fix" blocks (their TODO comments) are ported
//      as-is.
//   4. their computeFracturePath() pre-step calls an EMPTY overload (TearingAlgorithms.inl
//      L126-130) and only bumps m_stepCounter - omitted; we execute at our detector's
//      cadence.
//   5. their regular-FEM direction field is 30-frame averaged + maxStress/100-scaled; their
//      OWN updateTriangleInformation (BaseTearingEngine.inl L302-327) reads the OPTIM FEM's
//      instantaneous getTrianglePrincipalStress when that FEM is present - the OPTIM FEM is
//      what our scene uses as detector, so our K4 instantaneous direction IS their input
//      semantics here.
// NOT semantic (our engine's structural requirements, kept so the port actually runs):
// the GPU FEM reinit + the visual rebuild + the buffer invalidation after the topology
// change (their CPU FEM reads the live topology every addForce and needs none of these).
// =========================================================================================

template <class DataTypes>
bool CudaTearingEngine<DataTypes>::literalComputeSegmentMeshIntersection(
    const Coord& Pa, sofa::Index indexA, const Coord& endPoint,
    bool& endPoint_inTriangle, sofa::Index& endPointTriangle,
    std::vector<sofa::Index>& edges_list, std::vector<double>& coordsEdge_list,
    const VecCoord& input_position,
    std::vector<sofa::Index>* crossedTris)
{
    bool PATH_IS_OK = false;
    double EPS = 1e-8;
    std::vector<sofa::Index> triangle_list;

    bool resume = true;
    Coord current_point = Pa;
    sofa::Index current_triangle = (sofa::Index)m_triangleGeo->getTriangleInDirection(indexA, endPoint - current_point);
    triangle_list.push_back(current_triangle);
    if (current_triangle > (sofa::Index)m_triangleTopology->getNbTriangles() - 1)
        resume = false;

    //loop start
    while (resume)
    {
        sofa::type::vector<sofa::core::topology::BaseMeshTopology::PointID> candidateIndice;
        sofa::type::vector<Real> candidateBarycoef;
        sofa::type::vector<Real> candidateCoordKmin;
        bool intersection_exist = m_triangleGeo->computeIntersectionsLineTriangle(false, current_point, endPoint, current_triangle, candidateIndice, candidateBarycoef, candidateCoordKmin);
        if (intersection_exist == false)
        {
            resume = false;
            if (crossedTris) *crossedTris = triangle_list;   // stage-11 A/B: expose the crossed sequence on EVERY exit path
            return PATH_IS_OK;
        }

        //choose in candidats
        int j = -1;
        if (candidateBarycoef.size() > 1)
        {
            for (unsigned int i = 0; i < candidateBarycoef.size(); i++)
            {
                Coord next_point_candidat = input_position[candidateIndice[2 * i]] + candidateBarycoef[i] * (input_position[candidateIndice[2 * i + 1]] - input_position[candidateIndice[2 * i]]);
                if (sofa::type::dot(current_point - next_point_candidat, current_point - next_point_candidat) > EPS)
                {
                    j = (int)i;
                    break;
                }
            }
        }
        else
        {
            j = 0;
        }

        if (j == -1)
            if (crossedTris) *crossedTris = triangle_list;   // stage-11 A/B: expose the crossed sequence on EVERY exit path
            return PATH_IS_OK;

        //check if endPoint is passed
        if (candidateCoordKmin[j] > 1.0001)
        {
            endPoint_inTriangle = true;
            endPointTriangle = current_triangle;
            resume = false;
            PATH_IS_OK = true;
            if (crossedTris) *crossedTris = triangle_list;   // stage-11 A/B: expose the crossed sequence on EVERY exit path
            return PATH_IS_OK;
        }
        Coord next_point = input_position[candidateIndice[2 * j]] + candidateBarycoef[j] * (input_position[candidateIndice[2 * j + 1]] - input_position[candidateIndice[2 * j]]);

        sofa::Index next_triangle = (sofa::Index)-1;
        if (candidateBarycoef[j] < EPS || std::fabs(candidateBarycoef[j] - 1) < EPS)
        {
            //next_point is on an vertex
            if (candidateBarycoef[j] < EPS)
            {
                next_triangle = (sofa::Index)m_triangleGeo->getTriangleInDirection(candidateIndice[2 * j], endPoint - input_position[candidateIndice[2 * j]]);
            }
            else
            {
                next_triangle = (sofa::Index)m_triangleGeo->getTriangleInDirection(candidateIndice[2 * j + 1], endPoint - input_position[candidateIndice[2 * j + 1]]);
            }
        }
        else
        {
            //next_point is on an edge
            sofa::Index next_point_edgeId = (sofa::Index)m_triangleTopology->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
            auto next_triangle_candidate = m_triangleTopology->getTrianglesAroundEdge(next_point_edgeId);

            if (next_triangle_candidate.size() > 1)
                next_triangle = (current_triangle == (sofa::Index)next_triangle_candidate[0]) ? (sofa::Index)next_triangle_candidate[1] : (sofa::Index)next_triangle_candidate[0];
        }

        //if on an border, there is no next_triangle
        if (next_triangle > (sofa::Index)m_triangleTopology->getNbTriangles() - 1)
        {
            sofa::Index ind_edge = (sofa::Index)m_triangleTopology->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
            edges_list.push_back(ind_edge);
            auto e = m_triangleTopology->getEdge(ind_edge);
            if ((sofa::Index)e[0] == (sofa::Index)candidateIndice[2 * j])
            {
                coordsEdge_list.push_back(candidateBarycoef[j]);
            }
            else
            {
                coordsEdge_list.push_back(1 - candidateBarycoef[j]);
            }
            resume = false;
            PATH_IS_OK = true;
            if (crossedTris) *crossedTris = triangle_list;   // stage-11 A/B: expose the crossed sequence on EVERY exit path
            return PATH_IS_OK;
        }

        //check if we are not already pass in this triangle
        for (unsigned int i = 0; i < triangle_list.size(); i++)
        {
            if (next_triangle == triangle_list[i])
            if (crossedTris) *crossedTris = triangle_list;   // stage-11 A/B: expose the crossed sequence on EVERY exit path
                return PATH_IS_OK;
        }

        //MAJ
        current_triangle = next_triangle;
        current_point = next_point;
        triangle_list.push_back(current_triangle);

        sofa::Index ind_edge = (sofa::Index)m_triangleTopology->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
        edges_list.push_back(ind_edge);
        auto e = m_triangleTopology->getEdge(ind_edge);
        if ((sofa::Index)e[0] == (sofa::Index)candidateIndice[2 * j])
        {
            coordsEdge_list.push_back(candidateBarycoef[j]);
        }
        else
        {
            coordsEdge_list.push_back(1 - candidateBarycoef[j]);
        }
        PATH_IS_OK = true;
        candidateIndice.clear();
        candidateBarycoef.clear();
    }

    // ---- STAGE-11 A/B INPUT: expose the crossed-triangle sequence ----
    // Their computeSegmentMeshIntersection builds `triangle_list` (their
    // L455-570) as it walks. Our stage-6 chain construction consumes exactly
    // that: the shared edge of each CONSECUTIVE crossed pair. It was a local
    // that was discarded, which is why the A/B could not be built here even
    // though both sides of the comparison are computable in this function.
    if (crossedTris) *crossedTris = triangle_list;
    return PATH_IS_OK;
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::literalOfficialFracture()
{
    using BaseMeshTopology = sofa::core::topology::BaseMeshTopology;
    using ElementType = sofa::geometry::ElementType;
    using EdgeID = BaseMeshTopology::EdgeID;
    using PointID = BaseMeshTopology::PointID;
    using ElemID = BaseMeshTopology::ElemID;
    using GAVec3 = typename sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>::Vec3;

    if (!m_triangleTopology || !m_triangleGeo || !m_triangleModifier)
        return;

    // their BaseTearingEngine::handleEvent L653: the ONLY stop - the SUCCESSFUL
    // fracture count (a failed incise never increments it - see the header).
    // m_tearCount is the number of already committed fractures. `>` allowed
    // one extra successful split when the count was exactly at the configured
    // maximum (e.g. max=1 still admitted fracture #2).
    if (m_tearCount >= literalNbFractureMax.getValue())
    {
        m_pendingSteps.clear();
        return;
    }

    const VecCoord& x = this->getMState()->read(core::vec_id::read_access::position)->getValue();

    // their TearingEngine.inl L85-93: Pa = the MAX-STRESS VERTEX position;
    // Pb/Pc UNINITIALIZED (0,0,0) in the standard flow - the quirk, kept.
    const sofa::Index indexA = (sofa::Index)m_pendingSeedIdx;
    if (indexA >= x.size()) { m_pendingSteps.clear(); return; }
    Coord Pa = x[indexA];   // their L87 - by value, NON-const: SOFA's SplitAlongPath takes non-const point refs (their algoFracturePath signature passes Coord Pa by value too)
    const Coord principalStressDirection(m_pendingDir[0], m_pendingDir[1], m_pendingDir[2]);  // their L88 (the optim-FEM field)
    Coord Pb;   // their L90 - (0,0,0) ON PURPOSE
    Coord Pc;   // their L91 - (0,0,0) ON PURPOSE

    double EPS = 1e-8;
    const Coord backward = Pb - Pa;   // their L141 = -Pa
    const Coord forward  = Pc - Pa;   // their L142 = -Pa (the SAME line as backward)

    //computeSegmentMeshIntersection [Pa;Pc]   (their L144-167)
    bool sideC_resumed = true;
    sofa::Index current_triangle = (sofa::Index)m_triangleGeo->getTriangleInDirection(indexA, forward);
    bool triangleInDirectionC = true;
    if (current_triangle > (sofa::Index)m_triangleTopology->getNbTriangles() - 1)
    {
        sideC_resumed = false;
        triangleInDirectionC = false;
    }
    bool pointC_inTriangle = false;
    sofa::Index triangleC = -1;
    std::vector<sofa::Index> edges_listC;
    std::vector<double> coordsEdge_listC;
    std::vector<sofa::Index> crossedC;   // the crossed triangles, for the stage-11 A/B
    bool PATH_C_IS_OK = false;
    if (sideC_resumed)
        PATH_C_IS_OK = literalComputeSegmentMeshIntersection(Pa, indexA, Pc, pointC_inTriangle, triangleC, edges_listC, coordsEdge_listC, x, &crossedC);

    //computeSegmentMeshIntersection [Pa;Pb]   (their L169-188)
    bool sideB_resumed = true;
    current_triangle = (sofa::Index)m_triangleGeo->getTriangleInDirection(indexA, backward);
    bool triangleInDirectionB = true;
    if (current_triangle > (sofa::Index)m_triangleTopology->getNbTriangles() - 1)
    {
        sideB_resumed = false;
        triangleInDirectionB = false;
    }
    bool pointB_inTriangle = false;
    sofa::Index triangleB = -1;
    std::vector<sofa::Index> edges_listB;
    std::vector<double> coordsEdge_listB;
    std::vector<sofa::Index> crossedB;   // the crossed triangles, for the stage-11 A/B
    bool PATH_B_IS_OK = false;
    if (sideB_resumed)
        PATH_B_IS_OK = literalComputeSegmentMeshIntersection(Pa, indexA, Pb, pointB_inTriangle, triangleB, edges_listB, coordsEdge_listB, x, &crossedB);
    if (getenv("SOFA_TEARING_VERBOSE"))
        printf("[literal] legs C(ok=%d,edges=%d,triEndpoint=%d) B(ok=%d,edges=%d,triEndpoint=%d) Pa=(%.2f,%.2f) indexA=%u (Pb=Pc=(0,0,0) - their quirk)\n",
           (int)PATH_C_IS_OK, (int)edges_listC.size(), (int)triangleC,
           (int)PATH_B_IS_OK, (int)edges_listB.size(), (int)triangleB,
           (double)Pa[0], (double)Pa[1], (unsigned)indexA);
    fflush(stdout);

    //intersections with the mesh exists   (their L191)
    if (PATH_C_IS_OK || PATH_B_IS_OK)
    {
        sofa::type::vector<ElementType> topoPath_list;
        sofa::type::vector<ElemID> indices_list;
        sofa::type::vector<GAVec3> coords_list;
        int sizeB, sizeC;

        //convert path through different element - their pathAdaptationObject (L568-690), inlined
        sizeB = (int)edges_listB.size();
        sizeC = (int)edges_listC.size();

        //adaptation start: add point B ?   (their L583-616)
        if (pointB_inTriangle)
        {
            auto coefs_b = m_triangleGeo->computeTriangleBarycoefs(triangleB, Pb);
            bool B_isOnVertex = false;
            sofa::Index indexPointB = sofa::InvalidID;
            for (unsigned int i = 0; i < coefs_b.size(); i++)
            {
                if (std::fabs((double)coefs_b[i] - 1.0) < EPS)
                {
                    indexPointB = (sofa::Index)m_triangleTopology->getTriangle(triangleB)[i];
                    B_isOnVertex = true;
                    break;
                }
            }
            if (B_isOnVertex)
            {
                topoPath_list.push_back(ElementType::POINT);
                indices_list.push_back((ElemID)indexPointB);
                coords_list.push_back(GAVec3(Pb[0], Pb[1], Pb[2]));
            }
            else
            {
                topoPath_list.push_back(ElementType::TRIANGLE);
                indices_list.push_back((ElemID)triangleB);
                GAVec3 baryCoords; baryCoords[0] = coefs_b[0]; baryCoords[1] = coefs_b[1]; baryCoords[2] = coefs_b[2];
                coords_list.push_back(baryCoords);
            }
        }

        //intersection between B and A   (their L618-630)
        if (sizeB > 0)
        {
            for (auto i = 0; i < sizeB; i++)
            {
                topoPath_list.push_back(ElementType::EDGE);
                indices_list.push_back((ElemID)edges_listB[sizeB - 1 - i]);
                GAVec3 baryCoords; baryCoords[0] = coordsEdge_listB[sizeB - 1 - i]; baryCoords[1] = 0.0; baryCoords[2] = 0.0;
                coords_list.push_back(baryCoords);
            }
        }

        //add Pa   (their L632-635)
        topoPath_list.push_back(ElementType::POINT);
        indices_list.push_back((ElemID)indexA);
        coords_list.push_back(GAVec3(Pa[0], Pa[1], Pa[2]));

        //intersection between A and C   (their L637-649)
        if (sizeC > 0)
        {
            for (auto i = 0; i < sizeC; i++)
            {
                topoPath_list.push_back(ElementType::EDGE);
                indices_list.push_back((ElemID)edges_listC[i]);
                GAVec3 baryCoords; baryCoords[0] = coordsEdge_listC[i]; baryCoords[1] = 0.0; baryCoords[2] = 0.0;
                coords_list.push_back(baryCoords);
            }
        }

        //add point C ?   (their L651-684)
        if (pointC_inTriangle)
        {
            auto coefs_c = m_triangleGeo->computeTriangleBarycoefs(triangleC, Pc);
            bool C_isOnVertex = false;
            sofa::Index indexPointC = sofa::InvalidID;
            for (unsigned int i = 0; i < coefs_c.size(); i++)
            {
                if (std::fabs((double)coefs_c[i] - 1.0) < EPS)
                {
                    indexPointC = (sofa::Index)m_triangleTopology->getTriangle(triangleC)[i];
                    C_isOnVertex = true;
                    break;
                }
            }
            if (C_isOnVertex)
            {
                topoPath_list.push_back(ElementType::POINT);
                indices_list.push_back((ElemID)indexPointC);
                coords_list.push_back(GAVec3(Pc[0], Pc[1], Pc[2]));
            }
            else
            {
                topoPath_list.push_back(ElementType::TRIANGLE);
                indices_list.push_back((ElemID)triangleC);
                GAVec3 baryCoords; baryCoords[0] = coefs_c[0]; baryCoords[1] = coefs_c[1]; baryCoords[2] = coefs_c[2];
                coords_list.push_back(baryCoords);
            }
        }

        if (getenv("SOFA_TEARING_VERBOSE"))
            printf("[literal] path: %d elements (B tri=%d edges=%d | Pa | C edges=%d tri=%d)\n",
               (int)topoPath_list.size(), pointB_inTriangle ? 1 : 0, sizeB, sizeC, pointC_inTriangle ? 1 : 0);
        fflush(stdout);

        if (topoPath_list.size() > 1)   // their L206
        {
            // their "Temporary Fix" first-edge probe (L209-240), ported as-is
            bool rmFirstEdge = false;
            if (topoPath_list[0] == ElementType::EDGE)
            {
                auto triAEdge = m_triangleTopology->getTrianglesAroundEdge((EdgeID)indices_list[0]);
                const auto& ed = m_triangleTopology->getEdge((EdgeID)indices_list[0]);
                for (auto triId : triAEdge)
                {
                    auto bary = m_triangleGeo->computeTriangleCenter(triId);
                    Coord dir = bary - Pb;
                    auto sign = sofa::type::dot(dir, backward);
                    if (sign > 0.0)
                    {
                        const auto& tri = m_triangleTopology->getTriangle(triId);
                        sofa::Index idE = 0;
                        for (int j2 = 0; j2 < 3; ++j2)
                        {
                            if ((sofa::Index)tri[j2] != (sofa::Index)ed[0] && (sofa::Index)tri[j2] != (sofa::Index)ed[1]) { idE = (sofa::Index)j2; break; }
                        }
                        topoPath_list.insert(topoPath_list.begin(), ElementType::POINT);
                        indices_list.insert(indices_list.begin(), (ElemID)tri[idE]);
                        coords_list.insert(coords_list.begin(), GAVec3(1.0, 0.0, 0.0));
                        rmFirstEdge = true;
                    }
                }
            }

            // their "Temporary Fix" last-edge probe (L243-274), ported as-is
            bool rmLastEdge = false;
            if (topoPath_list.back() == ElementType::EDGE)
            {
                auto triAEdge = m_triangleTopology->getTrianglesAroundEdge((EdgeID)indices_list.back());
                const auto& ed = m_triangleTopology->getEdge((EdgeID)indices_list.back());
                for (auto triId : triAEdge)
                {
                    auto bary = m_triangleGeo->computeTriangleCenter(triId);
                    Coord dir = bary - Pc;
                    auto sign = sofa::type::dot(dir, forward);
                    if (sign > 0.0)
                    {
                        const auto& tri = m_triangleTopology->getTriangle(triId);
                        sofa::Index idE = 0;
                        for (int j2 = 0; j2 < 3; ++j2)
                        {
                            if ((sofa::Index)tri[j2] != (sofa::Index)ed[0] && (sofa::Index)tri[j2] != (sofa::Index)ed[1]) { idE = (sofa::Index)j2; break; }
                        }
                        topoPath_list.push_back(ElementType::POINT);
                        indices_list.push_back((ElemID)tri[idE]);
                        coords_list.push_back(GAVec3(1.0, 0.0, 0.0));
                        rmLastEdge = true;
                    }
                }
            }

            //split along path - their splitting() (L694-722), inlined.
            // THE EXCEPTION BARRIER: their pipeline, fed this same input class
            // (the folded-back doubled path), fails inside SplitAlongPath's
            // re-triangulation - MEASURED on their side as a raised exception
            // (the wrapper's logs) that their run SURVIVES as an error cascade
            // ("Edge NOT FOUND" spam + the corrupted mass). With /EHsc the same
            // fault is a fatal SEH access violation here, so this TU compiles
            // with /EHa and the barrier below restores their survival
            // semantics: the attempt aborts, nothing increments, the loop
            // continues (their behavior - including the possible corruption).
            int result = -1;
            bool splitFaulted = false;
            sofa::type::vector<EdgeID> new_edges;
            // ---- STAGE-11 A/B: our edge-only chain vs THEIR topo path ----
            // The claim under test: our stage-6 chain (crackChainKernel) is the
            // EDGE-only sub-case of the official's pathAdaptationObject. Both sides
            // are computable HERE because the literal port now exposes each leg's
            // crossed-triangle sequence (crossedC / crossedB), so our chain can be
            // built the same way stage 6 builds it while the official's assembled
            // triple is in hand. This is the check that says whether stage 6's
            // green row measures fidelity to the official or only self-consistency.
            {
                // THEIR EDGE entries, in the official's own order: leg B reversed
                // (their L650) then leg C forward (their L669).
                std::vector<sofa::Index> theirEdges;
                for (int i = 0; i < sizeB; ++i)
                    theirEdges.push_back(edges_listB[sizeB - 1 - i]);
                for (int i = 0; i < sizeC; ++i)
                    theirEdges.push_back(edges_listC[i]);

                // OURS: the stage-6 construction over the crossed triangles,
                // backward reversed then forward - the same spatial order the
                // official's EDGE entries are in.
                std::vector<sofa::Index> ourEdges;
                {
                    const auto& trisNow = m_triangleTopology->getTriangles();
                    std::vector<int> crossed;
                    for (int i = (int)crossedB.size() - 1; i >= 0; --i)
                        crossed.push_back((int)crossedB[(std::size_t)i]);
                    for (std::size_t i = 0; i < crossedC.size(); ++i)
                        crossed.push_back((int)crossedC[i]);
                    for (std::size_t p = 0; p + 1 < crossed.size(); ++p)
                    {
                        if (crossed[p] == crossed[p + 1]) continue;   // their dup skip
                        if (crossed[p] < 0 || crossed[p] >= (int)trisNow.size()) continue;
                        if (crossed[p+1] < 0 || crossed[p+1] >= (int)trisNow.size()) continue;
                        const auto& a = trisNow[(std::size_t)crossed[p]];
                        const auto& b = trisNow[(std::size_t)crossed[p + 1]];
                        int v0 = -1, v1 = -1;
                        for (int c = 0; c < 3; ++c)
                            for (int d = 0; d < 3; ++d)
                                if ((int)a[c] == (int)b[d]) { if (v0 < 0) v0 = (int)a[c]; else v1 = (int)a[c]; }
                        if (v0 < 0 || v1 < 0) continue;               // graze
                        EdgeID eid = m_triangleTopology->getEdgeIndex(v0, v1);
                        if (eid == BaseMeshTopology::InvalidID)
                            eid = m_triangleTopology->getEdgeIndex(v1, v0);
                        if (eid != BaseMeshTopology::InvalidID) ourEdges.push_back(eid);
                    }
                }

                const bool sameCount = (theirEdges.size() == ourEdges.size());
                bool sameIds = sameCount;
                std::size_t firstDiff = 0;
                if (sameCount)
                    for (std::size_t q = 0; q < theirEdges.size(); ++q)
                        if (theirEdges[q] != ourEdges[q]) { sameIds = false; firstDiff = q; break; }
                auto& TB11 = sofa::component::tearing::tearingBenchTotals();
                ++TB11.stage11Checked;
                TB11.stage11TheirEdges += (long)theirEdges.size();
                TB11.stage11OurEdges   += (long)ourEdges.size();
                if (sameIds) TB11.stage11Match += (long)ourEdges.size();
                else ++TB11.stage11Mismatched;
                if (getenv("SOFA_TEARING_VERBOSE") || !sameIds)
                {
                    printf("[stage11-ab] their topo path: %zu elements, %zu EDGE entries (B-rev %d + C %d)"
                           " | ours: %zu edges | verdict: %s\n",
                           topoPath_list.size(), theirEdges.size(), sizeB, sizeC, ourEdges.size(),
                           sameIds ? "EDGE-ONLY SUB-CASE CONFIRMED" : "DIVERGED from the official's edge sequence");
                    if (!sameIds)
                        printf("[stage11-ab]   first difference at EDGE %zu of %zu: theirs=%u ours=%u\n",
                               firstDiff, theirEdges.size(),
                               (firstDiff < theirEdges.size()) ? (unsigned)theirEdges[firstDiff] : 0u,
                               (firstDiff < ourEdges.size()) ? (unsigned)ourEdges[firstDiff] : 0u);
                    fflush(stdout);
                }
            }

            // ---- THE STAGE-12 BYPASS VERIFICATION ----
            // The decisive question for "superseded by design": does the
            // official's SplitAlongPath hand InciseAlongEdgeList edges it CREATED,
            // or only edges that already existed? Our production path passes
            // lineChain = pre-existing edges (it marches the mesh's own edges and
            // looks each one up with getEdgeIndex). If any new_edge id is
            // >= nbEdgesBefore, the subdivision created it, our chain can never
            // name it, and the bypass is NOT equivalent - stage 12 must be
            // ported. If every id is pre-existing on every tear, the bypass is
            // equivalent and stage 12 is genuinely superseded.
            // ---- THE STAGE-12 ENDPOINT-RESOLUTION SNAPSHOT ----
            // The ID test alone was inconclusive: it showed 1350 of 1414
            // new_edges are CREATED, but a created edge can span the same
            // geometric segment as a pre-existing one (the subdivision splits an
            // edge into two halves). The decisive question is GEOMETRY, not
            // identity: for each created edge, are its two endpoints already
            // connected by a pre-existing edge? Snapshot the pre-split edge set
            // as normalised (min,max) vertex pairs BEFORE the topology changes,
            // so the lookup after the split is against the pre-split mesh.
            // Gated on SOFA_TEARING_VERBOSE: 120K set insertions per tear x 485
            // tears is seconds of diagnostic cost, not production cost.
            std::set<std::pair<int,int>> preEdgeSet;
            if (getenv("SOFA_TEARING_VERBOSE"))
            {
                const auto& allE = m_triangleTopology->getEdges();
                for (std::size_t i = 0; i < allE.size(); ++i)
                {
                    const int a = (int)allE[i][0], b = (int)allE[i][1];
                    preEdgeSet.insert(a < b ? std::make_pair(a, b) : std::make_pair(b, a));
                }
            }
            const int nbEdgesBefore = (int)m_triangleTopology->getNbEdges();
            const int nbTrisBefore  = (int)m_triangleTopology->getNbTriangles();
            const int nbPtsBefore   = (int)m_triangleTopology->getNbPoints();
            try
            {
                int snapingValue = 0;
                int snapingBorderValue = 0;
                double epsilonSnap = (double)snapingValue / 200;
                double epsilonBorderSnap = (double)snapingBorderValue / 210; // their magic-number comment
                if (sizeB == 0)
                    result = m_triangleGeo->SplitAlongPath(BaseMeshTopology::InvalidID, Pa, BaseMeshTopology::InvalidID, Pc, topoPath_list, indices_list, coords_list, new_edges, epsilonSnap, epsilonBorderSnap);
                else if (sizeC == 0)
                    result = m_triangleGeo->SplitAlongPath(BaseMeshTopology::InvalidID, Pb, BaseMeshTopology::InvalidID, Pa, topoPath_list, indices_list, coords_list, new_edges, epsilonSnap, epsilonBorderSnap);
                else
                    result = m_triangleGeo->SplitAlongPath(BaseMeshTopology::InvalidID, Pb, BaseMeshTopology::InvalidID, Pc, topoPath_list, indices_list, coords_list, new_edges, epsilonSnap, epsilonBorderSnap);
            }
            catch (...)
            {
                splitFaulted = true;
            }

            // Classify new_edges against the pre-split edge count. An id below
            // nbEdgesBefore existed before this tear and our marched chain could
            // have named it; an id at/after it was minted by the subdivision.
            if (!splitFaulted && result >= 0)
            {
                // ---- THE ENDPOINT-RESOLUTION VERDICT ----
                // For every CREATED edge, is its (v0,v1) pair already connected
                // by a PRE-EXISTING edge? If yes for all of them, the cut is
                // geometrically identical to one our chain could name and the
                // bypass is defensible. If any fails, stage 12 must be ported.
                // A created edge with a NEW vertex endpoint (>= nbPtsBefore)
                // cannot possibly resolve - it is a crossing point the
                // subdivision inserted, which is exactly what our architecture
                // does not create.
                int nResolve = 0, nUnresolved = 0, nNewVert = 0;
                int firstUnres = -1;
                for (std::size_t i = 0; i < new_edges.size(); ++i)
                {
                    if ((int)new_edges[i] < nbEdgesBefore) continue;
                    const auto e = m_triangleTopology->getEdge((sofa::Index)new_edges[i]);
                    const int v0 = (int)e[0], v1 = (int)e[1];
                    if (v0 >= nbPtsBefore || v1 >= nbPtsBefore) { ++nNewVert; continue; }
                    const auto key = (v0 < v1) ? std::make_pair(v0, v1) : std::make_pair(v1, v0);
                    if (preEdgeSet.count(key)) ++nResolve;
                    else { ++nUnresolved; if (firstUnres < 0) firstUnres = (int)new_edges[i]; }
                }
                int nPre = 0, nNew = 0;
                int firstNew = -1;
                for (std::size_t i = 0; i < new_edges.size(); ++i)
                {
                    if ((int)new_edges[i] < nbEdgesBefore) ++nPre;
                    else { ++nNew; if (firstNew < 0) firstNew = (int)new_edges[i]; }
                }
                const int dEdges = (int)m_triangleTopology->getNbEdges()  - nbEdgesBefore;
                const int dTris  = (int)m_triangleTopology->getNbTriangles() - nbTrisBefore;
                const int dPts   = (int)m_triangleTopology->getNbPoints()   - nbPtsBefore;
                printf("[stage12-bypass] tear#%d frame=%ld: SplitAlongPath -> %zu edges"
                       " (%d pre-existing, %d CREATED by the split)"
                       " | mesh delta: edges +%d tris +%d pts +%d"
                       " | verdict: %s\n",
                       m_tearCount + 1, (long)m_framesRun, new_edges.size(),
                       nPre, nNew,
                       dEdges, dTris, dPts,
                       (nNew == 0) ? "BYPASS EQUIVALENT (all pre-existing)"
                                  : "BYPASS NOT EQUIVALENT - port stage 12");
                if (firstNew >= 0)
                    printf("[stage12-bypass]   first created edge id = %d (>= pre-split edge count %d)\n",
                           firstNew, nbEdgesBefore);
                // ---- THE VERDICT THAT MATTERS ----
                printf("[stage12-resolution] tear#%d frame=%ld: CREATED edges=%d"
                       " | resolved to a pre-existing (v0,v1) pair: %d"
                       " | spanning a NEW vertex (unresolvable by construction): %d"
                       " | neither (a genuinely new segment): %d\n",
                       m_tearCount + 1, (long)m_framesRun, nNew,
                       nResolve, nNewVert, nUnresolved);
                if (nNew == 0)
                    printf("[stage12-resolution]   NO created edges - trivially equivalent\n");
                else if (nUnresolved == 0)
                    printf("[stage12-resolution]   ALL created edges resolve geometrically - bypass DEFENSIBLE\n");
                else
                    printf("[stage12-resolution]   %d created edge(s) span a segment no pre-existing edge covers - PORT STAGE 12\n", nUnresolved);
                fflush(stdout);
                fflush(stdout);
            }

            if (getenv("SOFA_TEARING_VERBOSE"))
                printf("[literal] SplitAlongPath result=%d new_edges=%d%s\n", result, (int)new_edges.size(),
                   splitFaulted ? "  (FAULTED inside their re-triangulation - their measured failure; the attempt aborts, their loop continues)" : "");
            fflush(stdout);
            if (splitFaulted)
            {
                m_pendingSteps.clear();
                m_deviceTablesCurrent = false;   // OPT-26: SOFA-side mutation - device tables stale
                m_buffersAllocated = false;   // the topology may be half-mutated: re-sync everything next frame
                invalidateContactWeight();
                return;
            }

            if (result > 0)   // their L285
            {
                // their "hack to be removed" (L287-291)
                if (rmFirstEdge)
                    new_edges.erase(new_edges.begin());
                if (rmLastEdge)
                    new_edges.pop_back();

                //incise along new_edges   (their L293-305) - under the same barrier
                sofa::type::vector<PointID> new_points;
                sofa::type::vector<PointID> end_points;
                bool reachBorder = false;
                bool incision_ok = false;
                {
                OutputSuppressor litSilent;   // SOFA's msg_error from rejected chains; silent unless SOFA_TEARING_VERBOSE
                try
                {
                    incision_ok = m_triangleGeo->InciseAlongEdgeList(new_edges, new_points, end_points, reachBorder);
                }
                catch (...)
                {
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[literal] THEIR FAILURE SEMANTICS: InciseAlongEdgeList FAULTED (%d edges) - no counter increment, the detection re-fires next frame\n", (int)new_edges.size());
                    fflush(stdout);
                    m_pendingSteps.clear();
                    m_deviceTablesCurrent = false;   // OPT-26: SOFA-side mutation - device tables stale
                    m_buffersAllocated = false;
                    invalidateContactWeight();
                    return;
                }
                }

                if (!incision_ok)
                {
                    // their L300-304: error + return, NO counter increment ->
                    // their engine re-tears the same spot next frame. Mirrored.
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[literal] THEIR FAILURE SEMANTICS: InciseAlongEdgeList rejected the split's edges (%d) - no counter increment, the detection re-fires next frame\n", (int)new_edges.size());
                    fflush(stdout);
                    m_pendingSteps.clear();
                    return;
                }

                // their L305: m_fractureNumber += 1 - success only. Ours: the same
                // count + our engine's structurally-required post-tear bookkeeping
                // (the GPU FEM's device tables MUST be rebuilt after a topology
                // change; their CPU FEM reads the live topology and needs none of
                // this - see the header).
                m_tearCount++;
                m_framesSinceTear = 0;
                m_femForceField->reinit();
                // The literal split mutates the container directly (no topology
                // events) - reinit the node's OTHER triangular FEMs too (see the
                // GPU-commit site for the full rationale).
                for (auto* extraFem : m_extraFEMs)
                    if (extraFem)
                        extraFem->reinit();
                refreshVisuals();

                // Capture the last-tear draw state (showFracturePath) - the SAME
                // capture the split/incise path performs after its tear, so the
                // literal mode's tears draw their crack overlay too. The literal
                // march is unbounded (their knife-demo regime, fractureMaxLength
                // unset), so the draw takes the unbounded branch: the ACTUAL
                // opened crack through the seed + the open pairs - read at draw
                // time, so the marks follow the sheet.
                if (m_pendingSeedIdx >= 0)
                {
                    m_drawSeedIdx = m_pendingSeedIdx;
                    const float dln = std::sqrt(m_pendingDir[0]*m_pendingDir[0] + m_pendingDir[1]*m_pendingDir[1] + m_pendingDir[2]*m_pendingDir[2]);
                    if (dln > 1e-12f)
                    {
                        m_drawDir[0] = m_pendingDir[0] / dln;
                        m_drawDir[1] = m_pendingDir[1] / dln;
                        m_drawDir[2] = m_pendingDir[2] / dln;
                    }
                    m_drawHalfLen = fractureMaxLength.getValue();
                    m_tearDrawValid = true;
                }

                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[cut:literal] tear#=%d frame=%ld incise newPts=%d newEdges=%d (success increments their counter)\n",
                       m_tearCount, m_framesRun, (int)new_points.size(), (int)new_edges.size());
                fflush(stdout);

                // CRACK-OPENING TRACKER: the (newPoint, originVertex) pairs - the
                // same diagnostic the repaired path records (the origin = the
                // pre-tear vertex at the same position). RE-READ the positions:
                // the incise grew the mstate, so the earlier `x` reference may
                // dangle (the same re-read the repaired path does).
                {
                    const auto& xNow = this->getMState()->read(core::vec_id::read_access::position)->getValue();
                    m_openPairs.clear();
                    for (auto p : new_points)
                    {
                        if ((std::size_t)p >= xNow.size()) continue;
                        int origin = -1;
                        for (int v = 0; v < (int)xNow.size(); ++v)
                        {
                            if (v == (int)p) continue;
                            const float dx = (float)xNow[v][0] - (float)xNow[p][0];
                            const float dy = (float)xNow[v][1] - (float)xNow[p][1];
                            const float dz = (float)xNow[v][2] - (float)xNow[p][2];
                            if (dx*dx + dy*dy + dz*dz < 1e-12f) { origin = v; break; }
                        }
                        m_openPairs.push_back({(int)p, origin});
                    }
                {
                    std::vector<int> crackPath;
                    crackPath.reserve(new_points.size());
                    for (auto p : new_points)
                        if ((std::size_t)p < xNow.size())
                            crackPath.push_back((int)p);
                    if (crackPath.size() >= 2)
                        m_crackPointChains.push_back(std::move(crackPath));
                }
                }

                m_pendingSteps.clear();
                m_deviceTablesCurrent = false;   // OPT-26: SOFA-side mutation - device tables stale
                m_buffersAllocated = false;   // the topology changed: re-upload next frame
                m_chainDirty = true;   // the crack rewired triangles: the march cache must be brought up to date
                invalidateContactWeight();    // the buffers are stale (the mstate grew)
                sofa::component::tearing::tearingBenchTotals().gpuTears += 1;
            }
            else
            {
                // their L285: result <= 0 -> NOTHING happens: no error, no
                // increment, the detection re-fires next frame. Mirrored.
                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[literal] THEIR FAILURE SEMANTICS: SplitAlongPath result=%d - no increment, the detection re-fires next frame\n", result);
                fflush(stdout);
                m_pendingSteps.clear();
            }
        }
    }
    //there is no intersection with the mesh, either in direction of Pb or Pc - the T/X-junction branch   (their L314-416)
    else if (!triangleInDirectionB && !triangleInDirectionC && m_triangleTopology->getTrianglesAroundVertex(indexA).size() > 1)
    {
        sofa::type::vector<sofa::Index> indexTriangleList;
        for (auto t : m_triangleTopology->getTrianglesAroundVertex(indexA))
            indexTriangleList.push_back((sofa::Index)t);
        sofa::type::vector<sofa::Index> indexTriangleListSide1;
        sofa::type::vector<sofa::Index> indexTriangleListSide2;
        sofa::type::vector<sofa::topology::Triangle> triangleList2;

        indexTriangleListSide1.push_back((sofa::Index)m_pendingSeedTri);   // their L322: indexTriangleMaxStress = the seed triangle
        const auto& t = m_triangleTopology->getTriangle((BaseMeshTopology::TriangleID)m_pendingSeedTri);
        int k0 = (t[0] == indexA) ? 0 : 1;
        k0 = (t[k0] == indexA) ? k0 : 2;

        Coord normal = principalStressDirection;
        Coord p0a = x[t[k0]];
        Coord p1a = x[t[(3 + (k0 + 1)) % 3]];
        Coord vec_a = p1a - p0a;

        for (unsigned int i = 0; i < indexTriangleList.size(); i++)
        {
            if (indexTriangleList[i] != (sofa::Index)m_pendingSeedTri)
            {
                const auto& t_i = m_triangleTopology->getTriangle((BaseMeshTopology::TriangleID)indexTriangleList[i]);
                int k_i = (t_i[0] == indexA) ? 0 : 1;
                k_i = (t_i[k_i] == indexA) ? k_i : 2;
                Coord p0b = x[t_i[k_i]];
                Coord p1b = x[t_i[(3 + (k_i + 1)) % 3]];
                Coord vec_b = p1b - p0b;
                if (sofa::type::dot(vec_a, normal) * sofa::type::dot(vec_b, normal) > 0)
                    indexTriangleListSide1.push_back(indexTriangleList[i]);
                else
                {
                    indexTriangleListSide2.push_back(indexTriangleList[i]);
                    triangleList2.push_back(m_triangleTopology->getTriangle((BaseMeshTopology::TriangleID)indexTriangleList[i]));
                }
            }
        }
        if (indexTriangleListSide2.size() > 0)   // their L358: the X-junction
        {
            sofa::Index indexNewPoint = (sofa::Index)m_triangleTopology->getNbPoints();
            sofa::Index indexNewTriangle = (sofa::Index)m_triangleTopology->getNbTriangles();

            sofa::type::vector<sofa::Index> indexs_ancestor;
            indexs_ancestor.push_back(indexA);
            sofa::type::vector<sofa::type::vector<sofa::Index>> ancestors;
            ancestors.push_back(indexs_ancestor);
            sofa::type::vector<double> barycoefs;
            barycoefs.push_back(1.0);
            sofa::type::vector<sofa::type::vector<double>> coefs;
            coefs.push_back(barycoefs);
            m_triangleModifier->addPoints(1, ancestors, coefs);

            sofa::type::vector<sofa::topology::Triangle> triangles2Add;
            sofa::type::vector<sofa::Index> trianglesIndex2Add;
            sofa::type::vector<sofa::type::vector<sofa::Index>> triangles_ancestors;
            sofa::type::vector<sofa::type::vector<double>> triangles_baryCoefs;
            barycoefs.clear();
            barycoefs.push_back(1.0);
            barycoefs.push_back(1.0);
            barycoefs.push_back(1.0);
            for (unsigned int i = 0; i < triangleList2.size(); i++)
            {
                const auto& t2 = triangleList2[i];
                sofa::topology::Triangle new_triangle;
                for (unsigned int j2 = 0; j2 < 3; j2++)
                {
                    if ((sofa::Index)t2[j2] == indexA)
                        new_triangle[j2] = indexNewPoint;
                    else
                        new_triangle[j2] = t2[j2];
                }
                triangles2Add.push_back(new_triangle);
                trianglesIndex2Add.push_back(indexNewTriangle++);
                triangles_ancestors.resize(triangles_ancestors.size() + 1);
                triangles_baryCoefs.resize(triangles_baryCoefs.size() + 1);
                triangles_ancestors[triangles_ancestors.size() - 1].push_back(indexTriangleListSide2[i]);
                triangles_baryCoefs[triangles_baryCoefs.size() - 1].push_back(1.0);
            }
            m_triangleModifier->addRemoveTriangles(indexTriangleListSide2.size(), triangles2Add, trianglesIndex2Add, triangles_ancestors, triangles_baryCoefs, indexTriangleListSide2);
            m_tearCount++;   // their L406: m_fractureNumber += 1 (the X-junction counts as a fracture)
            m_framesSinceTear = 0;
            m_femForceField->reinit();
            refreshVisuals();
            m_pendingSteps.clear();
            m_deviceTablesCurrent = false;   // OPT-26: SOFA-side mutation (X-junction) - device tables stale
            m_buffersAllocated = false;
            invalidateContactWeight();
            sofa::component::tearing::tearingBenchTotals().gpuTears += 1;
            // the same draw-state capture as the split/incise path (the X-junction's
            // crack is the duplicated point; the overlay marks its seed + direction)
            if (m_pendingSeedIdx >= 0)
            {
                m_drawSeedIdx = m_pendingSeedIdx;
                const float dln = std::sqrt(m_pendingDir[0]*m_pendingDir[0] + m_pendingDir[1]*m_pendingDir[1] + m_pendingDir[2]*m_pendingDir[2]);
                if (dln > 1e-12f)
                {
                    m_drawDir[0] = m_pendingDir[0] / dln;
                    m_drawDir[1] = m_pendingDir[1] / dln;
                    m_drawDir[2] = m_pendingDir[2] / dln;
                }
                m_drawHalfLen = fractureMaxLength.getValue();
                m_tearDrawValid = true;
            }
            if (getenv("SOFA_TEARING_VERBOSE"))
                printf("[cut:literal] tear#=%d frame=%ld X-junction at Pa: %d triangles re-hung on the duplicated point\n",
                   m_tearCount, m_framesRun, (int)indexTriangleListSide2.size());
            fflush(stdout);
        }
        else
        {
            //their L408-415: the T-junction - skip Pa on the next detection
            if (getenv("SOFA_TEARING_VERBOSE"))
                printf("[literal] T-junction at Pa - their engine records it and skips (no fracture)\n");
            fflush(stdout);
            m_pendingSteps.clear();
        }
    }
    else
    {
        if (getenv("SOFA_TEARING_VERBOSE"))
            printf("[literal] no mesh intersection either direction and no junction - nothing happens this frame (their L314)\n");
        fflush(stdout);
        m_pendingSteps.clear();
    }
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::handleEvent(sofa::core::objectmodel::Event* event)
{
    // -------------------------------------------------------------------------
    // DEFERRED SPLIT: handleEvent(AnimateEndEvent) — after the solver's
    // integration has written positions back, BEFORE the next frame.
    // The solver's propagation erases new points added mid-loop, so the actual
    // SplitAlongPath must happen outside the solver step.
    // -------------------------------------------------------------------------
    if (dynamic_cast<sofa::simulation::AnimateEndEvent*>(event))
    {
        // STAGE-AUDIT frame budget: the AnimateEnd wall + the frame period +
        // the solve-and-others gap (from our addForce EXIT to here).
        const double aeEnter = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        if (m_buffers.auditActive)
        {
            if (m_buffers.auditHasPrev)
                m_buffers.pendSolveOthers += aeEnter - m_buffers.auditTLastPoint;
            m_buffers.auditTLastPoint = aeEnter;
        }
        // Per-frame pathological-vertex damper (split mode): free/coasting vertices
        // are snapped back to rest. Runs even after the tearing freeze so post-cut
        // coasters cannot stretch garbage across the paused final state.
        // [WALL-METER] never timed before - it walks all vertices every frame.
        {
            const double dc0 = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        dampCoasters();   // split-mode unconditionally (deletion mode removed)
            tearing_profile::add("cpu.ae.dampCoasters",
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now().time_since_epoch()).count() - dc0);
        }

        // OPT-24: snapshot the topology at AnimateEnd entry, BEFORE any tear
        // processing. The chain/incise region's trailing invalidation (the
        // original deferred-split tail) fires on EVERY approved frame -
        // including the P::E-scan retry frames where the split did not commit
        // AND the direct incise was rejected (measured: 20 of 28 reallocs ran
        // at an UNCHANGED nbTri, ~135 ms each = ~13 ms/frame amortized of
        // free + realloc + O(mesh) std::map adjacency rebuild for a topology
        // that never changed). The staleness flags are raised at the tail only
        // when the container/mstate really changed between here and the tail;
        // every real mutation path (split commit tails, literal/X-junction
        // commits, a successful direct incise that grows the mesh) still
        // invalidates exactly as before.
        const long opt24Tri0  = m_triangleTopology ? (long)m_triangleTopology->getNbTriangles() : -1;
        const long opt24Vtx0  = (long)this->getMState()->getSize();
        const long opt24Edge0 = m_triangleTopology ? (long)m_triangleTopology->getNbEdges() : -1;
        // OPT-26: whether the GPU split commit ran in THIS AnimateEnd (set at the
        // split gate below). When it did, the commit tails already raised the
        // staleness flags AND left m_deviceTablesCurrent=true (the K9/P9 uploads
        // match the container); the trailing OPT-24 tail below sees the commit's
        // growth in its snapshot delta and must NOT clobber that flag - otherwise
        // the next frame's phase-1 falls back to the full free + realloc +
        // O(mesh) re-upload (measured: all 8 growth reallocs took the full path).
        bool opt24GpuCommitted = false;

        // ---- STAGE B: the AnimateEnd-side verification window (the twin of
        // addForce's tearVerifyWindow). While it is open the tear chain runs
        // exactly as certified: the deferred march consumes the real pending
        // handoff (steps + seed + endpoints) with the host-resolved per-leg
        // picks, and the host A/B references run. Closed (production), the
        // handoff carries only m_pendingSplit: the march kernel reads its
        // inputs from the device buffers (self-gating on d_endPoints.ok) with
        // its own fan-pick entry, and the host references stay off (their
        // gates require the real pending fill). The first-8-checks budgets are
        // deliberately NOT part of this window: the device march + the
        // self-contained stage-11 A/B need no host pending state.
        const bool tearVerifyWindowAE = detCheckEnabled()
            || stageVerifyAllEnabled()
            || (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
            || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
            || (getenv("SOFA_CUDA_MARCH_VERIFY") != nullptr)
            || (getenv("SOFA_TEARING_KBENCH") != nullptr)
            || (getenv("SOFA_TEARING_VERBOSE") != nullptr)
            || m_buffers.auditActive;

        if (m_pendingSplit && m_triangleGeo
            && (tearVerifyWindowAE ? (!m_pendingSteps.empty() && m_pendingSeedIdx >= 0)
                                   : true))
        {
            ctTrace("T2 f=%ld commit entry steps=%zu seedV=%d endOk=%d",
                    (long)m_framesRun, m_pendingSteps.size(), m_pendingSeedIdx, (int)m_pendingEndOk);
            m_pendingSplit = false;

            // ---- LITERAL OFFICIAL SEMANTICS (literalOfficialSemantics=true):
            // run the VERBATIM port of their TearingAlgorithms stages 4-9
            // instead of our repaired construction. Setting literalTearHandled
            // here forces tearApproved=false below, so every downstream path
            // (the official-chain gate, the direction transplant, our march,
            // the walk-trim, the prefix-retry, inciseOnly, the split) is
            // skipped for this frame - all of it is OUR repair layer.
            bool literalTearHandled = false;
            if (literalOfficialSemantics.getValue())
            {
                literalOfficialFracture();
                literalTearHandled = true;
            }

            // ---- OFFICIAL-CHAIN GATE (officialDirection=true, comparison scenes):
            // our sheet must tear ONLY with the official engine's published chain.
            // Tearing on our own fallback march (before or without their tear)
            // diverges the twins: their chain would then incise an already-cut
            // sheet. No fresh capture with a chain -> defer this frame's tear;
            // the detection re-fires every frame while the stress is over the
            // threshold (m_pendingSteps is replaced wholesale at L692), so the
            // tear executes the moment their chain lands (the df window below
            // tolerates the +-1 frame event skew). officialDirection=false:
            // tearApproved stays true - zero behavior change for other scenes.
            bool tearApproved = !literalTearHandled;
            if (!literalTearHandled && officialDirection.getValue())
            {
                const auto& capG = sofa::component::tearing::officialTearCapture();
                const long dfG = capG.frame - (long)m_framesRun;
                tearApproved = capG.valid && dfG >= -1 && dfG <= 1 && !capG.chainEdges.empty();
                ctTrace("T3 f=%ld officialDir approved=%d capValid=%d df=%ld chain=%zu",
                        (long)m_framesRun, (int)tearApproved, (int)capG.valid, dfG, capG.chainEdges.size());
                if (!tearApproved && (m_framesRun % 50) == 0)
                {
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[stage] official-chain gate: no fresh official chain (valid=%d capFrame=%ld ours=%ld) - tear deferred\n",
                           (int)capG.valid, capG.frame, (long)m_framesRun);
                    fflush(stdout);
                }
            }

            // ---- OFFICIAL DIRECTION (officialDirection=true, comparison scenes):
            // take THE OFFICIAL ENGINE'S fracture direction for this frame instead
            // of our K4 optim-FEM direction. The two FEMs integrate structurally
            // different stress measures and at this scene's stress scale the
            // principal direction is ill-conditioned (sub-percent deformation
            // differences between the sheets rotate it by tens of degrees), while
            // the SEED detection agrees (same triangle, same vertex, same frame -
            // measured). The wrapper publishes its seed + direction every frame
            // (the officialTearCapture below, fresh at its AnimateEnd which runs
            // before ours - scene order); we run OUR OWN march + chain + incise
            // with it, so the GPU crack path replicates the official tear.
            // The DIRECTION is transplanted here; the ACTUAL incised chain is
            // transplanted in the inciseOnly path below (the capture carries
            // their final chain - the strongest guarantee of an identical cut).
            if (tearApproved && officialDirection.getValue())
            {
                const auto& cap = sofa::component::tearing::officialTearCapture();
                const long df = cap.frame - (long)m_framesRun;   // 0 = same frame, 1 = one frame behind
                if (cap.valid && df >= -1 && df <= 1
                    && cap.dir[0]*cap.dir[0] + cap.dir[1]*cap.dir[1] + cap.dir[2]*cap.dir[2] > 0.0f)
                {
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[stage] official-direction: using the official engine's frame %ld dir=(%.3f,%.3f) (official seedTri=%d seedVert=%d, our seedVert=%d, our K4 dir was (%.3f,%.3f))\n",
                           cap.frame, cap.dir[0], cap.dir[1],
                           cap.seedTri, cap.seedVert, m_pendingSeedIdx,
                           m_pendingDir[0], m_pendingDir[1]);
                    fflush(stdout);
                    m_pendingDir[0] = cap.dir[0];
                    m_pendingDir[1] = cap.dir[1];
                    m_pendingDir[2] = cap.dir[2];

                    // ---- RE-DERIVE THE ENDPOINTS WITH THE TRANSPLANTED DIRECTION ----
                    // m_pendingEndC/m_pendingEndB were computed at addFrame from OUR
                    // K4 direction. Transplanting only the DIRECTION left the device
                    // march with an incoherent pair: RayDir from the official
                    // direction, but the segment extent (endPoint, which drives the
                    // candidate enumeration) from ours. Measured on
                    // knife_compare_200x200: the official's published direction is
                    // out-of-plane (dir=(0.000,-0.000,..)) while ours was (0.463,
                    // 0.886), so the device enumerated candidates along our in-plane
                    // segment while accepting along the official's axis - both legs
                    // stopped at the seed (dev chain "76204 76204") against the host
                    // march's 8 crossings. Re-running the SAME stage-7 endpoints
                    // construction with the new direction makes the pair coherent,
                    // exactly as addFrame does.
                    if (m_buffers.d_endPoints && m_pendingSeedIdx >= 0 && m_pendingEndOk
                        && m_triangleTopology)
                    {
                        const float ndLen = std::sqrt(m_pendingDir[0]*m_pendingDir[0]
                                                    + m_pendingDir[1]*m_pendingDir[1]
                                                    + m_pendingDir[2]*m_pendingDir[2]);
                        if (ndLen > 1e-12f)
                        {
                            const float ndx = m_pendingDir[0] / ndLen;
                            const float ndy = m_pendingDir[1] / ndLen;
                            const float ndz = m_pendingDir[2] / ndLen;
                            // PUBLISH THE TRANSPLANTED DIRECTION: the device-resident
                            // endPointsKernel ignores its float args (u comes from
                            // d_fractureDirection - the K4 pick direction here), so
                            // without this upload the re-derivation below silently
                            // recomputed the endpoints with OUR direction while the
                            // intent (and the pre-redesign float-arg behavior) is the
                            // official's. march #2's rayDir also comes from
                            // d_fractureDirection, so this upload makes BOTH the
                            // re-derived endpoints and the march legs coherent with
                            // the transplanted direction.
                            const CudaVec3f transplantDir = CudaVec3f::make(ndx, ndy, ndz);
                            cudaMemcpy(m_buffers.d_fractureDirection, &transplantDir, sizeof(CudaVec3f), cudaMemcpyHostToDevice);
                            sofa::gpu::cuda::launchEndPointsKernel(
                                m_buffers, (int)m_triangleTopology->getTriangles().size(),
                                m_pendingSeedIdx,
                                m_pendingSeedPos[0], m_pendingSeedPos[1], m_pendingSeedPos[2],
                                ndx, ndy, ndz, fractureMaxLength.getValue());
                            sofa::gpu::cuda::TearingBuffers::EndPointsResult ep;
                            cudaMemcpy(&ep, m_buffers.d_endPoints, sizeof(ep), cudaMemcpyDeviceToHost);
                            if (ep.ok)
                            {
                                m_pendingEndC[0] = ep.endCx; m_pendingEndC[1] = ep.endCy; m_pendingEndC[2] = ep.endCz;
                                m_pendingEndB[0] = ep.endBx; m_pendingEndB[1] = ep.endBy; m_pendingEndB[2] = ep.endBz;
                            }
                        }
                    }
                }
                else
                {
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[stage] official-direction: NO fresh official capture (valid=%d capFrame=%ld ours=%ld) - keeping the K4 direction\n",
                           (int)cap.valid, cap.frame, (long)m_framesRun);
                    fflush(stdout);
                }
            }

            // GPU TOPOLOGY (stage 7) GATE - MOVED.
            // It used to sit here, BEFORE the production march. That was an
            // ordering bug: splitAlongPathOnGPU() reads m_buffers.d_crackSteps
            // and m_pendingN{Forward,Backward}, which at this point still held
            // the ADD-FORCE march's result (the fan-pick entry, no start-triangle
            // override). The two halves then began in DIFFERENT triangles
            // (measured: A=tri 79800 vs B=tri 79398) and the junction segment
            // was nonsense, so the kernel could never resolve it.
            // The gate now runs AFTER the production march below, on the
            // fresh-geometry, host-start-triangle steps - the same steps the
            // chain construction consumes.
            if (tearApproved)
                    {
                        const auto tI0 = std::chrono::steady_clock::now();
                        auto* mstate = this->getMState();
                        double splitMs = 0.0;

                        using sofa::core::topology::BaseMeshTopology;
                        using EdgeID = BaseMeshTopology::EdgeID;

                        const double ch0 = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: chain build start
                        // ---- THE CHAIN — the certified construction: the transplanted
                        // official chain (officialDirection), or the host line-march
                        // fallback (the replicated computeSegmentMeshIntersection
                        // semantics + the fractureMaxLength bound).
                        sofa::type::vector<EdgeID> lineChain;      // the chain the incise consumes
                        sofa::type::vector<EdgeID> officialChain;  // the transplanted official chain (comparison mode)
                        std::vector<int> crossed;   // the fallback march's crossed triangles (diagnostics)
                        {
                            const auto& cap = sofa::component::tearing::officialTearCapture();
                            const long df = cap.frame - (long)m_framesRun;
                            if (officialDirection.getValue() && cap.valid && df >= -1 && df <= 1
                                && !cap.chainEdges.empty())
                            {
                                const unsigned int nbEdges = m_triangleTopology->getNbEdges();
                                for (int e : cap.chainEdges)
                                if (e >= 0 && (unsigned)e < nbEdges)
                                officialChain.push_back((EdgeID)e);
                                // DUPLICATE-CHAIN GUARD: the wrapper keeps the capture
                                // live between fractures; an identical incoming chain =
                                // already incised - fall back to our own march (the
                                // detection re-fires).
                                if (!officialChain.empty() && officialChain.size() == m_lastOfficialChain.size()
                                    && std::equal(officialChain.begin(), officialChain.end(), m_lastOfficialChain.begin()))
                                {
                                    officialChain.clear();
                                }
                                if (!officialChain.empty())
                                {
                                    if (getenv("SOFA_TEARING_VERBOSE"))
                                    {
                                        printf("[stage] official-chain: incising THEIR final chain directly (%d edges:",
                                               (int)officialChain.size());
                                        for (auto e : officialChain) printf(" %d", (int)e);
                                        printf(")\n");
                                        fflush(stdout);
                                    }
                                }
                            }
                        }
                        // ALWAYS run our own march + stage 6.
                        // This block used to be gated on `if (lineChain.empty())`, i.e. it
                        // was SKIPPED whenever the official chain was transplanted. In
                        // comparison mode (officialDirection) that is exactly what happens
                        // on every tear, so the device march and the device stage-6 chain
                        // NEVER EXECUTED on the comparison scenes - their STAGE-VERIFY rows
                        // read 0/0 there, which is a coverage hole, not a pass. The incise
                        // still uses the transplanted official chain (selected below); this
                        // run is for verification, exactly as the host march below is the
                        // A/B reference on the non-comparison scenes.
                        // Hoisted out of the march block so the comparison-mode check
                        // after it can see the device stage-6 result.
                        bool devChainRan = false;
                        int  devGraze = 0;
                        sofa::type::vector<EdgeID> devChain;
                        {
                            // THE CHAIN = the plugin march semantics via the old
                            // helper, but with the two O(mesh) costs removed:
                            // (1) the adjacency map is CACHED (rebuilt only after a
                            // topology change, tracked by m_buffersAllocated)
                            // (2) the containing triangle = the K2 seed (no O(mesh) scan)
                            // Measured before: 4.36/58.7/236.1 ms at 3.2K/80K/180K.
                            // After: O(steps) — the actual march work only.
                            const auto& trisNow = m_triangleTopology->getTriangles();
                            const auto& xnow = mstate->read(core::vec_id::read_access::position)->getValue();
                            const double ca0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                            // THE ONE GATE, evaluated before any cache work is decided.
                            // m_chainTris / m_chainVerts below are needed by the DEVICE
                            // march and its topology re-upload, so they are refreshed
                            // unconditionally. m_chainAdj is ALSO maintained
                            // unconditionally since OPT-33 (its non-manifold edges feed
                            // the device walk's d_nmOverride override, which runs in
                            // production - not only while the A/B reference runs). The
                            // gate now decides ONLY the vertex-position refresh (host
                            // march only) and the host march itself.
                            const bool chainCacheNeeded = tearingHostMarchGate(m_pendingEndOk, m_marchChecks)
                                                          && !m_pendingSteps.empty();
                                                          // STAGE B: the production handoff
                                                          // carries empty steps - the host
                                                          // march + its vertex refresh must
                                                          // stay off (the device march reads
                                                          // the device buffers).
                            // ---- THE VERTEX-POSITION REFRESH: HOST-MARCH-ONLY ----
                            // OPT-28/29: the DEVICE march no longer reads m_chainVerts at
                            // all - its geometry input is the live mstate device vector
                            // (d_vertexPos aliases xcoords.deviceRead(), re-derived at the
                            // march site), so the stale-geometry risk this refresh used to
                            // cover moved entirely to SOFA's deviceRead() H2D sync, which
                            // the det battery verifies every frame (the "x" hash). The
                            // refresh now runs only when the HOST march A/B reference is
                            // actually running (the same tearingHostMarchGate that gates
                            // the host march below - both sides must read the same fresh
                            // array), i.e. the first 8 checks, a mismatch latch, or
                            // SOFA_CUDA_MARCH_VERIFY. In production (gate closed) this
                            // kills the O(nbVertices) double->float loop that dominated
                            // the adjacencyMap(cached) bracket (~0.68 ms x walk frames,
                            // measured). m_chainVerts stays populated from the FIRST
                            // build below (which runs regardless of the gate), so the
                            // march's !m_chainVerts.empty() precondition still holds and
                            // a mid-run gate reopen refreshes before the host march runs.
                            if (chainCacheNeeded)
                            {
                                if (m_chainVerts.size() != xnow.size()) m_chainVerts.resize(xnow.size());
                                for (std::size_t i = 0; i < xnow.size(); ++i)
                                    m_chainVerts[i] = sofa::type::Vec3f((float)xnow[i][0], (float)xnow[i][1], (float)xnow[i][2]);
                            }
                            // FULL REBUILD also when the mesh GREW: the GPU split-only
                            // commit appends triangles (80014->80020 measured), and the
                            // incremental branch below only rescans the CACHED range -
                            // the appended slots would never enter m_chainTris, leaving
                            // the march's start-triangle index space and stage 4's
                            // adjacency map one generation behind the container (the
                            // device march then starts in a seam triangle that does not
                            // contain the seed, and every later seed fails stage 4:
                            // measured endOk=0 / devSteps=0 from the frame after a
                            // split-only commit). Growth happens only on split frames,
                            // so the O(mesh) rebuild cost lands there, not per frame.
                            // GROWTH is handled by the incremental branch below (append,
                            // OPT-22): a split-only commit appends triangles (80014->80020
                            // measured) and only the appended slots need to enter
                            // m_chainTris — the O(mesh) full rebuild is now reserved for
                            // the FIRST build and (never observed) SHRINKS. The old
                            // rebuild-on-growth cost buildTriangleAdjacency + a full grid
                            // binning per tear (~66-92 ms at 80K) while the host march the
                            // map serves had usually already spent its A/B budget.
                            const bool grew   = trisNow.size() >  m_chainTris.size();
                            const bool shrank = trisNow.size() <  m_chainTris.size();
                            if (!m_chainCached || shrank)
                            {
                                std::vector<std::array<int,3>> triArr((size_t)trisNow.size());
                                for (std::size_t i = 0; i < trisNow.size(); ++i)
                                    triArr[i] = { (int)trisNow[i][0], (int)trisNow[i][1], (int)trisNow[i][2] };
                                std::vector<sofa::type::Vec3f> vertArr((size_t)xnow.size());
                                for (std::size_t i = 0; i < xnow.size(); ++i)
                                    vertArr[i] = sofa::type::Vec3f((float)xnow[i][0], (float)xnow[i][1], (float)xnow[i][2]);
                                m_chainTris = triArr;
                                m_chainVerts = vertArr;
                                // m_chainAdj is consumed by the host march
                                // (computeSegmentMeshIntersection), the mismatch dump, AND
                                // - since OPT-33 - the device walk's non-manifold edge
                                // override (the hop must replicate the host's
                                // getTriangleInDirection rule on tear-seam edges), so the
                                // map is maintained UNCONDITIONALLY now (the old
                                // chainCacheNeeded gate would leave the override stale
                                // while the device march keeps running). The incremental
                                // cost is O(changed) per commit; the O(mesh) rebuild only
                                // happens here (first build - now pre-built at bwdInit by
                                // OPT-31) or on a shrink (never observed).
                                sofa::component::solidmechanics::fem::elastic::tearing_cpu::buildTriangleAdjacency(triArr, m_chainAdj);
                                // OPT-33: re-derive the non-manifold set from the fresh map
                                // (order preserved; > NM_MAX_CANDS candidates -> overflow).
                                m_nmEdges.clear();
                                for (const auto& kv : m_chainAdj)
                                    if (kv.second.size() >= 3)
                                    {
                                        if (kv.second.size() > (std::size_t)TearingBuffers::NM_MAX_CANDS) m_nmOverflow = true;
                                        else m_nmEdges[kv.first] = kv.second;
                                    }
                                m_nmDirty = true;
                                m_chainCached = true;
                                tearing_profile::add("cpu.chain.adjacencyRebuild", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - ca0);
                            }
                            else if (m_chainDirty || grew)
                            {
                                // INCREMENTAL cache update - O(changed + added), not O(mesh).
                                // A tear keeps the triangle COUNT invariant and rewrites only
                                // the crack triangles' corners onto the duplicated points.
                                // A triangle's corner changed iff it was incident to the
                                // origin of a duplicated pair, so the union of
                                // trianglesAroundVertex(origin) over those pairs is a COMPLETE
                                // candidate set. For each candidate whose corners really
                                // changed: its 3 OLD edges leave the adjacency map, its 3 NEW
                                // edges enter. That is exactly the state the O(mesh) rebuild
                                // would have produced - the rebuild is kept as the fallback
                                // (and for the first build). GROWTH (split-only commit):
                                // the appended slots enter m_chainTris below - the old
                                // rebuild-on-growth path (OPT-22) is gone.
                                const double ic0 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                m_chainDirty = false;
                                // (the vertex-position refresh is hoisted ABOVE, before
                                // the rebuild/dirty dispatch - it must run on every march
                                // invocation, not only when the topology changed.)
                                // Changed triangles = the current topology's corners differ
                                // from what we cached.  An O(nbT) integer compare (no
                                // allocation, unlike the adjacency rebuild that follows),
                                // so the expensive part - the edge map maintenance - is only
                                // touched for the triangles that actually moved.
                                const auto& trisCur = m_triangleTopology->getTriangles();
                                // ---- GROWTH APPEND (OPT-22) ----
                                // A split-only commit appends triangles; the appended slots
                                // [oldN, n) enter m_chainTris here (the OLD code forced a full
                                // O(mesh) rebuild for this). Existing triangles' corner
                                // rewrites are handled by the dirty scan below. The edge-map
                                // extension is host-march-only (same gate as the rebuild).
                                if (trisCur.size() > m_chainTris.size())
                                {
                                    const size_t oldN = m_chainTris.size();
                                    m_chainTris.resize(trisCur.size());
                                    for (std::size_t i = oldN; i < trisCur.size(); ++i)
                                        m_chainTris[i] = { (int)trisCur[i][0], (int)trisCur[i][1], (int)trisCur[i][2] };
                                    // OPT-33: unconditional now (the map also feeds the
                                    // device walk's non-manifold override).
                                    for (std::size_t i = oldN; i < m_chainTris.size(); ++i)
                                    {
                                        const auto& cN = m_chainTris[i];
                                        for (int e = 0; e < 3; ++e)
                                        {
                                            int a = cN[e], b = cN[(e+1)%3]; if (a > b) std::swap(a, b);
                                            m_chainAdj[{a, b}].push_back((int)i);
                                            chainAdjNote(a, b);
                                        }
                                    }
                                }
                                std::vector<int> dirtyTris;
                                for (std::size_t i = 0; i < trisCur.size() && i < m_chainTris.size(); ++i)
                                    if (m_chainTris[i][0] != (int)trisCur[i][0] || m_chainTris[i][1] != (int)trisCur[i][1]
                                        || m_chainTris[i][2] != (int)trisCur[i][2])
                                        dirtyTris.push_back((int)i);

                                for (int T : dirtyTris)
                                {
                                    if ((std::size_t)T >= m_chainTris.size()) continue;
                                    const std::array<int,3> oldC = m_chainTris[T];
                                    const std::array<int,3> newC = { (int)trisCur[T][0], (int)trisCur[T][1], (int)trisCur[T][2] };
                                    if (oldC[0]==newC[0] && oldC[1]==newC[1] && oldC[2]==newC[2]) continue;
                                    // ---- THE EDGE MAP ----
                                    // m_chainAdj feeds the host march AND (OPT-33) the
                                    // device walk's non-manifold override, so it is
                                    // maintained unconditionally now. Each touched edge is
                                    // re-noted: size >= 3 -> upsert the record, < 3 -> drop.
                                    for (int e=0;e<3;++e){
                                        int a=oldC[e], b=oldC[(e+1)%3]; if(a>b) std::swap(a,b);
                                        auto it=m_chainAdj.find({a,b});
                                        if (it != m_chainAdj.end()){
                                            auto& vec=it->second;
                                            vec.erase(std::remove(vec.begin(),vec.end(),T), vec.end());
                                            if (vec.empty()) m_chainAdj.erase(it);
                                        }
                                        chainAdjNote(a, b);
                                    }
                                    for (int e=0;e<3;++e){
                                        int a=newC[e], b=newC[(e+1)%3]; if(a>b) std::swap(a,b);
                                        m_chainAdj[{a,b}].push_back(T);
                                        chainAdjNote(a, b);
                                    }
                                    m_chainTris[T] = newC;
                                }
                                const double ic1 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                tearing_profile::add("cpu.chain.adjacencyIncremental", ic1 - ic0);
            // ---- RE-UPLOAD THE DEVICE TOPOLOGY RIGHT HERE ----
            // The march below (stage 5, the production source) walks the DEVICE
            // arrays. m_chainTris/m_chainAdj have just been brought up to date
            // with the topology, but d_triangleConnectivity / d_triangleNeighbors
            // / d_vtxTri still hold the PRE-SPLIT generation - a split only
            // invalidated them (m_buffersAllocated=false at the tail) and the
            // refresh was deferred to the next addForce. The march would then
            // start in a triangle whose device corners are the old ones and stop
            // immediately (measured after a GPU-split tear: devCrossed=0 against
            // the host's 6 -> the marchchain A/B diverged, dev=0 host=6).
            // Uploading the exact cache the host marches on makes both sides walk
            // the same mesh, which is the whole point of the A/B.
            if (!m_buffersAllocated && m_buffers.d_triangleConnectivity && !m_chainTris.empty())
            {
                const double dr0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                const size_t nT = m_chainTris.size();
                std::vector<int> hostTris(3 * nT);
                for (size_t i = 0; i < nT; ++i)
                {
                    hostTris[3*i]     = m_chainTris[i][0];
                    hostTris[3*i + 1] = m_chainTris[i][1];
                    hostTris[3*i + 2] = m_chainTris[i][2];
                }
                cudaMemcpy(m_buffers.d_triangleConnectivity, hostTris.data(),
                           3 * nT * sizeof(int), cudaMemcpyHostToDevice);
                // Rebuild the neighbour table on device too: the incremental
                // update above rewired the crack triangles' edges.
                uploadDeviceAdjacency(hostTris);
                m_buffersAllocated = true;   // the device now matches the host cache
                tearing_profile::add("cpu.chain.devReupload", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - dr0);
            }
            }

                            // ---- OPT-33: UPLOAD THE NON-MANIFOLD EDGE OVERRIDE ----
                            // Unconditional (NOT inside the chainCacheNeeded gate): the
                            // device walk consumes d_nmOverride even when the host-march
                            // reference is not running. Only fires when an m_chainAdj
                            // mutation actually marked it dirty. On overflow (a seam edge
                            // incident to > NM_MAX_CANDS triangles) the record cannot be
                            // represented on device -> latch the permanent host fallback
                            // (the certified reference becomes production) and leave the
                            // device buffer as-is, exactly the pre-OPT-33 behaviour.
                            if (m_nmDirty)
                            {
                                m_nmDirty = false;
                                // OPT-33 diagnostics (env-gated, like the [mcd] probes):
                                // shows whether the override upload fires in the CURRENT
                                // mode and how many records it ships.
                                if (const char* nmDbgEnv = getenv("SOFA_CUDA_NM_DEBUG"))
                                    if (nmDbgEnv[0])
                                    {
                                        fprintf(stderr, "[nmdbg] f=%ld upload records=%zu overflow=%d latch=%d\n",
                                                m_framesRun, m_nmEdges.size(), (int)m_nmOverflow,
                                                (int)tearingMarchChainHostLatch());
                                        for (const auto& kv : m_nmEdges)
                                        {
                                            fprintf(stderr, "[nmdbg]   edge (%d,%d) n=%zu:", kv.first.first, kv.first.second, kv.second.size());
                                            for (int t : kv.second) fprintf(stderr, " %d", t);
                                            fprintf(stderr, "\n");
                                        }
                                    }
                                if (m_nmOverflow || m_nmEdges.size() > (std::size_t)TearingBuffers::NM_OVERRIDE_CAP)
                                {
                                    if (!tearingMarchChainHostLatch())
                                        msg_warning() << "[marchchain-opt] non-manifold edge overflow ("
                                                      << m_nmEdges.size() << " records, cap "
                                                      << TearingBuffers::NM_OVERRIDE_CAP
                                                      << ", or a > NM_MAX_CANDS fan) -> permanent host-march fallback";
                                    tearingMarchChainHostLatch() = true;
                                }
                                else if (m_buffers.d_nmOverride != nullptr)
                                {
                                    const int count = (int)m_nmEdges.size();
                                    std::vector<int> rec(1 + 12 * (size_t)count, 0);
                                    rec[0] = count;
                                    int r = 0;
                                    for (const auto& kv : m_nmEdges)
                                    {
                                        int* R = rec.data() + 1 + 12 * (size_t)r;
                                        R[0] = kv.first.first;         // vLo
                                        R[1] = kv.first.second;        // vHi
                                        R[2] = (int)kv.second.size();  // n (<= NM_MAX_CANDS, latched above otherwise)
                                        // R[3] pad; R[4..11] candidates in m_chainAdj's exact list order
                                        for (std::size_t k = 0; k < kv.second.size() && k < (std::size_t)TearingBuffers::NM_MAX_CANDS; ++k)
                                            R[4 + k] = kv.second[k];
                                        ++r;
                                    }
                                    cudaMemcpy(m_buffers.d_nmOverride, rec.data(),
                                               (1 + 12 * (size_t)count) * sizeof(int), cudaMemcpyHostToDevice);
                                }
                            }

                            const double ca1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                            const sofa::type::Vec3f dirP(m_pendingDir[0], m_pendingDir[1], m_pendingDir[2]);
                            const sofa::type::Vec3f startP(m_pendingSeedPos[0], m_pendingSeedPos[1], m_pendingSeedPos[2]);
                            const double cm0 = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
                            // Diagnostic sub-probe (SOFA_TEARING_CM_PROBE=1): per-frame
                            // wall of each segment inside this bracket - the picks, the
                            // device march, the split gate, the host march, the A/B.
                            const bool cmProbe = getenv("SOFA_TEARING_CM_PROBE") != nullptr;
                            double cmP = 0, cmD = 0, cmS = 0, cmHM = 0;
                            auto cmNow = []()
                            { return std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now().time_since_epoch()).count(); };
                            // (the march's start triangle is resolved per leg with the
                            // official's getTriangleInDirection rule - see the picks
                            // above the device march below.)
                            const sofa::type::Vec3f backP(-m_pendingDir[0], -m_pendingDir[1], -m_pendingDir[2]);
                            std::vector<int> fwd, bwd;
// ---- STAGE 5 ON DEVICE: THE MARCH IS THE PRODUCTION SOURCE ----
// The crossed-triangle sequence the chain construction below consumes
// now comes from crackMarch2Kernel. It runs FIRST, before the host
// march, for three reasons:
//   (1) PRODUCTION: devCrossed below is what feeds lineChain, so the
//       march is genuinely on the production path and its cost is the
//       0.06 ms kernel launch rather than the host O(steps) walk.
//   (2) GEOMETRY: d_vertexPos aliases xcoords.deviceRead(), which is
//       only refreshed at the next addForce. An incise appends vertices,
//       so at this point the device copy is a generation BEHIND
//       m_chainVerts (measured: v29996 held (-5.59,-6.57) where the host
//       has (-5.30, 3.43)). Re-syncing here makes the device march the
//       same mesh the host march walks.
//   (3) ENTRY: the per-leg official picks (marchStartTriFwd/Bwd, resolved
//       with the topology's own getTriangleInDirection) are passed to the
//       kernel, so the device legs begin exactly where the official's legs
//       begin. -2 is passed when a leg's pick failed (their resume=false ->
//       empty chain - CpuTearingReference.h L252 / TearingAlgorithms.inl
//       L155-159) so the device leg produces nothing either.
const int nTrisD = (int)m_chainTris.size();
std::vector<int> devCrossed;
int devNF = 0, devNB = 0;
int marchStartTriFwd = -1;   // the official per-leg fan pick (forward, [Pa;Pc])
int marchStartTriBwd = -1;   // the official per-leg fan pick (backward, [Pa;Pb])
// THE OFFICIAL ENTRY RULE, PER LEG (their computeSegmentMeshIntersection L459):
// each leg starts from getTriangleInDirection(indexA, endPoint - current_point),
// the seed vertex's directional fan pick - the old grid/scan entry could pick a
// seam triangle not containing the seed (a start the official can never
// produce, breaking the P::E scans). A pick < 0 = their resume=false -> the
// leg's chain is EMPTY (passed to the kernel as -2). Resolved for BOTH marches,
// outside the device-march guard (the host march needs them on all frames).
if (m_pendingEndOk && m_pendingSeedIdx >= 0 && m_triangleGeo)
{
    const sofa::type::Vec3f paV(m_pendingSeedPos[0], m_pendingSeedPos[1], m_pendingSeedPos[2]);
    const sofa::type::Vec3f legC(m_pendingEndC[0], m_pendingEndC[1], m_pendingEndC[2]);
    const sofa::type::Vec3f legB(m_pendingEndB[0], m_pendingEndB[1], m_pendingEndB[2]);
    marchStartTriFwd = m_triangleGeo->getTriangleInDirection(m_pendingSeedIdx, legC - paV);
    marchStartTriBwd = m_triangleGeo->getTriangleInDirection(m_pendingSeedIdx, legB - paV);
}
if (cmProbe) cmP = cmNow() - cm0;
if (m_pendingEndOk && m_pendingSeedIdx >= 0 && !m_pendingSteps.empty()
    && !m_chainVerts.empty() && (size_t)nTrisD == m_chainTris.size())
{
    // PER-STEP TRACE (SOFA_CUDA_MARCHTRACE=<tri>, CSV list): parsed here
    // and forwarded to the device walk so both sides print per-edge
    // numbers side by side. -1 = off.
    static const std::map<int,int> marchTraceSet = []()
    {
        std::map<int,int> m;
        if (const char* e = getenv("SOFA_CUDA_MARCHTRACE"))
            for (const char* p = e; *p; )
            {
                char* end = nullptr;
                const long v = strtol(p, &end, 10);
                if (end == p) break;
                m[(int)v] = 1;
                if (*end != ',') break;
                p = end + 1;
            }
        return m;
    }();
    const int marchTraceTri = marchTraceSet.empty() ? -1 : marchTraceSet.begin()->first;
    // THE LEG DIRECTION: the CPU stage normalises the RAW direction vector
    // (dir/|dir|, CpuTearingReference.h L242-244) with dirP = m_pendingDir
    // for the forward leg and backP = -m_pendingDir for the backward leg.
    // Deriving it from endPoint-Pa instead differs by an ULP and flips a
    // near-tie acceptance.
    const float dLen = std::sqrt(m_pendingDir[0]*m_pendingDir[0]
                                  + m_pendingDir[1]*m_pendingDir[1]
                                  + m_pendingDir[2]*m_pendingDir[2]);
    const float dnx = (dLen > 1e-12f) ? m_pendingDir[0] / dLen : 0.0f;
    const float dny = (dLen > 1e-12f) ? m_pendingDir[1] / dLen : 0.0f;
    const float dnz = (dLen > 1e-12f) ? m_pendingDir[2] / dLen : 0.0f;
    // ---- DEVICE GEOMETRY (the march's precondition) ----
    // OPT-28: the march's geometry input is the LIVE mstate device vector, not a
    // private snapshot. This used to be an explicit 40K-vertex H2D memcpy of
    // m_chainVerts (the float-cast host positions) through the phase-1 alias -
    // ~0.2-0.5 ms per walk invocation (the second half of the
    // adjacencyMap(cached) fat item). The copy is redundant when SOFA's
    // deviceRead() H2D sync is fresh: m_chainVerts is the exact double->float
    // cast of the host positions read below, and the device vector holds those
    // same float32 values (the only host-side mutation, dampCoasters'
    // beginEdit, precedes the phase-1 deviceRead() at L2625). The v29996
    // "generation behind" case that motivated this memcpy predates the
    // per-frame phase-1 alias. Re-deriving the pointer via xnow.deviceRead()
    // keeps d_vertexPos authoritative at march time (and lets SOFA sync if the
    // host were somehow newer); the det battery - which caught the original
    // stale-geometry bug - is the decisive gate for this change.
    m_buffers.d_vertexPos = static_cast<const CudaVec3f*>(xnow.deviceRead());
    sofa::gpu::cuda::launchCrackMarch2Kernel(
        m_buffers.d_vertexPos, m_buffers.d_triangleConnectivity,
        m_buffers.d_triangleNeighbors,
        m_buffers.d_vtxTriOff, m_buffers.d_vtxTri, nTrisD,
        m_pendingSeedPos[0], m_pendingSeedPos[1], m_pendingSeedPos[2],
        m_pendingSeedIdx,
        m_pendingEndC[0], m_pendingEndC[1], m_pendingEndC[2],
        m_pendingEndB[0], m_pendingEndB[1], m_pendingEndB[2],
        dnx, dny, dnz,
        -dnx, -dny, -dnz,
        m_buffers.d_crackSteps, m_buffers.d_crackNCrossed,
        CRACK_MARCH_MAX_STEPS, m_buffers, false,
        (marchStartTriFwd >= 0) ? marchStartTriFwd : -2,
        (marchStartTriBwd >= 0) ? marchStartTriBwd : -2,
        marchTraceTri);
    int hc[2] = { 0, 0 };
    cudaMemcpy(hc, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    devNF = std::max(0, std::min(hc[0], CRACK_MARCH_MAX_STEPS));
    devNB = std::max(0, std::min(hc[1], CRACK_MARCH_MAX_STEPS));
    m_pendingNForward  = devNF;   // the GPU split path reads these halves
    m_pendingNBackward = devNB;   // straight from d_crackSteps
    if (devNF > 0 || devNB > 0)
    {
        std::vector<sofa::gpu::cuda::CrackStepGPU> dF((size_t)std::max(1, devNF));
        std::vector<sofa::gpu::cuda::CrackStepGPU> dB((size_t)std::max(1, devNB));
        if (devNF > 0) cudaMemcpy(dF.data(), m_buffers.d_crackSteps,
            (size_t)devNF * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);
        if (devNB > 0) cudaMemcpy(dB.data(),
            static_cast<const sofa::gpu::cuda::CrackStepGPU*>(m_buffers.d_crackSteps) + CRACK_MARCH_MAX_STEPS,
            (size_t)devNB * sizeof(sofa::gpu::cuda::CrackStepGPU), cudaMemcpyDeviceToHost);
        // ---- THEIR STAGE-11 INPUT, READ BACK (part 1 of the pathAdaptationObject
        // port) ----
        // The march now publishes endPoint_inTriangle / endPointTriangle in the
        // terminal record's edgeV0/edgeV1 (see the convention comment in
        // marchLeg). Those are the two values their pathAdaptationObject needs
        // for the trailing POINT/TRIANGLE element of topoPath_list, so without
        // this read the stage-11 port cannot be built at all. Printed as a
        // diagnostic; NOT yet consumed by anything, so the mesh state is
        // unaffected (verified: 10 tears / 40431 / +30 / 120427).
        if (getenv("SOFA_CUDA_MARCHTRACE"))
        {
            const int fIn = (devNF > 0) ? dF[(size_t)devNF - 1].edgeV0 : -1;
            const int fTri = (devNF > 0) ? dF[(size_t)devNF - 1].edgeV1 : -1;
            const int bIn = (devNB > 0) ? dB[(size_t)devNB - 1].edgeV0 : -1;
            const int bTri = (devNB > 0) ? dB[(size_t)devNB - 1].edgeV1 : -1;
            printf("[march-ep] fwd: inTri=%d endTri=%d | bwd: inTri=%d endTri=%d"
                   "   (barycoef fwd=%.4g bwd=%.4g; -1 = recorded, no exit edge)\n",
                   fIn, fTri, bIn, bTri,
                   (devNF > 0) ? (float)dF[(size_t)devNF - 1].barycoef : 0.f,
                   (devNB > 0) ? (float)dB[(size_t)devNB - 1].barycoef : 0.f);
            fflush(stdout);
        }
        // crossed set: backward reversed then forward - the SAME spatial
        // order the host march builds at L3118. NOTE: the counts include
        // the terminal record (barycoef < 0), which is part of the chain
        // and must NOT be dropped here.
        devCrossed.reserve((size_t)devNB + (size_t)devNF);
        for (int i = devNB - 1; i >= 0; --i) devCrossed.push_back(dB[(size_t)i].crossedTri);
        for (int i = 0; i < devNF; ++i) devCrossed.push_back(dF[(size_t)i].crossedTri);
        // OPT-33 diagnostics: the PRODUCTION walk chain, per tear frame (env-gated).
        if (const char* nmDbgEnv = getenv("SOFA_CUDA_NM_DEBUG"))
            if (nmDbgEnv[0])
            {
                fprintf(stderr, "[nmdbg] f=%ld walk chain (%zu):", m_framesRun, devCrossed.size());
                for (int t : devCrossed) fprintf(stderr, " %d", t);
                fprintf(stderr, "\n");
            }
    }
    if (cmProbe) cmD = cmNow() - cm0 - cmP;
}
            else if (!tearVerifyWindowAE && m_pendingSplit && (size_t)nTrisD > 0)
            {
                // ---- PRODUCTION MARCH (STAGE B): device-resident. The window is
                // closed and a tear chain is pending: the kernel reads its inputs
                // (seed, Pa, endpoints, leg directions) from the device buffers the
                // pick + endpoints kernels wrote, and self-gates on d_endPoints.ok
                // == 0 (silent early-return, walk buffers byte-stale - the same
                // state the certified code's skipped launch produced). The start
                // triangles come from the kernel's own fan-pick entry (-1 = the
                // official getTriangleInDirection rule, the device replication the
                // endpoints A/B certifies); the host picks above need the real
                // pending handoff, which production does not carry. Only the 2-int
                // count readback (the split's admission gate) runs here.
                m_buffers.d_vertexPos = static_cast<const CudaVec3f*>(xnow.deviceRead());
                sofa::gpu::cuda::launchCrackMarch2Kernel(
                    m_buffers.d_vertexPos, m_buffers.d_triangleConnectivity,
                    m_buffers.d_triangleNeighbors,
                    m_buffers.d_vtxTriOff, m_buffers.d_vtxTri, nTrisD,
                    0.f, 0.f, 0.f, 0,
                    0.f, 0.f, 0.f,
                    0.f, 0.f, 0.f,
                    0.f, 0.f, 0.f,
                    0.f, 0.f, 0.f,   // legacy host args: the kernel's device-inputs
                                     // prologue overwrites every one of them
                    m_buffers.d_crackSteps, m_buffers.d_crackNCrossed,
                    CRACK_MARCH_MAX_STEPS, m_buffers, false,
                    -1, -1, -1);
                int hc[2] = { 0, 0 };
                cudaMemcpy(hc, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);
                devNF = std::max(0, std::min(hc[0], CRACK_MARCH_MAX_STEPS));
                devNB = std::max(0, std::min(hc[1], CRACK_MARCH_MAX_STEPS));
                m_pendingNForward  = devNF;   // the GPU split path reads these halves
                m_pendingNBackward = devNB;   // straight from d_crackSteps
                // (the step-half readback + devCrossed build above stay window-only:
                // production consumes the steps on device - the stage-11 kernel -
                // and the host A/B references are off.)
            }
            // ---- STAGE 7 ON DEVICE: the split runs HERE, on the steps this
            // same march just produced. Running it before the march (its old
            // position) made it consume the add-force march's steps, whose two
            // halves begin in different triangles and which were computed on
            // last frame's geometry. devCrossed/devNF/devNB and
            // m_buffers.d_crackSteps are now all in agreement, so the kernel
            // subdivides exactly the triangles the CPU path would.
            //
            // NO CPU FALLBACK: the only condition that can stop this is the
            // toggle itself or the device buffers genuinely not being uploaded.
            // A kernel failure is OUR bug (a wrong segment count, a bad corner,
            // a capacity miss) and is reported as such - see the counts print
            // in splitAlongPathOnGPU(), which now distinguishes
            // "kernel produced a graze -> skip the tear" (the CPU's
            // vertex-graze rule) from a real staging failure.
            bool gpuSplitCommitted = false;
            // COMPARISON MODE (officialDirection with a transplanted chain): the
            // GPU split must NOT commit. The wrapper's official-side construction
            // is their march + DIRECT InciseAlongEdgeList (their splitting is
            // bypassed - the found disconnected-chain bug), so the twins' cut is
            // the direct incise of THEIR chain on the PRISTINE container. A split
            // commit here would shift the edge ids (commitGPUTopologyChange
            // rebuilds d_edge first-seen) and the transplanted chain would then
            // incise the WRONG edges (measured: 2 welded duplicates of a
            // split-created vertex vs the official's 1 border-corner duplicate,
            // crack opening 0.0000). The device march + stage 6 above still ran -
            // their STAGE-VERIFY coverage is untouched - only the topology
            // mutation is reserved for the direct incise, exactly the official's.
            if (useGPUTopology.getValue() && m_buffersAllocated && (devNF + devNB) > 0
                && officialChain.empty()
                && m_triangleTopology && this->getMState())
            {
                ctTrace("T4 f=%ld gate PASS steps=%d alloc=%d endOk=%d",
                        (long)m_framesRun, devNF + devNB, (int)m_buffersAllocated, (int)m_pendingEndOk);
                if (getenv("SOFA_TEARING_VERBOSE"))
                {
                    printf("[gpuTopo] gate: tearApproved=1 useGPUTopology=1 allocated=1 "
                           "devFwd=%d devBwd=%d seedIdx=%d\n",
                           devNF, devNB, m_pendingSeedIdx);
                    fflush(stdout);
                }
                // STATUS: 0 = nothing committed (the CPU route may run), 1 = full
                // tear, 2 = split-only commit (the official keeps the split; the
                // CPU route must NOT run - it would re-split the split mesh).
                const int splitStatus = splitAlongPathOnGPU();
                ctTrace("T5 f=%ld splitStatus=%d devF=%d devB=%d endOk=%d",
                        (long)m_framesRun, splitStatus, devNF, devNB, (int)m_pendingEndOk);
                gpuSplitCommitted = (splitStatus != 0);
                opt24GpuCommitted = gpuSplitCommitted;   // OPT-26: see the snapshot note at AnimateEnd entry
                if (splitStatus == 0)
                {
                    // P::E (the P::P/P::E scan over the committed container) can
                    // legitimately fail to rebuild the path - the official hits the
                    // same empty-scan case and prints nothing (their stage-4 skip
                    // fires the same frame). Verbose-gated record; the stress
                    // persists and the tear retries on a later frame.
                    if (getenv("SOFA_TEARING_VERBOSE"))
                    {
                        printf("[gpuTopo] stage-7 split did not commit this frame "
                               "(P::E scan found no path - official-reachable); "
                               "tear retried on a later frame\n");
                        fflush(stdout);
                    }
                }
            }
            else if (useGPUTopology.getValue())
            {
                if (!officialChain.empty())
                {
                    // COMPARISON MODE: the split is reserved for the direct incise
                    // of the transplanted official chain (by design - see the gate
                    // comment above). The device march + stage 6 ran for their
                    // STAGE-VERIFY coverage; the topology change is the direct
                    // incise alone, exactly the official side's construction.
                    // Verbose record only - this is not a failure.
                    if (getenv("SOFA_TEARING_VERBOSE"))
                    {
                        printf("[gpuTopo] comparison mode: split reserved for the direct"
                               " incise of THEIR chain (%d edges) - device march ran"
                               " (%d steps) for verification only\n",
                               (int)officialChain.size(), devNF + devNB);
                        fflush(stdout);
                    }
                }
                // Which gate condition failed - and at which severity:
                //  - endOk=0: the official stage-4 skip (their
                //    computeEndPointsNeighboringTriangles failed ->
                //    algoFracturePath returns early, TearingEngine.inl L129). The
                //    official prints NOTHING for this - the message is
                //    SOFA_TEARING_VERBOSE-gated so the default terminal stays
                //    clean (official-equivalent) while verbose keeps the record.
                //  - endOk=1 with no march steps: a REAL anomaly (stage 4 ok but
                //    the device walk found nothing) - stays a loud error.
                else if (m_pendingEndOk)
                {
                    msg_error() << "[gpuTopo] gate FAILED: "
                                << "allocated=" << (int)m_buffersAllocated
                                << " devSteps=" << (devNF + devNB)
                                << " endOk=1"
                                << " seedIdx=" << m_pendingSeedIdx
                                << " pendingSteps=" << m_pendingSteps.size()
                                << " chainVerts=" << m_chainVerts.size()
                                << " - stage 4 ok but the march produced no steps";
                }
                else if (getenv("SOFA_TEARING_VERBOSE"))
                {
                    printf("[gpuTopo] gate (stage-4 skip): allocated=%d devSteps=%d endOk=0 "
                           "seedIdx=%d pendingSteps=%d chainVerts=%d - stage 7 cannot run "
                           "this frame (their stage-4 skip: computeEndPointsNeighboringTriangles "
                           "failed - TearingEngine.inl L129)\n",
                           (int)m_buffersAllocated, devNF + devNB, m_pendingSeedIdx,
                           (int)m_pendingSteps.size(), (int)m_chainVerts.size());
                    fflush(stdout);
                }
            }
            if (cmProbe) cmS = cmNow() - cm0 - cmP - cmD;
                            // ---- THE HOST MARCH: the A/B reference AND the fallback ----
                            // The device march above is the production source; this host
                            // march verifies it on every tear while the budget accumulates,
                            // then is SKIPPED (O(steps) of pure reference work). Forced back
                            // on by SOFA_CUDA_MARCH_VERIFY or the mismatch latch.
                            // GATED on m_pendingEndOk (the official stage-4 rule:
                            // computeEndPointsNeighboringTriangles failure is a hard early
                            // return in their computeFracturePath - running the march when
                            // it is false builds a chain the official never builds). The
                            // same gate drives the cache maintenance above
                            // (tearingHostMarchGate), so the caches exist exactly when the
                            // march reads them.
                            const bool hostMarchNeeded = tearingHostMarchGate(m_pendingEndOk, m_marchChecks)
                                                         && !m_pendingSteps.empty();
                                                         // STAGE B: with the production
                                                         // handoff (empty steps) the host
                                                         // march A/B never runs - it would
                                                         // read sentinel endpoints.
                            // The leg's stage-4 endpoint bounds the march (their [Pa;Pc] /
                            // [Pa;Pb]); hostMarchNeeded requires m_pendingEndOk, so these
                            // are only read on frames stage 4 initialised them.
                            const sofa::type::Vec3f endC(m_pendingEndC[0], m_pendingEndC[1], m_pendingEndC[2]);
                            const sofa::type::Vec3f endB(m_pendingEndB[0], m_pendingEndB[1], m_pendingEndB[2]);
                            // Same official per-leg picks as the device legs (above). A pick
                            // < 0 leaves the leg EMPTY - no scan/grid fallback (it would
                            // build a chain the official never builds).
                            if (hostMarchNeeded)
                            {
                                if (marchStartTriFwd >= 0)
                                    sofa::component::solidmechanics::fem::elastic::tearing_cpu::computeSegmentMeshIntersection(startP, dirP, m_chainTris, m_chainVerts, m_chainAdj, fwd, marchStartTriFwd, &endC);
                                if (marchStartTriBwd >= 0)
                                    sofa::component::solidmechanics::fem::elastic::tearing_cpu::computeSegmentMeshIntersection(startP, backP, m_chainTris, m_chainVerts, m_chainAdj, bwd, marchStartTriBwd, &endB);
                            }
                            if (cmProbe) cmHM = cmNow() - cm0 - cmP - cmD - cmS;

                                // ---- STAGES 8/9 ON DEVICE: the march itself ----
                                // Launched at AnimateEnd (BEFORE the incise): the mesh has not
                                // grown since the addForce upload, so triangle count, seed
                                // corners, seed position and fan CSR are byte-identical host
                                // vs device and the A/B below runs on every tear.
                                if (hostMarchNeeded
                                    && m_pendingSeedIdx >= 0 && !m_pendingSteps.empty())
                                {
    // STAGE 9's ENTRY: BOTH marches now enter with the official's per-leg
    // rule - getTriangleInDirection(seedIdx, endPoint - Pa), resolved once
    // above (marchStartTriFwd/Bwd) and handed to the device legs as their
    // startTriFwd/Bwd overrides and to the host march as knownStartTriangle.
    // A failed pick (< 0) leaves the leg EMPTY on both sides (their
    // resume=false). The device walk and the host march therefore start in
    // the same triangle and this A/B is a pure kernel-vs-host equality
    // check of the walk itself.
    // The device march ALREADY RAN above as the PRODUCTION source; this A/B
    // reuses its result (production chain == verified chain). On mismatch the
    // GPU march is wrong -> latch the permanent host fallback instead of
    // shipping a wrong cut.
    const std::vector<int>& dCrossed = devCrossed;
                                std::vector<int> hCrossed;
                                for (auto it = bwd.rbegin(); it != bwd.rend(); ++it) hCrossed.push_back(*it);
                                for (int t : fwd) hCrossed.push_back(t);
                                if (dCrossed == hCrossed)
                                {
                                    // One increment per verified tear: after 8 the budget
                                    // closes and BOTH the host march and its adjacency
                                    // cache stop on the default path.
                                    ++m_marchChecks;
                                    ++verifyMarchChain().checked;
                                }
                                else
                                {
                                    ++verifyMarchChain().mismatched;
                                    verifyMarchChain().latched = true;
                                    tearingMarchChainHostLatch() = true;   // permanent host fallback
                                    // OPT-22 coherence: while the gate was closed the
                                    // edge map was not maintained (it is host-march-only).
                                    // Force a full rebuild so the reopened host march
                                    // never reads a stale map (this is the bug path —
                                    // the device march just produced a wrong chain).
                                    m_chainCached = false;
                                    if (getenv("SOFA_CUDA_MARCHCHAIN_DUMP"))
                                    {
                                        fprintf(stderr, "[mcd] dev  (%zu):", dCrossed.size());
                                        for (int t : dCrossed) fprintf(stderr, " %d", t);
                                        fprintf(stderr, "\n[mcd] host (%zu):", hCrossed.size());
                                        for (int t : hCrossed) fprintf(stderr, " %d", t);
                                        fprintf(stderr, "\n");
                                        for (std::size_t q = 0; q < std::max(dCrossed.size(), hCrossed.size()); ++q)
                                        {
                                            const int dv = (q < dCrossed.size()) ? dCrossed[q] : -1;
                                            const int hv = (q < hCrossed.size()) ? hCrossed[q] : -1;
                                            fprintf(stderr, "[mcd]  step %2zu  dev=%d host=%d %s\n", q, dv, hv,
                                                    (dv == hv) ? "" : "  <-- FIRST DIFFERENCE");
                                        }
                                        fflush(stderr);
                                        // OPT-33: also compare the tables at the DECISION
                                        // point - the triangle the walk was in when the two
                                        // chains first diverged (the common predecessor of
                                        // the first differing step). A devNbr != hostAdj
                                        // there means the device neighbour table disagrees
                                        // with the container adjacency on that edge.
                                        {
                                            std::size_t fd = 0;
                                            while (fd < dCrossed.size() && fd < hCrossed.size() && dCrossed[fd] == hCrossed[fd]) ++fd;
                                            const int decTri = (fd > 0 && (std::size_t)(fd - 1) < dCrossed.size())
                                                                ? dCrossed[fd - 1] : -1;
                                            if (decTri >= 0 && (std::size_t)decTri < m_chainTris.size())
                                            {
                                                const auto& c = m_chainTris[(std::size_t)decTri];
                                                int dN[3] = {-9,-9,-9};
                                                cudaMemcpy(dN, m_buffers.d_triangleNeighbors + 3 * (size_t)decTri,
                                                           3 * sizeof(int), cudaMemcpyDeviceToHost);
                                                fprintf(stderr, "[mcd] decTri=%d corners=(%d,%d,%d) (first-diff predecessor)\n",
                                                        decTri, c[0], c[1], c[2]);
                                                for (int e = 0; e < 3; ++e)
                                                {
                                                    int a = c[e], b = c[(e+1)%3];
                                                    if (a > b) { int t = a; a = b; b = t; }
                                                    auto it = m_chainAdj.find({a, b});
                                                    fprintf(stderr, "[mcd]   e%d (%d,%d) hostAdj=", e, a, b);
                                                    if (it != m_chainAdj.end())
                                                        for (int n : it->second) fprintf(stderr, "%d ", n);
                                                    else fprintf(stderr, "- ");
                                                    fprintf(stderr, "devNbr=%d%s\n", dN[e],
                                                            (it != m_chainAdj.end() && it->second.size() == 1 && *it->second.begin() != dN[e]) ? "  <-- NEIGHBOUR MISMATCH" : "");
                                                }
                                                fflush(stderr);
                                            }
                                        }
                                        // OPT-33 part 2: ABSORPTION PROBE. Adapt BOTH the
                                        // production (device walk) chain and the official (host
                                        // march) chain with the exact CPU stage-6 rule
                                        // (consecutive pairs -> shared vertices -> edge id).
                                        // ABSORBED = identical edge chains (the extra seam
                                        // triangle emits no edge, production == official).
                                        // DIFFERENT = the march divergence propagates into the
                                        // chain the incise consumes.
                                        {
                                            const auto& tris6 = m_triangleTopology->getTriangles();
                                            auto adapt6 = [&](const std::vector<int>& in)
                                            {
                                                std::vector<int> out;
                                                for (std::size_t i = 0; i + 1 < in.size(); ++i)
                                                {
                                                    if (in[i] == in[i + 1]) continue;
                                                    const auto& a = tris6[(std::size_t)in[i]];
                                                    const auto& b = tris6[(std::size_t)in[i + 1]];
                                                    int v0 = -1, v1 = -1;
                                                    for (int c = 0; c < 3; ++c)
                                                    for (int d = 0; d < 3; ++d)
                                                    if ((int)a[c] == (int)b[d]) { if (v0 < 0) v0 = (int)a[c]; else v1 = (int)a[c]; }
                                                    if (v0 < 0 || v1 < 0) continue;   // graze
                                                    EdgeID eid = m_triangleTopology->getEdgeIndex(v0, v1);
                                                    if (eid == BaseMeshTopology::InvalidID)
                                                        eid = m_triangleTopology->getEdgeIndex(v1, v0);
                                                    if (eid != BaseMeshTopology::InvalidID) out.push_back((int)eid);
                                                }
                                                return out;
                                            };
                                            const std::vector<int> devAdapt = adapt6(dCrossed);
                                            const std::vector<int> hostAdapt = adapt6(hCrossed);
                                            fprintf(stderr, "[mcd] stage6(dev input) (%zu):", devAdapt.size());
                                            for (int e : devAdapt) fprintf(stderr, " %d", e);
                                            fprintf(stderr, "\n[mcd] stage6(host input) (%zu):", hostAdapt.size());
                                            for (int e : hostAdapt) fprintf(stderr, " %d", e);
                                            fprintf(stderr, "\n[mcd] ABSORPTION: %s\n",
                                                    (devAdapt == hostAdapt) ? "ABSORBED (edge chains identical)"
                                                                            : "*** DIFFERENT (march divergence propagates) ***");
                                            fflush(stderr);
                                        }
                                        // The last triangle BOTH chains visited: a devNbr != hostAdj
                                        // mismatch means the device neighbour table is stale;
                                        // identical values mean the acceptance/stop rule differs.
                                        const int stopTri = !dCrossed.empty() ? dCrossed.back()
                                                        : (!hCrossed.empty() ? hCrossed.back() : -1);
                                        if (stopTri >= 0 && (std::size_t)stopTri < m_chainTris.size())
                                        {
                                            const auto& c = m_chainTris[(std::size_t)stopTri];
                                            int dN[3] = {-9,-9,-9};
                                            cudaMemcpy(dN, m_buffers.d_triangleNeighbors + 3 * (size_t)stopTri,
                                                       3 * sizeof(int), cudaMemcpyDeviceToHost);
                                            fprintf(stderr, "[mcd] stopTri=%d corners=(%d,%d,%d)\n", stopTri, c[0], c[1], c[2]);
                                            for (int e = 0; e < 3; ++e)
                                            {
                                                int a = c[e], b = c[(e+1)%3];
                                                if (a > b) { int t = a; a = b; b = t; }
                                                auto it = m_chainAdj.find({a, b});
                                                int hn = -1;
                                                if (it != m_chainAdj.end())
                                                    for (int n : it->second) if (n != stopTri) { hn = n; break; }
                                                fprintf(stderr, "[mcd]   e%d (%d,%d) hostAdj=%d devNbr=%d %s\n",
                                                        e, a, b, hn, dN[e], (hn != dN[e]) ? "  <-- NEIGHBOUR MISMATCH" : "");
                                            }
                                        }
                                    }
                                    msg_warning()<<"[marchchain-opt] device walk chain != host march -> "
                                                <<"permanent host fallback (dev="<<dCrossed.size()
                                                <<" host="<<hCrossed.size()<<")";
                                }
                                }
                                const double cm1 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                if (cmProbe)
                                {
                                    const double cmAb = cm1 - cm0 - cmP - cmD - cmS - cmHM;
                                    printf("[cm-probe] f=%ld picks=%.3f devM=%.3f split=%.3f hostM=%.3f ab=%.3f tot=%.3f\n",
                                           (long)m_framesRun, cmP, cmD, cmS, cmHM, cmAb, cm1 - cm0);
                                    fflush(stdout);
                                }
                                if (m_buffers.auditActive){
                                    m_buffers.auditChainAdjMs += ca1 - ca0;
                                    m_buffers.auditChainMarchMs += cm1 - cm0;
                                    ++m_buffers.auditChainSubN;
                                }
                                // 13-STAGE PROFILE: stages 5-6 (the march legs +
                                // the adjacency map the chain consumes) - recorded
                                // unconditionally (the audit accumulators above stay
                                // audit-gated; profiling must work with AUDIT=0).
                                tearing_profile::add("cpu.chain.adjacencyMap(cached)", ca1 - ca0);
                                tearing_profile::add("cpu.chain.marches", cm1 - cm0);
                            // THE SPATIAL ORDER: the DEVICE march's crossed sequence
                            // (backward reversed then forward; skip identical adjacent
                            // pairs - the seed at the junction). This is stage 5 on the
                            // production path: the sequence comes from crackMarch2Kernel,
                            // which ran above with the host's start triangle, direction and
                            // geometry. The host march's fwd/bwd remain as the A/B
                            // reference (verified equal every tear above), and are used
                            // only if the device march could not run at all (no seed /
                            // no pending path) - in which case there is no production
                            // march to compare against either.
            // The topology change already happened ON DEVICE (stage 7 committed
            // above): the crossed list, the edge chain and the incise below are
            // the CPU route for the same tear, so all of it is skipped.
            const bool cpuTopologyNeeded = !gpuSplitCommitted;
                            if (cpuTopologyNeeded && !devCrossed.empty())
                            {
                                crossed.assign(devCrossed.begin(), devCrossed.end());
                            }
                            else if (!cpuTopologyNeeded)
                            {
                                // the device split already changed the topology: the
                                // CPU route for this tear must not run at all
                                crossed.clear();
                                lineChain.clear();
                            }
                            else if (fwd.empty() && bwd.empty())
                            {
                                // both sides empty -> no march this tear (the CPU stage's
                                // "no containing triangle" early return).
                            }
                            else
                            {
                                crossed.clear();
                                crossed.reserve(fwd.size() + bwd.size());
                                for (auto it = bwd.rbegin(); it != bwd.rend(); ++it) crossed.push_back(*it);
                                for (int t : fwd) crossed.push_back(t);
                            }
// THE CHAIN: the shared edge of each consecutive crossed pair.
// THE VERTEX-GRAZE GUARD: a consecutive pair sharing only a
// vertex = a graze (the plugin fan hop) - the edge-only chain
// cannot represent it - the tear is SKIPPED (the old helper
// semantics, which worked).

// ---- STAGE 6 ON DEVICE: the crossed-edge chain ----
// crackChainKernel reproduces the CPU loop below exactly - the same iteration
// order over the 9 (a-corner, b-corner) comparisons, the same "first match sets
// v0, any later match sets v1", the same junction-duplicate skip and the same
// graze rule - reading the triangle corners from d_triangleConnectivity, the
// SAME device array the march walks (and which the engine re-syncs from the
// host chain cache after a topology change).
// The vertex-pair -> EdgeID mapping stays on the host: it queries SOFA's
// topology container, which has no device mirror. That part is O(pairs) map
// lookups, not the geometric work this stage is.
devChainRan = false;
devGraze = 0;
devChain.clear();
if (!devCrossed.empty() && crossed.size() == devCrossed.size()
    && crossed.size() >= 2 && crossed.size() <= CRACK_MARCH_MAX_STEPS
    && m_buffers.d_crackChain && m_buffers.d_triangleConnectivity)
{
    const int nStepsD = devNF + devNB;
    if (nStepsD >= 2 && nStepsD <= CRACK_MARCH_MAX_STEPS)
    {
        sofa::gpu::cuda::launchCrackChainKernel(m_buffers.d_crackSteps, nStepsD, devNB,
            CRACK_MARCH_HALF_STRIDE, m_buffers.d_triangleConnectivity, nTrisD,
            m_buffers.d_crackChain);
        std::vector<int> pairs((size_t)(1 + 3 * CRACK_MARCH_MAX_STEPS));
        cudaMemcpy(pairs.data(), m_buffers.d_crackChain,
                   pairs.size() * sizeof(int), cudaMemcpyDeviceToHost);
        const int nPairs = std::min(pairs[0], CRACK_MARCH_MAX_STEPS);
        devChainRan = true;
        devGraze = 0;
        for (int k = 0; k < nPairs; ++k)
        {
            const int v0 = pairs[1 + 3*k], v1 = pairs[2 + 3*k], f = pairs[3 + 3*k];
            if (f == 2) continue;                        // the CPU's crossed[i]==crossed[i+1] continue
            if (f != 0) { ++devGraze; continue; }        // graze
            EdgeID eid = m_triangleTopology->getEdgeIndex(v0, v1);
            if (eid == BaseMeshTopology::InvalidID)
                eid = m_triangleTopology->getEdgeIndex(v1, v0);
            if (eid != BaseMeshTopology::InvalidID) devChain.push_back(eid);
            else ++devGraze;
        }
    }
}

// The CPU reference: the stage-6 loop as it was, over the same crossed list and
// the live topology's corners. It is now the A/B reference, not the source.
int grazeCount = 0;
sofa::type::vector<EdgeID> cpuChain;
for (std::size_t i = 0; i + 1 < crossed.size(); ++i)
{
    if (crossed[i] == crossed[i + 1]) continue;
    const auto& a = trisNow[(std::size_t)crossed[i]];
    const auto& b = trisNow[(std::size_t)crossed[i + 1]];
    int v0 = -1, v1 = -1;
    for (int c = 0; c < 3; ++c)
    for (int d = 0; d < 3; ++d)
    if ((int)a[c] == (int)b[d]) { if (v0 < 0) v0 = (int)a[c]; else v1 = (int)a[c]; }
    if (v0 < 0 || v1 < 0) { ++grazeCount; continue; }
    EdgeID eid = m_triangleTopology->getEdgeIndex(v0, v1);
    if (eid == BaseMeshTopology::InvalidID)
    eid = m_triangleTopology->getEdgeIndex(v1, v0);
    if (eid != BaseMeshTopology::InvalidID)
    cpuChain.push_back(eid);
    else
    ++grazeCount;
}

// ---- A/B + production selection ----
// The device chain is the stage-6 output the incise consumes; the CPU chain is
// the reference it is verified against on EVERY tear. On a mismatch the CPU
// chain is kept, so the incise can never consume a chain that differs from the
// CPU plugin's, and the divergence is latched and reported.
auto chainEqual = [](const sofa::type::vector<EdgeID>& x, const sofa::type::vector<EdgeID>& y)
{
    if (x.size() != y.size()) return false;
    for (std::size_t i = 0; i < x.size(); ++i) if (x[i] != y[i]) return false;
    return true;
};
static bool s_chainAdaptHostLatch = (getenv("SOFA_CUDA_CHAINADAPT_HOST") != nullptr);
bool useDevChain = devChainRan && !s_chainAdaptHostLatch;
if (devChainRan && !s_chainAdaptHostLatch)
{
    if (chainEqual(devChain, cpuChain) && devGraze == grazeCount)
    {
        ++verifyChainAdapt().checked;
    }
    else
    {
        ++verifyChainAdapt().mismatched;
        verifyChainAdapt().latched = true;
        s_chainAdaptHostLatch = true;
        useDevChain = false;
        msg_warning() << "[chainadapt-opt] device stage-6 chain != host -> permanent host fallback "
                      << "(dev edges=" << devChain.size() << " graze=" << devGraze
                      << " | host edges=" << cpuChain.size() << " graze=" << grazeCount << ")";
    }
}
lineChain = useDevChain ? devChain : cpuChain;
const int chainGraze = useDevChain ? devGraze : grazeCount;
if (chainGraze > 0)
{
    if (getenv("SOFA_TEARING_VERBOSE")) printf("[stage] VERTEX-GRAZE (%d hops) - skipping the tear event\n", chainGraze);
    fflush(stdout);
    lineChain.clear();
}
if (crossed.empty())
{
    if (getenv("SOFA_TEARING_VERBOSE"))
    printf("[stage] line-march: no chain from crossed=%d:\n", (int)crossed.size());
    fflush(stdout);
}
                        }

                        // ---- COMPARISON MODE: the incise consumes THEIR chain ----
                        // Our own march + stage 6 ran above (always, now), which is what
                        // gives the comparison scenes coverage for the device stages:
                        // previously this whole block was skipped whenever a chain was
                        // transplanted, so the device march and the device stage-6 chain
                        // never executed there and their STAGE-VERIFY rows read 0/0.
                        //
                        // THE INCISED CHAIN IS STILL THEIRS - unchanged behaviour, so
                        // the twins do not diverge.
                        //
                        // NOTE on chain-equality vs the official plugin: our device
                        // stage-6 chain is already verified equal to our HOST march
                        // (the "stage 6 chain" row above) on this same scene. Comparing
                        // it against the official engine's PUBLISHED chain is a
                        // different claim and I deliberately do NOT gate on it: the
                        // measured relation on knife_compare_200x200 is ours=6 edges vs
                        // theirs=4, i.e. OPPOSITE to the engine's documented
                        // "ours is a prefix of theirs" convention (which describes the
                        // incised chain, not the raw march output), and one data point
                        // is not enough to encode a gate. If the official engine's
                        // published chain is its post-prefix-retry result, then "theirs
                        // is a prefix of ours" would be the right relation - that needs
                        // measuring across scenes before it becomes a gate.
                        if (!officialChain.empty())
                        {
                            lineChain = officialChain;
                        }
                        else if (lineChain.empty())
                        {
                            // no official chain this frame (or it was the duplicate) -
                            // our own march result stands, exactly as before.
                        }
                        if (m_buffers.auditActive)
                        {
                            m_buffers.auditChainMs += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now().time_since_epoch()).count() - ch0;
                            ++m_buffers.auditChainN;
                        }
                        if (!lineChain.empty())
                        {
                            sofa::type::vector<BaseMeshTopology::PointID> ionPts, ionEnds;
                            bool ionReach = false;
                            bool ionOk = false;
                            // ---- OPT-30: SKIP THE PROVABLY-FUTILE PREFIX ATTEMPTS ----
                            // SOFA's InciseAlongEdgeList returns false ONLY at its first
                            // two gates (TriangleSetGeometryAlgorithms.inl): the
                            // connectivity walk (L4534-4557, "Edges are not connected")
                            // and the shell!=2 scan (L4561-4569). Both are PREFIX-INVARIANT
                            // (the walk/scan over a prefix of length n is the full-list
                            // walk/scan truncated), and both run BEFORE any mutation - the
                            // addPoints/addRemoveTriangles final step (L4707-4715) is only
                            // reached on the success path, which always returns true. So an
                            // attempt of length n > bound (bound = first failing index of
                            // either gate, size if none) returns false WITHOUT mutating,
                            // and its msg_error output is already suppressed by the
                            // OutputSuppressor below. Trimming lineChain to `bound` before
                            // the loop is therefore observably identical: the loop then
                            // starts at the longest prefix that can pass both gates, the
                            // per-attempt popping below handles the rest (a trimmed attempt
                            // can only succeed - possibly with the okEmpty 1-edge case -
                            // never gate-fail), and the final lineChain / mutations /
                            // m_lastOfficialChain are the same.
                            const std::size_t ocNb = lineChain.size();
                            std::size_t ocBound = ocNb;
                            {
                                const double oc0 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                std::size_t k0 = ocNb, s0 = ocNb;
                                {   // the connectivity walk, SOFA L4531-4557 exactly
                                    // (front=init[0], back=init.back(); the one-time swap
                                    // rule at L4537 is applied at i==1 before edge 1's
                                    // attach test; front is never read again)
                                    const BaseMeshTopology::Edge e0 = m_triangleTopology->getEdge(lineChain[0]);
                                    BaseMeshTopology::PointID front = e0[0], back = e0[1];
                                    for (std::size_t i = 1; i < ocNb; ++i)
                                    {
                                        const BaseMeshTopology::Edge e = m_triangleTopology->getEdge(lineChain[i]);
                                        if (i == 1 && (front == e[0] || front == e[1]))
                                            std::swap(front, back);
                                        if (e[0] == back)      back = e[1];
                                        else if (e[1] == back) back = e[0];
                                        else { k0 = i; break; }
                                    }
                                }
                                for (std::size_t i = 0; i < ocNb; ++i)   // shell!=2 scan, SOFA L4561-4569
                                {
                                    if (m_triangleTopology->getTrianglesAroundEdge(lineChain[i]).size() != 2)
                                    { s0 = i; break; }
                                }
                                ocBound = (k0 < s0) ? k0 : s0;
                                if (ocBound < ocNb)
                                    lineChain.resize(ocBound);
                                // ---- okEmpty SKIP (OPT-30b) ----
                                // A 1-edge chain whose BOTH endpoints are interior can never
                                // mutate: SOFA L4582-4583 gives first_new_point=1 >
                                // last_new_point=0, so STEP 1 creates no points, STEP 2/3 have
                                // nothing to rewrite, addPointsProcess(0)+addRemoveTriangles(0)
                                // run empty and the incise returns true with EMPTY new_points -
                                // which the retry loop below already treats as a failure and
                                // pops to empty (measured: 5/5 chains on the certified scene,
                                // ~229 ms/200f of pure overhead, first attempt 182 ms). Four
                                // shell lookups predict that outcome exactly; skipping is
                                // observably identical (no mutation, ionOk=false, chain empty).
                                if (ocBound == 1 && lineChain.size() == 1)
                                {
                                    const BaseMeshTopology::Edge e0 = m_triangleTopology->getEdge(lineChain[0]);
                                    const bool bOnB = m_triangleTopology->getTrianglesAroundVertex(e0[0]).size()
                                                    < m_triangleTopology->getEdgesAroundVertex(e0[0]).size();
                                    const bool eOnB = m_triangleTopology->getTrianglesAroundVertex(e0[1]).size()
                                                    < m_triangleTopology->getEdgesAroundVertex(e0[1]).size();
                                    if (!bOnB && !eOnB)
                                    {
                                        if (getenv("SOFA_TEARING_INCISE_PROBE"))
                                        {
                                            if (FILE* pf = fopen("incise_probe.log", "a"))
                                            {
                                                fprintf(pf, "f=%ld OKEMPTY-SKIP nb=%zu\n",
                                                        (long)m_framesRun, ocNb);
                                                fclose(pf);
                                            }
                                        }
                                        lineChain.clear();
                                    }
                                }
                                if (getenv("SOFA_TEARING_INCISE_PROBE"))
                                {
                                    printf("[incise-probe] f=%ld nb=%zu k0=%zu s0=%zu bound=%zu trimmed=%d",
                                           (long)m_framesRun, ocNb, k0, s0, ocBound, (int)(ocBound < ocNb));
                                    fflush(stdout);
                                }
                                tearing_profile::add("cpu.incisePreCheck", std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count() - oc0);
                            }
                            // SILENT INCISE: each rejected chain attempt makes SOFA's
                            // InciseAlongEdgeList print an "[ERROR] Edges are not
                            // connected" line - a dozen lines per grazing tear. The
                            // prefix-retry is DESIGNED to trim and succeed, so the
                            // errors are expected noise, not failures: suppress the
                            // stream while the retry runs (RAII restores it; the
                            // STAGE-AUDIT summary prints outside this scope).
                            // NOTE: the suppressor is constructed BEFORE the incise
                            // timing starts - its _dup/freopen cost must not land
                            // inside auditInciseMs.
                            OutputSuppressor inciseSilent;
                            const double in0 = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: incise start
                            {
                            int ocAttempt = 0;
                            while (!lineChain.empty() && !ionOk)
                            {
                                ionPts.clear(); ionEnds.clear(); ionReach = false;
                                const double at0 = getenv("SOFA_TEARING_INCISE_PROBE")
                                    ? std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now().time_since_epoch()).count() : 0.0;
                                ionOk = m_triangleGeo->InciseAlongEdgeList(lineChain, ionPts, ionEnds, ionReach);
                                if (getenv("SOFA_TEARING_INCISE_PROBE"))
                                {
                                    const double at1 = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now().time_since_epoch()).count();
                                    // OutputSuppressor redirects BOTH stdout and stderr,
                                    // so the per-attempt probe goes to a file append.
                                    if (FILE* pf = fopen("incise_probe.log", "a"))
                                    {
                                        fprintf(pf, "f=%ld at#%d len=%zu ok=%d pts=%zu ms=%.3f\n",
                                                (long)m_framesRun, ocAttempt++, (size_t)lineChain.size(),
                                                (int)ionOk, (size_t)ionPts.size(), at1 - at0);
                                        fclose(pf);
                                    }
                                }
                                if (!ionOk || ionPts.empty()) { ionOk = false; lineChain.pop_back(); }
                            }
                            if (getenv("SOFA_TEARING_INCISE_PROBE"))
                            {
                                if (FILE* pf = fopen("incise_probe.log", "a"))
                                {
                                    fprintf(pf, "f=%ld LOOP-END nb=%zu bound=%zu attempts=%d finalOk=%d finalLen=%zu\n",
                                            (long)m_framesRun, ocNb, ocBound, ocAttempt, (int)ionOk,
                                            (size_t)lineChain.size());
                                    fclose(pf);
                                }
                            }
                            }
                            if (m_buffers.auditActive)
                            {
                                m_buffers.auditInciseMs += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count() - in0;
                            ++m_buffers.auditInciseN;
                            }
                            // 13-STAGE PROFILE: stage 13 on the HOST route (the
                            // official-semantics incise through the SOFA API) -
                            // recorded unconditionally, outside the audit gate.
                            tearing_profile::add("cpu.incise(SOFA)", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - in0);
                            if (ionOk && !ionPts.empty())
                            {
                                // splitMs is captured at the END of this success
                                // block - the TRUE deferred-split wall (chain +
                                // incise + FEM reinit + visual + tracker + glue)
                                // STAGE-AUDIT sub-stages: reinit | visual | tracker
                                const double fr0 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                // REINIT THE FEM - CRITICAL. The incise reassigns the
                                // crack-side triangles' corners onto the duplicated
                                // points, but the GPU FEM's device tables (rebuilt ONLY
                                // in reinit) still list the OLD corners: without this
                                // reinit the duplicated crack points receive NO FEM
                                // force (zero stiffness, pure gravity - they free-fall
                                // and stretch their triangles into slivers: measured
                                // crack openings dt=200: gpu 1.51 vs official 0.0086).
                                const double frMid = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                m_femForceField->reinit();
                                const double frEnd = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                if (m_buffers.auditActive) m_buffers.auditFemReinitMs += frEnd - frMid;
                                tearing_profile::add("cpu.femReinit", frEnd - frMid);
                                // Rebuild the visual model from the now-current topology.
                                refreshVisuals();
                                tearing_profile::add("cpu.visualRebuild", std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now().time_since_epoch()).count() - frEnd);
                                if (m_buffers.auditActive) m_buffers.auditVisualMs += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count() - frEnd;
                                // remember the chain for the duplicate-chain guard
                                m_lastOfficialChain.assign(lineChain.begin(), lineChain.end());
                                // ---- THEIR STAGE 5 (processTjunctionTriangle): record ----
                                // The incise just told us whether the path reached a border
                                // (ionReach). On a 2-manifold sheet that is the same
                                // physical condition their splitting calls a T-junction
                                // ("no triangle on the other side of line [Pb;Pc]"). The
                                // pair is {this fracture's number, the max-stress
                                // triangle}, exactly their L434-436 payload, and their
                                // L434 admission rule consumes it on the NEXT fracture.
                                if (ionReach)
                                {
                                    m_TjunctionTris.push_back({ m_tearCount, m_pendingSeedTri });
                                    if (getenv("SOFA_TEARING_VERBOSE"))
                                    {
                                        printf("[stage5-tj] T-junction recorded: fracture=%d seedTri=%d (incise reachBorder=1)\n",
                                               m_tearCount, m_pendingSeedTri);
                                        fflush(stdout);
                                    }
                                }
                                // ---- STAGE-OUTPUT EQUALITY (the fracture stages) ----
                                // our incise's outputs vs the official plugin's, on
                                // the same frame with the same inputs: (a) our
                                // incised chain must be a PREFIX of their published
                                // chain (the prefix-retry may trim from the end),
                                // (b) the topology change must have the same size
                                // (new points), and at the crack-opening report dts
                                // (c) the twins' mean crack opening must agree (the
                                // physical state after the tear).
                                if (officialDirection.getValue())
                                {
                                    const auto& capT = sofa::component::tearing::officialTearCapture();
                                    if (capT.valid && !capT.chainEdges.empty())
                                    {
                                        ++m_buffers.auditTearVerifyN;
                                        bool prefix = lineChain.size() <= capT.chainEdges.size();
                                        if (prefix)
                                            for (std::size_t ci = 0; ci < lineChain.size(); ++ci)
                                                if ((int)lineChain[ci] != capT.chainEdges[ci]) { prefix = false; break; }
                                        if (prefix) ++m_buffers.auditChainMatchN;
                                        if (capT.newPts > 0 && (int)ionPts.size() == capT.newPts)
                                            ++m_buffers.auditTopoMatchN;
                                    }
                                }
                                if (getenv("SOFA_TEARING_VERBOSE"))
                            {
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf("[stage] line-march chain:");
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                for (auto e : lineChain) printf(" %d", (int)e);
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf(" -> newPts=%d\n", (int)ionPts.size());
                                fflush(stdout);
                            }
                                fflush(stdout);
                                const double tr0 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: tracker start
                                if (showFracturePath.getValue() || getenv("SOFA_TEARING_VERBOSE"))
                                // CRACK-OPENING TRACKER: record (newPoint, originVertex)
                                // pairs — the exact same diagnostic the official wrapper
                                // records.
                                {
                                    const auto& xNow = mstate->read(core::vec_id::read_access::position)->getValue();
                                    m_openPairs.clear();
                                    for (auto p : ionPts)
                                    {
                                        if ((std::size_t)p >= xNow.size()) continue;
                                        int origin = -1;
                                        for (int v = 0; v < (int)xNow.size(); ++v)
                                        {
                                            if (v == (int)p) continue;
                                            const float dx = (float)xNow[v][0] - (float)xNow[p][0];
                                            const float dy = (float)xNow[v][1] - (float)xNow[p][1];
                                            const float dz = (float)xNow[v][2] - (float)xNow[p][2];
                                            if (dx*dx + dy*dy + dz*dz < 1e-12f) { origin = v; break; }
                                        }
                                        m_openPairs.push_back({(int)p, origin});
                                    }
                                    {
                                        std::vector<int> crackPath;
                                        crackPath.reserve(ionPts.size());
                                        for (auto p : ionPts)
                                            if ((std::size_t)p < xNow.size())
                                                crackPath.push_back((int)p);
                                        if (crackPath.size() >= 2)
                                            m_crackPointChains.push_back(std::move(crackPath));
                                    }
                                    // CRACK TOPOLOGY dump (the mirror of the wrapper's)
                                    for (const auto& pr : m_openPairs)
                                    {
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            printf("[crack-topo] gpu newPt=%d origin=%d:\n", pr.first, pr.second);
                                        const auto& tNew = m_triangleTopology->getTrianglesAroundVertex((BaseMeshTopology::PointID)pr.first);
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            printf("[crack-topo]   trisAroundNew:");
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                        for (auto t : tNew) printf(" %d", (int)t);
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            printf("\n");
                                        if (pr.second >= 0)
                                        {
                                            const auto& tOrg = m_triangleTopology->getTrianglesAroundVertex((BaseMeshTopology::PointID)pr.second);
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                                printf("[crack-topo]   trisAroundOrigin:");
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                            for (auto t : tOrg) printf(" %d", (int)t);
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                                printf("\n");
                                        }
                                        fflush(stdout);
                                    }
                                }
                                if (m_buffers.auditActive)
                                    m_buffers.auditTrackerMs += std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now().time_since_epoch()).count() - tr0;
                                ++m_tearCount;
                                ++m_fractureSuccess;   // their m_fractureNumber += 1 - successful commit only
                                m_framesSinceTear = 0;
                                sofa::component::tearing::tearingBenchTotals().gpuTears += 1;
                                m_lastOfficialChain.clear();   // the chain is consumed
                                // THE TRUE DEFERRED-SPLIT WALL: tI0 (the split-branch
                                // entry) -> here (after the tracker). Covers chain +
                                // incise + FEM reinit + visual rebuild + tracker +
                                // the unbracketed glue between them.
                                splitMs = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - tI0).count();
                                m_totalSplitMs += splitMs;
                                if (m_buffers.auditActive && m_buffers.auditHasPrev)
                                    m_buffers.pendSplit += splitMs;   // PENDING: merged when the period closes
                                sofa::component::tearing::tearingBenchTotals().gpuSplitMs += splitMs;
                            }
                            else
                            {
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf("[stage] line-march FAILED even at 1 edge - skipping the tear event\n");
                                fflush(stdout);
                            }
                        }
                        // The pending steps are consumed (the one-shot gate).
                        // [the original deferred-split tail] - OPT-24: the
                        // staleness flags fire only when the topology actually
                        // changed (a successful direct incise grew the mesh).
                        // On P::E retry frames the split did not commit and the
                        // incise was rejected: nothing grew, so freeing +
                        // reallocating + rebuilding the O(mesh) std::map
                        // adjacency next frame was pure waste (20 of 28 reallocs
                        // measured at an unchanged nbTri=80004).
                        m_pendingSteps.clear();
                        const long opt24Tri1  = (long)m_triangleTopology->getNbTriangles();
                        const long opt24Vtx1  = (long)this->getMState()->getSize();
                        const long opt24Edge1 = (long)m_triangleTopology->getNbEdges();
                        if (opt24Tri1 != opt24Tri0 || opt24Vtx1 != opt24Vtx0
                            || opt24Edge1 != opt24Edge0)
                        {
                            invalidateContactWeight();   // buffers stale (mstate grew): detach the contact's weight pointer
                            if (!opt24GpuCommitted)      // OPT-26: a GPU commit leaves the device tables CURRENT (K9/P9);
                                m_deviceTablesCurrent = false;   // only a SOFA-side incise made them stale
                            m_buffersAllocated = false;  // topology changed; re-upload next frame
                            m_chainDirty = true;   // the crack rewired triangles: the march cache must be brought up to date
                        }
                    }
        }
        // CRACK-OPENING report (matches the wrapper's [tear-open] lines):
        // the physical separation of the duplicated crack points at +1/+10/+50/+200
        // frames after the tear - growing distance = the crack opens in physics.
        if (!m_openPairs.empty() && m_framesSinceTear > 0)
        {
            const int want[5] = {1, 10, 50, 200, 1000};
            for (int w : want)
            {
                if (m_framesSinceTear != w) continue;
                const auto& x = this->getMState()->read(core::vec_id::read_access::position)->getValue();
                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[tear-open] gpu dt=%d:", m_framesSinceTear);
                double openSum = 0.0; int openCnt = 0;
                for (const auto& pr : m_openPairs)
                {
                    if (pr.second < 0 || (std::size_t)pr.first >= x.size() || (std::size_t)pr.second >= x.size()) continue;
                    const float dx = (float)x[(std::size_t)pr.first][0] - (float)x[(std::size_t)pr.second][0];
                    const float dy = (float)x[(std::size_t)pr.first][1] - (float)x[(std::size_t)pr.second][1];
                    openSum += std::sqrt(dx*dx + dy*dy);
                    ++openCnt;
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf(" p%d(%.2f,%.2f)-o%d(%.2f,%.2f)=%.4f",
                           pr.first, (float)x[(std::size_t)pr.first][0], (float)x[(std::size_t)pr.first][1],
                           pr.second, (float)x[(std::size_t)pr.second][0], (float)x[(std::size_t)pr.second][1],
                           std::sqrt(dx*dx + dy*dy));
                }
                // STAGE-OUTPUT EQUALITY (the physical state after the tear): the
                // wrapper published ITS mean crack opening for this same dt (its
                // AnimateEnd runs first); the twins cut identical chains, so the
                // mean openings must agree within the sheets' float-noise swing.
                if (openCnt > 0)
                {
                    const auto& capO = sofa::component::tearing::officialTearCapture();
                    if (capO.valid && capO.openDt == w && capO.openMean >= 0.0f)
                    {
                        const float ourMean = (float)(openSum / openCnt);
                        const float diff = std::fabs(ourMean - capO.openMean);
                        if (diff > m_buffers.auditOpenMaxDiff) m_buffers.auditOpenMaxDiff = diff;
                        ++m_buffers.auditOpenN;
                    }
                }
                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("\n");
                fflush(stdout);
                // [flap-state] deep dump (dt=1 and dt=200): rest vs current vs
                // velocity of the crack's origin/duplicate points, plus the
                // restPosition buffer size - the mirror of the wrapper's dump on
                // the official side. Both FEMs build the flap triangles' rest
                // stiffness from the mstate's restPosition buffer; any
                // stale/zeroed/missed rest entry shows up here as the asymmetry
                // that makes the two flaps settle differently after the cut.
                if (w == 1 || w == 200)
                {
                    const auto& x0 = this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();
                    const auto& v = this->getMState()->read(core::vec_id::read_access::velocity)->getValue();
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[flap-state] gpu dt=%d size pos=%d rest=%d\n", w, (int)x.size(), (int)x0.size());
                    fflush(stdout);
                    // THE ACTUAL CRACK PAIRS (new point + its origin): pos/rest/
                    // velocity each. The new vertices' rest entries feed both
                    // FEMs' cut-face rest stiffness - a wrong/stale entry here is
                    // a REAL engine asymmetry (a bug), as opposed to the free-flap
                    // swing amplifying float noise (physics). An exactly-zero
                    // velocity = a PROJECTED (pinned/orphan) point.
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[flap-state] gpu crackPairs dt=%d:", w);
                    for (const auto& pr : m_openPairs)
                    {
                        if (pr.second < 0 || (std::size_t)pr.first >= x.size() || (std::size_t)pr.second >= x.size()
                            || (std::size_t)pr.first >= x0.size() || (std::size_t)pr.second >= x0.size()
                            || (std::size_t)pr.first >= v.size() || (std::size_t)pr.second >= v.size())
                            continue;
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf(" n%d(%.4f,%.4f)r(%.4f,%.4f)v(%.5f,%.5f)", (int)pr.first,
                               (double)x[pr.first][0], (double)x[pr.first][1],
                               (double)x0[pr.first][0], (double)x0[pr.first][1],
                               (double)v[pr.first][0], (double)v[pr.first][1]);
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf(" o%d(%.4f,%.4f)r(%.4f,%.4f)v(%.5f,%.5f)", (int)pr.second,
                               (double)x[pr.second][0], (double)x[pr.second][1],
                               (double)x0[pr.second][0], (double)x0[pr.second][1],
                               (double)v[pr.second][0], (double)v[pr.second][1]);
                    }
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("\n");
                    fflush(stdout);
                    // Smoking-gun checks ON THE CRACK PAIRS (mirror of the
                    // wrapper's): fixed-set membership (a projected point freezes
                    // with exactly zero velocity) + the triangle count around the
                    // new point (0 = an ORPHAN point: no FEM force, free fall).
                    // [Linux port] dependent nested type: gcc needs typename
                    typename sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>::SPtr fpc = nullptr;
                    this->getContext()->get(fpc, sofa::core::objectmodel::BaseContext::Local);
                    if (fpc)
                    {
                        const auto& fixed = fpc->d_indices.getValue();
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf("[flap-state] gpu fixedMembers:");
                        for (const auto& pr : m_openPairs)
                        {
                            bool inN = false, inO = false;
                            for (std::size_t k = 0; k < fixed.size(); ++k)
                            {
                                if ((int)fixed[k] == (int)pr.first) inN = true;
                                if ((int)fixed[k] == (int)pr.second) inO = true;
                            }
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf(" n%d=%c o%d=%c", (int)pr.first, inN ? 'Y' : 'n',
                                   (int)pr.second, inO ? 'Y' : 'n');
                        }
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf(" (fixedSet=%d)\n", (int)fixed.size());
                        fflush(stdout);
                    }
                    if (m_triangleTopology)
                    {
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf("[flap-state] gpu trisAroundNew:");
                        for (const auto& pr : m_openPairs)
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf(" n%d=%u", (int)pr.first,
                                   (unsigned)m_triangleTopology->getTrianglesAroundVertex((sofa::core::topology::BaseMeshTopology::PointID)pr.first).size());
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf("\n");
                        fflush(stdout);
                    }
                }
            }
        }

        // WEDGE FIX (render path): sync the position HOST copies HERE, at the END
        // of the animation step - AFTER the solver wrote the new device positions
        // and BEFORE the next GL paint. CudaVisualModel::internalDraw draws from
        // x.hostRead(); on a vector_device whose device copy is authoritative
        // (hostIsValid == false) that is a blocking D2H cudaMemcpy INTERLEAVED
        // WITH THE GL context - the rare, non-deterministic whole-app WDDM wedge
        // (the "everything vanishes" freeze: batch runs (no GL) never wedge, GUI
        // runs always eventually do, and the freeze always lands in the render
        // phase). Touching the host copy here forces the one D2H per frame onto
        // the animation side, so the draw's hostRead() is a NO-OP - together with
        // computeNormals="false" there is ZERO CUDA in the render path.
        // (A previous version of this fix lived in addForce, which runs BEFORE
        // the solver - the solver re-staled the host copy right after, so it
        // never actually protected the render.)
        {
            const VecCoord& xh = this->getMState()->read(sofa::core::vec_id::read_access::position)->getValue();
            if (xh.size() > 0)
            {
                const volatile Real touch = xh[0][0];
                (void)touch;   // force copyToHost() (one D2H per frame, animation side)
            }
        }
        // (Tool/blade states are NOT touched here any more: tool driving lives in
        // BladeDriver, which owns its blades' host-sync hygiene.)

        // STAGE-AUDIT frame budget: close the AnimateEnd phase (the wall; the
        // exit timestamp anchors the next frames pre-addForce gap).
        {
            const double aeExit = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            const bool wasAnchored = m_buffers.auditHasPrev;   // an anchored start exists?
            if (m_buffers.auditActive)
            {
                m_buffers.pendAnimEnd += aeExit - aeEnter;
                // PERIOD CLOSES HERE: merge the in-flight components into the
                // completed sums and add the complete period to the total.
                // From this point every printed table shows whole periods only,
                // and pre-addForce + addForce + solve+others + AnimateEnd equals
                // the frame total EXACTLY (same completed set, no partials).
                // First period: unanchored start (scene load) - dropped entirely.
                if (wasAnchored)
                {
                    m_buffers.auditPreAddForce += m_buffers.pendPreAddForce;
                    m_buffers.auditAddForceWall += m_buffers.pendAddForce;
                    m_buffers.auditSolveOthers += m_buffers.pendSolveOthers;
                    m_buffers.auditAnimEndWall += m_buffers.pendAnimEnd;
                    m_buffers.auditDetectWall += m_buffers.pendDetect;
                    m_buffers.auditAnimEndSplit += m_buffers.pendSplit;
                    m_buffers.auditFrameTotal += aeExit - m_buffers.auditTPrevAnimEnd;
                    ++m_buffers.auditBudgetFrames;   // a complete, anchored period ended
                }
                m_buffers.pendPreAddForce = 0.0;
                m_buffers.pendAddForce = 0.0;
                m_buffers.pendSolveOthers = 0.0;
                m_buffers.pendAnimEnd = 0.0;
                m_buffers.pendDetect = 0.0;
                m_buffers.pendSplit = 0.0;
                m_buffers.auditTLastPoint = aeExit;
            }
            m_buffers.auditTPrevAnimEnd = aeExit;
            m_buffers.auditHasPrev = true;
        }
        // STAGE-AUDIT summary from HERE as well: after a completed tear our
        // addForce early-returns (the tear-freeze), so a summary driven only
        // from addForce would stop printing mid-run (measured: the audit froze
        // at frame 86 of a 900-frame comparison run). AnimateEnd runs every
        // frame; the summary's own time gate makes this call free between the
        // prints. frameNo = the completed budget periods (m_framesRun freezes
        // with the GPU phase; the budget counts the real simulated frames).
        // The TOPOLOGY-GROWTH sample also lives here: the deferred split runs
        // in this very handler, and after a tear the heavy audit (which had
        // the growth logic) never runs again - the tear count and the
        // +tris/+verts growth were measured 0 in the comparison scene.
        if (m_buffers.auditActive && m_triangleTopology)
        {
            const long tNow = (long)m_triangleTopology->getNbTriangles();
            const long vNow = (long)m_triangleTopology->getNbPoints();
            const long eNow = (long)m_triangleTopology->getNbEdges();
            ctTrace("G0 f=%ld growth-sample: nbTri=%ld nbPts=%ld nbE=%ld",
                    (long)m_framesRun, tNow, vNow, eNow);
            if (m_buffers.auditLastTris >= 0)
            {
                const long dT = tNow - m_buffers.auditLastTris;
                const long dV = vNow - m_buffers.auditLastVerts;
                if (dT != 0 || dV != 0)
                {
                    m_buffers.auditDTris += dT;
                    m_buffers.auditDVerts += dV;
                    ++m_buffers.auditTears;
                }
            }
            m_buffers.auditLastTris = tNow;
            m_buffers.auditLastVerts = vNow;
        }
        if (m_buffers.auditActive)
            sofa::gpu::cuda::runTearingStageAuditSummary(m_buffers,
                m_buffers.auditFrames,   // the AUDIT frame counter (consistent across all tables)
                m_triangleTopology ? (long)m_triangleTopology->getNbTriangles() : (long)m_numTriangles,
                m_triangleTopology ? (long)m_triangleTopology->getNbPoints() : (long)m_numVertices,
                m_triangleTopology ? (long)m_triangleTopology->getNbEdges() : 0);
        // [WALL-METER] close the frame: our AnimateEnd wall + this frame's
        // addForce walls = the total wall OUR plugin added to this simulated
        // frame. Runs EVERY frame (the AnimateEnd branch never early-returns).
        {
            const double aeMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count() - aeEnter;
            g_prodFrameAccumMs += aeMs;
            if (aeMs > g_prodAEWorstMs)
            {
                g_prodAEWorstMs = aeMs;
                g_prodAEWorstNo = (long)m_framesRun;
            }
            if (g_prodFrameAccumMs > g_prodFrameWorstMs)
            {
                g_prodFrameWorstMs = g_prodFrameAccumMs;
                g_prodFrameWorstNo = (long)m_framesRun;
            }
            g_prodFrameTotalMs += g_prodFrameAccumMs;
            ++g_prodFrameCount;
            g_prodFrameWalls.push_back(g_prodFrameAccumMs);
            g_prodFrameAccumMs = 0.0;
        }
    }

    this->Inherit1::handleEvent(event);
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::addForce(const core::MechanicalParams* mparams,
                                              DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v)
{
    // STAGE-AUDIT frame budget: our whole addForce + the gap since the previous
    // AnimateEnd exit (the other components addForce - dominated by the FEM -
    // plus the frame setup).
    // FRAME-BUDGET TILING: every accounting boundary updates auditTLastPoint,
    // and each component measures the span since the PREVIOUS boundary. The
    // four components therefore tile the period [prev AnimateEnd exit -> this
    // AnimateEnd exit] with no gaps and no overlaps, whatever the number of
    // addForce invocations per period. The pendings merge into the completed
    // sums when the period closes (our AnimateEnd exit); a mid-period table
    // then shows whole completed periods only and the identity
    //   pre-addForce + addForce + solve+others + AnimateEnd == frame total
    // holds at EVERY print.
    const double afEnter = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (m_buffers.auditActive && m_buffers.auditHasPrev)
        m_buffers.pendPreAddForce += afEnter - m_buffers.auditTLastPoint;
    m_buffers.auditTLastPoint = afEnter;

    {
        const double dp0 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        addForceImpl(mparams, f, x, v);
        const double dp1 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        // [WALL-METER] whole-addForce wall into the per-frame accumulator
        // (always-on, audit-independent; the audit's pendAddForce keeps its
        // own books).
        g_prodFrameAccumMs += dp1 - dp0;
        if (dp1 - dp0 > g_prodAFWorstMs)
        {
            g_prodAFWorstMs = dp1 - dp0;
            g_prodAFWorstNo = (long)m_framesRun;
        }
        // [WALL-METER] named section so the avg/worst table can split the
        // FULL-FRAME wall into addForce vs AnimateEnd, and addForce itself
        // into detect (runGPUPhase1's sections) vs the ~0.55 ms/frame
        // non-detect residue.
        tearing_profile::add("cpu.addForce.total", dp1 - dp0);
        if (m_buffers.auditActive)
        {
            // PENDING: merged into the completed sums when THIS period closes
            // (our AnimateEnd exit). Gated on auditHasPrev so the first,
            // unanchored period contributes nothing.
            if (m_buffers.auditHasPrev)
                m_buffers.pendAddForce += dp1 - dp0;
            m_buffers.auditTLastPoint = dp1;
            // SOLVE+OTHERS starts at OUR ADDFORCE EXIT (see the AnimateEnd entry).
            m_buffers.auditTAddForceExit = dp1;
        }
    }
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::addForceImpl(const core::MechanicalParams* /*mparams*/,
                                             DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v)
{
    // [diagnostic removed during split-point debugging — the split + degenerate
    // cleanup is now stable, no NaN, verified batch+GUI]

    if (!enableTearing.getValue())
        return;

    ++m_framesSinceTear;   // the tear-open tracker's dt (printed at +1/+10/+50/+200)

    // WEDGE FIX: sync the position's HOST copy on the animation side, at the END
    // of handleEvent(AnimateEndEvent) - after the solve, before the next GL paint.
    // CudaVisualModel::internalDraw reads the host positions during the GL paint -
    // if the host copy is stale (the solver writes positions on the device), the
    // draw issues a blocking D2H cudaMemcpy INTERLEAVED WITH THE GL context. That
    // CUDA-under-GL combination is exactly where the rare, non-deterministic
    // whole-app wedge (the "everything vanishes" freeze) was traced on this WDDM
    // machine: batch runs (no GL) never wedge, GUI runs always eventually do, and
    // the freeze always lands in the render phase. An earlier version synced HERE
    // (before the solver) - but the solver re-stales the copy right after, so that
    // sync never actually protected the render; the sync lives at AnimateEnd now.
    // With the host copy synced there, the draw's hostRead() is a NO-OP - together
    // with computeNormals="false" there is no CUDA traffic in the render path.

    // Optional bound on the number of tear events (bounds the cut; used by the
    // knife demo so the block doesn't get destroyed by endless re-seeding).
    if (maxTearFrames.getValue() > 0 && m_tearCount >= maxTearFrames.getValue())
        return;

    // THEIR d_nbFractureMax: stop after N SUCCESSFUL fractures (an incise that
    // fails does not increment m_fractureSuccess - their semantics). Active
    // only when the official attribute is present in the scene; otherwise the
    // certified legacy bound (maxTearFrames above) is the only gate.
    if (m_effNbFractureMax > 0 && m_fractureSuccess >= m_effNbFractureMax)
        return;

    // GENERIC TEAR-FREEZE (tool-agnostic): stop tearing once the scene's tool
    // interaction is over (see the tearFreezeTime Data doc). Letting the
    // stress-driven tear continue into the post-cut phase re-seeds a tear EVERY
    // frame at the crack front / oscillating sheet - the measured cascade removes
    // half the block in ~55 frames while the positions diverge exponentially
    // (1e6 -> 1e12: a numerical blow-up, not physics).
    if (tearFreezeTime.getValue() > 0.0f
        && this->getContext()->getTime() > (SReal)tearFreezeTime.getValue())
        return;

    runGPUPhase1(x, v);
}


template <class DataTypes>
void CudaTearingEngine<DataTypes>::printProfile()
{
    std::cout << "\n========== GPU K1-K5 PROFILE ==========\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "K1 (principal stress):   " << m_buffers.gpu_k1_ms << " ms\n"
              << "K2 (threshold+argmax):   " << m_buffers.gpu_k2_ms << " ms\n"
              << "K3 (vertex scores):      " << m_buffers.gpu_k3_ms << " ms\n"
              << "K4+K5 (pick+dir):        " << m_buffers.gpu_k4_ms
              << " ms  (HOST code now - the <<<1,1>>> kernel was 121x slower than the host equivalent)\n";
    if (scoreSingleThread.getValue())
        std::cout << "K3seq (verify, 1 thread): " << m_buffers.gpu_k3seq_ms << " ms\n"
                  << "K3verify overhead:        " << m_buffers.k3verify_ms << " ms"
                  << " (frames=" << m_buffers.k3verifyFrames
                  << " bitDiffs=" << m_buffers.k3verifyBitDiffs
                  << " refDiffs=" << m_buffers.k3verifyRefDiffs << ")\n";
    std::cout << "GPU K1-K5 total:         " << m_buffers.gpu_total_ms << " ms\n"
              << "GPU relief cut:          " << m_buffers.gpu_cut_ms << " ms (removed "
              << m_profile.gpu_removed << ")\n"
              << "Transport D2H (syncs):   " << m_buffers.transport_d2h_ms << " ms\n"
              << "Transport H2D (uploads): " << m_buffers.transport_h2d_ms << " ms\n"
              << "Tearing: " << (m_profile.tearingOccurred ? "YES" : "NO")
              << " (Tri: " << m_profile.triangleIndexToBreak
              << ", Vert: " << m_profile.vertexIndexToBreak << ")\n"
              << "=====================================\n\n";
    // STAGE-VERIFY: every gate with BOTH a host reference and a device
    // implementation, accumulated over the whole run. A mismatch latches that
    // stage's permanent host fallback, so a wrong result cannot ship silently.
    printStageVerifyReport();
}

template <class DataTypes>
void CudaTearingEngine<DataTypes>::draw(const sofa::core::visual::VisualParams* vparams)
{
    // CRACK-PATH OVERLAY (showFracturePath): the official BaseTearingEngine::draw
    // d_showFracturePath semantics, same colors - the twin of the wrapper's
    // overlay (official/OfficialTearingRegistration.cpp). Green X = the bounded
    // crack [Pa - L*dir, Pa + L*dir] (their computeEndPoints rule), short green
    // line = the fracture direction actually used, red spheres = the incise's
    // inserted points at their CURRENT positions, dark line = the actual cut.
    // With officialDirection the drawn X is IDENTICAL to the official side's;
    // the overlay makes the tear visible in the GUI regardless of its
    // (sub-pixel) elastic opening.
    // THEIR d_showTearableCandidates: draw the tearable candidate triangles
    // (the triangleIdsOverThreshold set captured at the last candidate frame)
    // as yellow wireframes - their BaseTearingEngine::draw draws the same set.
    if (showTearableCandidates.getValue() && vparams != nullptr
        && m_triangleTopology && !triangleIdsOverThreshold.getValue().empty())
    {
        const VecCoord& xc = this->getMState()->read(core::vec_id::read_access::position)->getValue();
        const auto& tris = m_triangleTopology->getTriangles();
        std::vector<sofa::type::Vec3> cp;
        for (int t : triangleIdsOverThreshold.getValue())
        {
            if (t < 0 || (std::size_t)t >= tris.size()) continue;
            const auto& tri = tris[(std::size_t)t];
            for (int c = 0; c < 3; ++c)
            {
                const std::size_t a = (std::size_t)tri[c], b = (std::size_t)tri[(c + 1) % 3];
                if (a >= xc.size() || b >= xc.size()) continue;
                cp.push_back(sofa::type::Vec3((float)xc[a][0], (float)xc[a][1], (float)xc[a][2]));
                cp.push_back(sofa::type::Vec3((float)xc[b][0], (float)xc[b][1], (float)xc[b][2]));
            }
        }
        if (!cp.empty())
            vparams->drawTool()->drawLines(cp, 1, sofa::type::RGBAColor(1, 1, 0, 1));
    }
    if (!showFracturePath.getValue() || vparams == nullptr) return;
    if (!m_tearDrawValid || m_drawSeedIdx < 0) return;   // nothing torn yet
    const VecCoord& x = this->getMState()->read(core::vec_id::read_access::position)->getValue();
    if ((std::size_t)m_drawSeedIdx >= x.size()) return;
    const auto stateLifeCycle = vparams->drawTool()->makeStateLifeCycle();
    // Pa = the CURRENT position of the tear's seed vertex (follows the sheet,
    // exactly like their x[m_maxStressVertexIndex])
    const sofa::type::Vec3 pa((float)x[(std::size_t)m_drawSeedIdx][0],
                              (float)x[(std::size_t)m_drawSeedIdx][1],
                              (float)x[(std::size_t)m_drawSeedIdx][2]);
    sofa::type::Vec3 dir(m_drawDir[0], m_drawDir[1], m_drawDir[2]);
    const float dn = dir.norm();
    if (dn > 1e-12f) dir /= dn;
    // green X: the bounded crack [Pa - L*dir, Pa + L*dir]
    const float L = m_drawHalfLen;
    std::vector<sofa::type::Vec3> xp;
    xp.push_back(pa - L * dir);
    xp.push_back(pa);
    xp.push_back(pa);
    xp.push_back(pa + L * dir);
    vparams->drawTool()->drawPoints(xp, 10, sofa::type::RGBAColor(0, 1, 0, 1));
    vparams->drawTool()->drawLines(xp, 1, sofa::type::RGBAColor(0.2, 1, 0, 1));
    // short direction arrow at the crack (the fracture direction actually used)
    // - kept SHORT so the overlay reads as a direction marker at the tear
    std::vector<sofa::type::Vec3> dp;
    dp.push_back(pa);
    dp.push_back(pa + 2.5f * dir);
    vparams->drawTool()->drawPoints(dp, 10, sofa::type::RGBAColor(0, 1, 0.4, 1));
    vparams->drawTool()->drawLines(dp, 1, sofa::type::RGBAColor(0, 1, 0.8, 1));
    // red spheres: the incise's inserted points at their current positions
    if (!m_openPairs.empty())
    {
        std::vector<sofa::type::Vec3> np;
        for (const auto& pr : m_openPairs)
            if (pr.first >= 0 && (std::size_t)pr.first < x.size())
                np.push_back(sofa::type::Vec3((float)x[(std::size_t)pr.first][0],
                                              (float)x[(std::size_t)pr.first][1],
                                              (float)x[(std::size_t)pr.first][2]));
        if (!np.empty())
            vparams->drawTool()->drawSpheres(np, 0.12, sofa::type::RGBAColor::red());
    }
    // THE ACTUAL CUT HISTORY. drawLines consumes endpoint pairs (GL_LINES),
    // not a connected line strip. Expand each ordered incision chain into
    // consecutive endpoint pairs and retain all previous cuts; the former
    // implementation passed the point list directly and showed only isolated
    // dots/alternate segments, then discarded all but the latest tear.
    if (!m_crackPointChains.empty())
    {
        std::vector<sofa::type::Vec3> cp;
        for (const auto& path : m_crackPointChains)
        {
            for (std::size_t i = 1; i < path.size(); ++i)
            {
                const int ia = path[i - 1];
                const int ib = path[i];
                if (ia < 0 || ib < 0 || (std::size_t)ia >= x.size() || (std::size_t)ib >= x.size())
                    continue;
                // Lift the overlay a tiny amount toward the current camera to
                // keep it legible on coincident, still-closed crack faces.
                cp.emplace_back((float)x[(std::size_t)ia][0], (float)x[(std::size_t)ia][1],
                                (float)x[(std::size_t)ia][2] + 0.005f);
                cp.emplace_back((float)x[(std::size_t)ib][0], (float)x[(std::size_t)ib][1],
                                (float)x[(std::size_t)ib][2] + 0.005f);
            }
        }
        if (cp.size() >= 2)
        {
            vparams->drawTool()->drawLines(cp, 4, sofa::type::RGBAColor(0.05f, 0.05f, 0.05f, 1));
            vparams->drawTool()->drawPoints(cp, 6, sofa::type::RGBAColor(0.05f, 0.05f, 0.05f, 1));
        }
    }
}

} // namespace sofa::component::solidmechanics::fem::elastic
