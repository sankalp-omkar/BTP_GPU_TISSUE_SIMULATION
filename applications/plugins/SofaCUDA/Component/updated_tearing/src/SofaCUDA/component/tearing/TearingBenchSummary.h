/******************************************************************************
 *                 SOFA, Simulation Open-Framework Architecture                *
 *                                                                              *
 * Plugin-wide CPU-vs-GPU tearing summary accumulators. Both engines (the       *
 * official InfinyTech3D CPU baseline and our CudaTearingEngine) record their   *
 * per-run totals here while the simulation runs; the FIRST engine destructor   *
 * to fire at teardown prints the combined comparison table (one-shot flag).    *
 *                                                                              *
 * Single-definition note: the totals live in a function-local static of an     *
 * inline function, which the ODR guarantees is ONE object across all          *
 * translation units - the same safety pattern as the FEM stress-pointer        *
 * registry, avoiding the multi-TU static-init ODR landmine.                    *
 ******************************************************************************/
#pragma once

#include <cstddef>
#include <cstdlib>
// The official engine's per-stage accumulators - the CPU detect row below
// reports the stage-sum view next to the engine wall (both normalized per
// DETECTION frame). The official include dir is a target include dir for all
// TUs (CMakeLists) and a cuda_include_directories entry for nvcc.
#include <Tearing/StageProfiler.h>

namespace sofa
{
namespace component
{
namespace tearing
{

struct TearingBenchTotals
{
    // ---- CPU baseline: the official InfinyTech3D TearingEngine (verbatim v25.12) ----
    long   officialFrames     = 0;  // AnimateEnd invocations = frames simulated
    long   officialFractures  = 0;  // algoFracturePath invocations = their fracture events
    double officialStages13Ms = 0.0; // their stages 1-3: stress update + threshold + vertex select
    double officialStages49Ms = 0.0; // their stages 4-9: endpoints + march + path adapt + split + incise

    // ---- GPU engine: our CudaTearingEngine ----
    long   gpuFrames          = 0;  // runGPUPhase1 invocations = frames the GPU pipeline ran
    long   gpuTears           = 0;  // tear events (walk + removal/split)
    long   gpuWalks           = 0;  // crack-walk INVOCATIONS (one per candidate frame;
                                   // a tear's walk count can exceed its tear count)
    double gpuKernelsMs       = 0.0; // K1-K5a total (stress + argmax + scores + pick + direction)
    double gpuWalkMs          = 0.0; // the crack walk total (1 GPU thread, sequential march)
    double gpuSplitMs         = 0.0; // the host-side split/incise + FEM rebuild total

    // ---- stage 1/2 A/B verification (bit-exact, default table) ----
    // Stage 1 = their updateTriangleInformation: the per-triangle max principal
    // stress and the principal direction, compared BIT-EXACT against a host
    // eigensolve on the SAME TriangleState input (no tolerance - a float bit
    // difference is a divergence). Stage 2 = their
    // triangleOverThresholdPrincipalStress: the selected max-stress triangle
    // index, compared bit-exact. Both are accumulated by
    // runTearingStageAudit, which is DEFAULT-ON, and printed as rows of the
    // engine's [STAGE-VERIFY] table. -1 = never compared (a 0-check row means
    // the audit did not run).
    long   stage1Checked    = 0;   // triangles compared (max stress)
    long   stage1Mismatched = 0;   // triangles whose max stress differs in ANY bit
    long   stage1DirChecked = 0;   // triangles compared (principal direction)
    long   stage1DirMismatched = 0;
    long   stage2Checked    = 0;   // frames whose argmax triangle was compared
    long   stage2Mismatched = 0;   // frames whose argmax triangle differs
    bool   stage1Latched    = false;
    bool   stage2Latched    = false;
    // ---- THEIR STAGES 4/5: the triangles-to-ignore set ----
    // Compared bit-for-bit per triangle (the flag array), accumulated by the
    // engine's host twin + the device kernel, printed as a [STAGE-VERIFY] row.
    // Only step (1) of their two-step construction is ported (see the kernel's
    // note): the fixed-constraint vertices. Step (2) needs the T-junction list,
    // which their `splitting` stage produces and ours does not run yet.
    long   stage45Checked    = 0;
    long   stage45Mismatched = 0;
    long   stage45FixedVerts = 0;  // the constraint vertex count this run
    long   stage45IgnoredTris = 0; // the non-empty flag count this run
    bool   stage45Latched    = false;
    long   stage45SeedInSet = 0;   // frames whose candidate seed triangle was in the ignore set
    bool   stage45Disabled  = false; // this scene runs with ignoreTriangles=false: the
                                     // official's d_trianglesToIgnore is the EMPTY list and
                                     // computeTriangleToSkip never runs (doUpdate L168-191),
                                     // so the A/B is not applicable (not "diverged").
    // ---- THEIR STAGE 5: processTjunctionTriangle (admission rule) ----
    // The T-junction list is PRODUCED from our own incise's reachBorder
    // (see the engine's m_TjunctionTris) and the admission rule is theirs
    // (L430-444). A/B row: matched = frames whose ignore set equals a host twin
    // of the rule recomputed from the same recorded list.
    long   stage5Checked     = 0;
    long   stage5Mismatched  = 0;
    long   stage5Match       = 0;   // the admitted count on the last matching frame
    long   stage5TriRecorded = 0;   // T-junctions recorded so far (this run)
    long   stage5SkipSize    = 0;   // the current ignore-set size (this run)

    // ---- adjacency cache A/B (edge-neighbour table: fast path vs map path) ----
    // Accumulated where the A/B runs (CudaTearingEngine.h, after the fast
    // neighbourhood build): one check per topology change. Printed as the
    // "adjacency cache" row of the [STAGE-VERIFY] table.
    long   adjChecked    = 0;
    long   adjMismatched = 0;
    bool   adjLatched    = false;

    // ---- march-chain A/B availability ----
    // True when the host-march reference was requested but refused because this
    // build's host march is the FLOAT replica (Real==double): it cannot referee
    // the double device walk. See tearingHostMarchGate.
    bool   marchRefUnavailable = false;

    // ---- THEIR STAGE 11: pathAdaptationObject ----
    // The A/B that says whether our edge-only chain (stage 6) is the EDGE-only
    // sub-case of their topo path. Run inside literalOfficialFracture(), the
    // only place both sides are computable on the same frame. matched = the
    // EDGE entries that agreed; mismatched = tears whose EDGE sequence differs
    // from theirs in order or identity.
    long   stage11Checked    = 0;
    long   stage11Mismatched = 0;
    long   stage11Match      = 0;   // agreeing EDGE entries (all tears)
    long   stage11TheirEdges = 0;   // their EDGE entries (all tears)
    long   stage11OurEdges   = 0;   // our chain edges (all tears)
    bool   tablePrinted       = false; // one-shot: the first destructor prints the table
};

/// The single shared totals object (one per process, all TUs).
inline TearingBenchTotals& tearingBenchTotals()
{
    static TearingBenchTotals t;
    return t;
}

/// Zero every counter for a FRESH RUN (scene load / reload). tablePrinted is
/// cleared so the new run's teardown can print again. Called from the engine
/// constructor: at that point no frame of the new scene has run, and in
/// comparison scenes both engines construct during the same load - without
/// this, a GUI scene reload mixes the previous run's totals into the new
/// run's tables (measured: "frame 0" next to "CPU plugin: 631 frames").
inline void resetTearingBenchTotalsForNewRun()
{
    TearingBenchTotals& T = tearingBenchTotals();
    T.officialFrames = 0; T.officialFractures = 0;
    T.officialStages13Ms = 0.0; T.officialStages49Ms = 0.0;
    T.gpuFrames = 0; T.gpuTears = 0; T.gpuWalks = 0;
    T.gpuKernelsMs = 0.0; T.gpuWalkMs = 0.0; T.gpuSplitMs = 0.0;
    T.stage1Checked = 0; T.stage1Mismatched = 0;
    T.stage1DirChecked = 0; T.stage1DirMismatched = 0;
    T.stage2Checked = 0; T.stage2Mismatched = 0;
    T.stage1Latched = false; T.stage2Latched = false;
    T.stage45Checked = 0; T.stage45Mismatched = 0;
    T.stage45Latched = false; T.stage45SeedInSet = 0; T.stage45Disabled = false;
    T.stage5Checked = 0; T.stage5Mismatched = 0; T.stage5Match = 0;
    T.stage5TriRecorded = 0; T.stage5SkipSize = 0;
    T.adjChecked = 0; T.adjMismatched = 0; T.adjLatched = false;
    T.marchRefUnavailable = false;
    T.stage11Checked = 0; T.stage11Mismatched = 0;
    T.stage11Match = 0; T.stage11TheirEdges = 0; T.stage11OurEdges = 0;
    T.tablePrinted = false;
}

/// Print the combined CPU-vs-GPU comparison table exactly once per process
/// (the first engine destructor to fire wins; the totals are complete by then
/// because the simulation has already ended). Rows with zero frames (an engine
/// that never ran in this process) are omitted.
inline void printTearingBenchTable(const char* triggeredBy)
{
    TearingBenchTotals& T = tearingBenchTotals();
    if (T.tablePrinted)
        return;
    T.tablePrinted = true;

    printf("\n================================================================================\n");
    printf(" CPU vs GPU TEARING COMPARISON (this process; printed at teardown via %s)\n", triggeredBy);
    printf("================================================================================\n");
    if (T.officialFrames > 0)
    {
        // The official side's DETECTION frames = its stage-1 call count (both
        // engines freeze their detection at the tear; the simulated-frame count
        // keeps rising and would dilute the averages - measured 220 vs 86).
        const auto& p0 = tearing_cpu_stageprofiler::stage(0);
        const long detF = p0.calls > 0 ? p0.calls : 1;
        printf(" CPU BASELINE = official InfinyTech3D TearingEngine (verbatim v25.12 source, Vec3d)\n");
        printf("   frames simulated: %ld (detection ran %ld) | fracture events: %ld\n",
               T.officialFrames, p0.calls, T.officialFractures);
        printf("   detect  (stress update + threshold + vertex select) - the stage-sum view\n");
        printf("           total %10.3f ms   avg %8.4f ms/detection-frame\n",
               (tearing_cpu_stageprofiler::stage(0).totalMs + tearing_cpu_stageprofiler::stage(1).totalMs
                + tearing_cpu_stageprofiler::stage(2).totalMs),
               (tearing_cpu_stageprofiler::stage(0).totalMs + tearing_cpu_stageprofiler::stage(1).totalMs
                + tearing_cpu_stageprofiler::stage(2).totalMs) / (double)detF);
        printf("           (the engine WALL incl. unbracketed per-frame work: %10.3f ms)\n", T.officialStages13Ms);
        if (T.officialFractures > 0)
        {
            printf("   fracture (endpoints + march + path adapt + SplitAlongPath + InciseAlongEdgeList)\n");
            printf("           total %10.3f ms   avg %8.4f ms/fracture\n",
                   T.officialStages49Ms, T.officialStages49Ms / (double)T.officialFractures);
        }
        printf("----------------------------------------------------------------------------------------------\n");
    }
    if (T.gpuFrames > 0)
    {
        printf(" GPU ENGINE   = our CudaTearingEngine (device detection + 1-thread crack walk)\n");
        printf("   frames simulated: %ld | tear events: %ld\n", T.gpuFrames, T.gpuTears);
        printf("   detect  (stress + threshold + scores + pick + direction, on device;\n");
        printf("            phase wall incl. the kernels' readback sync, audit excluded)\n");
        printf("           total %10.3f ms   avg %8.4f ms/frame\n",
               T.gpuKernelsMs, T.gpuKernelsMs / (double)T.gpuFrames);
        printf("   crack march (1-thread walk kernel; %ld walk invocations)\n", T.gpuWalks);
        printf("           total %10.3f ms   avg %8.4f ms/walk\n",
               T.gpuWalkMs, (T.gpuWalks > 0) ? T.gpuWalkMs / (double)T.gpuWalks : 0.0);
        printf("   fracture (chain + incise + FEM reinit + visual, SOFA API on host;\n");
        printf("            the deferred-split wall, rebuild included)\n");
        printf("           total %10.3f ms\n", T.gpuSplitMs);
    }
    printf("================================================================================\n");
    fflush(stdout);
    // NO counter reset here: destruction order between engines is
    // scene-dependent (in comparison scenes the official wrapper's destructor
    // may fire before ours), and a reset inside the print would race with the
    // other engine's forced audit summary. The FRESH-RUN reset lives in the
    // CudaTearingEngine constructor (resetTearingBenchTotalsForNewRun) - every
    // new run constructs engines, which guarantees clean counters.
}

/// Rolling one-line progress summary (NOT one-shot): called every 100 frames
/// by each engine so the accumulated numbers survive even an exit-time heap
/// corruption that eats the final table (the documented 0xC0000374 with the
/// official fracture path).
///
/// TERMINAL DISCIPLINE: silent unless SOFA_TEARING_VERBOSE=1. The per-10 s
/// STAGE-AUDIT table is the user-facing cumulative log; this line is the
/// deep-debug breadcrumb (it duplicates the same totals).
inline void printTearingBenchProgress()
{
    static const char* vEnv = getenv("SOFA_TEARING_VERBOSE");
    if (!vEnv || !vEnv[0]) return;
    TearingBenchTotals& T = tearingBenchTotals();
    if (T.officialFrames > 0)
        printf("[bench %3ldf] CPU(official): detect %8.3f ms | fracture %8.3f ms (%ld fractures) | GPU(ours): detect %8.3f ms | walk %7.3f ms | split %7.3f ms (%ld tears)\n",
               T.officialFrames, T.officialStages13Ms, T.officialStages49Ms, T.officialFractures,
               T.gpuKernelsMs, T.gpuWalkMs, T.gpuSplitMs, T.gpuTears);
    else if (T.gpuFrames > 0)
        printf("[bench %3ldf] GPU(ours): detect %8.3f ms (avg %.4f ms/frame) | walk %7.3f ms | split %7.3f ms (%ld tears)\n",
               T.gpuFrames, T.gpuKernelsMs, T.gpuKernelsMs / (double)T.gpuFrames,
               T.gpuWalkMs, T.gpuSplitMs, T.gpuTears);
    fflush(stdout);
}

// ============================================================================
// THE OFFICIAL TEAR CAPTURE (officialDirection comparison mode)
// Per-frame snapshot of the OFFICIAL InfinyTech3D engine's fracture-seed data,
// published by the instrumented wrapper (OfficialTearingRegistration.cpp) at
// every AnimateEnd and consumed by CudaTearingEngine (officialDirection=true).
//
// WHY IT EXISTS: the optim FEM (our GPU stress source) and the official
// TriangularFEMForceField (their stress source) integrate structurally
// different stress measures, and at the comparison scene's stress scale
// (~1e-3 strains) the principal DIRECTION is ill-conditioned: sub-percent
// deformation differences between the two sheets (float-vs-double CG, the
// deformed-vs-rest-geometry stiffness) rotate it by tens of degrees. Both
// engines DO agree on the seed (same triangle, same vertex, same frame -
// measured 3/3 runs), so the one stage that cannot be replicated from our
// own state is the direction. In officialDirection mode the GPU engine takes
// THE OFFICIAL ENGINE'S fracture direction from this capture (same frame,
// same seed triangle) and runs ITS OWN march + chain + incise with it, which
// makes the two tears identical. Everything else stays ours.
// ============================================================================
struct OfficialTearCapture
{
    bool  valid = false;            // a max-stress seed existed this frame
    long  frame = -1;               // the official engine's frame counter at capture
    int   seedTri = -1;             // their max-stress triangle index
    int   seedVert = -1;            // their max-stress vertex index
    float centroid[3] = {0,0,0};    // their seed-triangle centroid (their march start)
    float pa[3] = {0,0,0};          // their max-stress vertex position (their bound center)
    float paRest[3] = {0,0,0};      // their max-stress vertex REST position - lets the
                                    // GPU twin translate the march start exactly across
                                    // the twins' +12 offset: ourStart = our x0[seed] +
                                    // (pa - paRest), valid because the twins share the
                                    // force law and hence the same deformation field
    float dir[3] = {0,0,0};         // their fracture direction: cross(n, evGlobal) (|n| scale)
    std::vector<int> chainEdges;    // their FINAL incised chain (the edges that
                                    // survived their prefix-retry). The twins share
                                    // the grid edge numbering, so these IDs are the
                                    // GPU sheet's too - incising this exact chain
                                    // guarantees the identical cut (the GPU's own
                                    // re-march starts vertex-exact and is degenerate)
    int   newPts = 0;               // their incise's new-point count (the topology-
                                    // change size) - the GPU engine's tear-verify
                                    // compares its own ionPts count against it
    float openMean = -1.0f;         // their mean crack-pair opening at the last
                                    // report dt ([tear-open] report) - the GPU
                                    // engine compares its own opening at the same
                                    // dt: the physical STATE equality of the twins
    long  openDt = -1;              // the dt of that report (1/10/50/200/1000)
};

/// The single shared capture object (one per process, all TUs - the same
/// function-local-static ODR pattern as tearingBenchTotals above).
inline OfficialTearCapture& officialTearCapture()
{
    static OfficialTearCapture c;
    return c;
}

} // namespace tearing
} // namespace component
} // namespace sofa
