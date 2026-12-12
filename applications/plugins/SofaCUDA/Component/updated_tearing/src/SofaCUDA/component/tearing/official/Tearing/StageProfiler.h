/******************************************************************************
 * StageProfiler.h — PROFILING INSTRUMENTATION ONLY.                          *
 *                                                                            *
 * This header is the ONE deliberate non-verbatim addition to the official    *
 * InfinyTech3D source folder (besides tearing24compat.h). It adds ZERO        *
 * behavior change: pure chrono brackets + static accumulators used to time   *
 * the official CPU pipeline's individual stages, for the per-stage           *
 * CPU-vs-GPU comparison. To restore pristine v25.12: remove this file and    *
 * every block marked "[STAGE-PROFILER]" in BaseTearingEngine.inl,            *
 * TearingEngine.inl and TearingAlgorithms.inl.                               *
 *                                                                            *
 * Stage indices:                                                             *
 *   0 = their stage 1: updateTriangleInformation (per-triangle stress)       *
 *   1 = their stage 2: triangleOverThresholdPrincipalStress (threshold)      *
 *   2 = their stage 3: fracture-seed selection (Pa + max-stress triangle)    *
 *          + the fracture direction. In the COMPARISON scenes the wrapper's  *
 *          algoFracturePath replacement performs this per candidate frame    *
 *          (bracketed there) - the same trigger as our engine's pick.        *
 *   3 = their stage 4: the crack endpoints (the fractureMaxLength bound,     *
 *          their computeEndPoints semantics) - bracketed in the wrapper's    *
 *          clean replication.                                                *
 *   4 = their stage 5: the two computeSegmentMeshIntersection march legs     *
 *          (in the comparison scenes: bracketed in the wrapper's replication)*
 *   5 = their stage 6: pathAdaptationObject + the first/last-edge fixups     *
 *          (in the comparison scenes: the replication's crossed-edge chain)  *
 *   6 = their stage 7: splitting (SplitAlongPath) - NOT part of either       *
 *          pipeline in the comparison scenes (their split is the found bug   *
 *          the wrapper replaces; ours is the direct-incise architecture)     *
 *   7 = their stage 8: InciseAlongEdgeList                                   *
 ******************************************************************************/
#pragma once

#include <chrono>
#include <cstdio>

namespace tearing_cpu_stageprofiler
{

struct StageAccum
{
    double totalMs = 0.0;
    double maxMs   = 0.0;   // worst single invocation seen (per-call cost ceiling)
    long   calls   = 0;
    void add(double ms) { totalMs += ms; if (ms > maxMs) maxMs = ms; ++calls; }
};

inline StageAccum& stage(int i)
{
    static StageAccum s[8];
    return s[i];
}

// The march's per-iteration counter: incremented inside
// computeSegmentMeshIntersection's while-loop; per-iteration cost =
// stage(4).totalMs / marchIters().  [STAGE-PROFILER]
inline long& marchIters()
{
    static long c = 0;
    return c;
}

// [STAGE-PROFILER] march SUB-STAGE timers: where one loop iteration's time
// goes. Sub 0 = the geometric solve (the computeIntersectionsLineTriangle
// call only); 1 = the container hop (getTriangleInDirection in the vertex
// case, getEdgeIndex + getTrianglesAroundEdge in the edge case); 2 = the
// visited-triangle linear scan; 3 = the chain assembly (the SECOND
// getEdgeIndex + getEdge + the edges_list/coordsEdge_list push_backs,
// including the border-exit block). The residual (stage 4 total minus the
// sum of the subs) is the machinery OUTSIDE the brackets: the three scratch
// vector ctor/dtor cycles, the candidate pick, the endPoint check and the
// m_fracturePath push_back. NOTE: each bracket costs ~25 ns (steady_clock);
// ~8 calls/iteration = ~0.9% overhead at the 22.4 us/step regime (80K),
// ~25% inflation at the 0.75 us/step regime - read the small-mesh subs as
// upper bounds.  [STAGE-PROFILER]
inline double& marchSub(int k)
{
    static double t[4] = { 0.0, 0.0, 0.0, 0.0 };
    return t[k];
}

inline void resetTotals()
{
    // FRESH RUN (scene reload): zero every stage accumulator + the march
    // iteration counter, so the next run's comparison tables start clean
    // (called from the CudaTearingEngine constructor, alongside the other
    // shared registries' resets).
    for (int i = 0; i < 8; ++i) { stage(i).totalMs = 0.0; stage(i).maxMs = 0.0; stage(i).calls = 0; }
    marchIters() = 0;
    for (int k = 0; k < 4; ++k) marchSub(k) = 0.0;   // [STAGE-PROFILER] march sub-stages
}

inline void printTotals()
{
    static const char* names[8] = {
        "their stage 1: updateTriangleInformation (per-triangle stress)",
        "their stage 2: threshold filter",
        "their stage 3: seed selection + fracture direction",
        "their stage 4: crack endpoints (fractureMaxLength bound)",
        "their stage 5: march (2x computeSegmentMeshIntersection)",
        "their stage 6: path adaptation (crossed-edge chain)",
        "their stage 7: splitting (SplitAlongPath) - not run in comparison scenes",
        "their stage 8: InciseAlongEdgeList",
    };
    printf("\n----- OFFICIAL CPU PIPELINE, PER-STAGE TOTALS (chrono, this process) -----\n");
    for (int i = 0; i < 8; ++i)
    {
        const StageAccum& a = stage(i);
        if (a.calls == 0) continue;
        printf("  %-62s total %10.3f ms   calls %6ld   avg %8.4f ms   worst %8.4f ms\n",
               names[i], a.totalMs, a.calls, a.totalMs / (double)a.calls, a.maxMs);
    }
    if (stage(4).calls > 0 && marchIters() > 0)
    {
        printf("  %-62s %10ld iterations   per-iteration %8.4f ms (march loop body)\n",
               "march loop iterations", marchIters(),
               stage(4).totalMs / (double)marchIters());
        // [STAGE-PROFILER] march sub-stages: where the iteration time goes
        static const char* subNames[4] = {
            "march sub 0: geometric solve (computeIntersectionsLineTriangle)",
            "march sub 1: container hop (getTriangleInDirection / getEdgeIndex+getTrianglesAroundEdge)",
            "march sub 2: visited-triangle linear scan",
            "march sub 3: chain assembly (2nd getEdgeIndex + getEdge + push_backs)",
        };
        double subSum = 0.0;
        for (int k = 0; k < 4; ++k) subSum += marchSub(k);
        for (int k = 0; k < 4; ++k)
        {
            if (marchSub(k) <= 0.0) continue;
            printf("  %-62s total %10.3f ms   per-iter %8.4f ms   %5.1f%% of stage 5\n",
                   subNames[k], marchSub(k),
                   marchSub(k) / (double)marchIters(),
                   100.0 * marchSub(k) / stage(4).totalMs);
        }
        const double residual = stage(4).totalMs - subSum;
        if (residual > 0.0)
            printf("  %-62s total %10.3f ms   per-iter %8.4f ms   %5.1f%% of stage 5\n",
                   "march residual: scratch-vector ctors/dtor + pick + endPoint + fracturePath",
                   residual, residual / (double)marchIters(), 100.0 * residual / stage(4).totalMs);
    }
    printf("---------------------------------------------------------------------------\n");
    fflush(stdout);
}

} // namespace tearing_cpu_stageprofiler
