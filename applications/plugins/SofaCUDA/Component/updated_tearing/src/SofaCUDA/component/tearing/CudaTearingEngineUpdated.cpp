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

#include "CudaTearingEngineUpdated.h"
#include "SpringBindFlag.h"
#include "TearingProfile.h"
#include <cstdio>
#include <cstdlib>
#include <iostream>
// tearing_cpu::buildTriangleAdjacency + computeSegmentMeshIntersection (the host
// line-march used by the GPU inciseOnly path) live in this header.
#include "CpuTearingReference.h"
#include "TearingBenchSummary.h"
#include <Tearing/StageProfiler.h>   // resetTotals() at construction (fresh-run registries)
#include <Tearing/TearingAlgorithms.h>   // [STAGE-11 TEST] the REAL official pathAdaptationObject (stage11SelfTest)
#include <sofa/geometry/Triangle.h>   // [MASS-REINIT] the mass recompute's area
// [MASS-REINIT] MUST precede DiagonalMass.h/.inl: CudaDiagonalMass.h declares the
// specialization that makes MassVector a CudaVector (otherwise the layout differs).
#include <SofaCUDA/component/mass/CudaDiagonalMass.h>
#include <sofa/component/mass/DiagonalMass.h>   // [MASS-REINIT] the topology-derived mass
#include <sofa/component/mass/DiagonalMass.inl>   // [MASS-REINIT] massInitialization() lives there
#include <sofa/component/mass/UniformMass.h>      // [MASS-REINIT] keep topology subset DOFs in sync after GPU commits
#include <sofa/helper/accessor.h>

#include <Tearing/TearingAlgorithms.inl> // [STAGE-11 TEST] template definitions (instantiated here)
#include <sofa/core/ObjectFactory.h>
#include <sofa/core/objectmodel/BaseContext.h>
#include <sofa/simulation/AnimateBeginEvent.h>
#include <sofa/simulation/AnimateEndEvent.h>
#include <SofaCUDA/component/visual/CudaVisualModel.h>
#include <sofa/gpu/cuda/mycuda.h>
#include <cuda_runtime.h>
#include "GpuMeshSnapshot.h"

#include <vector>
#include <algorithm>   // [OFF-SHELL REPLAY] std::remove / std::max
#include <unordered_map>   // [OFFICIAL SPRING REPLAY] vertex-space shell / spring maps
#include <cstdint>         // [OFFICIAL SPRING REPLAY] uint64 pair keys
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

// The official threshold has no margin; a margin suppresses valid candidates.
#define TEAR_STRESS_MARGIN 0.0f
#include <iomanip>
#include <algorithm>
#include <functional>

// OutputSuppressor temporarily redirects stdout+stderr to NUL.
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

void registerCudaTearingEngineUpdated(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(sofa::core::ObjectRegistrationData(
        "GPU Tearing Engine for triangular FEM (updated K1-K13 implementation).")
        .add<CudaTearingEngineUpdated<sofa::gpu::cuda::CudaVec3dTypes>>());
}

    // PRODUCTION WALL (always-on, audit-independent): the per-frame host wall
    static double g_prodDetectTotalMs = 0.0;
    static double g_prodDetectWorstMs = 0.0;
    static long   g_prodDetectFrames  = 0;
    // [WALL-METER] worst-case accounting (the "under 1 ms WORST-case frame"
    static double g_prodLastDetectMs      = 0.0;
    static long   g_prodDetectWorstFrame  = -1;
    static double g_prodSplitWallTotalMs  = 0.0;
    static double g_prodSplitWallWorstMs  = 0.0;
    static long   g_prodSplitWallCount    = 0;
    // [R4-TRACE] shared per-event tear counter (both commit routes print it).
    static long   g_r4TraceTearNo         = 0;
    static double g_prodTearFrameWorstMs  = 0.0;
    static long   g_prodTearFrameWorstNo  = -1;
    // [WALL-METER] FULL-FRAME wall: a simulated frame = the solver step (our addForce runs inside it:
    // phase-1 detect + realloc + pick) + our AnimateEnd handler (chain prep + walk + split + commit +
    static double g_prodFrameAccumMs   = 0.0;
    static double g_prodFrameTotalMs   = 0.0;   // ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¾ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â½ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â£ of all closed frames' walls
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

// [Linux port] These are used (inside member function templates) BEFORE their later definitions in
// this file's anonymous namespaces.
namespace
{
void printStageVerifyReport();
} // anonymous namespace

template <class DataTypes>
CudaTearingEngineUpdated<DataTypes>::CudaTearingEngineUpdated()
    : ruptureStress(initData(&ruptureStress, (Real)1e6f, "ruptureStress", "Stress threshold for fracture (Pa)"))
    , vertexSelectionMethod(initData(&vertexSelectionMethod, 0, "vertexSelectionMethod", "Seed-vertex pick (the official BaseTearingEngine dispatch): 0=inverse-distance weighted, 1=unweighted average, 2=area weighted"))
    , enableTearing(initData(&enableTearing, true, "enableTearing", "Enable tearing simulation"))
    , enableProfiling(initData(&enableProfiling, true, "enableProfiling", "Enable performance profiling"))
     , useGPUTopology(initData(&useGPUTopology, true, "useGPUTopology", "true (default): the topology change (their SplitAlongPath + InciseAlongEdgeList, both ported to device kernels - crackSplitKernel + crackInciseKernel) executes on GPU, then the CPU-side state is synced so every consumer (FEM, springs, constraint, solver, visual) uses it. false: the CPU does it (SOFA's modifier/InciseAlongEdgeList - the legacy route, kept as a reference)."))
    , inciseOnlyTear(initData(&inciseOnlyTear, false, "inciseOnlyTear", "true: skip the GPU split (stage 12) - the tear commits via the crossed-edge chain + the prefix-retry InciseAlongEdgeList (the official wrapper's construction: a vertex-duplication seam, +N verts / 0 new tris). Use on the demo_ab A/B scenes so both engines share ONE construction; the GPU split's subdivided gap (+12 tris/tear) lets the blade pinch the crack open into a whole-sheet NaN."))
    , officialDirection(initData(&officialDirection, false, "officialDirection", "comparison mode: recompute the fracture direction at every tear with a double-precision replica of the official InfinyTech3D CPU FEM's per-triangle stress (their TriangularFEMForceField 'large' formula), instead of our optim FEM's K4 stress direction. The two FEMs store structurally different stress measures whose principal directions deviate (~17 deg measured), which sends the crack march down a different triangle chain than the official engine even with the same seed. With this ON the GPU crack path replicates the official CPU tear (used by tearing_one_tear_each.scn)."))
    , fractureDirectionOverride(initData(&fractureDirectionOverride, sofa::type::Vec3f(0.f, 0.f, 0.f), "fractureDirectionOverride", "Optional scene-level crack direction in world coordinates. Zero (default) preserves the stress-derived direction. A non-zero vector is normalized and used for endpoint construction and the crack march; intended for controlled tool-cut scenes whose blade path defines the cut direction."))
    , oneSidedFracture(initData(&oneSidedFracture, false, "oneSidedFracture", "With a scene fractureDirectionOverride, march the incision only from the stress seed toward the positive endpoint. This is for a blade entering from a free boundary: the unused opposite ray would hit that boundary and truncate the useful inward cut. Default false preserves the two-sided crack march."))
    , fractureOverlayOffset(initData(&fractureOverlayOffset, 0.05f, "fractureOverlayOffset", "Camera-facing offset in world units for the visual cut centerline; physics is unchanged."))
    , fractureMaxLength(initData(&fractureMaxLength, (float)0.0f, "fractureMaxLength", ">0 (with officialDirection): bound the crack line-march to this length on both sides of the max-stress vertex - the official BaseTearingEngine::computeEndPoints semantics ([Pa - L*dir, Pa + L*dir]); 0 = march to the mesh boundary (our previous behaviour; the official default 0 means the same there)."))
    , showFracturePath(initData(&showFracturePath, false, "showFracturePath", "draw the LAST tear in the 3D view - the official BaseTearingEngine::draw d_showFracturePath semantics, same colors: green X = the bounded crack [Pa - L*dir, Pa + L*dir], long green line = the fracture direction used, red spheres = the incise's inserted points. Makes the crack visible in the GUI regardless of its sub-pixel elastic opening; with officialDirection the drawn X is identical to the official side's."))
    , crackMarksOnly(initData(&crackMarksOnly, false, "crackMarksOnly", "with showFracturePath=1: draw ONLY the crack marks (the red point spheres + the dark cut line), skipping the green X and the direction arrow - the FPS demo's side-by-side videos. The X/arrow sit at this engine's own max-stress seed and follow its own walk direction, which differs from the other engine's (independent scenes), so the loud green marks read as different tears even though the cracks nearly coincide; the crack marks ARE the tear and nearly coincide. Default false: the full overlay."))
    , forcedInciseEdges(initData(&forcedInciseEdges, "forcedInciseEdges", "DEMO exact-replication: when non-empty, the next tear's incise consumes THIS recorded edge chain (the official InfinyTech3D TearingEngine's FINAL INCISED chain on the identical twin mesh, from its [stage-official] incise line) instead of this engine's own march result - the same transplant the officialDirection comparison mode performs in-process via the wrapper's capture ('the GPU engine incises THIS exact chain, guaranteeing the identical cut'). The incise/seam/crack marks then replicate the official cut exactly; the tear's TIMING stays ours (ruptureStress detection). Empty default: every other scene is bit-unaffected."))
    , marchBlastRadius(initData(&marchBlastRadius, (float)0.0f, "marchBlastRadius", ">0: before each crack march, precompute the per-triangle intersection invariants in parallel for every triangle whose centroid is within this radius of the fracture start point (the march then finds that work already done, bit-exactly); 0 (default) = off - the march computes every invariant inline exactly as before. Env override: SOFA_TEARING_MARCH_PRECOMP=<radius>."))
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
    , stressSource(initData(&stressSource, std::string("optimFEM"), "stressSource", "stage-1 stress source: 'optimFEM' (default, our TriangularFEMForceFieldOptim detector K1 kernels - the certified path) or 'officialFEM' (the node's regular TriangularFEMForceField d_triangleInfo - the exact table the official engine thresholds on; required by upstream InfinyTech3D tissue scenes whose mechanics run the official force law). Default keeps every existing scene byte-unaffected."))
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

    // FRESH-RUN REGISTRY RESET (scene load / GUI reload): zero every process-lifetime profiling registry
    // so the new run's tables are self-consistent.
    sofa::component::tearing::resetTearingBenchTotalsForNewRun();
    tearing_cpu_stageprofiler::resetTotals();
    tearing_profile::reset();
}

template <class DataTypes>
CudaTearingEngineUpdated<DataTypes>::~CudaTearingEngineUpdated()
{
    // STAGE-AUDIT final print (forced) - BEFORE the bench table: scenes whose
    if (m_buffers.auditActive)
        sofa::gpu::cuda::runTearingStageAuditSummary(m_buffers,
            m_buffers.auditFrames,   // the AUDIT frame counter (consistent with the header's frame count)
            m_triangleTopology ? (long)m_triangleTopology->getNbTriangles() : (long)m_numTriangles,
            m_triangleTopology ? (long)m_triangleTopology->getNbPoints() : (long)m_numVertices,
            m_triangleTopology ? (long)m_triangleTopology->getNbEdges() : 0, /*force=*/true);

    // Teardown: the FIRST engine destructor of the process prints the combined
    // CPU-vs-GPU comparison table (one-shot flag in the shared totals; the
    // totals are complete because the simulation has already ended).
    sofa::component::tearing::printTearingBenchTable("CudaTearingEngineUpdated destructor");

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
        // TEAR-FRAME-PROFILE: the same pipeline rows, accumulated ONLY on
        // frames whose tear committed a split (the user-facing "what does a
        // tearing frame cost, stage by stage" answer).
        tearing_profile::printTearAll();
    }

    // PRODUCTION WALL (always prints, audit-independent - see the globals' comment): the verifiable
    // per-frame cost of OUR plugin.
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
        // The gate-refusal total (the rate-limited [gpuTopo] gate FAILED
        // diagnostic): every refused no-op march is counted here even though
        // only the first (+ every 25th) prints at full volume - the honest
        // record of how often candidates persisted over threshold without a
        // new tear being possible.
        if (m_gateRefusals > 0)
            printf("[PRODUCTION WALL] gate refusals (no-step marches on persisted candidates): %ld (first per chain state printed as [ERROR]; the settled state announced once as [INFO] then silent - every refusal counted)\n",
                   m_gateRefusals);
        // [WALL-METER] the tail metric: mean of the 30 heaviest FULL-FRAME walls (all frames when fewer than
        // 30 ran).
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
    // The contact-weakness device buffer: the pointer is detached above (the
    // contact can no longer dereference it); free the storage itself so a
    // scene reload does not leak it.
    if (m_d_contactWeight) { cudaFree(m_d_contactWeight); m_d_contactWeight = nullptr; }
    m_contactWeightCap = 0;

    // [MULTI-INSTANCE FIX] free this engine's commit-diff staging (per instance
    // now; the old CommitDiffStatics process-wide block was never freed here).
    if (m_diffDBuf)   { cudaFree(m_diffDBuf);       m_diffDBuf = nullptr; }
    if (m_diffPinned) { cudaFreeHost(m_diffPinned); m_diffPinned = nullptr; }

    // [ROUND2 OPT-R2b] free this engine's pinned connectivity staging (per
    // instance now; the old function-local statics were process-wide and were
    // freed only on a capacity GROWTH, i.e. leaked per scene reload).
    if (m_connPinned) { cudaFreeHost(m_connPinned); m_connPinned = nullptr; }
    m_connPinnedCap = 0;
    m_connPageableFallback.clear();
    m_connPageableFallback.shrink_to_fit();

    // Free the per-frame GPU buffers and invalidate the global stress-pointer
    // registry. Without this, a scene reload leaves a DANGLING device pointer in
    // the registry; the next engine would read freed memory, poisoning the CUDA
    // context (visuals then disappear for the rest of the process).
    if (m_buffersAllocated)
        sofa::gpu::cuda::freeTearingBuffers(m_buffers);
    m_deviceTablesCurrent = false;   // OPT-26: buffers freed - no device tables to grow from
    m_buffersAllocated = false;
    sofa::gpu::cuda::SetFEMTriangleStateDevicePtr(nullptr);
    sofa::gpu::cuda::SetFEMTriangleStateDeviceDoublePtr(nullptr);

    // [SPRING-TEARDOWN EXIT NET] Everything the engine prints at teardown is out; the buffers are freed.
    if (sofa::component::tearing::springsBoundForTeardown() && m_tearCount > 0)
    {
        std::cout.flush();
        std::cerr.flush();
        std::clog.flush();
        std::fflush(nullptr);
        ::_exit(0);
    }
}

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::init()
{
    this->Inherit1::init();

    // Just capture component references; do NOT access topology data yet.
    m_femForceField = this->getContext()->template get<TriangularFEMForceFieldOptim<DataTypes>>();
    // The node's OTHER triangular FEMs (comparison scenes run an official
    // TriangularFEMForceField<CudaVec3d> alongside the optim detector FEM).
    // The GPU commit path emits NO topology events, so these need an explicit
    // reinit after every device split (see the m_extraFEMs note in the header).
    {
        m_extraFEMs.clear();
        this->getContext()->getObjects(&m_extraFEMs,
            sofa::core::objectmodel::BaseContext::SearchDown);
        // [MASS-REINIT] see the member's comment: a topology-derived mass must be
        // recomputed after every device commit (the GPU path emits no events).
        m_extraMasses.clear();
        this->getContext()->getObjects(&m_extraMasses,
            sofa::core::objectmodel::BaseContext::SearchDown);
        // SearchDown does not consistently include objects attached to the
        // context node itself. The tissue's UniformMass is normally attached
        // right here, so explicitly retain it for the direct GPU-commit replay.
        auto* localUniformMass = this->getContext()->template get<
            sofa::component::mass::UniformMass<DataTypes>>();
        if (localUniformMass)
        {
            if (std::find(m_extraMasses.begin(), m_extraMasses.end(), localUniformMass) == m_extraMasses.end())
                m_extraMasses.push_back(localUniformMass);
        }
    }
    m_triangleTopology = this->getContext()->template get<sofa::component::topology::container::dynamic::CudaTriangleSetTopologyContainer>();
    m_triangleModifier = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyModifier>();
    m_triangleGeo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>>();
    // The blade's penalty contact (same node) - optional: the contact-weakness
    // weight is only applied when a CudaSphereContactForceField shares this node.
    // Optional same-node consumers the GPU-topology path keeps consistent explicitly
    // (the CPU path relies on topology events instead).
    m_bendSprings = this->getContext()->template get<sofa::component::solidmechanics::spring::TriangularBendingSprings<DataTypes>>();
    // [SPRING-TEARDOWN] a bound bending-springs component (the CUDA
    if (m_bendSprings)
        sofa::component::tearing::noteSpringsBoundForTeardown();
    m_fixedConstraint = this->getContext()->template get<sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>>();

    resolveOfficialParams();
}

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::resolveOfficialParams()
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
    // stressSource: 'optimFEM' (default) = the certified optim detector path;
    // 'officialFEM' = the regular TriangularFEMForceField's d_triangleInfo is
    // the stage-1 table (the exact values the official engine thresholds on).
    m_stressSourceMode = 0;
    if (stressSource.isSet() && stressSource.getValue() == "officialFEM")
        m_stressSourceMode = 1;
    if (m_stressSourceMode == 1 && m_extraFEMs.empty())
        msg_warning() << "stressSource='officialFEM' but no TriangularFEMForceField is"
                      << " bound in this node - falling back to the optim detector";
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

// stressSource="officialFEM": the stage-1 table upload.
template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::uploadOfficialFemStressTable(int numTris)
{
    if (m_stressSourceMode != 1 || numTris <= 0)
        return false;
    if (m_extraFEMs.empty() || m_extraFEMs[0] == nullptr)
        return false;
    auto* fem = m_extraFEMs[0];
    typedef typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceField<DataTypes>::TriangleInformation FemTriInfo;
    helper::ReadAccessor< Data< sofa::type::vector<FemTriInfo> > > info(fem->d_triangleInfo);
    if (info.size() != (size_t)numTris)
        return false;   // their updateTriangleInformation() early-returns (stale table)

    static std::vector<double> msHost;
    static std::vector<CudaVec3d> dirHost;
    msHost.resize((size_t)numTris);
    dirHost.resize((size_t)numTris);
    for (int i = 0; i < numTris; ++i)
    {
        // [FEMTABLE-FIX] The regular FEM's d_triangleInfo can hold NaN maxStress entries (triangles whose
        // principal-stress solve never ran - measured: 185-203 of 514 on the upstream hole-tissue scene).
        const double v = (double)info[(size_t)i].maxStress;
        msHost[(size_t)i] = (v == v) ? v : -std::numeric_limits<double>::infinity();
        const auto& d = info[(size_t)i].principalStressDirection;
        CudaVec3d dd;
        dd.x = (double)d[0];
        dd.y = (double)d[1];
        dd.z = (double)d[2];
        dirHost[(size_t)i] = dd;
    }
    // [FEMTABLE-DUMP] env-gated diagnostic: what the regular FEM's table actually holds
    static const bool s_femDump = [](){ const char* e = getenv("SOFA_TEARING_FEMTABLE_DUMP"); return e && e[0] == '1'; }();
    if (s_femDump)
    {
        int nNaN = 0, nZero = 0;
        double mx = 0.0; int mxI = -1;
        for (int i = 0; i < numTris; ++i)
        {
            const double v = msHost[(size_t)i];
            if (std::isnan(v)) ++nNaN;
            else if (v == 0.0) ++nZero;
            else if (v > mx) { mx = v; mxI = i; }
        }
        printf("[femtable-dump] n=%d NaN=%d zero=%d max=%.6g at %d  first3=(%.4g,%.4g,%.4g) stress0=(%.4g,%.4g,%.4g)\n",
               numTris, nNaN, nZero, mx, mxI,
               std::isnan(msHost[0])?-1.0:msHost[0], std::isnan(msHost[1])?-1.0:msHost[1], std::isnan(msHost[2])?-1.0:msHost[2],
               (double)info[0].stress[0], (double)info[0].stress[1], (double)info[0].stress[2]);
        fflush(stdout);
    }
    if (cudaMemcpy(m_buffers.d_maxStress, msHost.data(),
                   (size_t)numTris * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (cudaMemcpy(m_buffers.d_principalDirGlobal, dirHost.data(),
                   (size_t)numTris * sizeof(CudaVec3d), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    return true;
}

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::bwdInit()
{
    this->Inherit1::bwdInit();

    // [OFFICIAL-FEM BRIDGE] see runGPUPhase1: the Optim detector FEM is required
    // only when the engine computes its own stress (m_stressSourceMode != 1).
    if (((m_stressSourceMode != 1) && !m_femForceField) || !m_triangleTopology)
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

    // [OPT-P2f] PRE-RESERVE THE MSTATE CAPACITY to the tear budget (m_buffers.numVerticesMax = mesh +
    // SLACK_EVENTS*(4*CRACK_MARCH_MAX_STEPS+8), the same bound the split's S6 gate enforces).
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
        if (getenv("SOFA_TEARING_ALLOC_TRACE"))
        {
            size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
            fprintf(stderr, "[alloc-mem] after mstate reserve free=%.0f MB\n", fr / (1024.0 * 1024.0));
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
        if (getenv("SOFA_TEARING_ALLOC_TRACE"))
        {
            size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
            fprintf(stderr, "[alloc-mem] after adjacency upload free=%.0f MB\n", fr / (1024.0 * 1024.0));
        }
    }

    m_buffersAllocated = true;

    if (getenv("SOFA_GPU_MESH_SNAPSHOT"))
    {
        const auto& positions = mstate->read(core::vec_id::read_access::position)->getValue();
        gpu_mesh_snapshot::write<Coord>(positions.deviceRead(), positions.size(),
            m_buffers.d_triangleConnectivity, (size_t)m_numTriangles, (long)m_framesRun, "initial");
    }
    // OPT-27: warm the tear kernels' first-launch init (26-34 ms on
    // crackSplitKernel alone, split-kprobe) here, BEFORE the frame loop -
    // degenerate args (L=0 / nPairs=0 / 1-triangle arena), no production
    // buffer touched, nothing observable changes.
    sofa::gpu::cuda::warmupTearingKernels();
    if (getenv("SOFA_TEARING_ALLOC_TRACE"))
    {
        size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
        fprintf(stderr, "[alloc-mem] after warmupTearingKernels free=%.0f MB\n", fr / (1024.0 * 1024.0));
    }

    // OPT-31: pre-build the host-march chain cache at init.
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
        // OPT-33: the non-manifold override is derived from the CONTAINER at
        // upload time (rebuildNmOverrideFromContainer - the official's own
        // getTrianglesAroundEdge source/order), so init only schedules it.
        m_nmDirty = true;
        m_chainCached = true;
        // [OFF-SHELL REPLAY] seed the official incremental shell mirror from the
        // container HERE (both containers' createTrianglesAroundEdgeArray order
        // is byte-identical at init); commits replay their add/remove semantics.
        seedOffShellsFromContainer();
        // [OFFICIAL VERTEX-SHELL REPLAY] same for the per-vertex fans (the
        // X/T-junction depends on their incremental order).
        seedOffVtxTrisFromContainer();
    }
    if (getenv("SOFA_TEARING_ALLOC_TRACE"))
    {
        size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
        fprintf(stderr, "[alloc-mem] after OPT-31 chain pre-build free=%.0f MB\n", fr / (1024.0 * 1024.0));
    }

    // OPT-32: pre-warm the persistent flat-hash edge table (OPT-5/16d/17b) at the capacity the first
    // commit will request (next pow2 >= 6*nTris).
    prewarmEdgeTable((std::size_t)m_triangleTopology->getNbTriangles());

    // [OPT-P2a] fill the table EXACTLY (byte-verified against the container's d_edge) so the FIRST commit
    // takes the 1.8 ms splice instead of the 27.3 ms full re-derivation.
    if (!literalOfficialSemantics.getValue())
        prewarmEdgeTableExact();

    // [ROUND2 OPT-R2b] prewarm the commit's pinned connectivity staging
    prewarmCommitStaging((std::size_t)m_triangleTopology->getNbTriangles());

    msg_info() << "CudaTearingEngineUpdated: uploaded topology (" << m_numTriangles
               << " triangles, " << m_numVertices << " vertices)";

    // 13-STAGE PROFILE: close the one-time init bracket (everything above ran
    // once: alloc + uploads + OPT-31 chain pre-build + OPT-32 edge-table prewarm).
    tearing_profile::add("cpu.init.bwdInit", std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count() - initT0);

    // ---- STAGE-11 DUMMY DIFFERENTIAL (READ-ONLY) ----
    if (const char* e = getenv("SOFA_TEARING_STAGE11_TEST"); e && e[0] == '1')
        stage11SelfTest();

    // ---- STAGE-13 DUMMY DIFFERENTIAL (DESTRUCTIVE on the official side) ----
    if (const char* e = getenv("SOFA_TEARING_STAGE13_TEST"); e && e[0] == '1')
        stage13SelfTest();

    // ---- STAGE-12 DIFFERENTIAL SELF-TEST ----
    if (const char* e = getenv("SOFA_TEARING_STAGE12_TEST"); e && e[0] == '1')
        stage12SelfTest();

    // OPT-21: from here on the GPU pipeline is this container's ONLY mutator
    m_triangleTopology->enableShellCache(true);
}

// STAGE-12 DIFFERENTIAL SELF-TEST (scenario C - the PORT differential)
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::stage12SelfTest()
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

    // SCENARIO C - THE PORT DIFFERENTIAL: the real-tear shape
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
        m_offShellsValid = false;   // [OFF-SHELL REPLAY] arbitrary restore: mirror no longer tracks
        m_offVtxValid = false;      // [OFFICIAL VERTEX-SHELL REPLAY] same
        m_pendSplitReplay = false;
        commitGPUTopologyChange(numTriC, numVtxC, nullptr, m_buffers.d_triangleConnectivity);
        uploadDeviceAdjacency(connPreC);
        m_buffers.numTriangles = numTriC;
        m_buffers.numVertices  = numVtxC;
        m_buffers.numBlocks    = (m_buffers.numTriangles + 255) / 256;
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

// STAGE-11 DUMMY DIFFERENTIAL - our shared assembleStage11Path vs the REAL
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::stage11SelfTest()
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
        const double PaD[3] = { (double)PaF[0], (double)PaF[1], (double)PaF[2] };
        const double PbF[3] = { (double)B.endPos[0], (double)B.endPos[1], (double)B.endPos[2] };
        const double PcF[3] = { (double)C.endPos[0], (double)C.endPos[1], (double)C.endPos[2] };

        // ---- OUR side: the SHARED production member ----
        std::vector<sofa::gpu::cuda::SplitPathElemGPU> ourPath;
        bool ourRmF = false, ourRmL = false;
        const bool ourOk = assembleStage11Path(x, makeLeg(B), makeLeg(C), PaD, PbF, PcF,
                                               pa, ourPath, ourRmF, ourRmL);

        // ---- THEIR side: the REAL official pathAdaptationObject ----
        typename TearingOfficial::VecIds eb, ec;
        sofa::type::vector<double> cb, cc;
        for (auto eid : B.edges) eb.push_back((sofa::Index)eid);
        for (double b : B.barys) cb.push_back(b);
        for (auto eid : C.edges) ec.push_back((sofa::Index)eid);
        for (double b : C.barys) cc.push_back(b);
        const Coord PaC(PaD[0], PaD[1], PaD[2]);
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


// STAGE-13 DUMMY DIFFERENTIAL - our shared runIncise13OnDevice (the exact
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::stage13SelfTest()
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

    // The dummy differential's upload path is float32-typed (host Vec3f rows into
    // the device vectors). A double scene skips it; the SAME runIncise13OnDevice
    // code path is exercised by the production split through the double bridge.
    if constexpr (std::is_same_v<typename DataTypes::Real, double>)
    {
        printf("[stage13-test] skipped in a double scene (the production split exercises the same incise path)\n");
        return;
    }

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
    m_buffers.numBlocks    = (m_buffers.numTriangles + 255) / 256;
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
        m_offShellsValid = false;   // [OFF-SHELL REPLAY] arbitrary restore: mirror no longer tracks
        m_offVtxValid = false;      // [OFFICIAL VERTEX-SHELL REPLAY] same
        m_pendSplitReplay = false;
        commitGPUTopologyChange(numTri0, numVtx0, nullptr, m_buffers.d_triangleConnectivity);
        uploadDeviceAdjacency(conn0);
        m_buffers.numTriangles = numTri0;
        m_buffers.numVertices  = numVtx0;
        m_buffers.numBlocks    = (m_buffers.numTriangles + 255) / 256;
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
        CudaVec3d* tgtPos  = (CudaVec3d*)mstate->write(core::vec_id::write_access::position)->beginEdit()->deviceWrite();
        CudaVec3d* tgtVel  = (CudaVec3d*)mstate->write(core::vec_id::write_access::velocity)->beginEdit()->deviceWrite();
        CudaVec3d* tgtRest = hasRest ? (CudaVec3d*)mstate->write(core::vec_id::write_access::restPosition)->beginEdit()->deviceWrite() : nullptr;
        // the post-split rows: the SAME values the official split produced
        cudaMemcpy(tgtPos, posP.data(), (size_t)nbPtsP * sizeof(Coord), cudaMemcpyHostToDevice);
        cudaMemcpy(tgtVel, velP.data(), (size_t)nbPtsP * sizeof(Coord), cudaMemcpyHostToDevice);
        if (tgtRest)
            cudaMemcpy(tgtRest, restP.data(), (size_t)nbPtsP * sizeof(Coord), cudaMemcpyHostToDevice);
        // the post-split connectivity in the ORDER the official's shell cache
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
        m_buffers.numBlocks    = (m_buffers.numTriangles + 255) / 256;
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
        m_offShellsValid = false;   // [OFF-SHELL REPLAY] arbitrary restore: mirror no longer tracks
        m_offVtxValid = false;      // [OFFICIAL VERTEX-SHELL REPLAY] same
        m_pendSplitReplay = false;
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

    // C2: the single-pair chain ([EDGE][TRIANGLE] path -> 2 new points -> 1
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

    // C4: the border-end chain - [POINT pa][3 EDGEs inward][POINT pv] with pv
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
void CudaTearingEngineUpdated<DataTypes>::reinit()
{
    m_femForceField = this->getContext()->template get<TriangularFEMForceFieldOptim<DataTypes>>();
    m_triangleTopology = this->getContext()->template get<sofa::component::topology::container::dynamic::CudaTriangleSetTopologyContainer>();
    resolveOfficialParams();
}


// DETERMINISM CHECK (the professor's stage-by-stage localization method) Gated by the env var
// SOFA_TEARING_DET_CHECK=1 (off by default: zero cost in normal runs).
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
    // SYNC-PROBE BISECTION (retired): the no-audit fast regime was suspected of stalling tearing at 3
    // tears.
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

// STAGE VERIFICATION HARNESS (device vs host, cumulative) Every stage that has BOTH a host reference
// implementation and a device implementation is compared per event.
namespace
{
struct TearingStageVerify
{
    const char* name;
    long checked    = 0;
    long mismatched = 0;
    bool  latched   = false;
};

inline TearingStageVerify& verifyPick()  { static TearingStageVerify v{ "pick: seed vtx + dir + pos (bit)" }; return v; }
inline TearingStageVerify& verifyChain() { static TearingStageVerify v{ "adjacency cache (edge neighbours, fast vs map)" }; return v; }
inline TearingStageVerify& verifyEndpoints() { static TearingStageVerify v{ "computeEndPoints (Losange: C/B + ok, bit)" }; return v; }
inline TearingStageVerify& verifyMarchChain() { static TearingStageVerify v{ "march chain (device walk vs host march)" }; return v; }
inline TearingStageVerify& verifyChainAdapt() { static TearingStageVerify v{ "stage 6 chain (device edge pairs vs host)" }; return v; }
// ---- stages 1 and 2: device-vs-host, BIT-EXACT ----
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

// THE ONE HOST-MARCH LATCH.
inline bool& tearingMarchChainHostLatch()
{
    static bool latch = (getenv("SOFA_CUDA_MARCHCHAIN_HOST") != nullptr);
    return latch;
}

// THE ONE DEFINITION OF THE HOST-MARCH VERIFICATION GATE.
inline bool tearingHostMarchGate(bool stage4Ok, long checks, bool hostRefValid)
{
    (void)checks;
    // [DOUBLE BUILD] the host march is the FLOAT reference, by construction:
    if (!hostRefValid)
    {
        sofa::component::tearing::tearingBenchTotals().marchRefUnavailable = true;
        return false;
    }
    return stage4Ok
        && (tearingMarchChainHostLatch()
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
        verifyChain().checked    = TB.adjChecked;
        verifyChain().mismatched = TB.adjMismatched;
        verifyChain().latched    = TB.adjLatched;
    }
    const TearingStageVerify* all[] = { &vS1, &vS1d, &vS2, &vS45, &vS5, &verifyPick(), &verifyChain(), &verifyEndpoints(), &verifyMarchChain(), &verifyChainAdapt() };
    long totC = 0, totM = 0;
    for (const TearingStageVerify* v : all)
    {
        totC += v->checked;
        totM += v->mismatched;
        // checked == 0 means the gate for this stage was NOT armed in this run
        // (most gates are opt-in to keep production runs cheap) - it is NOT
        // evidence of equality. Say so explicitly so the table cannot be
        // misread as "everything verified" when nothing ran.
        fprintf(stderr, "  %-38s %9ld %9ld   %s\n", v->name, v->checked, v->mismatched,
                (v->checked == 0)
                    ? ((v == &vS45 && sofa::component::tearing::tearingBenchTotals().stage45Disabled)
                           ? "not applicable: ignoreTriangles=0 (official set empty)"
                       : (v == &verifyMarchChain() && sofa::component::tearing::tearingBenchTotals().marchRefUnavailable)
                           ? "not available: host replica is float (Real=double)"
                           : "not exercised (gate off)")
                    : ((v->mismatched > 0 || v->latched) ? "*** DIVERGED -> host fallback latched ***"
                                                        : "identical"));
    }
    fprintf(stderr, "  %-38s %9ld %9ld   %s\n", "TOTAL", totC, totM,
            (totC == 0) ? "no gate armed in this run"
                        : ((totM == 0 ? "ALL EXERCISED STAGES IDENTICAL" : "*** AT LEAST ONE STAGE DIVERGED ***")));
    fprintf(stderr, "  gates: SOFA_TEARING_STAGE_VERIFY=1 | SOFA_CUDA_PICKVERIFY | SOFA_CUDA_MARCH_VERIFY | SOFA_CUDA_CHAIN_VERIFY\n");
    fprintf(stderr, "================================================================\n\n");
    fflush(stderr);
}
} // anonymous namespace


// [OFFICIAL SKIP GATE] See the declaration in CudaTearingEngineUpdated.h.
template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::buildPickSkipMaskDevice(int nTm)
{
    if (!m_effIgnoreTriangles || nTm <= 0
        || !m_buffers.d_vtxTriOff || !m_buffers.d_vtxTri)
    {
        m_pickSkipMaskIsDevice = false;
        return false;
    }
    const bool rebuildNeeded = m_chainDirty || !m_pickSkipBuilt
                            || m_pickSkipTriN != (std::size_t)nTm;
    if (rebuildNeeded)
    {
        using FixC = sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>;
        std::vector<FixC*> fixC;
        this->getContext()->template get<FixC>(&fixC,
            sofa::core::objectmodel::BaseContext::SearchUp);
        std::vector<int> hostFixed;
        for (FixC* compo : fixC)
        {
            if (!compo) continue;
            for (int v : compo->d_indices.getValue())
                if (v >= 0 && (std::size_t)v < (std::size_t)this->getMState()->getSize())
                    hostFixed.push_back(v);
        }
        bool devOk = false;
        if (!hostFixed.empty())
        {
            if (!m_buffers.d_ignoreFlag || nTm > m_buffers.d_ignoreFlagCap)
            {
                if (m_buffers.d_ignoreFlag) cudaFree(m_buffers.d_ignoreFlag);
                m_buffers.d_ignoreFlagCap = nTm + 4096;
                cudaMalloc((void**)&m_buffers.d_ignoreFlag,
                           (size_t)m_buffers.d_ignoreFlagCap * sizeof(int));
            }
            if (!m_buffers.d_fixedVerts
                || (int)hostFixed.size() > m_buffers.d_fixedVertsCap)
            {
                if (m_buffers.d_fixedVerts) cudaFree(m_buffers.d_fixedVerts);
                m_buffers.d_fixedVertsCap = (int)hostFixed.size() + 1024;
                cudaMalloc((void**)&m_buffers.d_fixedVerts,
                           (size_t)m_buffers.d_fixedVertsCap * sizeof(int));
            }
            if (m_buffers.d_ignoreFlag && m_buffers.d_fixedVerts)
            {
                cudaMemset(m_buffers.d_ignoreFlag, 0, (size_t)nTm * sizeof(int));
                cudaMemcpy(m_buffers.d_fixedVerts, hostFixed.data(),
                           hostFixed.size() * sizeof(int), cudaMemcpyHostToDevice);
                m_buffers.numFixedVerts = (int)hostFixed.size();
                sofa::gpu::cuda::launchComputeTriangleToSkipKernel(
                    m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
                    m_buffers.d_fixedVerts, m_buffers.numFixedVerts,
                    nTm, m_buffers.d_ignoreFlag);
                devOk = true;
                m_pickSkipMaskIsDevice = true;
                // the host mirror: the pick path's host twin reads it on its
                // verify frames (isSkipped). nTm ints, rebuilt only on a
                // topology change - the cheapest possible D2H.
                m_pickSkipMask.resize((size_t)nTm);
                if (cudaMemcpy(m_pickSkipMask.data(), m_buffers.d_ignoreFlag,
                               (size_t)nTm * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
                    m_pickSkipMask.assign((size_t)nTm, 0);
            }
        }
        if (!devOk)
        {
            // HOST FALLBACK (the A/B-verified twin set): the one-pass corner
            // scan over the live container. Keeps the pick path's host twin
            // correct even if the device row could not be built (it also keeps
            // m_pickSkipMask consistent with an EMPTY fixed set).
            m_pickSkipMaskIsDevice = false;
            const auto& allTris = m_triangleTopology->getTriangles();
            std::vector<char> fixedV((size_t)std::max(0, (int)this->getMState()->getSize()), 0);
            for (FixC* compo : fixC)
            {
                if (!compo) continue;
                for (int v : compo->d_indices.getValue())
                    if (v >= 0 && (std::size_t)v < fixedV.size())
                        fixedV[(std::size_t)v] = 1;
            }
            m_pickSkipMask.assign((size_t)std::max(nTm, 0), 0);
            for (int t = 0; t < nTm && (std::size_t)t < allTris.size(); ++t)
            {
                const auto& tri = allTris[(std::size_t)t];
                const std::size_t a = (std::size_t)tri[0], b = (std::size_t)tri[1], cI = (std::size_t)tri[2];
                if ((a < fixedV.size() && fixedV[a])
                    || (b < fixedV.size() && fixedV[b])
                    || (cI < fixedV.size() && fixedV[cI]))
                    m_pickSkipMask[(std::size_t)t] = 1;
            }
        }
        m_pickSkipTriN = (std::size_t)nTm;
        m_pickSkipBuilt = true;
        if (getenv("SOFA_TEARING_VERBOSE"))
        {
            printf("[skip-gate] frame=%ld nTm=%d fixedVerts=%zu devOk=%d maskDev=%d\n",
                   (long)m_framesRun, nTm, hostFixed.size(), (int)devOk,
                   (int)m_pickSkipMaskIsDevice);
            fflush(stdout);
        }
    }
    return m_pickSkipMaskIsDevice;
}

template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::runGPUPhase1(const DataVecCoord& x, const DataVecDeriv& /*v*/)
{
    if (!enableTearing.getValue())
    {
        return false;
    }
    // [OFFICIAL-FEM BRIDGE] stressSource="officialFEM" (m_stressSourceMode==1)
    // does not run the engine's own K1: the stage-1 table is uploaded from the
    // scene's regular TriangularFEMForceField, so the Optim detector FEM is NOT
    // required. A twin may then carry exactly the official engine's component
    // set (no extra force field -> bit-identical physics).
    if (((m_stressSourceMode != 1) && !m_femForceField) || !m_triangleTopology)
    {
        return false;
    }
    // Reset the per-frame transport accumulators HERE (top of the frame), NOT inside
    // the re-upload block: the re-upload only runs on topology-change frames, so a
    // reset there would let transport accumulate across frames and report nonsense.
    // Kernel times need no reset (overwritten by the CUDA-event timing each call).
    m_buffers.transport_d2h_ms = 0.0;
    m_buffers.transport_h2d_ms = 0.0;
    m_buffers.commit_d2h_ms = 0.0;   // [COMMIT-AUDIT] same per-frame lifecycle

    // ---- THEIR STAGE 5 (processTjunctionTriangle): ADMIT ---- BaseTearingEngine.inl L430-444.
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

    // Read the FEM's triangle-state device pointer from the global registry.
    // In the optimFEM path, AnimateEnd refreshes it from post-response positions;
    // the normal force pass earlier in the timestep reflects the free state.
    if (m_stressSourceMode == 1)
    {
        // [OFFICIAL-FEM BRIDGE] no own K1: nothing reads the FEM's device
        // triangle state, so the registry read/validation below does not apply
        // (and no Optim detector FEM is needed).
        m_cachedStressDouble = nullptr;
        m_cachedStress = nullptr;
    }
    else if constexpr (std::is_same_v<typename DataTypes::Real, double>)
    {
        m_cachedStressDouble = sofa::gpu::cuda::GetFEMTriangleStateDeviceDoublePtr();
        if (!m_cachedStressDouble)
        {
            return false;
        }
        // Same dangling-pointer validation as the float registry: after a scene
        // reload the registry can hold the previous scene's FEM address.
        static const void* s_lastValidatedD = nullptr;
        if (m_cachedStressDouble != s_lastValidatedD)
        {
            cudaPointerAttributes attr;
            const cudaError_t pe = cudaPointerGetAttributes(&attr, m_cachedStressDouble);
            const bool validDevicePtr = (pe == cudaSuccess)
                                        && (attr.type == cudaMemoryTypeDevice
                                            || attr.type == cudaMemoryTypeManaged);
            if (!validDevicePtr)
            {
                sofa::gpu::cuda::SetFEMTriangleStateDeviceDoublePtr(nullptr);
                m_cachedStressDouble = nullptr;
                s_lastValidatedD = nullptr;
                return false;
            }
            s_lastValidatedD = m_cachedStressDouble;
        }
    }
    else
    {
    m_cachedStress = (const sofa::gpu::cuda::TriangleState*)sofa::gpu::cuda::GetFEMTriangleStateDevicePtr();
    if (!m_cachedStress)
    {
        return false;
    }

    // Validate the pointer: after a scene reload the registry can hold a DANGLING pointer (the previous
    // scene's FEM was destroyed).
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
    }   // end float-registry branch (double scenes use the double registry above)

    if (!m_buffersAllocated)
    {
        const double rl0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        // RE-READ THE FEM'S DEVICE TRIANGLE-STATE POINTER.
        if (m_stressSourceMode != 1)
        {
            if constexpr (std::is_same_v<typename DataTypes::Real, double>)
            {
                m_cachedStressDouble = sofa::gpu::cuda::GetFEMTriangleStateDeviceDoublePtr();
                if (!m_cachedStressDouble) return false;
            }
            else
            {
                m_cachedStress = (const sofa::gpu::cuda::TriangleState*)sofa::gpu::cuda::GetFEMTriangleStateDevicePtr();
                if (!m_cachedStress) return false;
            }
        }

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
        bool opt26Grew = false;
        // SPLIT-HEADROOM INVARIANT (the S6-gate contract, CudaTearingEngineUpdated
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
        // old (leaked) buffers and leave the fresh ones with garbage indices ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¾ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¯ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¿ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â½ K3/K4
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
        {
            if (m_contactFF)
                m_contactFF->setVertexContactWeight(nullptr);
        }

        m_buffersAllocated = true;
        tearing_profile::add("cpu.phase1.realloc", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - rl0);
        }   // ---- end of the OPT-26 full-realloc path (if (!opt26Grew)) ----
    }

    if constexpr (std::is_same_v<typename DataTypes::Real, double>)
    {
        // DOUBLE SCENE: convert the FEM's TriangleState<double> to the float32
        // view the certified kernels consume (device kernel; see the bridge in
        // CudaTearingKernels). The mirror is refreshed every frame, exactly as
        // the buffer alias is retargeted every frame in the float path.
        if (!sofa::gpu::cuda::ensureDoubleBridgeBuffers(m_buffers, m_numVertices, m_numTriangles, -1))
            return false;
        sofa::gpu::cuda::launchDoubleToFloatTriangleState(m_cachedStressDouble, m_buffers.d_triangleStateF, m_numTriangles);
        m_buffers.d_triangleState = m_buffers.d_triangleStateF;
    }
    else
        m_buffers.d_triangleState = m_cachedStress;
    m_buffers.d_triangleVertices = m_buffers.d_triangleConnectivity;

    // Vertex positions (device pointer) from the mechanical object.
    const VecCoord& xcoords = x.getValue();
    if constexpr (std::is_same_v<typename DataTypes::Real, double>)
    {
        // DOUBLE SCENE: the certified kernels read through a float32 mirror of
        // the double positions (device kernel, stream-ordered before K1).
        if (!sofa::gpu::cuda::ensureDoubleBridgeBuffers(m_buffers, m_numVertices, m_numTriangles, -1))
            return false;
        sofa::gpu::cuda::launchDoubleToFloatVec3(xcoords.deviceRead(), m_buffers.d_vertexPosF, m_numVertices);
        m_buffers.d_vertexPos = m_buffers.d_vertexPosF;
    }
    else
        m_buffers.d_vertexPos = static_cast<const CudaVec3d*>(xcoords.deviceRead());

    const auto t0 = std::chrono::steady_clock::now();
    m_buffers.gpu_auditSelf_ms = 0.0;   // the audit's per-frame share (assigned on audited frames only)

    // DETERMINISM CHECK: the frame's INPUTS (positions after the previous solve,
    // the FEM's per-triangle stress) - the earliest observable stages.
    detCheckHash("x",        m_buffers.d_vertexPos,    (size_t)m_numVertices  * sizeof(CudaVec3d), m_framesRun);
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
    // [SUGGESTION-1] set by the K3 gate below; the score-consuming fallback
    // branches after this block re-launch K3 lazily when it is true.
    bool k3Skipped = false;
    {
        // [SUGGESTION-1: K3 GATE] K3 (accumulateVertexScores, 17-25 us + launch
        static const bool k3DevPickEnabled =
            [](){ const char* e = getenv("SOFA_CUDA_PICK_DEVICE"); return !(e && e[0] == '0'); }();
        const bool k3OfficialReady =
            k3DevPickEnabled
            && m_effVertexMethod >= 0 && m_effVertexMethod <= 2
            && (m_femForceField || m_stressSourceMode == 1) && m_triangleGeo
            && m_buffersAllocated
            && m_buffers.d_triangleConnectivity && m_buffers.d_maxStress
            && m_buffers.d_principalDirGlobal && m_buffers.d_vertexPos
            && m_buffers.d_vtxTriOff && m_buffers.d_vtxTri
            && m_buffers.d_pickFanOff && m_buffers.d_pickFan;
        const bool k3VerifyNeeds =
            detCheckEnabled() || stageVerifyAllEnabled()
            || (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
            || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
            || (getenv("SOFA_CUDA_MARCH_VERIFY") != nullptr)
            || (getenv("SOFA_TEARING_KBENCH") != nullptr)
            || (getenv("SOFA_TEARING_VERBOSE") != nullptr)
            || m_buffers.auditActive
            || scoreSingleThread.getValue()
            || m_pickHostLatch || m_endpointsHostLatch;
        const bool runVertexScores = !k3OfficialReady || k3VerifyNeeds;
        const double d0 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        // [OFFICIAL-FEM STRESS] stressSource="officialFEM": upload this frame's
        // stage-1 table (maxStress + principalStressDirection) from the regular
        // TriangularFEMForceField's d_triangleInfo - the exact values the official
        // engine thresholds on - and let phase 1 skip its own K1 kernels.
        // Default ("optimFEM") leaves the certified path byte-unaffected.
        const bool officialFemStress = uploadOfficialFemStressTable(m_numTriangles);
        if (getenv("SOFA_TEARING_L0_PROBE"))
            printf("[phase1-dbg] frame=%ld mode=%d upload=%d numTris=%d\n",
                   (long)m_framesRun, m_stressSourceMode, (int)officialFemStress, m_numTriangles);
        // ---- [OFFICIAL SKIP GATE] their doUpdate() computes
        bool pickSkipLive = false;
        {
            const int nTm = (int)m_triangleTopology->getNbTriangles();
            pickSkipLive = buildPickSkipMaskDevice(nTm);
            // the tiny tjunction + user list (their d_trianglesToIgnore tail),
            // uploaded once per frame - the same content the pick path uses.
            std::vector<int> skipDev = m_triangleToSkip;
            if (m_effIgnoreTriangles)   // their else-branch clears the whole list
                skipDev.insert(skipDev.end(), m_userSkip.begin(), m_userSkip.end());
            if (!skipDev.empty())
            {
                if (!m_buffers.d_pickSkipList
                    || (int)skipDev.size() > m_buffers.d_pickSkipListCap)
                {
                    if (m_buffers.d_pickSkipList) cudaFree(m_buffers.d_pickSkipList);
                    m_buffers.d_pickSkipListCap = (int)skipDev.size() + 1024;
                    cudaMalloc((void**)&m_buffers.d_pickSkipList,
                               (size_t)m_buffers.d_pickSkipListCap * sizeof(int));
                }
                if (m_buffers.d_pickSkipList)
                {
                    cudaMemcpy(m_buffers.d_pickSkipList, skipDev.data(),
                               skipDev.size() * sizeof(int), cudaMemcpyHostToDevice);
                    m_buffers.numPickSkip = (int)skipDev.size();
                }
            }
            else
                m_buffers.numPickSkip = 0;
        }

        sofa::gpu::cuda::runTearingPhase1_K1_K5(
            m_buffers, m_effRupture * (1.0f + TEAR_STRESS_MARGIN),
            m_effVertexMethod, 0, scoreSingleThread.getValue(),
            runVertexScores, &h_triangleIndexToBreak, officialFemStress,
            pickSkipLive ? m_buffers.d_ignoreFlag : nullptr,
            pickSkipLive ? 1 : 0,
            m_buffers.d_pickSkipList, m_buffers.numPickSkip);
        // [STRESS-SAMPLE] env-gated (SOFA_TEARING_STRESS_SAMPLE=1): per-frame max
        // principal stress over the top quad-row strip (where the rip/taut pull
        // loads the sheet). Calibration for ruptureStress tuning: shows the
        // stress scale the tension actually reaches when K2 never fires.
        static const bool stressSampleDump = getenv("SOFA_TEARING_STRESS_SAMPLE") != nullptr;
        if (stressSampleDump && m_buffers.d_maxStress && m_numTriangles > 0)
        {
            const int nS = 2000;
            if (m_numTriangles > nS)
            {
                // d_maxStress is a DOUBLE row in every build (K1's kernel
                // signature is `double* maxStress`): copy whole elements, not
                // the first half of them (the original float read returned the
                // low words of the first nS/2 doubles).
                static std::vector<double> sbuf((size_t)nS, 0.0);
                cudaMemcpy(sbuf.data(), m_buffers.d_maxStress + (m_numTriangles - nS),
                           (size_t)nS * sizeof(double), cudaMemcpyDeviceToHost);
                double mx = 0.0;
                for (int i = 0; i < nS; ++i) if (sbuf[(size_t)i] > mx) mx = sbuf[(size_t)i];
                printf("[stress-sample] f=%ld topStripMax=%.5g candTri=%d\n",
                       (long)m_framesRun, mx, h_triangleIndexToBreak);
                fflush(stdout);
            }
        }
        // the lazy-K3 flag for the score-consuming fallback branches below
        k3Skipped = !runVertexScores;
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


        // ---- THEIR STAGE 4: computeTriangleToSkip (device twin + host A/B) ---- ALLOCATION STRATEGY: the two
        // buffers are allocated ONCE, lazily, here - NOT in allocateTearingBuffers.
        {
            const int nT = (int)m_triangleTopology->getNbTriangles();
            // THEIR GATE (BaseTearingEngine::doUpdate L168-191): the ignore set is built ONLY when
            // d_ignoreTriangles is true.
            if (m_effIgnoreTriangles)
            {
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
                    // THE SAME VALIDATION the production pick-skip path applies
                    for (int v : compo->d_indices.getValue())
                        if (v >= 0 && (std::size_t)v < (std::size_t)mstate->getSize())
                            hostFixed.push_back(v);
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
            else
            {
                // ignoreTriangles=false: report the row as not-applicable rather
                // than as a zero-check "gate off" (the gate here is the SCENE's
                // ignoreTriangles flag, not an env var).
                sofa::component::tearing::tearingBenchTotals().stage45Disabled = true;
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
    detCheckHash("K1max",  m_buffers.d_maxStress,          (size_t)m_numTriangles * sizeof(double),  m_framesRun);
    detCheckHash("K1dir",  m_buffers.d_principalDirGlobal, (size_t)m_numTriangles * sizeof(CudaVec3d), m_framesRun);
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

    // TEAR-FRAME LEDGER: this frame's detection produced a candidate - open the staging window.
    if (teared && m_buffersAllocated)
    {
        tearing_profile::beginTearFrame();
        m_tearFrameSplitMark = m_totalSplitMs;
        if (m_buffers.gpu_k1_ms >= 0.0f)
            tearing_profile::addTearSeed("gpu.stage01.K1.stress+dir", m_buffers.gpu_k1_ms);
        if (m_buffers.gpu_k2_ms >= 0.0f)
            tearing_profile::addTearSeed("gpu.stage02.K2.threshold+argmax", m_buffers.gpu_k2_ms);
        if (m_buffers.gpu_k3_ms >= 0.0f)
            tearing_profile::addTearSeed("gpu.stage03.K3.vertexScores", m_buffers.gpu_k3_ms);
    }

    m_profile.tearingOccurred = teared;
    m_profile.triangleIndexToBreak = h_triangleIndexToBreak;
    m_profile.vertexIndexToBreak = -1;

if (teared)
    {
        // ---- HOST PICK + FRACTURE DIRECTION (the former K4+K5a kernel) ----
        const double tp0 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: pick start
        int h_vertexIndexToBreak = -1;
        CudaVec3d h_dir; h_dir.x = 1.0f; h_dir.y = 0.0f; h_dir.z = 0.0f;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        // STAGE 7 latch: set once the device endpoints kernel and the host Losange ever disagree, so the host
        // path stays authoritative from then on.
        const bool endpointsHostRef = m_endpointsHostLatch
                                    || (getenv("SOFA_CUDA_ENDPOINTS_HOST") != nullptr)
                                    || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
                                    || stageVerifyAllEnabled();
        // DEVICE PICK (fused K4+K5a): one <<<1,1>>> kernel reads the K3 scores, K1
        bool devicePickDone = false;
        // Device pick is the default: the kernel's arithmetic matches the host's

        // ---- STAGE B (the device-resident pipeline) ---- The certification window (tearVerifyWindow) is
        // defined right after the official pick below - it must know officialPickUsed (see there).
        const bool pickWindowBase = detCheckEnabled()
                                 || stageVerifyAllEnabled()
                                 || (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
                                 || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
                                 || (getenv("SOFA_CUDA_MARCH_VERIFY") != nullptr)
                                 || (getenv("SOFA_TEARING_KBENCH") != nullptr)
                                 || (getenv("SOFA_TEARING_VERBOSE") != nullptr)
                                 || m_buffers.auditActive
                                 || m_pickHostLatch || m_endpointsHostLatch;
        // [TEST/PROD SEPARATION] the official pick's host twin + shadow-kernel
        const bool officialPickVerifyFrame = pickWindowBase;
        const int nTrisPick = (int)m_triangleTopology->getNbTriangles();
        // [PHASE 4 pick-gpu] the pick-fan pack buffers, lazily allocated once
        // (tiny: 4 offsets + the 3 corners' shells; NEVER in
        // allocateTearingBuffers - allocation-order sensitivity). They are
        // FILLED every candidate frame in the device branch below.
        if (m_buffersAllocated && !m_buffers.d_pickFanOff)
        {
            cudaMalloc((void**)&m_buffers.d_pickFanOff, 4 * sizeof(int));
            m_buffers.d_pickFanOffCap = 4;
        }
        if (m_buffersAllocated && !m_buffers.d_pickFan)
        {
            cudaMalloc((void**)&m_buffers.d_pickFan, 4096 * sizeof(int));
            m_buffers.d_pickFanCap = 4096;
        }
        // the pick A/B evidence buffers, allocated as soon as the verify
        if (m_buffersAllocated && officialPickVerifyFrame && !m_buffers.d_officialPickVerify)
        {
            cudaMalloc((void**)&m_buffers.d_officialPickVerify,
                       sizeof(TearingBuffers::OfficialPickVerify));
            cudaMallocHost((void**)&m_buffers.d2hPinnedOfficialPick,
                           sizeof(TearingBuffers::OfficialPickVerify));
        }
        // [PHASE 4 pick-gpu] diagnostic kill-switch: SOFA_CUDA_PICK_DEVICE=0
        // forces the certified host-twin path (officialDevReady=false) - the
        // exact p3 behavior - for the pick-cost A/B.
        static const bool pickDevEnabled =
            [](){ const char* e = getenv("SOFA_CUDA_PICK_DEVICE"); return !(e && e[0] == '0'); }();
        const bool officialDevReady =
            pickDevEnabled
            && m_effVertexMethod >= 0 && m_effVertexMethod <= 2
            && (m_femForceField || m_stressSourceMode == 1) && m_triangleGeo
            && h_triangleIndexToBreak >= 0
            && h_triangleIndexToBreak < nTrisPick
            && m_buffersAllocated
            && m_buffers.d_triangleConnectivity && m_buffers.d_maxStress
            && m_buffers.d_principalDirGlobal && m_buffers.d_vertexPos
            && m_buffers.d_vtxTriOff && m_buffers.d_vtxTri
            && m_buffers.d_pickFanOff && m_buffers.d_pickFan;
        // the host twin gate: fallback (device path unavailable) or a verifier
        // can still need the host values
        const bool officialPickHost = !officialDevReady || officialPickVerifyFrame;
        // verify-mode exports (filled by the twin below, consumed by the A/B)
        Real officialScoreH[3] = { Real(0), Real(0), Real(0) };
        std::vector<int> officialFanH[3];
        TearingBuffers::OfficialPickVerify officialPickVerifyH{};
        bool officialPickVerifyRan = false;
        int officialPickVtx = -1;
        if (officialPickHost)
        {
            const int selMethod = m_effVertexMethod;
            const int nTrisNow = (int)m_triangleTopology->getNbTriangles();
            if (selMethod >= 0 && selMethod <= 2 && (m_femForceField || m_stressSourceMode == 1) && m_triangleGeo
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
                // ids. Their doUpdate CLEARS the whole set (user entries too)
                // whenever ignoreTriangles=false, so the user list only matters
                // on the ignoreTriangles=true path; mirror that gate.
                if (m_effIgnoreTriangles)
                    pickSkip.insert(pickSkip.end(), m_userSkip.begin(), m_userSkip.end());
                {
                    const double pkSkip0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    using FixC = sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>;
                    std::vector<FixC*> fixC;
                    this->getContext()->template get<FixC>(&fixC,
                        sofa::core::objectmodel::BaseContext::SearchUp);
                    tearing_profile::add("cpu.pick.skip.get", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkSkip0);
                    const double pkSkip1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    // [FIX pick-skip / OPT-23] the fixed-vertex triangle skip set, CACHED between candidate frames
                    // (rebuilt on a topology commit (m_chainDirty) or a triangle-count change; the fixed set itself never
                    const sofa::Index nbTriStamp = m_triangleTopology->getNbTriangles();
                    // THEIR computeTriangleToSkip runs only when
                    // ignoreTriangles=true (their inl L143 / L168) - when the
                    // scene sets it false the fixed-vertex triangles never
                    // enter the skip set (and the cached build is skipped).
                    if (m_effIgnoreTriangles
                        && (m_chainDirty || !m_pickSkipBuilt
                        || m_pickSkipTriN != (std::size_t)nbTriStamp))
                    {
                        // the kernel's INPUT: the fixed-vertex list (host
                        // bookkeeping only - gathered up the context exactly like
                        // the stage-4 A/B twin does)
                        std::vector<int> hostFixed;
                        for (FixC* compo : fixC)
                        {
                            if (!compo) continue;
                            for (int v : compo->d_indices.getValue())
                                if (v >= 0 && (std::size_t)v < (std::size_t)mstate->getSize())
                                    hostFixed.push_back(v);
                        }
                        const int nTm = (int)nbTriStamp;
                        bool devOk = false;
                        if (m_buffersAllocated && m_buffers.d_vtxTriOff && m_buffers.d_vtxTri
                            && nTm > 0 && !hostFixed.empty())
                        {
                            // lazy (re)allocation with growth headroom: split
                            // commits append triangles, so reserve nTm + 4096 rows
                            if (!m_buffers.d_ignoreFlag || nTm > m_buffers.d_ignoreFlagCap)
                            {
                                if (m_buffers.d_ignoreFlag) cudaFree(m_buffers.d_ignoreFlag);
                                m_buffers.d_ignoreFlagCap = nTm + 4096;
                                cudaMalloc((void**)&m_buffers.d_ignoreFlag,
                                           (size_t)m_buffers.d_ignoreFlagCap * sizeof(int));
                            }
                            if (!m_buffers.d_fixedVerts
                                || (int)hostFixed.size() > m_buffers.d_fixedVertsCap)
                            {
                                if (m_buffers.d_fixedVerts) cudaFree(m_buffers.d_fixedVerts);
                                m_buffers.d_fixedVertsCap = (int)hostFixed.size() + 1024;
                                cudaMalloc((void**)&m_buffers.d_fixedVerts,
                                           (size_t)m_buffers.d_fixedVertsCap * sizeof(int));
                            }
                            if (m_buffers.d_ignoreFlag && m_buffers.d_fixedVerts)
                            {
                                cudaMemset(m_buffers.d_ignoreFlag, 0, (size_t)nTm * sizeof(int));
                                cudaMemcpy(m_buffers.d_fixedVerts, hostFixed.data(),
                                           hostFixed.size() * sizeof(int), cudaMemcpyHostToDevice);
                                m_buffers.numFixedVerts = (int)hostFixed.size();
                                sofa::gpu::cuda::launchComputeTriangleToSkipKernel(
                                    m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
                                    m_buffers.d_fixedVerts, m_buffers.numFixedVerts,
                                    nTm, m_buffers.d_ignoreFlag);
                                m_pickSkipMask.resize((size_t)nTm);
                                cudaMemcpy(m_pickSkipMask.data(), m_buffers.d_ignoreFlag,
                                           (size_t)nTm * sizeof(int), cudaMemcpyDeviceToHost);
                                m_pickSkipMaskIsDevice = true;
                                devOk = true;
                            }
                        }
                        if (!devOk)
                        {
                            // HOST FALLBACK (the A/B-verified twin set): the legacy
                            // one-pass corner scan over the live container
                            m_pickSkipMaskIsDevice = false;   // [PHASE 4 pick-gpu] the kernel must not consult d_ignoreFlag
                            std::vector<char> fixedV(mstate->getSize(), 0);
                            for (FixC* compo : fixC)
                            {
                                if (!compo) continue;
                                for (int v : compo->d_indices.getValue())
                                    if (v >= 0 && (std::size_t)v < fixedV.size())
                                        fixedV[(std::size_t)v] = 1;
                            }
                            m_pickSkipMask.assign((size_t)std::max(nTm, 0), 0);
                            for (std::size_t t = 0; t < (std::size_t)nTm; ++t)
                            {
                                const auto& tri = allTris[t];
                                const std::size_t a = (std::size_t)tri[0], b = (std::size_t)tri[1], cI = (std::size_t)tri[2];
                                if ((a < fixedV.size() && fixedV[a])
                                    || (b < fixedV.size() && fixedV[b])
                                    || (cI < fixedV.size() && fixedV[cI]))
                                    m_pickSkipMask[t] = 1;
                            }
                        }
                        m_pickSkipTriN = (std::size_t)nbTriStamp;
                        m_pickSkipBuilt = true;
                    }
                    tearing_profile::add("cpu.pick.skip.fans", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkSkip1);
                }
                // [FIX pick-skip] skip membership: the fixed-triangle flag row is the device
                // mask; the tjunction admissions and the user list stay host-side.
                const bool pickMaskLive = m_effIgnoreTriangles && m_pickSkipBuilt;
                const auto isSkipped = [&pickSkip, &mask = m_pickSkipMask,
                                        pickMaskLive](int t)
                {
                    if (pickMaskLive && t >= 0 && t < (int)mask.size() && mask[(size_t)t])
                        return true;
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
                // [PHASE 4 pick-gpu] export the container-order fan lists for
                // the device A/B (the weight<->stress pairing is order-semantic)
                for (int c = 0; c < 3; ++c) officialFanH[c] = valid[c];

                // THE PREFIX STRESSES: one D2H of d_maxStress[0 ..
                const int nPrefix = (int)std::min<size_t>(maxFan, (size_t)std::max(0, nTrisNow));
                std::vector<double> prefixStress((size_t)std::max(1, nPrefix), 0.0);
                bool prefixOk = true;
                if (nPrefix > 0)
                {
                    const double pkD2h0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    if (m_buffers.d_maxStress)
                        cudaMemcpy(prefixStress.data(), m_buffers.d_maxStress,
                                   (size_t)nPrefix * sizeof(double), cudaMemcpyDeviceToHost);
                    else
                        prefixOk = false;
                    tearing_profile::add("cpu.pick.d2h", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkD2h0);
                }

                // THE PREFIX AREAS (their triangleFEMInf[k].area gate + method 2's
                const VecCoord& x0p = this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();
                auto prefixArea = [&allTris, &x0p](int k) -> Real
                {
                    if (k < 0 || k >= (int)allTris.size()) return Real(0);
                    const auto& t = allTris[k];
                    if ((int)t[0] >= (int)x0p.size() || (int)t[1] >= (int)x0p.size() || (int)t[2] >= (int)x0p.size())
                        return Real(0);
                    const Real ax = x0p[t[0]][0], ay = x0p[t[0]][1], az = x0p[t[0]][2];
                    const Real abx = x0p[t[1]][0]-ax, aby = x0p[t[1]][1]-ay, abz = x0p[t[1]][2]-az;
                    const Real acx = x0p[t[2]][0]-ax, acy = x0p[t[2]][1]-ay, acz = x0p[t[2]][2]-az;
                    // computeTriangleRotation: frame[0] = ab/|ab| (bx = ab.frame[0]
                    // = |ab|), n = ab x ac, frame[1] = (n x ab)/|n x ab| (cy =
                    // ac.frame[1], > 0 by construction).
                    const Real nx = aby*acz - abz*acy;
                    const Real ny = abz*acx - abx*acz;
                    const Real nz = abx*acy - aby*acx;
                    const Real yx = ny*abz - nz*aby;
                    const Real yy = nz*abx - nx*abz;
                    const Real yz = nx*aby - ny*abx;
                    const Real yl = std::sqrt(yx*yx + yy*yy + yz*yz);
                    const Real al = std::sqrt(abx*abx + aby*aby + abz*abz);
                    if (yl == Real(0) || al == Real(0)) return Real(0);   // degenerate rest triangle
                    const Real cy = (acx*yx + acy*yy + acz*yz) / yl;
                    return Real(0.5) * al * cy;
                };

                if (prefixOk)
                {
                    const double pkW0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    Real StressPerVertex[3] = { Real(0), Real(0), Real(0) };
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

                        // THEIR accumulation loop (L473-490 / L526-534 / L562-574): the stress index is the LOOP COUNTER - the
                        // prefix bug.
                        Real averageStress = Real(0);
                        double sumArea = 0.0;
                        for (size_t k = 0; k < valid[c].size(); ++k)
                        {
                            const Real pA = prefixArea((int)k);
                            if (pA == Real(0))               // their `if (tFEMinfo.area)`
                                continue;
                            const Real ps = (k < prefixStress.size()) ? (Real)prefixStress[k] : Real(0);
                            if (selMethod == 0)
                                averageStress = (Real)((double)averageStress + std::fabs((double)ps) * weight[k]);
                            else if (selMethod == 1)
                                averageStress += std::fabs(ps);
                            else
                            {
                                averageStress += std::fabs(ps) * pA;
                                sumArea += (double)pA;
                            }
                        }
                        if (selMethod == 2 && sumArea != 0.0)   // their `if (sumArea)`
                            averageStress = (Real)((double)averageStress / sumArea);
                        StressPerVertex[c] = averageStress;
                    }

                    // THEIR TIE RULE: a later corner wins.
                    int kk = (StressPerVertex[0] > StressPerVertex[1]) ? 0 : 1;
                    kk = (StressPerVertex[kk] > StressPerVertex[2]) ? kk : 2;
                    officialPickVtx = (int)selT[kk];
                    // [PHASE 4 pick-gpu] export the per-corner scores for the
                    // device A/B (compared through the verify record's double
                    // fields sd0..sd2 - exact at the official's own precision)
                    officialScoreH[0] = StressPerVertex[0];
                    officialScoreH[1] = StressPerVertex[1];
                    officialScoreH[2] = StressPerVertex[2];
                    tearing_profile::add("cpu.pick.wsum", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkW0);
                }
            }
        }
        const bool officialPickUsed = (officialPickVtx >= 0);

        // ---- [PHASE 4 pick-gpu] THE OFFICIAL PICK ON DEVICE ---- Single-thread kernel replicating the host
        // twin bit-exactly.
        bool officialPickDeviceUsed = false;
        if (officialDevReady && !m_pickHostLatch)
        {
            // the tjunction + user skip list (tiny; uploaded per candidate
            // frame - the fixed-vertex part is the device flag row below)
            std::vector<int> pickSkipDev = m_triangleToSkip;
            if (m_effIgnoreTriangles)   // their else-branch clears the list
                pickSkipDev.insert(pickSkipDev.end(), m_userSkip.begin(), m_userSkip.end());
            if (!pickSkipDev.empty())
            {
                if (!m_buffers.d_pickSkipList
                    || (int)pickSkipDev.size() > m_buffers.d_pickSkipListCap)
                {
                    if (m_buffers.d_pickSkipList) cudaFree(m_buffers.d_pickSkipList);
                    m_buffers.d_pickSkipListCap = (int)pickSkipDev.size() + 1024;
                    cudaMalloc((void**)&m_buffers.d_pickSkipList,
                               (size_t)m_buffers.d_pickSkipListCap * sizeof(int));
                }
                if (m_buffers.d_pickSkipList)
                {
                    cudaMemcpy(m_buffers.d_pickSkipList, pickSkipDev.data(),
                               pickSkipDev.size() * sizeof(int), cudaMemcpyHostToDevice);
                    m_buffers.numPickSkip = (int)pickSkipDev.size();
                }
            }
            else
                m_buffers.numPickSkip = 0;
            // the fixed-vertex triangle skip set ON DEVICE - the shared cached
            const int nTm = nTrisPick;
            m_pickSkipMaskIsDevice = buildPickSkipMaskDevice(nTm);
            const bool useMask = m_effIgnoreTriangles && m_pickSkipBuilt
                              && m_pickSkipMaskIsDevice;
            // rest positions (device alias; the lazy H2D sync keeps the device
            // bytes equal to the host mirror the twin's prefixArea reads)
            const VecCoord& x0pd = this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();
            if constexpr (std::is_same_v<typename DataTypes::Real, double>)
            {
                // DOUBLE SCENE: float32 mirror of the double rest positions
                // (device kernel; the pick kernel's fan areas read it).
                if (sofa::gpu::cuda::ensureDoubleBridgeBuffers(m_buffers, m_numVertices, m_numTriangles, -1))
                {
                    sofa::gpu::cuda::launchDoubleToFloatVec3(x0pd.deviceRead(), m_buffers.d_vertexRestF, m_numVertices);
                    m_buffers.d_vertexRest = m_buffers.d_vertexRestF;
                }
                else
                    m_buffers.d_vertexRest = nullptr;
            }
            else
                m_buffers.d_vertexRest = static_cast<const CudaVec3d*>(x0pd.deviceRead());
            const bool wantVerify = officialPickVerifyFrame;
            static const bool seedProbeScores = getenv("SOFA_TEARING_SEED_PROBE") != nullptr;
            if ((wantVerify || seedProbeScores) && !m_buffers.d_officialPickVerify)
            {
                cudaMalloc((void**)&m_buffers.d_officialPickVerify,
                           sizeof(TearingBuffers::OfficialPickVerify));
                cudaMallocHost((void**)&m_buffers.d2hPinnedOfficialPick,
                               sizeof(TearingBuffers::OfficialPickVerify));
            }
            // [PHASE 4 pick-gpu] THE 3-CORNER FAN PACK.
            {
                const auto& htPack = m_triangleTopology->getTriangles();
                int offP[4]; offP[0] = 0;
                std::vector<int>& fanPackIds = m_pickFanPack;
                fanPackIds.clear();
                for (int c = 0; c < 3; ++c)
                {
                    const auto& shell = m_triangleTopology->getTrianglesAroundVertex(
                        (sofa::Index)(int)htPack[(size_t)h_triangleIndexToBreak][c]);
                    for (auto t : shell) fanPackIds.push_back((int)t);
                    offP[c + 1] = (int)fanPackIds.size();
                }
                if ((int)fanPackIds.size() > m_buffers.d_pickFanCap)
                {
                    cudaFree(m_buffers.d_pickFan);
                    m_buffers.d_pickFanCap = (int)fanPackIds.size() + 4096;
                    cudaMalloc((void**)&m_buffers.d_pickFan,
                               (size_t)m_buffers.d_pickFanCap * sizeof(int));
                }
                if (m_buffers.d_pickFanOff && m_buffers.d_pickFan)
                {
                    cudaMemcpy(m_buffers.d_pickFanOff, offP, 4 * sizeof(int),
                               cudaMemcpyHostToDevice);
                    if (!fanPackIds.empty())
                        cudaMemcpy(m_buffers.d_pickFan, fanPackIds.data(),
                                   fanPackIds.size() * sizeof(int), cudaMemcpyHostToDevice);
                }
                // [SEED-PROBE] the HOST shells fed to the pick kernel (sizes
                // before the kernel's skip filter) - comparison baseline for
                // the official's ValidTrianglesAround.
                if (seedProbeScores)
                {
                    const auto& htP2 = htPack[(size_t)h_triangleIndexToBreak];
                    printf("[seed-probe] gpu-pack f=%ld tri=%d corners=(%d,%d,%d)"
                           " shellN=(%d,%d,%d) nSkip=%d useMask=%d\n",
                           (long)m_framesRun, h_triangleIndexToBreak,
                           (int)htP2[0], (int)htP2[1], (int)htP2[2],
                           offP[1] - offP[0], offP[2] - offP[1], offP[3] - offP[2],
                           (int)m_triangleToSkip.size() + (int)m_userSkip.size(),
                           (int)useMask);
                    fflush(stdout);
                }
            }
            if (m_buffers.d_vertexRest && m_buffers.d_pickFanOff && m_buffers.d_pickFan)
            {
                sofa::gpu::cuda::launchOfficialPickKernel(m_buffers,
                    h_triangleIndexToBreak, m_effVertexMethod, useMask ? 1 : 0,
                    nTrisPick, (int)mstate->getSize(), wantVerify, seedProbeScores);
                if (!wantVerify)
                {
                    // PRODUCTION: device-resident.
                    officialPickDeviceUsed = true;
                    devicePickDone = true;
                    cudaMemcpy(&h_vertexIndexToBreak, m_buffers.d_vertexIndexToBreak,
                               sizeof(int), cudaMemcpyDeviceToHost);
                    CudaVec3d devPa; cudaMemcpy(&devPa, m_buffers.d_fractureStartPoint,
                               sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                    CudaVec3d devDr; cudaMemcpy(&devDr, m_buffers.d_fractureDirection,
                               sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                    sx = devPa.x; sy = devPa.y; sz = devPa.z;
                    h_dir = devDr;
                    // [SEED-PROBE] diagnostic-only: the kernel's full-precision
                    // per-corner scores + valid fan sizes, for comparing the
                    // vertex tie against the official engine's own pick.
                    if (seedProbeScores && m_buffers.d2hPinnedOfficialPick)
                    {
                        cudaMemcpy(m_buffers.d2hPinnedOfficialPick,
                                   m_buffers.d_officialPickVerify,
                                   sizeof(TearingBuffers::OfficialPickVerify),
                                   cudaMemcpyDeviceToHost);
                        const auto& pv = *m_buffers.d2hPinnedOfficialPick;
                        printf("[seed-probe] gpu-scores f=%ld tri=%d vtx=%d"
                               " sd=(%.17g,%.17g,%.17g) fanN=(%d,%d,%d)\n",
                               (long)m_framesRun, h_triangleIndexToBreak, pv.vertex,
                               pv.sd0, pv.sd1, pv.sd2,
                               pv.fanN[0], pv.fanN[1], pv.fanN[2]);
                        // [SEED-PROBE] the device stress table's top-3 triangles
                        // (diagnostic-only D2H) - shows whether a split-created
                        // element carries the stress the official sees.
                        if (m_buffers.d_maxStress && m_buffers.numTriangles > 0)
                        {
                            std::vector<double> st((size_t)m_buffers.numTriangles, 0.0);
                            if (cudaMemcpy(st.data(), m_buffers.d_maxStress,
                                           (size_t)m_buffers.numTriangles * sizeof(double),
                                           cudaMemcpyDeviceToHost) == cudaSuccess)
                            {
                                int b0 = -1, b1 = -1, b2 = -1;
                                double v0 = -1e300, v1 = -1e300, v2 = -1e300;
                                for (int t = 0; t < m_buffers.numTriangles; ++t)
                                {
                                    const double v = st[(size_t)t];
                                    if (!(v == v)) continue;   // NaN
                                    if (v > v0) { v2=v1; b2=b1; v1=v0; b1=b0; v0=v; b0=t; }
                                    else if (v > v1) { v2=v1; b2=b1; v1=v; b1=t; }
                                    else if (v > v2) { v2=v; b2=t; }
                                }
                                printf("[seed-probe] gpu-top f=%ld n=%d"
                                       " t0=(%d,%.9g) t1=(%d,%.9g) t2=(%d,%.9g)\n",
                                       (long)m_framesRun, m_buffers.numTriangles,
                                       b0, v0, b1, v1, b2, v2);
                                fflush(stdout);
                                // [SEED-PROBE] the device stress table's top-3 triangles (diagnostic-only D2H) - shows whether a
                                // split-created element carries the stress the official sees.
                                if (m_buffers.d_blockMaxVal && m_buffers.d_blockMaxIdx
                                    && m_buffers.d_blockValid && m_buffers.numBlocks > 0)
                                {
                                    const int nb = m_buffers.numBlocks;
                                    std::vector<double> bv((size_t)nb, -1e300);
                                    std::vector<int> bi((size_t)nb, -1), bva((size_t)nb, 0);
                                    cudaMemcpy(bv.data(), m_buffers.d_blockMaxVal,
                                               (size_t)nb * sizeof(double), cudaMemcpyDeviceToHost);
                                    cudaMemcpy(bi.data(), m_buffers.d_blockMaxIdx,
                                               (size_t)nb * sizeof(int), cudaMemcpyDeviceToHost);
                                    cudaMemcpy(bva.data(), m_buffers.d_blockValid,
                                               (size_t)nb * sizeof(int), cudaMemcpyDeviceToHost);
                                    int k0 = -1, k1 = -1, k2 = -1;
                                    double q0 = -1e300, q1 = -1e300, q2 = -1e300;
                                    for (int b = 0; b < nb; ++b)
                                    {
                                        if (!bva[(size_t)b]) continue;
                                        const double v = bv[(size_t)b];
                                        if (v > q0) { q2=q1; k2=k1; q1=q0; k1=k0; q0=v; k0=b; }
                                        else if (v > q1) { q2=q1; k2=k1; q1=v; k1=b; }
                                        else if (v > q2) { q2=v; k2=b; }
                                    }
                                    printf("[seed-probe] gpu-blk f=%ld nb=%d"
                                           " b0=(%d,%.9g) b1=(%d,%.9g) b2=(%d,%.9g)\n",
                                           (long)m_framesRun, nb,
                                           k0, q0, k1, q1, k2, q2);
                                    fflush(stdout);
                                }
                            }
                        }
                    }
                }
                else
                {
                    cudaMemcpy(m_buffers.d2hPinnedOfficialPick,
                               m_buffers.d_officialPickVerify,
                               sizeof(TearingBuffers::OfficialPickVerify),
                               cudaMemcpyDeviceToHost);
                    officialPickVerifyH = *m_buffers.d2hPinnedOfficialPick;
                    officialPickVerifyRan = true;
                    // the host twin ran above (officialPickHost) and the
                    // readback block below publishes the host values (the
                    // authoritative bytes whether or not the A/B passes);
                    // the A/B compare runs right after that publish.
                }
            }
        }

        // ---- STAGE B (the device-resident pipeline): the certification window --
        const bool tearVerifyWindow = detCheckEnabled()
                                    || stageVerifyAllEnabled()
                                    || (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
                                    || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
                                    || (getenv("SOFA_CUDA_MARCH_VERIFY") != nullptr)
                                    || (getenv("SOFA_TEARING_KBENCH") != nullptr)
                                    || (getenv("SOFA_TEARING_VERBOSE") != nullptr)
                                    || m_buffers.auditActive
                                    || m_pickHostLatch || m_endpointsHostLatch;
        // [TEST/PROD SEPARATION] the (m_pickChecks < 8) / (m_endpointsChecks
        // < 8) auto-windows are GONE: without the verify envs (or a latch)
        // this window stays closed and the pick-seed kernel runs production
        // (device-only) from frame 1, like the official pick above.
        if (m_buffers.d_pickResult && m_buffers.d2hPinnedPick && !m_pickHostLatch
            && !officialPickUsed && !officialPickDeviceUsed)
        {
            // [SUGGESTION-1: LAZY K3] this legacy pick consumes d_vertexScore
            // (K3's output) - if the runner skipped K3 this frame (production
            // gate), accumulate it now. Same stream order as the runner's
            // launch had (after K2 pass-2's zeroing), so the bytes are
            // identical to the ungated path.
            if (k3Skipped)
            {
                sofa::gpu::cuda::launchAccumulateVertexScoresKernel(
                    m_buffers.d_triangleVertices, m_buffers.d_maxStress,
                    m_buffers.d_vertexPos,
                    m_buffers.numTriangles, m_buffers.numVertices,
                    m_effVertexMethod, m_buffers.d_vertexScore);
            }
            const bool pickVerify = (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
                                || stageVerifyAllEnabled();
            const int hvt = h_triangleIndexToBreak;
            sofa::gpu::cuda::launchPickSeedKernel(m_buffers, hvt);
            if (!tearVerifyWindow)
            {
                // PRODUCTION (window closed): the pick kernel's result stays device-resident;
                // no readback or verdict runs.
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
                CudaVec3d rpDir; cudaMemcpy(&rpDir, m_buffers.d_principalDirGlobal + hvt, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                CudaVec3d rp0, rp1, rp2;
                cudaMemcpy(&rp0, m_buffers.d_vertexPos + rv0, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                cudaMemcpy(&rp1, m_buffers.d_vertexPos + rv1, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                cudaMemcpy(&rp2, m_buffers.d_vertexPos + rv2, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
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
                CudaVec3d rHdir = CudaVec3d::make(1.0f,0.0f,0.0f);
                if (rfl > 1e-6f) { rHdir.x = rfrx/rfl; rHdir.y = rfry/rfl; rHdir.z = rfrz/rfl; }
                const bool dirBitExact = (pk.dx==rHdir.x && pk.dy==rHdir.y && pk.dz==rHdir.z);
                if (!dirBitExact) ok = false;
                // Seed POSITION: the march is anchored on it, so a last-bit change
                // here changes the crack path even with an identical vertex.
                const CudaVec3d rBestP = (rbest == rv0) ? rp0 : (rbest == rv1) ? rp1 : rp2;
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
            // [SUGGESTION-1: LAZY K3] the score readbacks below only feed the
            // LEGACY pick (officialPickUsed replaces the pick but keeps the
            // position readbacks). If the runner skipped K3 this frame, the
            // scores must be accumulated before the copies - same stream
            // order as the runner's launch had, byte-identical result.
            if (!officialPickUsed && k3Skipped)
            {
                sofa::gpu::cuda::launchAccumulateVertexScoresKernel(
                    m_buffers.d_triangleVertices, m_buffers.d_maxStress,
                    m_buffers.d_vertexPos,
                    m_buffers.numTriangles, m_buffers.numVertices,
                    m_effVertexMethod, m_buffers.d_vertexScore);
            }
            unsigned long long s0 = 0, s1 = 0, s2 = 0;
            CudaVec3d pDir; pDir.x = 1.0f; pDir.y = 0.0f; pDir.z = 0.0f;
            CudaVec3d p0, p1, p2; p0.x=p0.y=p0.z=0.0f; p1=p0; p2=p0;
            {
                int minV = v0, maxV = v0;
                if (v1 < minV) minV = v1; if (v1 > maxV) maxV = v1;
                if (v2 < minV) minV = v2; if (v2 > maxV) maxV = v2;
                if (minV >= 0 && (maxV - minV) <= 64)
                {
                    unsigned long long sR[65]; CudaVec3d pR[65];
                    const int span = maxV - minV + 1;
                    cudaMemcpy(sR, m_buffers.d_vertexScore + minV, (size_t)span * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(pR, m_buffers.d_vertexPos   + minV, (size_t)span * sizeof(CudaVec3d),            cudaMemcpyDeviceToHost);
                    s0 = sR[v0-minV]; s1 = sR[v1-minV]; s2 = sR[v2-minV];
                    p0 = pR[v0-minV]; p1 = pR[v1-minV]; p2 = pR[v2-minV];
                    cudaMemcpy(&pDir, m_buffers.d_principalDirGlobal + h_triangleIndexToBreak, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                }
                else
                {
                    cudaMemcpy(&s0, m_buffers.d_vertexScore + v0, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&s1, m_buffers.d_vertexScore + v1, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&s2, m_buffers.d_vertexScore + v2, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&pDir, m_buffers.d_principalDirGlobal + h_triangleIndexToBreak, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&p0, m_buffers.d_vertexPos + v0, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&p1, m_buffers.d_vertexPos + v1, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                    cudaMemcpy(&p2, m_buffers.d_vertexPos + v2, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                }
            }

            if (officialPickUsed)
            {
                // THE OFFICIAL PICK (resolved above) replaces the K3-score pick.
                // The seed POSITION comes from the same device bytes as before
                // (the march is anchored on it); the direction below is unchanged.
                h_vertexIndexToBreak = officialPickVtx;
                const CudaVec3d bestP = (officialPickVtx == v0) ? p0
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
            const CudaVec3d bestP = (best == v0) ? p0 : (best == v1) ? p1 : p2;
            sx = bestP.x; sy = bestP.y; sz = bestP.z;
            }

            const double nrx = (p1.y-p0.y)*(p2.z-p0.z) - (p1.z-p0.z)*(p2.y-p0.y);
            const double nry = (p1.z-p0.z)*(p2.x-p0.x) - (p1.x-p0.x)*(p2.z-p0.z);
            const double nrz = (p1.x-p0.x)*(p2.y-p0.y) - (p1.y-p0.y)*(p2.x-p0.x);
            const double nl = std::sqrt(nrx*nrx + nry*nry + nrz*nrz);
            const double nx = (nl > 1e-6) ? nrx/nl : 1.0;
            const double ny = (nl > 1e-6) ? nry/nl : 0.0;
            const double nz = (nl > 1e-6) ? nrz/nl : 0.0;
            const double frx = ny*pDir.z - nz*pDir.y;
            const double fry = nz*pDir.x - nx*pDir.z;
            const double frz = nx*pDir.y - ny*pDir.x;
            const double fl = std::sqrt(frx*frx + fry*fry + frz*frz);
            if (fl > 1e-6) { h_dir.x = frx/fl; h_dir.y = fry/fl; h_dir.z = frz/fl; }
            else { h_dir.x = 1.0; h_dir.y = 0.0; h_dir.z = 0.0; }

            // Publish the host pick's results to the device buffers the
            // endpoints/march/stage-11 kernels read. UNCONDITIONAL (was
            // det-check-only): the host pick is the fallback path (the pick
            // A/B latch) and the officialPick path - both must feed the
            // device-resident pipeline even when the pick kernel did not run.
            {
                const CudaVec3d selP = (h_vertexIndexToBreak == v0) ? p0
                                     : (h_vertexIndexToBreak == v1) ? p1 : p2;
                cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak, sizeof(int), cudaMemcpyHostToDevice);
                cudaMemcpy(m_buffers.d_fractureStartPoint, &selP, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                if (officialPickVerifyRan && officialPickUsed)
                {
                    // [PHASE 4 pick-gpu A/B] the official pick kernel vs the host twin: scores,
                    // fans and seed checked bit-exact; a mismatch latches the host fallback.
                    const TearingBuffers::OfficialPickVerify& pv = officialPickVerifyH;
                    const char* why = nullptr;
                    bool ok = (pv.ok == 1);
                    // scores compared in the official's own precision (the
                    // record carries the kernel's exact double scores)
                    if (ok && pv.vertex != h_vertexIndexToBreak) { why = "vertex"; ok = false; }
                    if (ok && pv.sd0 != (double)officialScoreH[0]) { why = "score0"; ok = false; }
                    if (ok && pv.sd1 != (double)officialScoreH[1]) { why = "score1"; ok = false; }
                    if (ok && pv.sd2 != (double)officialScoreH[2]) { why = "score2"; ok = false; }
                    if (ok && (pv.px != selP.x || pv.py != selP.y || pv.pz != selP.z)) { why = "seedpos"; ok = false; }
                    if (ok && (pv.dx != h_dir.x || pv.dy != h_dir.y || pv.dz != h_dir.z)) { why = "dir"; ok = false; }
                    if (ok) for (int c = 0; c < 3; ++c)
                    {
                        if (pv.fanN[c] != (int)officialFanH[c].size())
                            { why = (c == 0) ? "fanN0" : (c == 1) ? "fanN1" : "fanN2"; ok = false; break; }
                        const int nc = std::min<int>(pv.fanN[c], TearingBuffers::OPV_FAN_CAP);
                        for (int q = 0; q < nc; ++q)
                            if (pv.fan[c][q] != officialFanH[c][q])
                                { why = (c == 0) ? "fan0" : (c == 1) ? "fan1" : "fan2"; ok = false; break; }
                        if (!ok) break;
                    }
                    if (!ok)
                    {
                        m_pickHostLatch = true;
                        ++verifyPick().mismatched;
                        verifyPick().latched = true;
                        fprintf(stderr, "[pick-official-opt] device pick != host -> permanent host fallback "
                                        "first-diff=%s (vtx dev=%d host=%d fanTrunc=%d frame=%ld)\n",
                                why ? why : "ok-flag", pv.vertex, h_vertexIndexToBreak,
                                pv.fanTrunc, (long)m_framesRun);
                    }
                    else
                    {
                        ++m_officialPickChecks;
                        ++verifyPick().checked;   // [STAGE-VERIFY] the pick row
                        if (getenv("SOFA_TEARING_VERBOSE"))
                        {
                            fprintf(stderr, "[pick-official-opt] A/B ok (%d checks, frame=%ld tri=%d vtx=%d)\n",
                                    m_officialPickChecks, (long)m_framesRun, h_triangleIndexToBreak,
                                    h_vertexIndexToBreak);
                            fflush(stderr);
                        }
                    }
                }
            }
            detCheckHash("K4dir", m_buffers.d_fractureDirection, sizeof(CudaVec3d), m_framesRun);
            tearing_profile::add("cpu.pick.readback", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - pkRb0);
            tearing_profile::add("cpu.pick+direction", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - tp0);
        }
        // THEIR OUTPUTS (d_maxStress / d_triangleIdsOverThreshold): published
        if (showTearableCandidates.getValue())
        {
            if (h_triangleIndexToBreak >= 0 && m_buffers.d_maxStress)
            {
                // d_maxStress is a DOUBLE row (K1's kernel signature): a
                // sizeof(float) copy read only the low word of the double.
                double msv = 0.0;
                cudaMemcpy(&msv, m_buffers.d_maxStress + h_triangleIndexToBreak,
                           sizeof(double), cudaMemcpyDeviceToHost);
                maxStress.setValue((Real)msv);
            }
            if (m_buffers.d_maxStress && m_buffers.numTriangles > 0)
            {
                std::vector<double> allStress((size_t)m_buffers.numTriangles, 0.0);
                if (cudaMemcpy(allStress.data(), m_buffers.d_maxStress,
                               allStress.size() * sizeof(double),
                               cudaMemcpyDeviceToHost) == cudaSuccess)
                {
                    // their filter: stress >= d_stressThreshold, compared in
                    // the official's Real precision (no margin)
                    const Real thr = m_effRupture;
                    sofa::type::vector<int> cands;
                    for (int t = 0; t < m_buffers.numTriangles; ++t)
                        if ((Real)allStress[(size_t)t] >= thr) cands.push_back(t);
                    triangleIdsOverThreshold.setValue(cands);
                }
            }
        }
        if (getenv("SOFA_CUDA_PICKDIAG"))
            fprintf(stderr, "[pick-final] f=%ld tri=%d vtx=%d dir=%.9g,%.9g,%.9g pos=%.9g,%.9g,%.9g\n",
                    m_framesRun, h_triangleIndexToBreak, h_vertexIndexToBreak,
                    h_dir.x, h_dir.y, h_dir.z, sx, sy, sz);
        // [SEED-PROBE] diagnostic-only (env-gated by SOFA_TEARING_SEED_PROBE):
        // the same tag the official engine prints after its AnimateEnd
        // detection, so the per-frame triangle/vertex picks can be compared.
        // Reads only, changes nothing.
        if (getenv("SOFA_TEARING_SEED_PROBE") != nullptr)
        {
            printf("[seed-probe] gpu f=%ld tri=%d vert=%d\n", m_framesRun,
                   h_triangleIndexToBreak, h_vertexIndexToBreak);
            fflush(stdout);
        }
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
                    // THE SEED POSITION computed in the HOST pick+direction block above, from the AUTHORITATIVE
                    // device-side positions (D2H of the 3 breaking-triangle vertices).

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
                        {
                            const CudaVec3d selPR = CudaVec3d::make(sx, sy, sz);
                            cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak, sizeof(int), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureStartPoint, &selPR, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                        }
                    }

                    // A controlled cut scene may define the desired incision
                    // axis from the tool trajectory instead of the local
                    // principal-stress direction. Publish the normalized
                    // override before endpoint generation so both the host
                    // march and device kernels consume the same direction.
                    const sofa::type::Vec3f requestedCutDir = fractureDirectionOverride.getValue();
                    const float requestedCutDirNorm = requestedCutDir.norm();
                    if (requestedCutDirNorm > 1e-8f && std::isfinite(requestedCutDirNorm))
                    {
                        h_dir = CudaVec3d::make(requestedCutDir[0] / requestedCutDirNorm,
                                                requestedCutDir[1] / requestedCutDirNorm,
                                                requestedCutDir[2] / requestedCutDirNorm);
                        cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf("[stage] scene fracture-direction override=(%.3f,%.3f,%.3f)\n",
                                   h_dir.x, h_dir.y, h_dir.z);
                    }

                    // ---- [K-VERIFY] OUR KERNELS vs THE ACTUAL OFFICIAL PLUGIN ----
                    {
                        static const char* kvEnv = getenv("SOFA_TEARING_KERNEL_VERIFY");
                        // STAGE-OUTPUT EQUALITY (stage 3: seed selection): the comparison below is ALWAYS accumulated into the
                        // audit (a fresh capture costs a handful of compares); the PRINT stays deep-debug gated.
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
                    // Two-directional march the REPLICATED official
                    // These endpoint values are only valid when endpointsOk is
                    // true. Initialize the payload anyway: the latched path
                    // publishes the struct even on an invalid-fan frame, and
                    // that frame must not copy indeterminate host values to
                    // device memory. The consumer checks pub.ok before use.
                    double endCx = 0.0, endCy = 0.0, endCz = 0.0;
                    double endBx = 0.0, endBy = 0.0, endBz = 0.0;
                    bool endpointsOk = true;
                    int hostFan[2] = { -1, -1 };   // DIVERGENCE FORENSICS: the host's per-leg fan triangle
                    const double te0 = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: endpoints start
                    const float dn = sqrtf(h_dir.x * h_dir.x + h_dir.y * h_dir.y + h_dir.z * h_dir.z);
                    const float ux = (dn > 1e-12f) ? h_dir.x / dn : 0.0f;
                    const float uy = (dn > 1e-12f) ? h_dir.y / dn : 0.0f;
                    const float uz = (dn > 1e-12f) ? h_dir.z / dn : 0.0f;
                    // THE KERNEL'S ACTUAL INPUTS (verify-only: 3 tiny D2H, only
                    // when the referee runs). The kernel overwrites its host args
                    // with these same buffers, so reading them is what makes the
                    // A/B compare like with like.
                    int refSeed = h_vertexIndexToBreak;
                    CudaVec3d refPa = CudaVec3d::make(sx, sy, sz);
                    CudaVec3d refDir = h_dir;
                    if (endpointsHostRef)
                    {
                        if (m_buffers.d_vertexIndexToBreak)
                            cudaMemcpy(&refSeed, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
                        if (m_buffers.d_fractureStartPoint)
                            cudaMemcpy(&refPa, m_buffers.d_fractureStartPoint, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                        if (m_buffers.d_fractureDirection)
                            cudaMemcpy(&refDir, m_buffers.d_fractureDirection, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                    }
                    // CudaTearingKernels.cu L669-672 verbatim, in double
                    const double refDn = std::sqrt(refDir.x * refDir.x + refDir.y * refDir.y + refDir.z * refDir.z);
                    const double refUx = (refDn > 1e-12) ? refDir.x / refDn : 0.0;
                    const double refUy = (refDn > 1e-12) ? refDir.y / refDn : 0.0;
                    const double refUz = (refDn > 1e-12) ? refDir.z / refDn : 0.0;
                    const CudaVec3d* xdev = nullptr;
                    if constexpr (std::is_same_v<typename DataTypes::Real, double>)
                        xdev = m_buffers.d_vertexPos;   // the phase-1 float32 mirror
                    else
                        xdev = static_cast<const CudaVec3d*>(xcoords.deviceRead());
                    // (h_vertexIndexToBreak comes from the HOST pick block above
                    if (m_endpointsHostLatch && !tearVerifyWindow)
                    {
                        int devSeed = -1;
                        cudaMemcpy(&devSeed, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
                        CudaVec3d devPa; cudaMemcpy(&devPa, m_buffers.d_fractureStartPoint, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                        CudaVec3d devDir; cudaMemcpy(&devDir, m_buffers.d_fractureDirection, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                        h_vertexIndexToBreak = devSeed;
                        h_dir = devDir;
                        sx = devPa.x; sy = devPa.y; sz = devPa.z;
                    }
                    const int h_vertexIndexToBreak_read = h_vertexIndexToBreak;
                    if (endpointsHostRef && fractureMaxLength.getValue() > 0.0f)
                    {
                        // devComputeEndPoints' fml branch, in double, on the
                        // kernel's own Pa / unit direction (L1011-1021)
                        const double L = (double)fractureMaxLength.getValue();
                        endCx = refPa.x + refUx * L; endCy = refPa.y + refUy * L; endCz = refPa.z + refUz * L;
                        endBx = refPa.x - refUx * L; endBy = refPa.y - refUy * L; endBz = refPa.z - refUz * L;
                    }
                    else if (endpointsHostRef)
                    {
                        for (int leg = 0; leg < 2 && endpointsOk; ++leg)
                        {
                            const double sgn = (leg == 0) ? 1.0 : -1.0;
                            const sofa::type::Vec<3, Real> dirLegS((Real)refUx * (Real)sgn,
                                                                   (Real)refUy * (Real)sgn,
                                                                   (Real)refUz * (Real)sgn);
                            const int fanTri = m_triangleGeo->getTriangleInDirection(refSeed, dirLegS);
                            hostFan[leg] = fanTri;
                            if (fanTri < 0 || fanTri >= nTrisM)
                            {
                                // THEIR FAILURE BRANCH (their computeIntersectionNeighborTriangle
                                // L62-63: getTriangleInDirection < 0 -> InvalidID -> their
                                // computeEndPointsNeighboringTriangles returns false -> their
                                // algoFracturePath L129 returns): no endpoints this frame.
                                endpointsOk = false; break;
                            }
                            const auto& triNow = m_triangleTopology->getTriangles()[fanTri];
                            int localA = -1;
                            for (int c = 0; c < 3; ++c)
                                if ((int)triNow[c] == refSeed) { localA = c; break; }
                            if (localA < 0) { endpointsOk = false; break; }
                            const auto& eIds = m_triangleTopology->getEdgesInTriangle(fanTri);
                            const auto& e = m_triangleTopology->getEdge(eIds[localA]);
                            // the opposite edge's vertex positions, from the AUTHORITATIVE
                            // device side (the host mirror may be stale in the deletion
                            // scenes - measured garbage seed positions there)
                            CudaVec3d pE0d, pE1d;
                            cudaMemcpy(&pE0d, (const void*)&xdev[(std::size_t)e[0]], sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                            cudaMemcpy(&pE1d, (const void*)&xdev[(std::size_t)e[1]], sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                            // devComputeEndPoints' leg branch, in double, on the
                            // kernel's own Pa / unit direction (L1036-1052)
                            const double dx0 = pE0d.x - refPa.x, dy0 = pE0d.y - refPa.y, dz0 = pE0d.z - refPa.z;
                            const double dx1 = pE1d.x - refPa.x, dy1 = pE1d.y - refPa.y, dz1 = pE1d.z - refPa.z;
                            const double len = std::sqrt(dx0*dx0 + dy0*dy0 + dz0*dz0)
                                             + std::sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1);
                            if (leg == 0) { endCx = refPa.x + refUx * len; endCy = refPa.y + refUy * len; endCz = refPa.z + refUz * len; }
                            else          { endBx = refPa.x - refUx * len; endBy = refPa.y - refUy * len; endBz = refPa.z - refUz * len; }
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
                        {
                            const CudaVec3d paPub = CudaVec3d::make(sx, sy, sz);
                            cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak_read, sizeof(int), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureStartPoint, &paPub, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                        }
                    }
                    // ---- STAGE 7 ON DEVICE: computeEndPoints ----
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
                // PRODUCTION (window closed): the verify readback is retired, but the march launch below passes
                // endCx/endBz as EXPLICIT host args - so the endpoints result must still be ADOPTED here.
                cudaMemcpy(m_buffers.d2hPinnedEndPoints, m_buffers.d_endPoints,
                    sizeof(TearingBuffers::EndPointsResult), cudaMemcpyDeviceToHost);
                const TearingBuffers::EndPointsResult ep = *m_buffers.d2hPinnedEndPoints;
                endCx = ep.endCx; endCy = ep.endCy; endCz = ep.endCz;
                endBx = ep.endBx; endBy = ep.endBy; endBz = ep.endBz;
                endpointsOk = (ep.ok != 0);
            }
            else
            {
            // Synchronous D2H from pinned memory: ONE API call instead of the cudaMemcpyAsync + cudaEventRecord +
            // cudaEventSynchronize triple, which cost ~80 us of pure WDDM overhead per detection frame.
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
                            // THREE-WAY BYTE DUMP (frame-21 fanB forensics): the kernel reads d_vertexPos (captured at phase-1
                            // top), the edge reads use xdev (captured in the Losange), the host wedge uses xh.
                            for (int k = 0; k < nDev && k < 8; ++k)
                            {
                                const int t = devT[k];
                                for (int c = 0; c < 3; ++c)
                                {
                                    const int v = devConn[(size_t)k * 3 + c];
                                    CudaVec3d xd, xdV;
                                    cudaMemcpy(&xd, (const void*)&xdev[v], sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                                    cudaMemcpy(&xdV, (const void*)&m_buffers.d_vertexPos[v], sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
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
                            const CudaVec3d paPub = CudaVec3d::make(sx, sy, sz);
                            cudaMemcpy(m_buffers.d_vertexIndexToBreak, &h_vertexIndexToBreak_read, sizeof(int), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureStartPoint, &paPub, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
                            cudaMemcpy(m_buffers.d_fractureDirection, &h_dir, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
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
                    // DIVERGENCE FORENSICS: the device trio the endpoints/march kernels consume vs the host pick state
                    // this frame.
                    {
                        int dSeed = -1; CudaVec3d dPa, dDir;
                        cudaMemcpy(&dSeed, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
                        cudaMemcpy(&dPa, m_buffers.d_fractureStartPoint, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                        cudaMemcpy(&dDir, m_buffers.d_fractureDirection, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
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

        // Device-resident geometry for the walk: the phase-1 float32 mirror in
        // double scenes, the live device vector in float scenes (the pointer the
        // certified path has always passed). Declared in this scope because the
        // production march below (outside the audit bracket) reads it too.
        const void* marchPosDevice = nullptr;
        if constexpr (std::is_same_v<typename DataTypes::Real, double>)
            marchPosDevice = (const void*)m_buffers.d_vertexPos;
        else
            marchPosDevice = xcoords.deviceRead();

        // [K-BENCH walk] the GPU walk vs the host march (the SAME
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
                        const bool auditVerifyOn = (saEnvW && saEnvW[0]) && (!sacEnvW || sacEnvW[0] != 0x30);   // (the A/B no longer fires from the audit ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¾ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¯ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¿ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â½ only from KBENCH)
                        const bool walkAB = (kbEnvW && kbEnvW[0]);
                        if (walkAB && endpointsOk)
                        {
                            const int R = 50;
                            double gWalk = 0.0;
                            for (int r = 0; r < R; ++r)
                                gWalk += sofa::gpu::cuda::launchCrackMarch2Kernel(
                                    marchPosDevice, m_buffers.d_triangleConnectivity,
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
                    // [NBR-CHECK] diagnostic (SOFA_TEARING_NBR_CHECK): is the
                    // device neighbour table still consistent with the current
                    // connectivity + fan table? Prints on every tear frame.
                    if (getenv("SOFA_TEARING_NBR_CHECK"))
                    {
                        int zero = 0;
                        cudaMemcpy(m_buffers.d_adjScratch, &zero, sizeof(int), cudaMemcpyHostToDevice);
                        sofa::gpu::cuda::launchNbrCheckKernel(
                            m_buffers.d_triangleConnectivity, nTrisM, m_numVertices,
                            m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
                            m_buffers.d_triangleNeighbors, m_buffers.d_adjScratch, 32);
                        int nbrHits = -1;
                        cudaMemcpy(&nbrHits, m_buffers.d_adjScratch, sizeof(int), cudaMemcpyDeviceToHost);
                        if (nbrHits != 0)
                        {
                            int nbrRecs[1 + 4 * 32];
                            const int nRep = std::min(nbrHits, 32);
                            cudaMemcpy(nbrRecs, m_buffers.d_adjScratch + 1,
                                       4 * nRep * sizeof(int), cudaMemcpyDeviceToHost);
                            printf("[nbr-check] f=%ld tris=%d verts=%d STALE=%d\n",
                                   (long)m_framesRun, nTrisM, m_numVertices, nbrHits);
                            for (int q = 0; q < nRep; ++q)
                                printf("[nbr-check]   t=%d e=%d stored=%d expected=%d\n",
                                       nbrRecs[4*q], nbrRecs[4*q+1], nbrRecs[4*q+2], nbrRecs[4*q+3]);
                        }
                        else
                            printf("[nbr-check] f=%ld tris=%d verts=%d OK\n",
                                   (long)m_framesRun, nTrisM, m_numVertices);
                        fflush(stdout);
                    }
                    const double walkMs = endpointsOk
                        ? sofa::gpu::cuda::launchCrackMarch2Kernel(
                            marchPosDevice, m_buffers.d_triangleConnectivity,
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
                        : 0.0;   // their computeEndPointsNeighboringTriangles failed ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¾ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¾ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ no path this frame

                    // DETERMINISM CHECK: the walk's stage output (the crack path).
                    detCheckHash("walkN",  m_buffers.d_crackNCrossed, 2 * sizeof(int), m_framesRun);
                    detCheckHash("walkSteps", m_buffers.d_crackSteps,
                                 2 * CRACK_MARCH_MAX_STEPS * sizeof(sofa::gpu::cuda::CrackStepGPU), m_framesRun);

                    // Copy BOTH walk results back.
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
                    printf("[stage] f=%ld engine=%s seedTri=%d seedPos=(%.2f,%.2f) seedVert=%d dir=(%.3f,%.3f) nSteps=%d nF=%d nB=%d",
                           (long)m_framesRun, this->getName().c_str(), h_triangleIndexToBreak, sx, sy,
                           h_vertexIndexToBreak, (float)h_dir.x, (float)h_dir.y, nSteps,
                           nForward, nBackward);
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

                    // ---- WALK-OUTPUT VALIDATION a garbage march (e.g.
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
                    {
                        // Pacing (the official InfinyTech3D d_stepModulo): at most one
                        // split event every tearStepModulo frames. Default 1 = the
                        // crack-tip propagation regime (the next event extends the
                        // previous crack's tip). Larger values space the events out so
                        // each crack lands in fresh territory below the blade.
                        ++m_stepCounter;
                        const int modulo = m_effStepModulo;
                        // The explicit official alias uses `counter > step`,
                        // resetting when a fracture is attempted. Keep legacy
                        // tearStepModulo semantics when the alias is not set.
                        const bool officialWait = step.isSet() && m_stepCounter <= modulo;
                        const bool legacyWait = !step.isSet() && modulo > 1 && (m_stepCounter % modulo) != 0;
                        if (officialWait || legacyWait)
                        {
                            // not this frame: drop the pending detection entirely
                        }
                        else
                        {
                        if (step.isSet()) m_stepCounter = 0;
                        // (h_vertexIndexToBreak is the HOST pick's result ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¾ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¾Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¯ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¿ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â½ no D2H)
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
                        // ---- PRODUCTION FILL: the certified handoff.
                        m_pendingSplit = true;
                        m_pendingSteps.clear();
                        m_pendingSeedIdx = h_vertexIndexToBreak_local;
                        m_pendingSeedTri = h_triangleIndexToBreak;   // their m_maxStressTriangleIndex (the literal mode's T-junction branch needs it)
                        m_pendingSeedPos[0] = sx; m_pendingSeedPos[1] = sy; m_pendingSeedPos[2] = sz;
                        m_pendingDir[0] = h_dir.x; m_pendingDir[1] = h_dir.y; m_pendingDir[2] = h_dir.z;
                        m_pendingEndC[0] = endCx; m_pendingEndC[1] = endCy; m_pendingEndC[2] = endCz;
                        m_pendingEndB[0] = endBx; m_pendingEndB[1] = endBy; m_pendingEndB[2] = endBz;
                        m_pendingEndOk = endpointsOk;     // the real stage-4 verdict
                                                          // (their skip semantics at
                                                          // the commit gate)
                        m_pendingWalkMs = totalWalkMs;
                        m_pendingNForward = 0;   // the detect-phase counts were not
                        m_pendingNBackward = 0;  // read back (device-resident); the
                                                 // commit march overwrites both from
                                                 // its own d_crackNCrossed readback
                        }
                        }
                        m_buffers.gpu_cut_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tCut0).count();
                    }  // end split mode (the only mode: split+incise)
                 }
                 // REMOVED (stage-7 blocker): this block cleared m_buffersAllocated here, at the END of addForce, on
                 // every frame a DETECTION fired.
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

// OFFICIAL DIRECTION REPLICA (officialDirection=true)
template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::computeOfficialFractureDirection(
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

// [MULTI-INSTANCE FIX] the commit-time edge table (OPT-32) and the commit-time triangle-diff staging
// (OPT-P2g) are PER-INSTANCE members now (m_edge* / m_diff*; declared in CudaTearingEngineUpdated.h).
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::prewarmEdgeTable(std::size_t nTriangles)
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
    m_edgeScanStamp.assign(cap, 0u);   // [OPT-3 COMMIT-AUDIT]
    m_edgeOrient.assign(cap, 1u);      // [ORIENT-INCR] 1 = (min,max); see header
}

// [ROUND2 OPT-R2b] prewarmCommitStaging: allocate the commit's pinned connectivity staging + the
// commit-diff staging at INIT instead of inside the first tear's commit frame.
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::prewarmCommitStaging(std::size_t nTriangles)
{
    const std::size_t needTris = nTriangles * 3;
    if (needTris > 0 && m_connPinnedCap < needTris)
    {
        // [ROUND3 DIFF-TEST HOOK "allocfail"] fail this (init-time) attempt
        // (default off): the commit's grow path must retry lazily and succeed,
        // or fall back to the pageable vector - never consume stale staging.
        static const bool dtAlloc =
            [](){ const char* e = getenv("SOFA_TEARING_DIFF_TEST"); return e && strstr(e, "allocfail"); }();
        if (dtAlloc)
        {
            printf("[diff-test] allocfail: failing prewarmCommitStaging's pinned allocation\n");
            fflush(stdout);
        }
        else
        {
        std::size_t cap = 16;
        while (cap < needTris + needTris / 2) cap <<= 1;   // same amortized headroom formula as the commit's grow path
        int* p = nullptr;
        if (cudaMallocHost((void**)&p, cap * sizeof(int)) == cudaSuccess)
        {
            if (m_connPinned) { cudaFreeHost(m_connPinned); m_connPinned = nullptr; }
            m_connPinned = p;
            m_connPinnedCap = cap;
            memset(m_connPinned, 0, cap * sizeof(int));   // fault the pages in here, not in the first tear frame
        }
        // on failure: leave m_connPinned/m_connPinnedCap untouched - the commit
        // retries the allocation lazily exactly as before this optimization.
        }
    }
    ensureCommitDiff();   // m_diffTried/m_diffOk semantics unchanged; on failure the commit falls back to the full-download path as before
}

template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::ensureCommitDiff()
{
    if (!m_diffTried)
    {
        m_diffTried = true;
        const bool coldProbe = getenv("SOFA_TEARING_COLD_PROBE") != nullptr;
        // [ROUND3 DIFF-TEST HOOK "allocfail"] fail the FIRST allocation attempt
        // (default off): exercises the m_diffTried/m_diffOk latch semantics -
        // after a failed attempt the diff path must report NOT usable (the
        // full-download fallback on every commit), never half-initialized.
        static const bool dtAlloc =
            [](){ const char* e = getenv("SOFA_TEARING_DIFF_TEST"); return e && strstr(e, "allocfail"); }();
        if (dtAlloc)
        {
            printf("[diff-test] allocfail: failing ensureCommitDiff's first allocation attempt\n");
            fflush(stdout);
            m_diffOk = false;
            return m_diffOk;
        }
        const auto tCd0 = std::chrono::steady_clock::now();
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
        if (coldProbe)
        {
            printf("[cold-probe] f=%ld ensureCommitDiff alloc (%.2f MB dev + %.2f MB pinned) took %.3f ms\n",
                   (long)m_framesRun,
                   (1 + 4 * kDiffRecCap) * 4.0 / 1048576.0,
                   (1 + 4 * kDiffRecCap) * 4.0 / 1048576.0,
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - tCd0).count());
            fflush(stdout);
        }
    }
    return m_diffOk;
}




template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::refreshVisuals(bool deviceTopologyValid)
{
    if (deviceTopologyValid && getenv("SOFA_GPU_MESH_SNAPSHOT"))
    {
        const auto& positions = mstate->read(core::vec_id::read_access::position)->getValue();
        gpu_mesh_snapshot::write<Coord>(positions.deviceRead(), positions.size(),
            m_buffers.d_triangleConnectivity, (size_t)m_triangleTopology->getNbTriangles(),
            (long)m_framesRun, "gpu-commit");
    }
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
            // [OPT-P2c] DEFER the visual rebuild to draw time.
            cvm->needUpdateTopology = true;
            // This SOFA 26.06 checkout's CudaVisualModel uses its host topology
            // container and does not expose the GPU-topology handoff API from
            // the reference fork. Marking it dirty makes it rebuild from the
            // committed container on the next visual update.
            const auto v0 = std::chrono::steady_clock::now();
            if (visProbe)
                printf("[visual-probe] f=%ld deferred(reinit removed)=%.3f ms\n",
                       (long)m_framesRun,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v0).count());
            // OPT-14: the stats below (lo/hi/rlo/rhi) feed only the VERBOSE printf, so the
            // whole block is gated on that env var.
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

// [OPT-P2a] Fill the persistent flat-hash edge table EXACTLY at bwdInit, so the FIRST topology commit
// takes the OPT-17b splice instead of the full re-derivation.
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::prewarmEdgeTableExact()
{
    if (!m_triangleTopology || m_numTriangles <= 0)
        return;
    auto& keys         = m_edgeKeys;
    auto& firstTri     = m_edgeFirstTri;
    auto& liveStamp    = m_edgeLiveStamp;
    auto& scanStamp    = m_edgeScanStamp;
    auto& lkeys        = m_edgeLkeys;
    auto& lstamp       = m_edgeLstamp;
    auto& triFirstEdge = m_edgeTriFirstEdge;
    auto& s_epoch      = m_edgeEpoch;
    auto& s_mainExact  = m_edgeMainExact;
    // [MULTI-INSTANCE FIX] the table is a per-INSTANCE member now (was an EdgeTableStatics<DataTypes>
    // per-instantiation static: one copy per process).
    if (s_mainExact)
        return;

    {
        // [2M-VRAM] phase probe
        size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
        fprintf(stderr, "[alloc-mem] prewarmEdgeTableExact ENTER free=%.0f MB\n", fr / (1024.0 * 1024.0));
    }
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
        scanStamp.assign(cap, 0u);
        lkeys.assign(cap, ~0ull);
        lstamp.assign(cap, 0u);
        m_edgeOrient.assign(cap, 1u);   // [ORIENT-INCR]
    }
    if (keys.size() > cap) cap = keys.size();   // mask must match the allocation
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
            // [ORIENT-PARITY] the container's edge row orientation is the official
            // load-time rule: the unsorted corner pair of the first triangle introducing it.
            const unsigned rawA = (unsigned)triangles[i][e],
                           rawB = (unsigned)triangles[i][(e + 1) % 3];
            unsigned a = rawA, b = rawB;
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
            ref.push_back(Edge((PointID)rawA, (PointID)rawB));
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
                            keys[s] = key; firstTri[s] = i; liveStamp[s] = epoch;
                            // [ORIENT-INCR] load-time rows keep the
                            // addTriangleProcess corner order - remember it.
                            m_edgeOrient[s] = (rawA < rawB) ? 1u : 0u;
                            break;
                        }
                        if (tomb == (std::size_t)-1) tomb = h;
                    }
                    h = (h + 1) & mask;
                }
            }
        }
    }

    // Byte-verify against the container's load-time array.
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
            // [2M-VRAM] phase probe: before the device-visible d_edge rewrite
            size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
            fprintf(stderr, "[alloc-mem] pre-rewrite free=%.0f MB\n", fr / (1024.0 * 1024.0));
            helper::WriteAccessor< Data< sofa::type::vector<Edge> > > edgeW = m_triangleTopology->d_edge;
            edgeW.clear();
            edgeW.reserve(ref.size());
            for (std::size_t k = 0; k < ref.size(); ++k)
                edgeW.push_back(ref[k]);
            size_t fr2 = 0, to2 = 0; cudaMemGetInfo(&fr2, &to2);
            fprintf(stderr, "[alloc-mem] post-rewrite free=%.0f MB\n", fr2 / (1024.0 * 1024.0));
        }
        m_triangleTopology->rebuildAdjacencyFast();
        {
            // [2M-VRAM] phase probe: after the adjacency rebuild
            size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
            fprintf(stderr, "[alloc-mem] post-rebuild free=%.0f MB\n", fr / (1024.0 * 1024.0));
        }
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
        {
            // [2M-VRAM] init-end VRAM probe: how much free VRAM remains once
            // the scene + tearing buffers are all loaded.
            size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
            fprintf(stderr, "[alloc-mem] after edge-prewarm free=%.0f MB total=%.0f MB\n",
                    fr / (1024.0 * 1024.0), to / (1024.0 * 1024.0));
        }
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

// OPT-33: mirror the CONTAINER's non-manifold edge shells (shell size >= 3)
// into m_nmEdges, preserving getTrianglesAroundEdge's order - the same source
// and order the official march's hop rule consumes:
//   next = (current == shell[0]) ? shell[1] : shell[0].
// The map's key is the edge's sorted vertex pair (d_nmOverride's probe key).
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::rebuildNmOverrideFromContainer()
{
    m_nmEdges.clear();
    m_nmOverflow = false;
    if (m_triangleTopology != nullptr)
    {
        using EdgeID = BaseMeshTopology::EdgeID;
        const EdgeID nbEdges = (EdgeID)m_triangleTopology->getNbEdges();
        for (EdgeID e = 0; e < nbEdges; ++e)
        {
            const auto& sh = m_triangleTopology->getTrianglesAroundEdge(e);
            if (sh.size() < 3) continue;                 // manifold/border: neighbour table covers it
            const auto& ed = m_triangleTopology->getEdge(e);
            int a = (int)ed[0], b = (int)ed[1];
            if (a > b) { const int t = a; a = b; b = t; }
            if (sh.size() > (std::size_t)TearingBuffers::NM_MAX_CANDS)
            {
                m_nmOverflow = true;                     // unrepresentable -> permanent host fallback
                continue;
            }
            std::vector<int>& dst = m_nmEdges[{a, b}];
            dst.resize(sh.size());
            for (std::size_t k = 0; k < sh.size(); ++k) dst[k] = (int)sh[k];
        }
    }
    m_nmDirty = false;
}

// ============================================================================
// [OFF-SHELL REPLAY] the official container's incremental trianglesAroundEdge
// mirror (see CudaTearingEngineUpdated.h). Host bookkeeping only.
// ============================================================================
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::ensureOffShellScratch()
{
    const std::size_t triInts  = (std::size_t)3 * SPL_MAX_NEW_TRIS_H;
    const std::size_t pathInts = (std::size_t)SPL_PATH_MAX_ELEMS_H;
    if (m_pendSplitNewTris.size()  < triInts)  m_pendSplitNewTris.resize(triInts);
    if (m_pendSplitRemoved.size()  < pathInts) m_pendSplitRemoved.resize(pathInts);
    if (m_pendSplitPts.size()      < 3 * pathInts) m_pendSplitPts.resize(3 * pathInts);
}

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::seedOffShellsFromContainer()
{
    ensureOffShellScratch();
    m_offShells.clear();
    m_offShellsValid = false;
    if (m_triangleTopology == nullptr) return;
    using EdgeID = BaseMeshTopology::EdgeID;
    const EdgeID nbEdges = (EdgeID)m_triangleTopology->getNbEdges();
    if (nbEdges <= 0) return;
    for (EdgeID e = 0; e < nbEdges; ++e)
    {
        const auto& ed = m_triangleTopology->getEdge(e);
        int a = (int)ed[0], b = (int)ed[1];
        if (a > b) { const int t = a; a = b; b = t; }
        const auto& sh = m_triangleTopology->getTrianglesAroundEdge(e);
        std::vector<int>& dst = m_offShells[{a, b}];
        dst.resize(sh.size());
        for (std::size_t k = 0; k < sh.size(); ++k) dst[k] = (int)sh[k];
    }
    m_offShellsValid = true;
}

// Replay one official addRemoveTriangles() on the mirror: addTrianglesProcess
// (append oldN+t to every edge of the new triangle, in creation order) followed
// by removeTrianglesProcess (descending removed slots; erase the removed row's
// id from its edges, then replace(last -> idx) on the current last row's edges).
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::applyOfficialShellUpdates(int oldN, const std::vector<int>& oldConn)
{
    if (!m_offShellsValid) return;
    const int nNew     = m_pendSplitNNew;
    const int nRemoved = m_pendSplitNRemoved;
    if (nNew < 0 || nRemoved < 0 || nNew > SPL_MAX_NEW_TRIS_H || nRemoved > SPL_PATH_MAX_ELEMS_H)
    { m_offShellsValid = false; return; }
    if ((int)m_pendSplitOldConn.size() < 3 * oldN) { m_offShellsValid = false; return; }
    const int* newTris = m_pendSplitNewTris.data();
    const int* removed  = m_pendSplitRemoved.data();
    auto keyOf = [](int a, int b) { if (a > b) { const int t = a; a = b; b = t; } return std::make_pair(a, b); };
    auto pushId = [&](int a, int b, int id) { m_offShells[keyOf(a, b)].push_back(id); };
    auto eraseId = [&](int a, int b, int id)
    {
        auto it = m_offShells.find(keyOf(a, b));
        if (it == m_offShells.end()) return;
        std::vector<int>& v = it->second;
        v.erase(std::remove(v.begin(), v.end(), id), v.end());
    };
    auto replaceId = [&](int a, int b, int from, int to)
    {
        auto it = m_offShells.find(keyOf(a, b));
        if (it == m_offShells.end()) return;
        for (int& x : it->second) if (x == from) x = to;
    };
    // 1. addTrianglesProcess: push_back per edge, in triangles2Add order.
    for (int t = 0; t < nNew; ++t)
    {
        const int id = oldN + t;
        const int* tr = newTris + 3 * t;
        for (int j = 0; j < 3; ++j) pushId(tr[(j + 1) % 3], tr[(j + 2) % 3], id);
    }
    // 2. removeTrianglesProcess: removals already sorted DESCENDING.
    int last = oldN + nNew - 1;
    for (int q = 0; q < nRemoved; ++q)
    {
        const int idx = removed[q];
        if (idx < 0 || idx >= oldN + nNew) { m_offShellsValid = false; return; }
        // the CURRENT row at idx: a previous removal of the same slot owns the
        // appended piece it swapped in, else the old row.
        int prev = -1;
        for (int qq = q - 1; qq >= 0; --qq)
            if (removed[qq] == idx) { prev = qq; break; }
        const int* row = (prev >= 0) ? (newTris + 3 * (nNew - 1 - prev))
                                     : (m_pendSplitOldConn.data() + 3 * idx);
        for (int j = 0; j < 3; ++j) eraseId(row[(j + 1) % 3], row[(j + 2) % 3], idx);
        if (idx < last)
        {
            const int* qrow = (last >= oldN) ? (newTris + 3 * (last - oldN))
                                             : (m_pendSplitOldConn.data() + 3 * last);
            for (int j = 0; j < 3; ++j) replaceId(qrow[(j + 1) % 3], qrow[(j + 2) % 3], last, idx);
        }
        --last;
    }
}

// removePointsProcess(removeIsolatedPoints=true): for step i the official renames
// lastPoint = numVerticesOld-1-i -> pointID in the triangles connected to
// lastPoint (hence in the edge pairs) and moves that point's shell into pointID.
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::applyOfficialPointRemoval(int numVerticesOld)
{
    if (!m_offShellsValid) return;
    const int nPts = m_pendSplitNPts;
    if (nPts <= 0) return;
    if (nPts > 3 * SPL_PATH_MAX_ELEMS_H) { m_offShellsValid = false; return; }
    for (int i = 0; i < nPts; ++i)
    {
        const int p    = m_pendSplitPts[i];
        const int last = numVerticesOld - 1 - i;
        if (p == last) continue;                 // removed point already the tail: no-op
        // rename every pair that references `last` -> p (point p is isolated, so
        // no pair already references it and no collision is possible)
        std::map<std::pair<int,int>, std::vector<int>> moved;
        for (auto it = m_offShells.begin(); it != m_offShells.end(); )
        {
            if (it->first.first == last || it->first.second == last)
            {
                int a = it->first.first, b = it->first.second;
                if (a == last) a = p;
                if (b == last) b = p;
                if (a > b) { const int t = a; a = b; b = t; }
                moved[{a, b}] = std::move(it->second);
                it = m_offShells.erase(it);
            }
            else ++it;
        }
        for (auto& kv : moved) m_offShells[kv.first] = std::move(kv.second);
    }
}

// [OFFICIAL VERTEX-SHELL REPLAY] Seed the per-vertex fan mirror from the
// container's triangles in ASCENDING triangle order - exactly what the official
// stock container's createTrianglesAroundVertexArray builds at init.
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::seedOffVtxTrisFromContainer()
{
    m_offVtxTris.clear();
    m_offVtxValid = false;
    if (!m_triangleTopology) return;
    const int nV = (int)m_triangleTopology->getNbPoints();
    if (nV <= 0) return;
    helper::ReadAccessor< Data< sofa::type::vector<sofa::core::topology::Triangle> > > triR =
        m_triangleTopology->d_triangle;
    const int nT = (int)triR.size();
    m_offVtxTris.resize((std::size_t)nV);
    for (int t = 0; t < nT; ++t)
        for (int c = 0; c < 3; ++c)
        {
            const int v = (int)triR[t][c];
            if (v >= 0 && v < nV) m_offVtxTris[(std::size_t)v].push_back(t);
        }
    m_offVtxValid = true;
}

// [OFFICIAL VERTEX-SHELL REPLAY] Replay the official TriangleSetTopologyModifier
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::applyOfficialVtxShellUpdates()
{
    if (!m_offVtxValid) return;
    const int oldN = (int)(m_sprReplayOldTris.size() / 3);
    const int nNew = m_sprReplayNNew;
    const int nRemoved = m_sprReplayNRemoved;
    if (oldN <= 0 || nNew < 0 || nRemoved < 0
        || nNew > SPL_MAX_NEW_TRIS_H || nRemoved > SPL_PATH_MAX_ELEMS_H
        || m_sprReplayNPtsRemoved != 0)
    { m_offVtxValid = false; return; }
    if ((int)m_sprReplayNewTris.size() < 3 * nNew) { m_offVtxValid = false; return; }

    auto pushId = [&](int v, int id)
    {
        if (v < 0) return;
        if ((std::size_t)v >= m_offVtxTris.size())
            m_offVtxTris.resize((std::size_t)v + 1);
        m_offVtxTris[(std::size_t)v].push_back(id);
    };
    auto eraseId = [&](int v, int id)
    {
        if (v < 0 || (std::size_t)v >= m_offVtxTris.size()) return;
        std::vector<int>& sh = m_offVtxTris[(std::size_t)v];
        sh.erase(std::remove(sh.begin(), sh.end(), id), sh.end());
    };
    auto replaceId = [&](int v, int from, int to)
    {
        if (v < 0 || (std::size_t)v >= m_offVtxTris.size()) return;
        for (int& x : m_offVtxTris[(std::size_t)v]) if (x == from) x = to;
    };

    // 1. addTrianglesProcess: ids oldN..oldN+nNew-1, creation order.
    for (int k = 0; k < nNew; ++k)
    {
        const int id = oldN + k;
        const int* tr = m_sprReplayNewTris.data() + 3 * (std::size_t)k;
        for (int j = 0; j < 3; ++j) pushId(tr[j], id);
    }
    // 2. removeTrianglesProcess: the list is already DESCENDING.
    int last = oldN + nNew - 1;
    for (int q = 0; q < nRemoved; ++q)
    {
        const int idx = m_sprReplayRemoved[(std::size_t)q];
        if (idx < 0 || idx >= oldN + nNew) { m_offVtxValid = false; return; }
        // the CURRENT row at idx: a previous removal of the same slot owns the
        // appended piece it swapped in, else the old/appended row.
        int prev = -1;
        for (int qq = q - 1; qq >= 0; --qq)
            if (m_sprReplayRemoved[(std::size_t)qq] == idx) { prev = qq; break; }
        const int* row = (prev >= 0)
            ? (m_sprReplayNewTris.data() + 3 * (std::size_t)(nNew - 1 - prev))
            : ((idx >= oldN)
                ? (m_sprReplayNewTris.data() + 3 * (std::size_t)(idx - oldN))
                : (m_sprReplayOldTris.data() + 3 * (std::size_t)idx));
        for (int j = 0; j < 3; ++j) eraseId(row[j], idx);
        if (idx < last)
        {
            const int* qrow = (last >= oldN)
                ? (m_sprReplayNewTris.data() + 3 * (std::size_t)(last - oldN))
                : (m_sprReplayOldTris.data() + 3 * (std::size_t)last);
            for (int j = 0; j < 3; ++j) replaceId(qrow[j], last, idx);
        }
        --last;
    }
}

// removePointsProcess for the per-vertex mirror: step i renames the current
// tail (numVerticesOld-1-i) to pointID p, so p inherits the tail's shell and
// the tail disappears.
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::applyOfficialVtxPointRemoval(int numVerticesOld)
{
    if (!m_offVtxValid) return;
    const int nPts = m_sprReplayNPtsRemoved;
    if (nPts <= 0) return;
    if (nPts > 3 * SPL_PATH_MAX_ELEMS_H || nPts > numVerticesOld)
    { m_offVtxValid = false; return; }
    for (int i = 0; i < nPts; ++i)
    {
        const int p = m_sprReplayRemovedPts[(std::size_t)i];
        const int last = numVerticesOld - 1 - i;
        if (p < 0 || p >= numVerticesOld || last < 0) { m_offVtxValid = false; return; }
        if (p == last) continue;
        if ((std::size_t)p >= m_offVtxTris.size()
            || (std::size_t)last >= m_offVtxTris.size())
        { m_offVtxValid = false; return; }
        std::vector<int>& dst = m_offVtxTris[(std::size_t)p];
        std::vector<int>& src = m_offVtxTris[(std::size_t)last];
        dst.insert(dst.end(), src.begin(), src.end());
        src.clear();
    }
    m_offVtxTris.resize((std::size_t)(numVerticesOld - nPts));
}

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::rebuildNmOverrideFromOffShells()
{
    m_nmEdges.clear();
    m_nmOverflow = false;
    for (const auto& kv : m_offShells)
    {
        const std::vector<int>& sh = kv.second;
        if (sh.size() < 3) continue;
        if (sh.size() > (std::size_t)TearingBuffers::NM_MAX_CANDS) { m_nmOverflow = true; continue; }
        m_nmEdges[kv.first] = sh;
    }
    m_nmDirty = false;
}

// [OFFICIAL SPRING REPLAY] Rebuild the bending-spring table by replaying the official
// TriangleSetTopologyModifier event sequence in VERTEX space: 1.
template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::replayOfficialSpringTable()
{
    if (!m_bendSprings || !m_triangleTopology) return false;
    if (m_sprReplayNNew < 0 || m_sprReplayNNew > SPL_MAX_NEW_TRIS_H) return false;
    if (m_sprReplayNRemoved < 0 || m_sprReplayNRemoved > SPL_PATH_MAX_ELEMS_H) return false;
    if (m_sprReplayOldTris.size() % 3 != 0 || m_sprReplayOldTris.size() < 3) return false;
    if ((int)m_sprReplayNewTris.size() < 3 * m_sprReplayNNew) return false;
    const bool trace = getenv("SOFA_TEARING_SPRREPLAY_TRACE") != nullptr;
    if (m_sprReplayNPtsRemoved != 0)
    {
        if (trace)
            std::printf("[sprreplay] nPtsRemoved=%d -> fallback reinit\n", m_sprReplayNPtsRemoved);
        return false;
    }

    const int oldN = (int)(m_sprReplayOldTris.size() / 3);
    const int newN = m_sprReplayNNew;
    auto keyOf = [](int a, int b) -> std::uint64_t
    {
        if (a > b) { const int t = a; a = b; b = t; }
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32)
             |  static_cast<std::uint32_t>(b);
    };

    // Pre-removal shells: old triangles, then appended triangles.
    std::unordered_map<std::uint64_t, std::vector<int>> shell;
    shell.reserve((std::size_t)(3 * (oldN + newN)));
    for (int i = 0; i < oldN; ++i)
    {
        const int* t = &m_sprReplayOldTris[3 * (std::size_t)i];
        for (int j = 0; j < 3; ++j) shell[keyOf(t[(j+1)%3], t[(j+2)%3])].push_back(i);
    }
    for (int k = 0; k < newN; ++k)
    {
        const int* t = &m_sprReplayNewTris[3 * (std::size_t)k];
        for (int j = 0; j < 3; ++j) shell[keyOf(t[(j+1)%3], t[(j+2)%3])].push_back(oldN + k);
    }

    struct SprState
    {
        bool init = false, act = false;
        int m1 = 0, m2 = 0;
        double rest = 0.0, ks = 0.0, kd = 0.0;
    };
    const VecCoord& restPos =
        this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();

    std::unordered_map<std::uint64_t, SprState> spr;
    spr.reserve((m_sprTableAligned ? m_sprReplaySeed.size() : (std::size_t)(3 * oldN))
                + (std::size_t)(3 * newN));

    // The official's load-time table (and every applyEdgeCreation) stamps each spring with the component's
    // uniform ks/kd.
    const Real ks = m_bendSprings->getKs();
    const Real kd = m_bendSprings->getKd();

    if (m_sprTableAligned)
    {
        for (const auto& sd : m_sprReplaySeed)
        {
            SprState s;
            s.init = sd.isInit != 0;
            s.act  = sd.isAct  != 0;
            s.m1 = sd.m1; s.m2 = sd.m2; s.rest = sd.rest; s.ks = sd.ks; s.kd = sd.kd;
            spr[keyOf(sd.a, sd.b)] = s;
        }
    }
    else
    {
        // Pre-tear table rebuilt from FIRST PRINCIPLES (the official's table
        // before a tear, since its load-time build is also a from-scratch pass):
        // every pre-tear edge is initialized; a spring is active iff the edge is
        // shared by exactly two pre-tear triangles, and then m1/m2 are the two
        // opposite corners (exactly applyTriangleCreation on a fresh table).
        std::unordered_map<std::uint64_t, std::vector<int>> preShell;
        preShell.reserve((std::size_t)(3 * oldN));
        for (int i = 0; i < oldN; ++i)
        {
            const int* t = &m_sprReplayOldTris[3 * (std::size_t)i];
            for (int j = 0; j < 3; ++j) preShell[keyOf(t[(j+1)%3], t[(j+2)%3])].push_back(i);
        }
        for (const auto& kv : preShell)
        {
            const std::uint64_t key = kv.first;
            const std::vector<int>& sh = kv.second;
            SprState s;
            s.init = true;
            s.act  = false;
            s.ks = (double)ks; s.kd = (double)kd;
            if (sh.size() == 2)
            {
                const int* t0 = &m_sprReplayOldTris[3 * (std::size_t)sh[0]];
                const int* t1 = &m_sprReplayOldTris[3 * (std::size_t)sh[1]];
                int o0 = -1, o1 = -1;
                for (int j = 0; j < 3; ++j)
                {
                    if (keyOf(t0[(j+1)%3], t0[(j+2)%3]) == key) o0 = t0[j];
                    if (keyOf(t1[(j+1)%3], t1[(j+2)%3]) == key) o1 = t1[j];
                }
                if (o0 < 0 || o1 < 0) return false;
                s.act = true;
                s.m1 = o0; s.m2 = o1;
                Coord u = restPos[o0] - restPos[o1];
                s.rest = (double)u.norm();
            }
            spr[key] = s;
        }
    }

    if (trace)
    {
        std::printf("[sprstage] oldN=%d newN=%d removed=%d aligned=%d\n", oldN, newN,
                    m_sprReplayNRemoved, (int)m_sprTableAligned);
        for (int k = 0; k < newN; ++k)
            std::printf("[sprnew] k=%d %d %d %d\n", k,
                        m_sprReplayNewTris[3 * (std::size_t)k],
                        m_sprReplayNewTris[3 * (std::size_t)k + 1],
                        m_sprReplayNewTris[3 * (std::size_t)k + 2]);
        for (int q = 0; q < m_sprReplayNRemoved; ++q)
            std::printf("[sprrem] q=%d r=%d\n", q, m_sprReplayRemoved[(std::size_t)q]);
        for (const auto& sd : m_sprReplaySeed)
            std::printf("[sprseed] a=%d b=%d init=%d act=%d m1=%d m2=%d rest=%.17g\n",
                        sd.a, sd.b, sd.isInit, sd.isAct, sd.m1, sd.m2, sd.rest);
        {
            const int rn = (int)restPos.size();
            for (int v = std::max(0, rn - 6); v < rn; ++v)
                std::printf("[sprest] v=%d %.17g %.17g %.17g\n", v,
                            (double)restPos[v][0], (double)restPos[v][1], (double)restPos[v][2]);
        }
        std::fflush(stdout);
    }

    auto restLen = [&](int a, int b) -> double
    {
        Coord u = restPos[a] - restPos[b];
        return (double)u.norm();
    };
    auto opp = [&](std::uint64_t key, int ti) -> int
    {
        const int* t = (ti < oldN) ? &m_sprReplayOldTris[3 * (std::size_t)ti]
                                   : &m_sprReplayNewTris[3 * (std::size_t)(ti - oldN)];
        for (int j = 0; j < 3; ++j)
            if (keyOf(t[(j+1)%3], t[(j+2)%3]) == key) return t[j];
        return -1;
    };

    // (2) creation callbacks, in creation order (official applyTriangleCreation)
    for (int k = 0; k < newN; ++k)
    {
        const int ti = oldN + k;
        const int* t = &m_sprReplayNewTris[3 * (std::size_t)k];
        for (int j = 0; j < 3; ++j)
        {
            const std::uint64_t key = keyOf(t[(j+1)%3], t[(j+2)%3]);
            SprState& s = spr[key];
            if (s.init) continue;              // official: only !is_initialized initializes
            s.init = true;
            auto shIt = shell.find(key);
            if (shIt == shell.end() || shIt->second.size() != 2)
            {
                s.act = false;                 // non-manifold edge: no spring
                continue;
            }
            const int ti0 = shIt->second[0], ti1 = shIt->second[1];
            const int other = (ti1 == ti) ? ti0 : ti1;
            const int a = opp(key, other);
            const int b = opp(key, ti);
            if (a < 0 || b < 0) return false;
            s.m1 = a; s.m2 = b; s.rest = restLen(a, b);
            s.ks = (double)ks; s.kd = (double)kd;
            s.act = true;
        }
    }

    // (3) destruction callbacks over the staged original slots (pre-removal shell)
    for (int q = 0; q < m_sprReplayNRemoved; ++q)
    {
        const int r = m_sprReplayRemoved[q];
        if (r < 0 || r >= oldN) return false;
        const int* t = &m_sprReplayOldTris[3 * (std::size_t)r];
        for (int j = 0; j < 3; ++j)
        {
            const std::uint64_t key = keyOf(t[(j+1)%3], t[(j+2)%3]);
            auto it = spr.find(key);
            if (it == spr.end()) return false;
            SprState& s = it->second;
            if (!s.init) { s.act = false; s.init = false; continue; }
            auto shIt = shell.find(key);
            if (shIt == shell.end()) return false;
            if (shIt->second.size() == 3)
            {
                int o1 = -1, o2 = -1;
                for (int id : shIt->second)
                {
                    if (id == r) continue;
                    if (o1 < 0) o1 = id;
                    else if (o2 < 0) o2 = id;
                }
                if (o1 < 0 || o2 < 0) return false;
                const int a1 = opp(key, o1), a2 = opp(key, o2);
                if (a1 < 0 || a2 < 0) return false;
                s.m1 = a1; s.m2 = a2;
                s.ks = (double)ks; s.kd = (double)kd;
                s.rest = restLen(a1, a2);
                s.act = true;
            }
            else
            {
                s.act = false; s.init = false;
            }
        }
    }

    // (4) write the table aligned to the FINAL host container edge ids.
    typedef typename sofa::component::solidmechanics::spring::
        TriangularBendingSprings<DataTypes>::EdgeInformation EdgeInformation;
    const auto& finalEdges = m_triangleTopology->getEdges();
    // Only edges actually referenced by a FINAL triangle carry a spring. The
    // commit's edge splice can retain a few stale / unreferenced rows (measured:
    // 857 host rows vs the official's 852 at f43). Those must stay inactive -
    // writing them active would duplicate a spring the official dropped.
    std::vector<char> referenced(finalEdges.size(), 0);
    {
        const int nbT = (int)m_triangleTopology->getNbTriangles();
        for (int t = 0; t < nbT; ++t)
        {
            const auto& te = m_triangleTopology->getEdgesInTriangle(t);
            for (std::size_t j = 0; j < te.size(); ++j)
            {
                const std::size_t eid = (std::size_t)te[j];
                if (eid >= referenced.size()) return false;
                referenced[eid] = 1;
            }
        }
    }
    int nAct = 0, nMissing = 0, nStale = 0;
    {
        helper::WriteOnlyAccessor< Data< sofa::type::vector<EdgeInformation> > > edgeInf =
            m_bendSprings->d_edgeInfo;
        edgeInf.resize(finalEdges.size());
        const int dim = (int)DataTypes::spatial_dimensions;
        for (std::size_t eid = 0; eid < finalEdges.size(); ++eid)
        {
            EdgeInformation& ei = edgeInf[eid];
            for (int u = 0; u < dim; ++u)
                for (int v = 0; v < dim; ++v)
                    ei.DfDx[u][v] = Real(0);
            ei.is_initialized = false;
            ei.is_activated   = false;
            ei.m1 = 0; ei.m2 = 0;
            ei.restlength = Real(0);
            ei.ks = Real(0); ei.kd = Real(0);
            if (!referenced[eid]) { ++nStale; continue; }
            const std::uint64_t key = keyOf((int)finalEdges[eid][0], (int)finalEdges[eid][1]);
            auto it = spr.find(key);
            if (it == spr.end()) { ++nMissing; continue; }
            const SprState& s = it->second;
            ei.is_initialized = s.init;
            ei.is_activated   = s.act;
            ei.m1 = s.m1; ei.m2 = s.m2;
            ei.restlength = (Real)s.rest;
            ei.ks = (Real)s.ks; ei.kd = (Real)s.kd;
            if (s.act) ++nAct;
            if (trace)
                std::printf("[sprfin] a=%d b=%d init=%d act=%d m1=%d m2=%d rest=%.17g eid=%zu\n",
                            (int)finalEdges[eid][0], (int)finalEdges[eid][1],
                            (int)s.init, (int)s.act, s.m1, s.m2, s.rest, eid);
        }
    }
    if (trace)
        std::printf("[sprreplay] oldN=%d newN=%d removed=%d seed=%zu finalEdges=%zu active=%d stale=%d missing=%d\n",
                    oldN, newN, m_sprReplayNRemoved, spr.size(),
                    finalEdges.size(), nAct, nStale, nMissing);
    if (nMissing > 0) return false;   // inconsistent container: fall back to reinit()
    m_sprTableAligned = true;
    return true;
}

// [MASS-REINIT] See the use site in commitGPUTopologyChange: our event-less
template <class MassT>
struct DiagMassAccess : public MassT
{
    typedef MassT Base;
    // DiagonalMass::massInitialization() dispatches on isSet() with TOTALMASS
    static void recomputeDensity(Base* m)
    { static_cast<DiagMassAccess*>(m)->initFromMassDensity(); }
    static void recomputeTotal(Base* m)
    { static_cast<DiagMassAccess*>(m)->initFromTotalMass(); }

    // [MASS-REPLAY] Replay the official DiagonalMass TRIANGLESADDED / TRIANGLESREMOVED callbacks instead
    // of a whole-mesh recompute.
    static void applyOfficialEvents(Base* m, int newNumVertices,
                                    const int* newTris, int nNew,
                                    const int* removedIds, int nRemoved,
                                    const int* oldTris, int oldTriCount)
    {
        typedef typename MassT::MassVector MassVectorT;
        typedef typename MassT::Real Real;
        typedef typename MassT::Coord Coord;

        if (nNew < 0 || nRemoved < 0 || oldTriCount < 0) return;

        const auto& restPos =
            m->l_geometryState->read(core::vec_id::read_access::restPosition)->getValue();

        {
            helper::WriteAccessor<Data<MassVectorT> > masses(m->d_vertexMass);

            // applyPointCreation: each appended point starts at 0.
            const std::size_t oldN = (std::size_t)masses.size();
            if (newNumVertices > 0 && (std::size_t)newNumVertices > oldN)
            {
                masses.resize((std::size_t)newNumVertices);
                for (std::size_t q = oldN; q < (std::size_t)newNumVertices; ++q)
                    masses[q] = Real(0);
            }
            const std::size_t nV = (std::size_t)masses.size();
            if (nV == 0) return;

            const Real md = (Real)m->getMassDensity();
            Real dTotal = Real(0);

            // applyTriangleCreation, in creation order.
            for (int k = 0; k < nNew; ++k)
            {
                const int a = newTris[3 * (std::size_t)k + 0];
                const int b = newTris[3 * (std::size_t)k + 1];
                const int c = newTris[3 * (std::size_t)k + 2];
                if (a < 0 || b < 0 || c < 0) continue;
                if ((std::size_t)a >= nV || (std::size_t)b >= nV || (std::size_t)c >= nV) continue;
                const Coord& p0 = restPos[(std::size_t)a];
                const Coord& p1 = restPos[(std::size_t)b];
                const Coord& p2 = restPos[(std::size_t)c];
                const auto triangleArea = sofa::geometry::Triangle::area(p0, p1, p2);
                const Real mass = (md * triangleArea) / Real(3.0);
                masses[(std::size_t)a] += mass;
                masses[(std::size_t)b] += mass;
                masses[(std::size_t)c] += mass;
                dTotal += Real(3.0) * mass;
            }

            // applyTriangleDestruction, pre-tear connectivity, official order.
            for (int q = 0; q < nRemoved; ++q)
            {
                const int r = removedIds[(std::size_t)q];
                if (r < 0 || r >= oldTriCount) continue;
                const int a = oldTris[3 * (std::size_t)r + 0];
                const int b = oldTris[3 * (std::size_t)r + 1];
                const int c = oldTris[3 * (std::size_t)r + 2];
                if (a < 0 || b < 0 || c < 0) continue;
                if ((std::size_t)a >= nV || (std::size_t)b >= nV || (std::size_t)c >= nV) continue;
                const Coord& p0 = restPos[(std::size_t)a];
                const Coord& p1 = restPos[(std::size_t)b];
                const Coord& p2 = restPos[(std::size_t)c];
                const auto triangleArea = sofa::geometry::Triangle::area(p0, p1, p2);
                const Real mass = (md * triangleArea) / Real(3.0);
                masses[(std::size_t)a] -= mass;
                masses[(std::size_t)b] -= mass;
                masses[(std::size_t)c] -= mass;
                dTotal -= Real(3.0) * mass;
            }

            helper::WriteAccessor<Data<Real> > totalMass(m->d_totalMass);
            totalMass += dTotal;
        }

        // [MASS-REPLAY] Mirror DiagonalMass::applyTriangle{Creation,Destruction}: both end with
        // this->cleanTracker().
        static_cast<DiagMassAccess*>(m)->cleanTracker();
    }
};

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::commitGPUTopologyChange(int newNumTriangles, int newNumVertices,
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
    // [COMMIT-AUDIT 2026-11-15] fine-grained sub-segments (profile rows are measured unconditionally, like
    // the other 13-STAGE rows; the probe print of them stays ctProbe-gated).
    double ctD2h = 0, ctD2hConn = 0, ctDiffProc = 0, ctLive = 0, ctSuf = 0;
    double sfEav = 0.0, sfRsplice = 0.0, sfScan = 0.0;   // [R4-SUFFIX-PROBE] segments
    double ctFemPrim = 0, ctFemExtra = 0, ctFemBend = 0, ctRemap = 0;
    double ctAdj = 0;   // [ROUND2 COLD-PROBE] adjacency update sub-segment of ctInit

    // 1. Download the kernel-produced NEW triangle list (the staging buffer, or
    //    the explicitly passed source - the stage-12-only commit reads
    //    d_triangleConnectivity) and rewrite the container's triangle array.
    if (sourceConn == nullptr) sourceConn = m_buffers.d_connStage;
    // OPT-10: the connectivity download lands in PINNED staging (persistent, capacity-grown) - the
    // previous pageable std::vector target cost a slow buffered copy per tear.
    auto& s_pinnedTris = m_connPinned;
    auto& s_pinnedCap  = m_connPinnedCap;
    auto& s_pageableFallback = m_connPageableFallback;
    // [ROUND2 COLD-PROBE] SOFA_TEARING_COLD_PROBE=1: one-time prints of the
    // first-commit lazy allocations (pinned staging, diff staging) and the
    // ctInit sub-split. Diagnostic only; zero cost when the env var is absent.
    static const bool coldProbe = getenv("SOFA_TEARING_COLD_PROBE") != nullptr;
    const std::size_t needTris = (std::size_t)newNumTriangles * 3;
    int* hostTris = nullptr;
    if (needTris > 0)
    {
        if (needTris > s_pinnedCap)
        {
            const double tPa0 = ctNow();
            if (s_pinnedTris) { cudaFreeHost(s_pinnedTris); s_pinnedTris = nullptr; }
            s_pinnedCap = needTris + needTris / 2;   // headroom: grow amortized
            if (cudaMallocHost((void**)&s_pinnedTris, s_pinnedCap * sizeof(int)) != cudaSuccess)
            {
                s_pinnedTris = nullptr;
                s_pinnedCap = 0;
            }
            if (coldProbe)
            {
                printf("[cold-probe] f=%ld pinnedTris alloc cap=%zu (%.2f MB) took %.3f ms\n",
                       (long)m_framesRun, s_pinnedCap, s_pinnedCap * 4.0 / 1048576.0, ctNow() - tPa0);
                fflush(stdout);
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
    // ---- [ROUND3 DIFF-TEST HOOK] mode parse (SOFA_TEARING_DIFF_TEST), default off.
    static const bool dtEmpty =
        [](){ const char* e = getenv("SOFA_TEARING_DIFF_TEST"); return e && strstr(e, "empty"); }();
    static const bool dtBadId =
        [](){ const char* e = getenv("SOFA_TEARING_DIFF_TEST"); return e && strstr(e, "badid"); }();
    static const bool dtDup =
        [](){ const char* e = getenv("SOFA_TEARING_DIFF_TEST"); return e && strstr(e, "dup"); }();
    static const bool dtOverflow =
        [](){ const char* e = getenv("SOFA_TEARING_DIFF_TEST"); return e && strstr(e, "overflow"); }();
    // OPT-17a: when the container will take the incremental tav patch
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
    // [OFF-SHELL REPLAY] consume the split's staged add/remove lists: mirror the
    // official container's incremental shells BEFORE the container is rewritten
    // (the replay needs the OLD rows the removal swap reads).
    if (m_pendSplitReplay)
    {
        m_pendSplitOldConn.resize(3 * (std::size_t)std::max(0, oldTriCount));
        {
            helper::ReadAccessor< Data< sofa::type::vector<Triangle> > > triR0 = m_triangleTopology->d_triangle;
            for (int i = 0; i < oldTriCount; ++i)
                for (int c = 0; c < 3; ++c)
                    m_pendSplitOldConn[3 * (std::size_t)i + (std::size_t)c] = (int)triR0[i][c];
        }
        applyOfficialShellUpdates(oldTriCount, m_pendSplitOldConn);
        applyOfficialPointRemoval(m_pendSplitNVertsOld);
        m_pendSplitReplay = false;
    }
    // [OFFICIAL SPRING REPLAY] Capture everything the vertex-space replay needs
    m_sprReplayArmed = false;
    m_sprReplayNNew = 0;
    m_sprReplayNRemoved = 0;
    m_sprReplayNPtsRemoved = 0;
    if (m_officialSplitStaged && m_buffers.d_splitScratch)
    {
        m_sprReplayOldTris.resize(3 * (std::size_t)std::max(0, oldTriCount));
        {
            helper::ReadAccessor< Data< sofa::type::vector<Triangle> > > triR0 = m_triangleTopology->d_triangle;
            for (int i = 0; i < oldTriCount; ++i)
                for (int c = 0; c < 3; ++c)
                    m_sprReplayOldTris[3 * (std::size_t)i + (std::size_t)c] = (int)triR0[i][c];
        }
        if (m_bendSprings)
        {
            const auto& edgesPre = m_triangleTopology->getEdges();
            const auto& eiPre    = m_bendSprings->d_edgeInfo.getValue();
            m_sprReplaySeed.clear();
            if (m_sprTableAligned)
            {
                const std::size_t nSeed = std::min(edgesPre.size(), eiPre.size());
                m_sprReplaySeed.reserve(nSeed);
                for (std::size_t e = 0; e < nSeed; ++e)
                {
                    SpringReplaySeed s;
                    s.a  = (int)edgesPre[e][0];
                    s.b  = (int)edgesPre[e][1];
                    const auto& ei = eiPre[e];
                    s.isInit = ei.is_initialized ? 1 : 0;
                    s.isAct  = ei.is_activated   ? 1 : 0;
                    s.m1 = (int)ei.m1; s.m2 = (int)ei.m2;
                    s.rest = (double)ei.restlength;
                    s.ks   = (double)ei.ks; s.kd = (double)ei.kd;
                    m_sprReplaySeed.push_back(s);
                }
            }
        }
        m_sprReplayNewTris.resize(3 * (std::size_t)SPL_MAX_NEW_TRIS_H);
        m_sprReplayRemoved.resize((std::size_t)SPL_PATH_MAX_ELEMS_H);
        m_sprReplayRemovedPts.resize(3 * (std::size_t)SPL_PATH_MAX_ELEMS_H);
        sofa::gpu::cuda::readSplitFinalScratchForReplay(
            m_buffers.d_splitScratch,
            &m_sprReplayNNew, &m_sprReplayNRemoved,
            m_sprReplayNewTris.data(), m_sprReplayRemoved.data(),
            m_sprReplayRemovedPts.data(), &m_sprReplayNPtsRemoved);
        // [OFFICIAL VERTEX-SHELL REPLAY] replay the official add/remove sequence
        // on the per-vertex fans. A commit that also removes points cannot use
        // this model (the spring replay falls back too) - mark it invalid.
        if (m_sprReplayNPtsRemoved == 0)
            applyOfficialVtxShellUpdates();
        else
            m_offVtxValid = false;
        if (m_bendSprings) m_sprReplayArmed = true;
    }
    else
    {
        // No staged add/remove model for this commit: the mirror can no longer
        // be trusted. Fall back to the container's own shell at a junction.
        m_offVtxValid = false;
    }
    m_officialSplitStaged = false;
    const bool doPatch = topoPatch && oldTriCount > 0 && oldTriCount <= newNumTriangles;   // ids preserved (never shrink; initial build -> full)
    // [OPT-1 COMMIT-AUDIT] the tav* scratch vectors are per-engine members now
    // (capacity retained across commits; see the header note). Same names, so
    // the code below is unchanged.
    auto& tavEraseIds = m_tavEraseIds;
    auto& tavEraseOld = m_tavEraseOld;
    auto& tavInsertIds = m_tavInsertIds;
    auto& tavInsertNew = m_tavInsertNew;
    if (doPatch)
    {
        tavEraseIds.clear();
        tavEraseOld.clear();
        tavInsertIds.clear();
        tavInsertNew.clear();
        tavEraseIds.reserve(256);
        tavEraseOld.reserve(768);
        tavInsertIds.reserve(256);
        tavInsertNew.reserve(768);
    }
    // [OPT-P2g] FAST PATH: patch the container from the commit-time device change records (O(changed))
    // instead of downloading the full array + diffing all 80K rows (measured 1.5-2.3 ms/commit).
    bool fastPatchApplied = false;
    // [ROUND3 DIFF-TEST HOOK "overflow"] first tear behaves as if the device
    // append had reported capacity overflow (splitDiffOk=false -> cookie not
    // set): the commit must take the full-download fallback and produce the
    // same final state as the diff path.
    if (dtOverflow && m_diffTestFaultN == 0)
    {
        m_diffTestFaultN = 1;
        m_splitDiffCollected = false;
        printf("[diff-test] overflow: tear 1 forced onto the full-download fallback path\n");
        fflush(stdout);
    }

    const bool tryFastPatch = doPatch && m_splitDiffCollected
                              && ensureCommitDiff();
    m_splitDiffCollected = false;   // consume the cookie (either branch)
    if (tryFastPatch)
    {
        // [MULTI-INSTANCE FIX] the diff staging is this engine's m_diffDBuf / m_diffPinned pair (was the
        // CommitDiffStatics process-wide block: a second engine read the FIRST engine's records).
        const double tDh0 = ctNow();
        cudaMemcpy(m_diffPinned, m_diffDBuf,
                   (std::size_t)(1 + 4 * kDiffRecCap) * sizeof(int),
                   cudaMemcpyDeviceToHost);
        ctD2h = ctNow() - tDh0;
        m_buffers.commit_d2h_ms += ctD2h;
        tearing_profile::add("cpu.commit.d2hDiff", ctD2h);
        const double tDp0 = ctNow();
        // [ROUND3 DIFF-TEST HOOK "empty"] the re-entrant empty commit forces
        // nRec=0 over the stale-but-valid device block (see the re-entry at the
        // function end): the valid empty-diff state - container already
        // consistent, count unchanged, zero records to apply.
        const int nRec = m_diffTestForceEmpty ? 0 : m_diffPinned[0];
        // [R4 OPT6 DP-PROBE] SOFA_TEARING_DP_PROBE=1: sub-stage walls of the
        // FAST diff apply (sort / accessor+COW / resize / apply loop) plus
        // record counts. Diagnostic only, default off; the chrono calls are
        // behind the probe flag so clean builds are unaffected.
        static const bool dpProbe =
            [](){ const char* e = getenv("SOFA_TEARING_DP_PROBE"); return e && e[0] == '1'; }();
        double dpSort = 0, dpAcc = 0, dpResize = 0, dpApply = 0;
        // [ROUND3 DIFF-TEST HOOK "badid"/"dup"] record injection AFTER the readback, BEFORE the sort (default
        // off).
        if ((dtBadId || dtDup) && nRec > 0 && !m_diffTestForceEmpty)
        {
            struct DiffRecT { int id, n0, n1, n2; };
            DiffRecT* recsT = reinterpret_cast<DiffRecT*>(m_diffPinned + 1);
            if (dtDup && m_diffTestFaultN == 0)
            {
                m_diffTestFaultN = 1;
                recsT[1] = recsT[0];
                printf("[diff-test] dup: duplicated record 0 (id=%d) at slot 1\n", recsT[0].id);
                fflush(stdout);
            }
            else if (dtBadId && m_diffTestFaultN < 3)
            {
                const int variant = m_diffTestFaultN++;
                if (variant == 0)      recsT[0].id = -7;
                else if (variant == 1) recsT[nRec - 1].id = newNumTriangles + 42;
                else                   recsT[nRec / 2].id = newNumTriangles + 1;
                printf("[diff-test] badid variant %d: injected invalid id "
                       "(nRec=%d newTri=%d) - expect reject + rollback + fallback\n",
                       variant, nRec, newNumTriangles);
                fflush(stdout);
            }
        }
        if (nRec >= 0 && nRec <= kDiffRecCap)
        {
            struct DiffRec { int id, n0, n1, n2; };
            DiffRec* recs = reinterpret_cast<DiffRec*>(m_diffPinned + 1);
            const double dpT0 = dpProbe ? ctNow() : 0.0;
            std::stable_sort(recs, recs + nRec,
                             [](const DiffRec& a, const DiffRec& b) { return a.id < b.id; });
            if (dpProbe) dpSort = ctNow() - dpT0;
            bool okApply = true;
            int k = 0;
            const double dpA0 = dpProbe ? ctNow() : 0.0;
            helper::WriteAccessor< Data< sofa::type::vector<Triangle> > > triA =
                m_triangleTopology->d_triangle;
            if (dpProbe) dpAcc = ctNow() - dpA0;
            const double dpR0 = dpProbe ? ctNow() : 0.0;
            // [R4 OPT6 DIFF-RESERVE] the write accessor's creation may trigger
            triA.reserve((std::size_t)newNumTriangles);
            triA.resize((std::size_t)newNumTriangles);
            if (dpProbe) dpResize = ctNow() - dpR0;
            const double dpP0 = dpProbe ? ctNow() : 0.0;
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
                // [ROUND2 OPT-R2c] the hostTris materialization memcpy is
                // GONE: the edge scans read the patched container directly
                // (scanTris below). hostTris stays unwritten on this path -
                // it is only the fallback path's D2H download target.
                if (ctProbe)
                    printf("[commit-probe] FAST patch f=%ld recs=%d newTri=%d\n",
                           (long)m_framesRun, nRec, newNumTriangles);
                ctTrace("C1 f=%ld commit(FAST): recs=%d triA written size=%zu hostTris0=[%d %d %d]",
                        (long)m_framesRun, nRec, (std::size_t)newNumTriangles,
                        !triA.empty() ? (int)triA[0][0] : 0, !triA.empty() ? (int)triA[0][1] : 0,
                        !triA.empty() ? (int)triA[0][2] : 0);
            }
            // [COMMIT-AUDIT] diff processing = sort + apply (+ rollback or
            // hostTris materialization) - a SUBSEGMENT of ctTri.
            ctDiffProc = ctNow() - tDp0;
            tearing_profile::add("cpu.commit.diffProcess", ctDiffProc);
            if (dpProbe)
            {
                dpApply = ctNow() - dpP0;
                std::size_t nAppended = 0;
                for (int q : tavInsertIds) if (q >= oldTriCount) ++nAppended;
                printf("[dp-probe] f=%ld tot=%.4f sort=%.4f acc=%.4f resize=%.4f apply=%.4f ms "
                       "nRec=%d newTri=%d oldTri=%d groups=%ld unchanged=%ld erased=%zu inserted=%zu appended=%zu "
                       "capAfter=%zu\n",
                       (long)m_framesRun, ctDiffProc, dpSort, dpAcc, dpResize, dpApply,
                       nRec, newNumTriangles, oldTriCount,
                       (long)(tavInsertIds.size() - nAppended),
                       (long)(tavInsertIds.size() - nAppended) - (long)tavEraseIds.size(),
                       tavEraseIds.size(), tavInsertIds.size(), nAppended,
                       (size_t)m_triangleTopology->d_triangle.getValue().capacity());
                fflush(stdout);
            }
        }
    }
    if (!fastPatchApplied)
    {
        // [OPT-P2g] FALLBACK (the unchanged contract): the full D2H download
        // + the O(mesh) byte-diff write loop. Runs for host-path commits,
        // init/self-test commits, any diff fault, and diff-count overflow.
        if (needTris > 0 && hostTris != nullptr)
        {
            // [COMMIT-AUDIT] true D2H transfer time of the full download.
            const double tDh1 = ctNow();
            cudaMemcpy(hostTris, sourceConn, needTris * sizeof(int), cudaMemcpyDeviceToHost);
            ctD2h = ctNow() - tDh1;
            ctD2hConn = ctD2h;
            m_buffers.commit_d2h_ms += ctD2h;
            tearing_profile::add("cpu.commit.d2hConn", ctD2h);
        }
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
    // [ROUND2 OPT-R2c] edge-scan triangle source.
    const int* scanTris = hostTris;
    helper::ReadAccessor< Data< sofa::type::vector<Triangle> > > triScanR =
        m_triangleTopology->d_triangle;
    if (fastPatchApplied && needTris > 0)
        scanTris = reinterpret_cast<const int*>(&triScanR[0]);
    // 2. Edge array update (first-seen order, matching createEdgeSetArray).
    int eavCut = -1;
    int spliceM = -1;
    // [OPT-1 COMMIT-AUDIT] per-engine scratch (capacity retained).
    auto& eavAffected = m_eavAffected;
    eavAffected.clear();
    {
        helper::WriteAccessor< Data< sofa::type::vector<Edge> > > edgeA = m_triangleTopology->d_edge;
        // Table size: next power of two >= 2x the upper bound of distinct edges (3 per triangle, <= 1.5x load
        // factor at the theoretical maximum).
        auto& keys         = m_edgeKeys;
        auto& firstTri     = m_edgeFirstTri;
        auto& liveStamp    = m_edgeLiveStamp;
        auto& scanStamp    = m_edgeScanStamp;   // [OPT-3 COMMIT-AUDIT]
        auto& lkeys        = m_edgeLkeys;
        auto& lstamp       = m_edgeLstamp;
        auto& triFirstEdge = m_edgeTriFirstEdge;
        auto& s_epoch      = m_edgeEpoch;
        auto& s_mainExact  = m_edgeMainExact;
        ++s_epoch;
        const unsigned int curEpoch = (unsigned int)s_epoch;

        std::size_t cap = 16;
        while (cap < (std::size_t)newNumTriangles * 3 * 2) cap <<= 1;
        // NEVER shrink below the allocated array: `mask` is derived from `cap`.
        if (keys.size() > cap) cap = keys.size();
        bool tableGrew = false;
        const bool wasExactBeforeGrow = s_mainExact;
        if (keys.size() < cap)
        {
            keys.assign(cap, ~0ull);
            firstTri.assign(cap, -1);
            liveStamp.assign(cap, 0u);
            scanStamp.assign(cap, 0u);
            lkeys.assign(cap, ~0ull);
            lstamp.assign(cap, 0u);
            m_edgeOrient.assign(cap, 1u);   // [ORIENT-INCR] (the live set was lost -> s_mainExact=false -> full path)
            tableGrew = true;
            s_mainExact = false;   // live entries lost -> the splice precondition breaks
        }
        // Invariant: every table array is exactly as long as `keys` (mask is
        // keys.size()-1). Repair a stale allocation without dropping the live
        // set; growing a shorter array only pads with "free" defaults.
        if (firstTri.size() != keys.size() || liveStamp.size() != keys.size()
            || scanStamp.size() != keys.size() || lkeys.size() != keys.size()
            || lstamp.size() != keys.size() || m_edgeOrient.size() != keys.size())
        {
            firstTri.resize(keys.size(), -1);
            liveStamp.resize(keys.size(), 0u);
            scanStamp.resize(keys.size(), 0u);
            lkeys.resize(keys.size(), ~0ull);
            lstamp.resize(keys.size(), 0u);
            m_edgeOrient.resize(keys.size(), 1u);
        }
        const std::size_t mask = cap - 1;
        const auto hOf = [&](unsigned long long key)
        { return (std::size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & mask; };

        // [ORIENT-INCR] A table GROWTH throws the live set away, so the per-slot orientation bits go with it.
        std::vector<std::pair<unsigned long long, unsigned char>> orientOld;
        bool haveOrientOld = false;
        if (tableGrew && wasExactBeforeGrow)
        {
            orientOld.reserve((std::size_t)edgeA.size());
            for (sofa::Size k = 0; k < edgeA.size(); ++k)
            {
                unsigned a = (unsigned)edgeA[k][0], b = (unsigned)edgeA[k][1];
                const unsigned char o = (a < b) ? 1u : 0u;
                if (a > b) std::swap(a, b);
                orientOld.push_back(std::make_pair(((unsigned long long)a << 32) | (unsigned long long)b, o));
            }
            std::sort(orientOld.begin(), orientOld.end());
            haveOrientOld = true;
        }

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
        const auto mainKill = [&](unsigned long long key)
        {
            const long s = mainFind(key);
            if (s >= 0) liveStamp[s] = 0u;   // tombstone: lookups continue past it
        };
        // [OPT-3 COMMIT-AUDIT 2026-11-15] MERGED PROBE.
        const bool seProbe =
            [](){ const char* e = getenv("SOFA_TEARING_SE_PROBE"); return e && e[0] == '1'; }();
        // [OPT-4 CLEAN-RUN] per-commit marker for edges already contributed by
        // COPIED clean runs (epoch-stamped, indexed by owner triangle id).
        // Consumed only while seSkipCopied is set (the dirty-run scans of the
        // clean-run rebuild); every other scanEmit caller leaves it inert.
        static std::vector<unsigned int> seCopyStamp;
        static unsigned int seCopyEpoch = 0;
        bool seSkipCopied = false;
        const auto scanEmit = [&](int tStart, int tEnd, int mEff, const char* label)
        {
            const double pT0 = seProbe ? ctNow() : 0.0;
            long pPairs = 0, pSteps = 0, pFound = 0, pKept = 0, pStamp = 0, pEmit = 0, pCopy = 0;
            int pos = (int)edgeA.size();
            for (int i = tStart; i < tEnd; ++i)
            {
                for (int e = 0; e < 3; ++e)
                {
                    if (seProbe) ++pPairs;
                    // [ORIENT-PARITY] emit the container's OFFICIAL row
                    // orientation: the UNSORTED corner pair (t[e], t[e+1]) of
                    // the first triangle introducing the pair (= their
                    // (t[(j+1)%3], t[(j+2)%3])). The sorted pair is the hash
                    // key only; ids/order are unchanged.
                    const unsigned rawA = (unsigned)scanTris[3*i+e],
                                   rawB = (unsigned)scanTris[3*i+(e+1)%3];
                    unsigned a = rawA, b = rawB;
                    if (a > b) std::swap(a, b);
                    const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
                    std::size_t h = hOf(key);
                    std::size_t tomb = (std::size_t)-1;
                    bool found = false;
                    while (true)
                    {
                        if (seProbe) ++pSteps;
                        if (liveStamp[h] != 0u)
                        {
                            if (keys[h] == key) { found = true; break; }
                        }
                        else if (keys[h] == ~0ull)   // never used: end of chain
                            break;
                        else if (tomb == (std::size_t)-1)
                            tomb = h;
                        h = (h + 1) & mask;
                    }
                    if (found)
                    {
                        if (seProbe) ++pFound;
                        if (firstTri[h] < mEff)   // kept-prefix edge
                        { if (seProbe) ++pKept; continue; }
                        if (scanStamp[h] == curEpoch)   // emitted this scan
                        { if (seProbe) ++pStamp; continue; }
                        // [OPT-4 CLEAN-RUN] the pair is owned by a triangle
                        // whose edge slice was already copied this commit:
                        // its owner is clean, hence unchanged, hence still
                        // the first-seen owner - skip without refresh.
                        if (seSkipCopied && firstTri[h] < (int)seCopyStamp.size()
                            && seCopyStamp[firstTri[h]] == seCopyEpoch)
                        { if (seProbe) ++pCopy; continue; }
                        firstTri[h] = i;                    // the mainUpsert refresh
                    }
                    else
                    {
                        const std::size_t s = (tomb != (std::size_t)-1) ? tomb : h;
                        keys[s] = key; firstTri[s] = i; liveStamp[s] = curEpoch;
                    }
                    scanStamp[found ? h : (tomb != (std::size_t)-1 ? tomb : h)] = curEpoch;
                    // [ORIENT-INCR] The container row orientation is fixed at edge creation and is
                    // never re-derived: a live pair keeps the row it was created with, and new edges
                    // are emitted ascending.
                    unsigned char ori;
                    if (found)
                        ori = m_edgeOrient[h];
                    else
                    {
                        ori = 1u;
                        if (haveOrientOld)
                        {
                            auto lo = std::lower_bound(orientOld.begin(), orientOld.end(),
                                                       std::make_pair(key, (unsigned char)0));
                            if (lo != orientOld.end() && lo->first == key) ori = lo->second;
                        }
                        m_edgeOrient[(tomb != (std::size_t)-1) ? tomb : h] = ori;
                    }
                    edgeA.push_back(ori ? Edge((PointID)a, (PointID)b)
                                        : Edge((PointID)b, (PointID)a));
                    if (triFirstEdge[i] < 0) triFirstEdge[i] = pos;
                    ++pos;
                    if (seProbe) ++pEmit;
                }
            }
            if (seProbe)
                printf("[se-probe] %-9s t=[%d,%d) mEff=%d pairs=%ld steps=%ld found=%ld "
                       "kept=%ld stamp=%ld copy=%ld emit=%ld wall=%.4f ms\n",
                       label, tStart, tEnd, mEff, pPairs, pSteps, pFound, pKept,
                       pStamp, pCopy, pEmit, ctNow() - pT0);
        };
        // (The shared first-seen scan - the full path runs it with mEff = 0
        // after the table is cleared - is the MERGED scanEmit above.)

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
            const double tLv0 = ctNow();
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
            // [COMMIT-AUDIT] liveness = the changed-edge dead/alive pass
            // (shell intersections + tombstones) - a SUBSEGMENT of ctEdge.
            ctLive = ctNow() - tLv0;
            tearing_profile::add("cpu.commit.edgeLiveness", ctLive);
        }

        if (splice)
        {
            // Keep [0, d), drop the suffix, re-derive it from triangles [m, ..).
            const double tSf0 = ctNow();
            if (seProbe)
                printf("[se-probe] tear m=%d d=%d oldTri=%d newTri=%d oldE=%d "
                       "nChanged=%zu buf=%p cap=%d\n",
                       m, d, oldTriCount, newNumTriangles, oldEdgeCount,
                       tavEraseIds.size(),
                       (const void*)m_triangleTopology->d_edge.getValue().data(),
                       (int)m_triangleTopology->d_edge.getValue().capacity());
            // [R4-SUFFIX-PROBE] segment walls (default measured; the rows land
            // in the profile table only, so production behavior is unchanged):
            //   eav = suffix-endpoint dedup over edges [d, oldEdgeCount)
            //   rsplice = edgeA.resize + triFirstEdge reset
            //   scan = scanEmit (the re-derivation scan over triangles [m, ..))
            const double tSfA0 = ctNow();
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
            sfEav = ctNow() - tSfA0;
            const double tSfB0 = ctNow();
            // [R4 BAND-SPLICE] The full-suffix re-derivation walks ALL triangles [m, newNumTriangles) - O(newTri -
            // m) hash probes - although only the (3-12) diff records' triangles changed.
            int B = -1;
            for (std::size_t q = 0; q < tavEraseIds.size(); ++q)
            {
                if (tavEraseIds[q] > B) B = tavEraseIds[q];
                for (int c = 0; c < 3; ++c)
                {
                    const auto& shell = m_triangleTopology->getTrianglesAroundVertex(
                        (PointID)tavEraseOld[3 * q + c]);
                    for (std::size_t s = 0; s < shell.size(); ++s)
                        if ((int)shell[s] > B) B = (int)shell[s];
                }
            }
            if (B < 0 || B >= oldTriCount - 1)
            {
                // No changed old triangle strictly below the last old row (or
                // no erases at all): the (B, oldTriCount) tail is empty and the
                // full-suffix re-derivation IS the minimal band - keep the
                // original path byte-for-byte.
                edgeA.resize((std::size_t)d);
                if (triFirstEdge.size() < (std::size_t)newNumTriangles)
                    triFirstEdge.resize((std::size_t)newNumTriangles, -1);
                for (int t = m; t < newNumTriangles; ++t) triFirstEdge[t] = -1;
                sfRsplice = ctNow() - tSfB0;
                const double tSfC0 = ctNow();
                scanEmit(m, newNumTriangles, m, "fallback");
                sfScan = ctNow() - tSfC0;
                {
                    static const bool bandTrace =
                        [](){ const char* e = getenv("SOFA_TEARING_BAND_TRACE"); return e && e[0] == '1'; }();
                    if (bandTrace)
                        printf("[band-trace] m=%d B=%d oldTri=%d FULL-SUFFIX-FALLBACK\n",
                               m, B, oldTriCount);
                }
            }
            else
            {
                // First tail triangle that owns an edge (triFirstEdge == -1
                // owns nothing and is skipped by the scan exactly like the full
                // re-derivation skips it). Needed by the clean-run validation
                // below (slice upper bound) and by the tail relocation.
                int dTail = oldEdgeCount;
                for (int t = B + 1; t < oldTriCount; ++t)
                    if (triFirstEdge[t] >= 0) { dTail = triFirstEdge[t]; break; }
                const int tailCount = oldEdgeCount - dTail;   // >= 0
                // [OPT-4 CLEAN-RUN] Partition the band [m, B] into dirty/clean runs BEFORE any mutation.
                static std::vector<unsigned int> seDirtyStamp;
                static unsigned int seDirtyEpoch = 0;
                static std::vector<int> runStart, runEnd, runF1, runX;
                static std::vector<unsigned char> runClean;
                bool cleanOK = (d >= 0 && d <= oldEdgeCount && B >= m && B < oldTriCount);
                if (cleanOK)
                {
                    if (seDirtyStamp.size() < (std::size_t)oldTriCount)
                        seDirtyStamp.resize((std::size_t)oldTriCount, 0u);
                    ++seDirtyEpoch;
                    const auto seMark = [&](int v)
                    {
                        const auto& shell =
                            m_triangleTopology->getTrianglesAroundVertex((PointID)v);
                        for (std::size_t s = 0; s < shell.size(); ++s)
                        {
                            const int t = (int)shell[s];
                            if (t >= m && t <= B) seDirtyStamp[t] = seDirtyEpoch;
                        }
                    };
                    for (std::size_t q = 0; q < tavEraseIds.size(); ++q)
                    {
                        const int cid = tavEraseIds[q];
                        if (cid < m || cid > B || cid >= oldTriCount) continue;
                        seDirtyStamp[cid] = seDirtyEpoch;
                        for (int c = 0; c < 3; ++c)
                        {
                            seMark(tavEraseOld[3 * q + c]);   // old corners
                            seMark(scanTris[3 * cid + c]);    // new corners (patched)
                        }
                    }
                    // Maximal same-cleanliness runs over [m, B].
                    runStart.clear(); runEnd.clear(); runClean.clear();
                    for (int t = m; t <= B;)
                    {
                        const bool cl = (seDirtyStamp[t] != seDirtyEpoch);
                        int j = t;
                        while (j + 1 <= B && (seDirtyStamp[j + 1] != seDirtyEpoch) == cl) ++j;
                        runStart.push_back(t); runEnd.push_back(j); runClean.push_back(cl ? 1u : 0u);
                        t = j + 1;
                    }
                    // Per clean run: the old contiguous own-edge slice
                    runF1.assign(runStart.size(), -1);
                    runX.assign(runStart.size(), -1);
                    long seDirty = 0;
                    for (std::size_t r = 0; r < runStart.size() && cleanOK; ++r)
                    {
                        if (!runClean[r])
                        {
                            seDirty += runEnd[r] - runStart[r] + 1;
                            continue;
                        }
                        const int i1 = runStart[r], i2 = runEnd[r];
                        int f1 = -1;
                        for (int t = i1; t <= i2; ++t)
                            if (triFirstEdge[t] >= 0) { f1 = triFirstEdge[t]; break; }
                        if (f1 < 0) continue;   // run owns nothing: contributes no slice
                        int X = oldEdgeCount;
                        for (int t = i2 + 1; t < oldTriCount; ++t)
                            if (triFirstEdge[t] >= 0) { X = triFirstEdge[t]; break; }
                        if (f1 < d || X > dTail || X < f1) { cleanOK = false; break; }
                        int prev = f1 - 1;
                        for (int t = i1; t <= i2; ++t)
                            if (triFirstEdge[t] >= 0)
                            {
                                const int f = triFirstEdge[t];
                                if (f <= prev || f >= X) { cleanOK = false; break; }
                                prev = f;
                            }
                        if (!cleanOK) break;
                        runF1[r] = f1;
                        runX[r] = X;
                    }
                    if (seProbe)
                        printf("[se-probe] clean-run m=%d B=%d bandTri=%d dirty=%ld "
                               "runs=%zu cleanOK=%d nChanged=%zu\n",
                               m, B, B + 1 - m, seDirty, runStart.size(),
                               (int)cleanOK, tavEraseIds.size());
                }
                // Transient per-commit buffer: filled and fully consumed within
                // this splice, never carried across calls (same single-threaded
                // commit assumption as the eavStamp static above). Grow-only so
                // the warm path performs no allocation after the first tears.
                static std::vector<Edge> tailScratch;
                double tSfC0 = 0.0;
                if (cleanOK)
                {
                    // [OPT-4 CLEAN-RUN] Fast rebuild.
                    const int stashCount = oldEdgeCount - d;   // >= 0
                    if ((int)tailScratch.size() < stashCount)
                        tailScratch.resize((std::size_t)stashCount);
                    if (stashCount > 0)
                        std::copy(edgeA.begin() + d, edgeA.end(), tailScratch.begin());
                    // Worst-case final size: every band triangle emits 3 pairs, the tail is unchanged, appends emit <= 3
                    // per triangle.
                    const int capBound = d + 3 * (B + 1 - m) + tailCount
                                         + 3 * (newNumTriangles - oldTriCount);
                    edgeA.reserve((std::size_t)capBound);
                    edgeA.resize((std::size_t)d);
                    if (triFirstEdge.size() < (std::size_t)newNumTriangles)
                        triFirstEdge.resize((std::size_t)newNumTriangles, -1);
                    // Band reset: DIRTY runs only. Clean owners keep their old
                    // triFirstEdge until their slice is copied (the shift below
                    // rewrites them into the new offsets); clean non-owners are
                    // already -1, exactly what the full reset would leave.
                    for (std::size_t r = 0; r < runStart.size(); ++r)
                        if (!runClean[r])
                            for (int t = runStart[r]; t <= runEnd[r]; ++t)
                                triFirstEdge[t] = -1;
                    sfRsplice = ctNow() - tSfB0;
                    tSfC0 = ctNow();
                    if (seCopyStamp.size() < (std::size_t)newNumTriangles)
                        seCopyStamp.resize((std::size_t)newNumTriangles, 0u);
                    ++seCopyEpoch;
                    for (std::size_t r = 0; r < runStart.size(); ++r)
                    {
                        if (runClean[r])
                        {
                            const int f1 = runF1[r];
                            if (f1 < 0) continue;   // run owns nothing
                            const int i1 = runStart[r], i2 = runEnd[r];
                            const int X = runX[r];
                            const int copyPos = (int)edgeA.size();
                            const int len = X - f1;
                            edgeA.resize((std::size_t)(copyPos + len));   // within capBound
                            if (len > 0)
                                std::copy(tailScratch.begin() + (f1 - d),
                                          tailScratch.begin() + (X - d),
                                          edgeA.begin() + copyPos);
                            const int shift = copyPos - f1;
                            for (int t = i1; t <= i2; ++t)
                                if (triFirstEdge[t] >= 0)
                                {
                                    triFirstEdge[t] += shift;
                                    seCopyStamp[t] = seCopyEpoch;
                                }
                        }
                        else
                        {
                            seSkipCopied = true;
                            scanEmit(runStart[r], runEnd[r] + 1, m, "dirty");
                            seSkipCopied = false;
                        }
                    }
                }
                else
                {
                    // Original path (byte-identical fallback): full-band stash,
                    // full band reset, full re-derivation scan.
                    if ((int)tailScratch.size() < tailCount)
                        tailScratch.resize((std::size_t)tailCount);
                    if (tailCount > 0)
                        std::copy(edgeA.begin() + dTail, edgeA.end(), tailScratch.begin());
                    edgeA.resize((std::size_t)d);
                    if (triFirstEdge.size() < (std::size_t)newNumTriangles)
                        triFirstEdge.resize((std::size_t)newNumTriangles, -1);
                    for (int t = m; t <= B; ++t) triFirstEdge[t] = -1;   // band reset only
                    sfRsplice = ctNow() - tSfB0;
                    tSfC0 = ctNow();
                    scanEmit(m, B + 1, m, "band");                               // band re-derivation
                }
                const int pos = (int)edgeA.size();
                const int delta = pos - dTail;
                const double pDl0 = seProbe ? ctNow() : 0.0;
                if (delta != 0)
                    for (int t = B + 1; t < oldTriCount; ++t)
                        if (triFirstEdge[t] >= 0) triFirstEdge[t] += delta;
                const double pDl1 = seProbe ? ctNow() : 0.0;
                // [OPT-4] the fast path stashed [d, oldEdgeCount), so the tail
                // edges start at offset (dTail - d); the fallback stashed
                // [dTail, oldEdgeCount) at offset 0.
                const int tailOff = cleanOK ? (dTail - d) : 0;
                if (tailCount > 0)
                    for (int q = 0; q < tailCount; ++q)
                        edgeA.push_back(tailScratch[tailOff + q]);   // amortized: no grow-resize
                if (seProbe)
                    printf("[se-probe] tail-region dTail=%d tailEdges=%d delta=%d "
                           "shiftWall=%.4f pushWall=%.4f ms edgeCap=%d size=%d buf=%p\n",
                           dTail, tailCount, delta, pDl1 - pDl0, ctNow() - pDl1,
                           (int)m_triangleTopology->d_edge.getValue().capacity(),
                           (int)edgeA.size(),
                           (const void*)m_triangleTopology->d_edge.getValue().data());
                const double tA0 = ctNow();
                for (int t = oldTriCount; t < newNumTriangles; ++t) triFirstEdge[t] = -1;
                scanEmit(oldTriCount, newNumTriangles, oldTriCount, "append"); // appends only
                sfScan = ctNow() - tSfC0;
                {
                    static const bool bandTrace =
                        [](){ const char* e = getenv("SOFA_TEARING_BAND_TRACE"); return e && e[0] == '1'; }();
                    if (bandTrace)
                        printf("[band-trace] m=%d B=%d bandTri=%d dTail=%d tailEdges=%d "
                               "bandEdges=%d delta=%d oldE=%d newE=%d ENGAGED\n",
                               m, B, B + 1 - m, dTail, tailCount, pos - d, delta,
                               oldEdgeCount, (int)edgeA.size());
                }
            }
            // [COMMIT-AUDIT] suffix = eav-endpoint dedup + edgeA splice + the
            // re-derivation scan - a SUBSEGMENT of ctEdge (the SPLICE_VERIFY
            // referee below is deliberately excluded).
            ctSuf = ctNow() - tSf0;
            tearing_profile::add("cpu.commit.edgeSuffix", ctSuf);
            tearing_profile::add("cpu.commit.edgeSuffix.eavDedup", sfEav);
            tearing_profile::add("cpu.commit.edgeSuffix.spliceResize", sfRsplice);
            tearing_profile::add("cpu.commit.edgeSuffix.scanEmit", sfScan);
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
                        // [ROUND2 OPT-R2c] same source as the splice scan (scanTris) - pre-R2c this read hostTris, which was
                        // byte-identical to the patched container by construction (the removed memcpy).
                        const unsigned rawA = (unsigned)scanTris[3*i+e],
                                       rawB = (unsigned)scanTris[3*i+(e+1)%3];
                        unsigned a = rawA, b = rawB;
                        if (a > b) std::swap(a, b);
                        const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
                        std::size_t h = hOf(key);
                        while (true)
                        {
                            if (vstamp[h] != 1u) { vkeys[h] = key; vstamp[h] = 1u;
                                ref.push_back(Edge((PointID)rawA, (PointID)rawB)); break; }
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
            const double tSf1 = ctNow();
            if (!s_mainExact || tableGrew)
            {
                std::fill(keys.begin(), keys.end(), ~0ull);
                std::fill(liveStamp.begin(), liveStamp.end(), 0u);
                std::fill(scanStamp.begin(), scanStamp.end(), 0u);
            }
            s_mainExact = true;
            triFirstEdge.assign((std::size_t)newNumTriangles, -1);
            edgeA.clear();
            // OPT-8: reserve the upper bound (3 per triangle) - kills the growth
            // reallocations of a 240K-element vector; same push order, same output.
            edgeA.reserve((std::size_t)newNumTriangles * 3);
            scanEmit(0, newNumTriangles, 0, "full");
            spliceM = 0;   // OPT-P4a: full re-derivation -> nothing is kept exact
            // [COMMIT-AUDIT] the full path's re-derivation cost (same row as
            // the splice suffix - the two never run in the same commit).
            ctSuf = ctNow() - tSf1;
            tearing_profile::add("cpu.commit.edgeSuffix", ctSuf);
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
        const double tAd0 = ctNow();   // [ROUND2 COLD-PROBE] adjacency sub-segment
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
    ctAdj = ctNow() - ctT0 - ctTri - ctEdge;   // [ROUND2 COLD-PROBE] (before the edge-table refresh)
    tearing_profile::add("cpu.commit.adjacency", ctAdj);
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

    // 4. The FEM's tables and the bending springs' EdgeData: reinit from the
    // now-current container (OPT-P4a: only the suffix after spliceM when splicing).
    const bool femPresync = []()
    { const char* e = getenv("SOFA_TEARING_FEM_PRESYNC"); return e != nullptr && e[0] == '1'; }();
    double ctFemPresync = 0;
    if (femPresync && m_femForceField)
    {
        auto* mo = this->getMState();
        const double tPs0 = ctNow();
        const auto& xv0 = mo->read(core::vec_id::read_access::restPosition)->getValue();
        xv0.hostRead();
        ctFemPresync = ctNow() - tPs0;
        tearing_profile::add("cpu.commit.femPresync", ctFemPresync);
    }
    const double tFp0 = ctNow();
    if (spliceM >= 0 && m_femForceField)
    {
        // SOFA 26.06 exposes the prefix-based overload only. Recompute from
        // the first changed triangle onward; the updated fork's changed-id
        // overload is an optimization and is not required for correctness.
        m_femForceField->reinitFrom((sofa::Index)spliceM);
    }
    else if (m_femForceField)
        m_femForceField->reinit();
    // [COMMIT-AUDIT] primary-FEM reinit cost, split out of ctFem.
    ctFemPrim = ctNow() - tFp0;
    tearing_profile::add("cpu.commit.femPrimary", ctFemPrim);
    const double tFe0 = ctNow();

    // A direct GPU topology commit does not dispatch SOFA's normal topology
    // events. Replay the mass updates those events would have made: the
    // density-derived DiagonalMass updates below, and UniformMass's point
    // subset (used by addMToMatrix) plus its total/per-point mass bookkeeping.
    {
        typedef sofa::component::mass::DiagonalMass<sofa::defaulttype::Vec3Types> DM_Vec3;
        typedef sofa::component::mass::DiagonalMass<sofa::defaulttype::Vec3fTypes> DM_Vec3f;
        typedef sofa::component::mass::DiagonalMass<sofa::gpu::cuda::CudaVec3fTypes> DM_CVec3f;
        typedef sofa::component::mass::DiagonalMass<sofa::gpu::cuda::CudaVec3dTypes> DM_CVec3d;
        typedef sofa::component::mass::UniformMass<DataTypes> UniformMassT;
        for (auto* extraMass : m_extraMasses)
        {
            if (!extraMass) continue;

            // UniformMass::init() installs a TopologySubsetIndices handler
            // that normally appends each new point ID at ENDING_EVENT. This
            // GPU path mutates the topology directly, so without this replay
            // addMToMatrix() omits the new point's mass diagonal. The response
            // matrix then has empty rows for the duplicated vertex's 3 DOFs
            // and the post-tear Cholesky solve fails.
            if (auto* uniformMass = dynamic_cast<UniformMassT*>(extraMass))
            {
                using IndexArray = typename UniformMassT::SetIndexArray;
                using MassType = typename UniformMassT::MassType;
                helper::WriteAccessor<Data<IndexArray>> indices(uniformMass->d_indices);

                for (int point = static_cast<int>(nbPointsBefore); point < newNumVertices; ++point)
                {
                    const auto pointId = static_cast<sofa::Index>(point);
                    if (std::find(indices.begin(), indices.end(), pointId) == indices.end())
                        indices.push_back(pointId);
                }

                if (!indices.empty())
                {
                    if (uniformMass->d_preserveTotalMass.getValue())
                    {
                        helper::WriteAccessor<Data<MassType>> vertexMass(uniformMass->d_vertexMass);
                        *vertexMass = static_cast<MassType>(
                            uniformMass->d_totalMass.getValue() / static_cast<SReal>(indices.size()));
                    }
                    else
                    {
                        helper::WriteAccessor<Data<SReal>> totalMass(uniformMass->d_totalMass);
                        *totalMass = static_cast<SReal>(indices.size()) *
                            static_cast<SReal>(uniformMass->d_vertexMass.getValue());
                    }
                }

                if (getenv("SOFA_TEARING_VERBOSE"))
                    std::fprintf(stderr, "[mass-replay] points=%zu->%d, matrixMassIndices=%zu\n",
                                 static_cast<std::size_t>(nbPointsBefore), newNumVertices, indices.size());
                continue;
            }

            // only the density-derived path (a scene vertexMass list is fixed)
            bool densityDerived = false;
            if (auto* dm = dynamic_cast<DM_Vec3*>(extraMass))   densityDerived = dm->d_massDensity.isSet();
            else if (auto* dm = dynamic_cast<DM_Vec3f*>(extraMass))  densityDerived = dm->d_massDensity.isSet();
            else if (auto* dm = dynamic_cast<DM_CVec3f*>(extraMass)) densityDerived = dm->d_massDensity.isSet();
            else if (auto* dm = dynamic_cast<DM_CVec3d*>(extraMass)) densityDerived = dm->d_massDensity.isSet();
            else continue;
            if (!densityDerived) continue;

            // [MASS-REPLAY] A staged official split carries the exact
            // TRIANGLESADDED/TRIANGLESREMOVED lists the official's mass
            // callbacks saw. Replay them; the whole-mesh recompute is only the
            // fallback (no stage, or a stage that also removes points - that
            // path is not replayed by the spring table either).
            const bool massReplay = (m_sprReplayArmed && m_sprReplayNPtsRemoved == 0);

            if (auto* dm = dynamic_cast<DM_Vec3*>(extraMass))
            { if (massReplay) DiagMassAccess<DM_Vec3>::applyOfficialEvents(dm, newNumVertices,
                    m_sprReplayNewTris.data(), m_sprReplayNNew, m_sprReplayRemoved.data(),
                    m_sprReplayNRemoved, m_sprReplayOldTris.data(),
                    (int)(m_sprReplayOldTris.size() / 3));
              else if (densityDerived) DiagMassAccess<DM_Vec3>::recomputeDensity(dm);
              else                DiagMassAccess<DM_Vec3>::recomputeTotal(dm); }
            else if (auto* dm = dynamic_cast<DM_Vec3f*>(extraMass))
            { if (massReplay) DiagMassAccess<DM_Vec3f>::applyOfficialEvents(dm, newNumVertices,
                    m_sprReplayNewTris.data(), m_sprReplayNNew, m_sprReplayRemoved.data(),
                    m_sprReplayNRemoved, m_sprReplayOldTris.data(),
                    (int)(m_sprReplayOldTris.size() / 3));
              else if (densityDerived) DiagMassAccess<DM_Vec3f>::recomputeDensity(dm);
              else                DiagMassAccess<DM_Vec3f>::recomputeTotal(dm); }
            else if (auto* dm = dynamic_cast<DM_CVec3f*>(extraMass))
            { if (massReplay) DiagMassAccess<DM_CVec3f>::applyOfficialEvents(dm, newNumVertices,
                    m_sprReplayNewTris.data(), m_sprReplayNNew, m_sprReplayRemoved.data(),
                    m_sprReplayNRemoved, m_sprReplayOldTris.data(),
                    (int)(m_sprReplayOldTris.size() / 3));
              else if (densityDerived) DiagMassAccess<DM_CVec3f>::recomputeDensity(dm);
              else                DiagMassAccess<DM_CVec3f>::recomputeTotal(dm); }
            else if (auto* dm = dynamic_cast<DM_CVec3d*>(extraMass))
            {
              if (massReplay) DiagMassAccess<DM_CVec3d>::applyOfficialEvents(dm, newNumVertices,
                    m_sprReplayNewTris.data(), m_sprReplayNNew, m_sprReplayRemoved.data(),
                    m_sprReplayNRemoved, m_sprReplayOldTris.data(),
                    (int)(m_sprReplayOldTris.size() / 3));
              else if (densityDerived) DiagMassAccess<DM_CVec3d>::recomputeDensity(dm);
              else                DiagMassAccess<DM_CVec3d>::recomputeTotal(dm);
            }
        }
    }

    // THE NODE'S OTHER TRIANGULAR FEMs (the comparison scenes' official
    for (auto* extraFem : m_extraFEMs)
        if (extraFem)
        {
            if (spliceM >= 0)
                extraFem->reinitFrom((sofa::Index)spliceM);
            else
                extraFem->reinit();
        }
    // [COMMIT-AUDIT] extra-FEMs reinit cost, split out of ctFem.
    ctFemExtra = ctNow() - tFe0;
    tearing_profile::add("cpu.commit.femExtra", ctFemExtra);
    const double ctFemF = ctProbe ? ctNow() - ctT0 - ctTri - ctEdge - ctInit : (ctFemPrim + ctFemExtra);
    const double tFb0 = ctNow();
    if (m_bendSprings)
    {
        // [OFFICIAL SPRING REPLAY] When this commit carries a valid stage-12 split, replace reinit() with the
        // official's EXACT incremental create/destroy replay.
        bool didReplay = false;
        if (m_sprReplayArmed)
        {
            m_sprReplayArmed = false;
            didReplay = replayOfficialSpringTable();
        }
        if (!didReplay)
        {
        // [SPRING-REINIT GUARD] The springs' reinit() reads the host adjacency (getEdgesInTriangle -> edge
        // ids) and indexes its d_edgeInfo with them.
        const size_t hostEdgeCount = m_triangleTopology->getEdges().size();
        bool adjacencyConsistent = true;
        int badTri = -1, badEdge = -1;
        size_t maxAdj = 0;
        for (int t = 0; t < (int)m_triangleTopology->getNbTriangles() && adjacencyConsistent; ++t)
        {
            const auto& eit = m_triangleTopology->getEdgesInTriangle(t);
            for (size_t k = 0; k < eit.size(); ++k)
            {
                maxAdj = std::max(maxAdj, (size_t)eit[k]);
                if ((size_t)eit[k] >= hostEdgeCount) { adjacencyConsistent = false; badTri = t; badEdge = (int)eit[k]; break; }
            }
        }
        ctTrace("SPRINGGUARD f=%ld hostEdges=%zu nbTri=%d maxAdj=%zu consistent=%d badTri=%d badEdge=%d",
                (long)m_framesRun, hostEdgeCount, (int)m_triangleTopology->getNbTriangles(),
                maxAdj, (int)adjacencyConsistent, badTri, badEdge);
        if (adjacencyConsistent)
        {
            m_bendSprings->reinit();
            m_sprTableAligned = true;   // reinit() indexes d_edgeInfo by edge id
        }
        }
    }
    // [COMMIT-AUDIT] bending-springs reinit cost, split out of ctFem.
    ctFemBend = ctNow() - tFb0;
    tearing_profile::add("cpu.commit.femBend", ctFemBend);
    ctFem = ctNow() - ctT0 - ctTri - ctEdge - ctInit;
    ctTrace("C3 f=%ld commit: after fem reinit nbTri=%d nbPts=%d",
            (long)m_framesRun, (int)m_triangleTopology->getNbTriangles(),
            (int)m_triangleTopology->getNbPoints());

    // 5. Removal mode only: remap the fixed constraint's indices through the
    //    compaction (old -> new, dropping removed ones - the event-less equivalent
    //    of TopologySubsetIndices::removePostProcess).
    if (vertexNewIndex && m_fixedConstraint)
    {
        const double tRm0 = ctNow();
        // The constraint's indices Data (linked through "@boxROI.indices") is a TopologySubsetData -
        // beginEdit/endEdit is exactly what its PointsRemoved handler would do on the CPU path.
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
        // [COMMIT-AUDIT] fixed-constraint remap (removal-mode commits only) -
        // previously unprofiled glue inside the visualRest remainder.
        ctRemap = ctNow() - tRm0;
        tearing_profile::add("cpu.commit.constraintRemap", ctRemap);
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
        // [COMMIT-AUDIT 2026-11-15] fine-grained sub-segments (SUBSEGMENTS of
        // the [commit-probe] rows - never add them to the parents):
        //   d2hDiff/d2hConn = true cudaMemcpy D2H (exactly one is nonzero),
        //   diffProc = sort+apply, live/suffix = edge-block parts,
        //   femPrim/femExtra/femBend = the FEM reinits, remap = constraint.
        printf("[commit-probe2] f=%ld d2hDiff=%.3f diffProc=%.3f d2hConn=%.3f "
               "live=%.3f suffix=%.3f (eav=%.3f rsplice=%.3f scan=%.3f) "
               "femPrim=%.3f femExtra=%.3f femBend=%.3f remap=%.3f presync=%.3f\n",
               (long)m_framesRun, ctD2h, ctDiffProc, ctD2hConn,
               ctLive, ctSuf, sfEav, sfRsplice, sfScan,
               ctFemPrim, ctFemExtra, ctFemBend, ctRemap, ctFemPresync);
        fflush(stdout);
    }

    // ---- [ROUND3 DIFF-TEST HOOK "empty"] one forced empty-diff commit -------
    if (dtEmpty && !m_diffTestEmptyDone && !m_diffTestForceEmpty
        && vertexNewIndex == nullptr && tryFastPatch
        && newNumTriangles > 0
        && newNumTriangles == (int)m_triangleTopology->getNbTriangles())
    {
        m_diffTestEmptyDone = true;
        m_diffTestForceEmpty = true;
        m_splitDiffCollected = true;   // re-arm the diff cookie for the synthetic pass
        const int nbE = (int)m_triangleTopology->getEdges().size();
        printf("[diff-test] empty: re-entering the commit with a forced empty diff "
               "(nbTri=%d nbEdges=%d)\n", newNumTriangles, nbE);
        fflush(stdout);
        commitGPUTopologyChange(newNumTriangles, newNumVertices, vertexNewIndex, sourceConn);
        m_diffTestForceEmpty = false;
        printf("[diff-test] empty: re-entry completed (nbTri=%d nbEdges=%d) - "
               "topology must be unchanged and all referees green\n",
               (int)m_triangleTopology->getNbTriangles(),
               (int)m_triangleTopology->getEdges().size());
        fflush(stdout);
    }
}
// Host helpers for the GPU path assembly - DOUBLE, operation-for-operation

static void hostTriBarycoefs(const double a[3], const double b[3], const double c[3],
                             const double p[3], double out[3])
{
    // devTriBarycoefs's host twin (CudaTearingKernels.h): the IDENTICAL double
    // statement order through the same pin* shims - MSVC /fp:precise neither
    // contracts x*y+z nor rounds differently, so both passes produce the same
    // bits. The stage-11 A/B (device kernel vs this function) is what certifies
    // the device path, so the two must stay operation-for-operation identical.
    const double ZERO = 1e-12;
    const double ba0 = sofa::gpu::cuda::pinSub(b[0], a[0]), ba1 = sofa::gpu::cuda::pinSub(b[1], a[1]), ba2 = sofa::gpu::cuda::pinSub(b[2], a[2]);
    const double ca0 = sofa::gpu::cuda::pinSub(c[0], a[0]), ca1 = sofa::gpu::cuda::pinSub(c[1], a[1]), ca2 = sofa::gpu::cuda::pinSub(c[2], a[2]);
    const double M0 = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(ba1, ca2), sofa::gpu::cuda::pinMul(ba2, ca1));
    const double M1 = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(ba2, ca0), sofa::gpu::cuda::pinMul(ba0, ca2));
    const double M2 = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(ba0, ca1), sofa::gpu::cuda::pinMul(ba1, ca0));
    const double norm2 = sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinMul(M0, M0), sofa::gpu::cuda::pinMul(M1, M1)), sofa::gpu::cuda::pinMul(M2, M2));
    if (norm2 < ZERO)
    {
        out[0] = (double)(1.0 / 3.0);
        out[1] = (double)(1.0 / 3.0);
        out[2] = (double)(1.0 - (out[0] + out[1]));
        return;
    }
    const double N0 = sofa::gpu::cuda::pinDiv(M0, norm2), N1 = sofa::gpu::cuda::pinDiv(M1, norm2), N2 = sofa::gpu::cuda::pinDiv(M2, norm2);
    const double bp0 = sofa::gpu::cuda::pinSub(b[0], p[0]), bp1 = sofa::gpu::cuda::pinSub(b[1], p[1]), bp2 = sofa::gpu::cuda::pinSub(b[2], p[2]);
    const double cp0 = sofa::gpu::cuda::pinSub(c[0], p[0]), cp1 = sofa::gpu::cuda::pinSub(c[1], p[1]), cp2 = sofa::gpu::cuda::pinSub(c[2], p[2]);
    const double xa = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(bp1, cp2), sofa::gpu::cuda::pinMul(bp2, cp1));   // (b-p) x (c-p)
    const double ya = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(bp2, cp0), sofa::gpu::cuda::pinMul(bp0, cp2));
    const double za = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(bp0, cp1), sofa::gpu::cuda::pinMul(bp1, cp0));
    const double coef_a = sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinMul(N0, xa), sofa::gpu::cuda::pinMul(N1, ya)), sofa::gpu::cuda::pinMul(N2, za));
    const double ap0 = sofa::gpu::cuda::pinSub(a[0], p[0]), ap1 = sofa::gpu::cuda::pinSub(a[1], p[1]), ap2 = sofa::gpu::cuda::pinSub(a[2], p[2]);
    const double xb = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(cp1, ap2), sofa::gpu::cuda::pinMul(cp2, ap1));   // (c-p) x (a-p)
    const double yb = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(cp2, ap0), sofa::gpu::cuda::pinMul(cp0, ap2));
    const double zb = sofa::gpu::cuda::pinSub(sofa::gpu::cuda::pinMul(cp0, ap1), sofa::gpu::cuda::pinMul(cp1, ap0));
    const double coef_b = sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinMul(N0, xb), sofa::gpu::cuda::pinMul(N1, yb)), sofa::gpu::cuda::pinMul(N2, zb));
    out[0] = coef_a;
    out[1] = coef_b;
    out[2] = (double)(1.0 - (coef_a + coef_b));
}

// computeTriangleCenter (L302-308): (p[t0] + p[t1] + p[t2]) / (Real)3.0 -
// left-associated componentwise add, then a componentwise float divide
// (Vec.h L349-355 divscalar).
static void hostTriCenter(const double a[3], const double b[3], const double c[3], double out[3])
{
    // devTriCenter's host twin: left-associated adds, then one divide - the
    // same pins as the device side (see the barycoefs note above).
    out[0] = sofa::gpu::cuda::pinDiv(sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinAdd(a[0], b[0]), c[0]), 3.0);
    out[1] = sofa::gpu::cuda::pinDiv(sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinAdd(a[1], b[1]), c[1]), 3.0);
    out[2] = sofa::gpu::cuda::pinDiv(sofa::gpu::cuda::pinAdd(sofa::gpu::cuda::pinAdd(a[2], b[2]), c[2]), 3.0);
}

// STAGE 11 - THE SHARED HOST PATH ASSEMBLY

template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::assembleStage11Path(
    const typename DataTypes::VecCoord& x,
    const std::vector<sofa::gpu::cuda::CrackStepGPU>& legB,
    const std::vector<sofa::gpu::cuda::CrackStepGPU>& legC,
    const double Pa[3], const double Pb[3], const double Pc[3],
    int indexA,
    std::vector<sofa::gpu::cuda::SplitPathElemGPU>& path,
    bool& rmFirstEdge, bool& rmLastEdge)
{
    path.clear();
    rmFirstEdge = false;
    rmLastEdge = false;

    // their L142-143: type::Vec3 (double) backward/forward - the hacks' sign
    // test dots a DOUBLE (center - end) difference against these in double
    // (the kernel's pins: __dadd_rn/__dmul_rn, which MSVC's /fp:precise
    // reproduces exactly, so the plain expression below is bit-identical).
    const double bwd[3] = { (double)(Pb[0] - Pa[0]), (double)(Pb[1] - Pa[1]), (double)(Pb[2] - Pa[2]) };
    const double fwd[3] = { (double)(Pc[0] - Pa[0]), (double)(Pc[1] - Pa[1]), (double)(Pc[2] - Pa[2]) };

    // one leg's end element (their pathAdaptationObject L609-641 / L677-710):
    auto pushLegEnd = [&](std::vector<sofa::gpu::cuda::SplitPathElemGPU>& elems,
                          const sofa::gpu::cuda::CrackStepGPU& last,
                          const double pEnd[3]) -> bool
    {
        if (last.barycoef < 0.0f && (int)last.edgeV0 == 1)
        {
            const int triId = (int)last.edgeV1;
            const int nbT = m_triangleTopology->getNbTriangles();
            if (triId < 0 || triId >= nbT) return 0;
            const auto& t = m_triangleTopology->getTriangle(triId);
            // DOUBLE, like the kernel's pushLegEnd (it reads x[tri[3t+j]].x/y/z
            // off the CudaVec3d device array).
            const double a[3] = { x[t[0]][0], x[t[0]][1], x[t[0]][2] };
            const double b[3] = { x[t[1]][0], x[t[1]][1], x[t[1]][2] };
            const double c[3] = { x[t[2]][0], x[t[2]][1], x[t[2]][2] };
            double bc[3];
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
            // the kernel: pinSub(1.0, st.barycoef) in DOUBLE - the float
            // subtract below loses the low bits and disagrees with it.
            el.b0 = ((int)e[0] == (int)st.edgeV0) ? st.barycoef : 1.0 - st.barycoef;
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
    if (path.front().type == 1)
    {
        const int eid = m_triangleTopology->getEdgeIndex(path.front().v0, path.front().v1);
        if (eid < 0) return false;
        const auto e = m_triangleTopology->getEdge(eid);
        const auto& shell = m_triangleTopology->getTrianglesAroundEdge(eid);
        for (const auto triId : shell)
        {
            const auto& t = m_triangleTopology->getTriangle(triId);
            double cen[3];
            {
                const double a[3] = { x[t[0]][0], x[t[0]][1], x[t[0]][2] };
                const double b[3] = { x[t[1]][0], x[t[1]][1], x[t[1]][2] };
                const double c[3] = { x[t[2]][0], x[t[2]][1], x[t[2]][2] };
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
            double cen[3];
            {
                const double a[3] = { x[t[0]][0], x[t[0]][1], x[t[0]][2] };
                const double b[3] = { x[t[1]][0], x[t[1]][1], x[t[1]][2] };
                const double c[3] = { x[t[2]][0], x[t[2]][1], x[t[2]][2] };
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

// STAGE 13: THE SHARED DEVICE INCISE - the exact production block (the caller-applied erasures -> the
// gate -> crackInciseKernel -> the counts readback).
template <class DataTypes>
double CudaTearingEngineUpdated<DataTypes>::runIncise13OnDevice(
    const int* chainBase, int effPairs, int numTriPost, int numVtxPost,
    CudaVec3d* tgtPos, CudaVec3d* tgtVel, CudaVec3d* tgtRest,
    int counts13[4], bool& inciseRan, bool connPrefilled)
{
    inciseRan = false;
    counts13[0] = 0; counts13[1] = 0; counts13[2] = 0; counts13[3] = 0;
    // Their `result > 0` gate (the pair count after the erasures) + the
    // kernel's own MAXCHAIN cap: outside it the incise cannot run - the exact
    // production semantics (verdict (b): the SPLIT-ONLY commit).
    if (effPairs < 1 || effPairs > 2 * CRACK_MARCH_MAX_STEPS)
        return 0.0;
    const bool splitTrace = getenv("SOFA_CUDA_SPLIT_TRACE") != nullptr;
    // Async on the default stream: zeroes the counts before the kernel without
    // a blocking host->device copy (the split path already syncs at the readback).
    cudaMemsetAsync(m_buffers.d_topoCounts, 0, 4 * sizeof(int));
    const double ms13 = sofa::gpu::cuda::launchCrackInciseKernel(
        chainBase, effPairs,
        m_buffers.d_triangleConnectivity, numTriPost, numVtxPost,
        m_buffers.d_triangleNeighbors, m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
        m_buffers.d_connStage, m_buffers.d_topoCounts,
        tgtPos, tgtVel, tgtRest, splitTrace, connPrefilled ? 1 : 0);
    inciseRan = ms13 >= 0.0;
    cudaMemcpy(counts13, m_buffers.d_topoCounts, 4 * sizeof(int), cudaMemcpyDeviceToHost);
    return ms13;
}

// STAGES 12 + 13 ON DEVICE: SplitAlongPath -> adjacency rebuild -> Incise The full official split
// chain (TearingAlgorithms.inl L208-330), ported: 1.

// STAGE 11 latch: set once the device path assembly (assembleStage11PathKernel) and the host
// assembleStage11Path ever disagree, so the host assembly stays authoritative from then on.

// ============================================================================
// STAGE 11 ON DEVICE: the device edge-orientation table refresh (see the
// header). Uploads d_edge + rebuilds the pair->edge hash.
// ============================================================================
template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::refreshDeviceEdgeTable(int suffixFrom)
{
    if (!m_buffersAllocated || !m_triangleTopology || !m_buffers.d_edgeOri
        || m_buffers.deviceEdgeHashCap <= 0) return;
    const auto& edges = m_triangleTopology->getEdges();
    const int nE = (int)edges.size();
    if (nE <= 0) return;   // (numEdges <= 3*numTrianglesMax = the alloc bound, always)
    const int* ePtr = reinterpret_cast<const int*>(edges.data());
    const auto edt0 = std::chrono::steady_clock::now();
    // [OPT-P2b] suffix refresh: the commit's edge splice keeps d_edge[0, cut)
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
int CudaTearingEngineUpdated<DataTypes>::splitAlongPathOnGPU()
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
            CudaVec3d paD; cudaMemcpy(&paD, m_buffers.d_fractureStartPoint, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
            TearingBuffers::EndPointsResult epD; cudaMemcpy(&epD, m_buffers.d_endPoints, sizeof(TearingBuffers::EndPointsResult), cudaMemcpyDeviceToHost);
            int idxD = -1; cudaMemcpy(&idxD, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
            const double Pa[3] = { paD.x, paD.y, paD.z };
            const double Pb[3] = { epD.endBx, epD.endBy, epD.endBz };
            const double Pc[3] = { epD.endCx, epD.endCy, epD.endCz };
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
    CudaVec3d paD; cudaMemcpy(&paD, m_buffers.d_fractureStartPoint, sizeof(paD), cudaMemcpyDeviceToHost);
    int idxD = -1; cudaMemcpy(&idxD, m_buffers.d_vertexIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
    const double Pa[3] = { paD.x, paD.y, paD.z };
    const double Pb[3] = { epPre.endBx, epPre.endBy, epPre.endBz };
    const double Pc[3] = { epPre.endCx, epPre.endCy, epPre.endCz };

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

    const double tRz0 = spNow();
    mo->resize(newNbMax);
    tearing_profile::add("cpu.split.mstateResize", spNow() - tRz0);
    const VecCoord& x0h = mstate->read(core::vec_id::read_access::restPosition)->getValue();
    const bool hasRest = (int)x0h.size() == newNbMax;
    if (spProbe) spResize = spNow() - spT0 - spRead - spPath;
    const double tRz1 = spNow();

    CudaVec3d* tgtPos = nullptr;
    CudaVec3d* tgtVel = nullptr;
    CudaVec3d* tgtRest = nullptr;
    int counts12[4] = { 0, 0, 0, 0 };
    int counts13[4] = { 0, 0, 0, 0 };
    double ms12 = 0.0, msAdj = 0.0, ms13 = 0.0;
    bool stage12Ok = false, inciseRan = false;
    {
        tgtPos  = (CudaVec3d*)mstate->write(core::vec_id::write_access::position)->beginEdit()->deviceWrite();
        tgtVel  = (CudaVec3d*)mstate->write(core::vec_id::write_access::velocity)->beginEdit()->deviceWrite();
        tgtRest = hasRest ? (CudaVec3d*)mstate->write(core::vec_id::write_access::restPosition)->beginEdit()->deviceWrite() : nullptr;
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
            m_buffers.d_splitCounts,
            m_buffers.d_splitScratch);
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
            // The fans + neighbour table for the SPLIT mesh, then the split list becomes d_triangleConnectivity
            // (stage 13 reads its input there and writes its own output over d_connStage).
            const int splitVtxCap = numVertices + 2 * CRACK_MARCH_MAX_STEPS + 16;
            const int fanTriCap = 3 * connTriCap
                                + 4 * (splitVtxCap - (numVertices + counts12[1]));
            // [OFFICIAL VERTEX-SHELL REPLAY] oldConn = the fans' current connectivity;
            // splitStaging = the split's own add/remove lists, so the fans follow the
            // container's incremental sequence instead of the counting sort.
            msAdj = sofa::gpu::cuda::launchRebuildAdjacencyKernel(
                m_buffers.d_connStage, m_buffers.d_triangleConnectivity,
                numTriangles, counts12[0],
                numVertices, numVertices + counts12[1],
                m_buffers.d_triangleNeighbors, m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
                m_buffers.d_adjScratch, fanTriCap,
                // [OFFICIAL SPRING REPLAY] pass NO staging: d_splitScratch now carries the split's add/remove lists
                // for the spring-table replay, but the adjacency rebuild must keep the certified counting-sort path.
                nullptr);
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
                const int* chainBase = m_buffers.d_splitChain + (rmFirstEdge ? 3 : 0);
                int effPairs = counts12[2] - (rmFirstEdge ? 1 : 0) - (rmLastEdge ? 1 : 0);
                if (counts12[1] > 0)
                    ms13 = runIncise13OnDevice(chainBase, effPairs, counts12[0],
                                               numVertices + counts12[1],
                                               tgtPos, tgtVel, tgtRest,
                                               counts13, inciseRan, true);
                if (spProbe) sp13 = spNow() - spT0 - spRead - spPath - spResize - spEdit - sp12 - spAdj;
                // 13-STAGE PROFILE: the stage-13 WALL (incise launch + counts
                // readback) - the kernel-only ms13 row hides the sync bubble.
                tearing_profile::add("cpu.split.stage13Wall", spNow() - tS13a);

                // CREATED POINTS' REST POSITIONS come from crackSplitKernel itself:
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
    // 13-STAGE PROFILE: the deferred split pipeline, per tear event.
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
               "ms12=%.3f adj=%.3f ms13=%.3f endEdit=%.3f det=%.3f noncommit=%.3f tot=%.3f\n",
               (long)m_framesRun, spRead, spPath, spResize, spEdit,
               sp12, spAdj, sp13, spEnd, g_prodLastDetectMs,
               spRead + spPath + spEdit + sp12 + spAdj + sp13 + spEnd,
               spNow() - spT0);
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
        // [OFFICIAL SPRING REPLAY] valid stage-12 staging: replay the official
        // incremental spring events instead of reinit() (see the commit).
        m_officialSplitStaged = (msAdj >= 0.0);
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
        // [R4-TRACE] per-event split-wall trace (default OFF; env
        // SOFA_TEARING_SPLIT_WALL_TRACE=1): one line per committed split so
        // the INDIVIDUAL tear events (not just the per-run mean/worst) can be
        // extracted from the raw log. Pure host printf - no behavior change.
        {
            static int s_traceEnv = -1;
            if (s_traceEnv < 0)
            {
                const char* e = getenv("SOFA_TEARING_SPLIT_WALL_TRACE");
                s_traceEnv = (e && e[0] == '1') ? 1 : 0;
            }
            if (s_traceEnv && m_framesRun > 0)
            {
                printf("[SPLIT-WALL-TRACE] tear %ld frame %ld cutMs %.4f\n",
                       ++g_r4TraceTearNo, (long)m_framesRun, cutMs0);
                fflush(stdout);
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
        // [ADJ-REPLAY] the post-incise fans, rebuilt BEFORE the connectivity
        const int splitVtxCapC = numVertices + 2 * CRACK_MARCH_MAX_STEPS + 16;
        const int fanTriCapC   = 3 * connTriCap + 4 * (splitVtxCapC - newNb);
        const double msAdj13 = sofa::gpu::cuda::launchRebuildAdjacencyKernel(
            m_buffers.d_connStage, m_buffers.d_triangleConnectivity,
            counts12[0], counts13[0],
            newNb12, newNb,
            m_buffers.d_triangleNeighbors, m_buffers.d_vtxTriOff, m_buffers.d_vtxTri,
            m_buffers.d_adjScratch, fanTriCapC);
        cudaMemcpy(m_buffers.d_triangleConnectivity, m_buffers.d_connStage,
                   (size_t)counts13[0] * 3 * sizeof(int), cudaMemcpyDeviceToDevice);
        detCheckHash("s13Conn", m_buffers.d_triangleConnectivity,
                     (size_t)counts13[0] * 3 * sizeof(int), m_framesRun);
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
    // [OFFICIAL SPRING REPLAY] the incise created no point, so the container
    // is exactly the stage-12 split state and its staged add/remove lists are
    // still authoritative for the springs. (The incise kernel never touches
    // d_splitScratch.)
    m_officialSplitStaged = (counts13[1] == 0);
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
    // The march's topology cache is now stale too (the incise rewired the crack triangles' corners).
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
    // [R4-TRACE] per-event split-wall trace (default OFF; env
    // SOFA_TEARING_SPLIT_WALL_TRACE=1): one line per committed split so
    // the INDIVIDUAL tear events (not just the per-run mean/worst) can be
    // extracted from the raw log. Pure host printf - no behavior change.
    {
        static int s_traceEnv = -1;
        if (s_traceEnv < 0)
        {
            const char* e = getenv("SOFA_TEARING_SPLIT_WALL_TRACE");
            s_traceEnv = (e && e[0] == '1') ? 1 : 0;
        }
        if (s_traceEnv && m_framesRun > 0)
        {
            printf("[SPLIT-WALL-TRACE] tear %ld frame %ld cutMs %.4f\n",
                   ++g_r4TraceTearNo, (long)m_framesRun, cutMs);
            fflush(stdout);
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
void CudaTearingEngineUpdated<DataTypes>::dampCoasters()
{
    // A vertex whose stiffness is (near-)zero - a survivor sliver, a mis-filled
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

// ---- LITERAL OFFICIAL SEMANTICS (literalOfficialSemantics="1") --------------------------

template <class DataTypes>
bool CudaTearingEngineUpdated<DataTypes>::literalComputeSegmentMeshIntersection(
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
    static const bool litdbgW = (std::getenv("SOFA_TEARING_LITDBG") != nullptr);
    if (litdbgW)
    {
        std::printf("[litwalk] start tri=%d nbTri=%d Pa=(%.17g,%.17g,%.17g) idxA=%d end=(%.17g,%.17g,%.17g)\n",
                    (int)current_triangle, (int)m_triangleTopology->getNbTriangles(),
                    (double)Pa[0], (double)Pa[1], (double)Pa[2], (int)indexA,
                    (double)endPoint[0], (double)endPoint[1], (double)endPoint[2]);
        std::fflush(stdout);
    }

    //loop start
    while (resume)
    {
        sofa::type::vector<sofa::core::topology::BaseMeshTopology::PointID> candidateIndice;
        sofa::type::vector<Real> candidateBarycoef;
        sofa::type::vector<Real> candidateCoordKmin;
        bool intersection_exist = m_triangleGeo->computeIntersectionsLineTriangle(false, current_point, endPoint, current_triangle, candidateIndice, candidateBarycoef, candidateCoordKmin);
        if (litdbgW)
        {
            std::printf("[litwalk]  it tri=%d ncand=%d ok=%d\n", (int)current_triangle,
                        (int)candidateBarycoef.size(), (int)intersection_exist);
            std::fflush(stdout);
        }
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

    // ---- STAGE-11 A/B INPUT: expose the crossed-triangle sequence ---- Their
    // computeSegmentMeshIntersection builds `triangle_list` (their L455-570) as it walks.
    if (crossedTris) *crossedTris = triangle_list;
    return PATH_IS_OK;
}

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::literalOfficialFracture()
{
    using BaseMeshTopology = sofa::core::topology::BaseMeshTopology;
    using ElementType = sofa::geometry::ElementType;
    using EdgeID = BaseMeshTopology::EdgeID;
    using PointID = BaseMeshTopology::PointID;
    using ElemID = BaseMeshTopology::ElemID;
    using GAVec3 = typename sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>::Vec3;

    if (getenv("SOFA_TEARING_LITDBG"))
    {
        printf("[litdbg] enter f=%ld topo=%d geo=%d mod=%d tearCount=%d litMax=%d seed=%d steps=%zu\n",
               (long)m_framesRun, (int)(m_triangleTopology != nullptr), (int)(m_triangleGeo != nullptr),
               (int)(m_triangleModifier != nullptr), (int)m_tearCount, (int)literalNbFractureMax.getValue(),
               (int)m_pendingSeedIdx, m_pendingSteps.size());
        fflush(stdout);
    }

    if (!m_triangleTopology || !m_triangleGeo || !m_triangleModifier)
        return;

    // their BaseTearingEngine::handleEvent L653: the ONLY stop - the SUCCESSFUL
    // fracture count (a failed incise never increments it - see the header).
    if (m_tearCount > literalNbFractureMax.getValue())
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
    Coord Pb;   // their L90 - Coord is Vec3d -> zero-initialized (the quirk: (0,0,0))
    Coord Pc;   // their L91 - same quirk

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

            // split along path - their splitting() (L694-722), inlined.
            int result = -1;
            bool splitFaulted = false;
            sofa::type::vector<EdgeID> new_edges;
            // ---- STAGE-11 A/B: our edge-only chain vs THEIR topo path ---- The claim under test: our stage-6
            // chain (crackChainKernel) is the EDGE-only sub-case of the official's pathAdaptationObject.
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
                // ---- THE ENDPOINT-RESOLUTION VERDICT ---- For every CREATED edge, is its (v0,v1) pair already
                // connected by a PRE-EXISTING edge?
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

                // Capture the last-tear draw state (showFracturePath) - the SAME capture the split/incise path
                // performs after its tear, so the literal mode's tears draw their crack overlay too.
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

// [OFFICIAL T/X-JUNCTION] the no-intersection branch of the official algoFracturePath
// (TearingAlgorithms.inl L352-506).
template <class DataTypes>
int CudaTearingEngineUpdated<DataTypes>::tryJunctionCommitOnGPU(int marchStartTriFwd,
                                                        int marchStartTriBwd)
{
    if constexpr (!std::is_same_v<typename DataTypes::Real, double>)
        return 0;   // the junction kernel is compiled for the double state only

    const bool jTrace = (getenv("SOFA_TEARING_JUNCTION_TRACE") != nullptr);

    // their branch conditions: BOTH stage-4 picks failed, fan size > 1.
    if (marchStartTriFwd >= 0 || marchStartTriBwd >= 0) return 0;
    if (!m_buffersAllocated || !m_pendingEndOk) return 0;
    if (m_pendingSeedIdx < 0 || m_pendingSeedTri < 0) return 0;
    if (!m_triangleTopology || !this->getMState()) return 0;
    if (!m_buffers.d_junction || !m_buffers.d_junctionFan
        || !m_buffers.d_connStage || !m_buffers.d_splitScratch
        || !m_buffers.d_principalDirGlobal || !m_buffers.d_vertexPos
        || !m_buffers.d_triangleConnectivity) return 0;

    const int numTri = m_buffers.numTriangles;
    const int numVtx = m_buffers.numVertices;
    if (numTri <= 0 || numVtx <= 0) return 0;
    if (numTri != (int)m_triangleTopology->getNbTriangles()) return 0;
    if (m_pendingSeedTri >= numTri) return 0;

    const int indexA = m_pendingSeedIdx;
    if (indexA >= numVtx) return 0;

    // The official getTrianglesAroundVertex order. The device CSR is an
    // ascending rebuild, so use the incremental host mirror when it is valid
    // and agrees (as a multiset) with the container; otherwise fall back to the
    // container's own shell (membership is right, order may not be).
    std::vector<int> fan;
    {
        const auto& contFan = m_triangleTopology->getTrianglesAroundVertex(indexA);
        fan.reserve(contFan.size());
        for (auto t : contFan) fan.push_back((int)t);
    }
    bool usedMirror = false;
    if (m_offVtxValid && (std::size_t)indexA < m_offVtxTris.size()
        && m_offVtxTris[(std::size_t)indexA].size() == fan.size())
    {
        std::vector<int> a = m_offVtxTris[(std::size_t)indexA];
        std::vector<int> b = fan;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a == b)
        {
            fan = m_offVtxTris[(std::size_t)indexA];
            usedMirror = true;
        }
    }
    if ((int)fan.size() <= 1) return 0;   // their `.size() > 1`
    if ((int)fan.size() > m_buffers.numJunctionFanMax) return 0;
    for (int t : fan) if (t < 0 || t >= numTri) return 0;

    if (cudaMemcpy(m_buffers.d_junctionFan, fan.data(),
                   (std::size_t)fan.size() * sizeof(int),
                   cudaMemcpyHostToDevice) != cudaSuccess)
        return 0;
    cudaMemset(m_buffers.d_junction, 0,
               (std::size_t)TearingBuffers::JunctionStageHeader * sizeof(int));

    if (!sofa::gpu::cuda::launchJunctionStageKernel(
            m_buffers.d_triangleConnectivity, numTri, numVtx,
            m_buffers.d_junctionFan, (int)fan.size(),
            m_buffers.d_vertexPos, m_buffers.d_principalDirGlobal,
            indexA, m_pendingSeedTri,
            m_buffers.d_connStage, m_buffers.d_splitScratch,
            m_buffers.d_junction))
        return 0;

    int hdr[TearingBuffers::JunctionStageHeader] = {0};
    if (cudaMemcpy(hdr, m_buffers.d_junction,
                   (std::size_t)TearingBuffers::JunctionStageHeader * sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return 0;

    const int kind  = hdr[0];
    const int nSide2 = hdr[1];
    if (jTrace)
    {
        std::printf("[junction-gpu] f=%ld seedV=%d seedTri=%d mirror=%d kind=%d nSide2=%d fan=[",
                    (long)m_framesRun, indexA, m_pendingSeedTri, (int)usedMirror, kind, nSide2);
        for (int t : fan) std::printf("%d,", t);
        std::printf("]\n");
        std::fflush(stdout);
    }
    if (kind == 2)
    {
        // their L408-415: the T-junction is recorded (skip Pa on the next
        // detection) and nothing changes topologically.
        m_TjunctionTris.push_back({m_tearCount, m_pendingSeedTri});
        m_pendingSteps.clear();
        m_pendingSplit = false;
        return 2;
    }
    if (kind != 1) return 0;
    if (nSide2 < 1 || nSide2 > (int)fan.size()
        || nSide2 > TearingBuffers::JunctionMaxCands)
        return 0;

    const int newPoint       = numVtx;
    const int newNumVertices = numVtx + 1;
    const int newNumTriangles = numTri;   // the X-junction reuses the old slots

    // their addPoints(1, ancestors=[[indexA]], barycoefs=[[1.0]]): the duplicate
    // is the seed's exact ancestor copy in position, velocity and rest position.
    {
        auto* mo = this->getMState();
        mo->resize(newNumVertices);
        const bool hasRest =
            (int)mo->read(core::vec_id::read_access::restPosition)->getValue().size()
                == newNumVertices;
        CudaVec3d* tgtPos = (CudaVec3d*)mo->write(core::vec_id::write_access::position)
                                ->beginEdit()->deviceWrite();
        CudaVec3d* tgtVel = (CudaVec3d*)mo->write(core::vec_id::write_access::velocity)
                                ->beginEdit()->deviceWrite();
        CudaVec3d* tgtRest = hasRest
            ? (CudaVec3d*)mo->write(core::vec_id::write_access::restPosition)
                  ->beginEdit()->deviceWrite()
            : nullptr;
        cudaMemcpy(tgtPos + newPoint, tgtPos + indexA,
                   sizeof(CudaVec3d), cudaMemcpyDeviceToDevice);
        cudaMemcpy(tgtVel + newPoint, tgtVel + indexA,
                   sizeof(CudaVec3d), cudaMemcpyDeviceToDevice);
        if (tgtRest)
            cudaMemcpy(tgtRest + newPoint, tgtRest + indexA,
                       sizeof(CudaVec3d), cudaMemcpyDeviceToDevice);
        mo->write(core::vec_id::write_access::position)->endEdit();
        mo->write(core::vec_id::write_access::velocity)->endEdit();
        if (hasRest) mo->write(core::vec_id::write_access::restPosition)->endEdit();
    }

    // The kernel already wrote the X rows into d_connStage and the official
    // add-then-remove lists into d_splitScratch. Commit exactly like a split:
    // equal triangle count (the removed slots receive the re-hung rows), one
    // appended vertex, full-download fallback (no diff cookie).
    m_splitDiffCollected = false;
    m_officialSplitStaged = true;
    commitGPUTopologyChange(newNumTriangles, newNumVertices, nullptr,
                            m_buffers.d_connStage);
    refreshVisuals();

    m_buffers.numTriangles = newNumTriangles;
    m_buffers.numVertices  = newNumVertices;
    m_pendingSplit = false;
    m_pendingSteps.clear();
    ++m_tearCount;          // their L406: m_fractureNumber += 1
    ++m_fractureSuccess;
    m_framesSinceTear = 0;
    sofa::component::tearing::tearingBenchTotals().gpuTears += 1;
    m_deviceTablesCurrent = false;   // SOFA-side X-junction: device tables stale
    m_buffersAllocated = false;
    invalidateContactWeight();
    m_chainDirty = true;
    m_lastOfficialChain.clear();
    // The duplicated point is the tear-time crack pair (openings are tracked
    // exactly like the split path's).
    m_openPairs.clear();
    m_openPairs.push_back({newPoint, indexA});
    if (m_pendingSeedIdx >= 0)
    {
        m_drawSeedIdx = m_pendingSeedIdx;
        const float dln = std::sqrt(m_pendingDir[0]*m_pendingDir[0]
                                  + m_pendingDir[1]*m_pendingDir[1]
                                  + m_pendingDir[2]*m_pendingDir[2]);
        if (dln > 1e-12f)
        {
            m_drawDir[0] = m_pendingDir[0] / dln;
            m_drawDir[1] = m_pendingDir[1] / dln;
            m_drawDir[2] = m_pendingDir[2] / dln;
        }
        m_drawHalfLen = fractureMaxLength.getValue();
        m_tearDrawValid = true;
    }
    if (jTrace || getenv("SOFA_TEARING_VERBOSE"))
    {
        std::printf("[cut:gpu] tear#=%d frame=%ld X-junction at Pa: %d triangles re-hung on the duplicated point %d (seed vertex %d)\n",
                    m_tearCount, (long)m_framesRun, nSide2, newPoint, indexA);
        std::fflush(stdout);
    }
    return 1;
}

template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::handleEvent(sofa::core::objectmodel::Event* event)
{
    // DEFERRED SPLIT: handleEvent(AnimateEndEvent) after the solver's integration has written positions
    // back, BEFORE the next frame.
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

        // Contact response updates the mechanical state after the normal FEM
        // force pass. Refresh the Optim FEM stress state from that corrected
        // position, then detect tearing once for this completed timestep.
        if (enableTearing.getValue())
        {
            ++m_framesSinceTear;
            const bool withinTearFrameLimit = maxTearFrames.getValue() <= 0
                || m_tearCount < maxTearFrames.getValue();
            const bool withinFractureLimit = m_effNbFractureMax <= 0
                || m_fractureSuccess < m_effNbFractureMax;
            const bool beforeFreezeTime = tearFreezeTime.getValue() <= 0.0f
                || this->getContext()->getTime() <= (SReal)tearFreezeTime.getValue();
            if (withinTearFrameLimit && withinFractureLimit && beforeFreezeTime)
            {
                const auto* x = this->getMState()->read(core::vec_id::read_access::position);
                const auto* v = this->getMState()->read(core::vec_id::read_access::velocity);
                if (x && v)
                {
                    if (m_stressSourceMode != 1 && m_femForceField)
                    {
                        m_femForceField->computeStressAtState(*x, *v);
                        if (getenv("SOFA_TEARING_VERBOSE"))
                        {
                            const int triangles = m_triangleTopology
                                ? static_cast<int>(m_triangleTopology->getNbTriangles()) : 0;
                            std::printf("[post-response-FEM] frame=%ld time=%.6f triangles=%d stress refreshed from corrected state\n",
                                        m_framesRun, static_cast<double>(this->getContext()->getTime()), triangles);
                            std::fflush(stdout);
                        }
                    }
                    runGPUPhase1(*x, *v);
                }
            }
        }

        // OPT-24: snapshot the topology at AnimateEnd entry, BEFORE any tear processing.
        const long opt24Tri0  = m_triangleTopology ? (long)m_triangleTopology->getNbTriangles() : -1;
        const long opt24Vtx0  = (long)this->getMState()->getSize();
        const long opt24Edge0 = m_triangleTopology ? (long)m_triangleTopology->getNbEdges() : -1;
        // OPT-26: whether the GPU split commit ran in THIS AnimateEnd (set at the split gate below).
        bool opt24GpuCommitted = false;

        // ---- STAGE B: the AnimateEnd-side verification window (the twin of addForce's tearVerifyWindow).
        const bool tearVerifyWindowAE = detCheckEnabled()
            || stageVerifyAllEnabled()
            || (getenv("SOFA_CUDA_PICKVERIFY") != nullptr)
            || (getenv("SOFA_CUDA_ENDPOINTSVERIFY") != nullptr)
            || (getenv("SOFA_CUDA_MARCH_VERIFY") != nullptr)
            || (getenv("SOFA_TEARING_KBENCH") != nullptr)
            || (getenv("SOFA_TEARING_VERBOSE") != nullptr)
            || m_buffers.auditActive;

        if (getenv("SOFA_TEARING_LITDBG"))
        {
            printf("[litdbg] AE f=%ld pendingSplit=%d steps=%zu seed=%d lit=%d\n",
                   (long)m_framesRun, (int)m_pendingSplit, m_pendingSteps.size(),
                   (int)m_pendingSeedIdx, (int)literalOfficialSemantics.getValue());
            fflush(stdout);
        }
        if (m_pendingSplit && m_triangleGeo
            && (tearVerifyWindowAE ? (!m_pendingSteps.empty() && m_pendingSeedIdx >= 0)
                                   : true))
        {
            ctTrace("T2 f=%ld commit entry steps=%zu seedV=%d endOk=%d",
                    (long)m_framesRun, m_pendingSteps.size(), m_pendingSeedIdx, (int)m_pendingEndOk);
            // The handoff flag is latched HERE and cleared immediately: the
            // branches below (notably the production march's `else if`) consume
            // the latch, not the member - it is already false by then.
            const bool splitHandoffPending = m_pendingSplit;
            m_pendingSplit = false;

            // ---- LITERAL OFFICIAL SEMANTICS (literalOfficialSemantics=true): run the VERBATIM port of their
            // TearingAlgorithms stages 4-9 instead of our repaired construction.
            bool literalTearHandled = false;
            if (literalOfficialSemantics.getValue())
            {
                literalOfficialFracture();
                literalTearHandled = true;
            }

            // ---- OFFICIAL-CHAIN GATE (officialDirection=true, comparison scenes): our sheet must tear ONLY with
            // the official engine's published chain.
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

            // ---- OFFICIAL DIRECTION (officialDirection=true, comparison scenes): take THE OFFICIAL ENGINE'S
            // fracture direction for this frame instead of our K4 optim-FEM direction.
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

                    // ---- RE-DERIVE THE ENDPOINTS WITH THE TRANSPLANTED DIRECTION ---- m_pendingEndC/m_pendingEndB were
                    // computed at addFrame from OUR K4 direction.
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
                            const CudaVec3d transplantDir = CudaVec3d::make((double)ndx, (double)ndy, (double)ndz);
                            cudaMemcpy(m_buffers.d_fractureDirection, &transplantDir, sizeof(CudaVec3d), cudaMemcpyHostToDevice);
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
            if (tearApproved)
                    {
                        const auto tI0 = std::chrono::steady_clock::now();
                        auto* mstate = this->getMState();
                        double splitMs = 0.0;

                        using sofa::core::topology::BaseMeshTopology;
                        using EdgeID = BaseMeshTopology::EdgeID;

                        const double ch0 = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();   // STAGE-AUDIT: chain build start
                        // ---- THE CHAIN â€” the certified construction: the transplanted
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
                        bool devChainRan = false;
                        int  devGraze = 0;
                        sofa::type::vector<EdgeID> devChain;
                        {
                            // THE CHAIN = the plugin march semantics via the old
                            const auto& trisNow = m_triangleTopology->getTriangles();
                            const auto& xnow = mstate->read(core::vec_id::read_access::position)->getValue();
                            const double ca0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                            // THE ONE GATE, evaluated before any cache work is decided.
                            const bool chainCacheNeeded = tearingHostMarchGate(m_pendingEndOk, m_marchChecks,
                                                                              std::is_same_v<typename DataTypes::Real, float>)
                                                          && !m_pendingSteps.empty();
                                                          // STAGE B: the production handoff carries empty steps - the host march + its vertex refresh must stay
                                                          // off (the device march reads the device buffers).
                            if (chainCacheNeeded)
                            {
                                if (m_chainVerts.size() != xnow.size()) m_chainVerts.resize(xnow.size());
                                for (std::size_t i = 0; i < xnow.size(); ++i)
                                    m_chainVerts[i] = sofa::type::Vec3f((float)xnow[i][0], (float)xnow[i][1], (float)xnow[i][2]);
                            }
                            // FULL REBUILD also when the mesh GREW: the GPU split-only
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
                                const double ic0 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                m_chainDirty = false;
                                // (the vertex-position refresh is hoisted ABOVE, before
                                const auto& trisCur = m_triangleTopology->getTriangles();
                                // ---- GROWTH APPEND (OPT-22) ---- A split-only commit appends triangles; the appended slots [oldN, n)
                                // enter m_chainTris here (the OLD code forced a full O(mesh) rebuild for this).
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
            // ---- RE-UPLOAD THE DEVICE TOPOLOGY RIGHT HERE ---- The march below (stage 5, the production source)
            // walks the DEVICE arrays.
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
// ---- STAGE 5 ON DEVICE: THE MARCH IS THE PRODUCTION SOURCE ---- The crossed-triangle sequence the
// chain construction below consumes now comes from crackMarch2Kernel.
bool seedRefreshed = false;
if (tearApproved && m_pendingEndOk && m_pendingSeedIdx >= 0
    && (size_t)m_chainTris.size() > 0
    && m_buffers.d_endPoints && m_buffers.d_vertexPos)
{
    m_buffers.d_vertexPos = static_cast<const CudaVec3d*>(xnow.deviceRead());
    sofa::gpu::cuda::launchRefreshSeedGeometryKernel(m_buffers, (int)m_chainTris.size(),
                                                     fractureMaxLength.getValue(),
                                                     /*useLiteralOriginEndpoints=*/literalOfficialSemantics.getValue());
    TearingBuffers::EndPointsResult epR;
    cudaMemcpy(&epR, m_buffers.d_endPoints, sizeof(epR), cudaMemcpyDeviceToHost);
    if (epR.ok)
    {
        m_pendingEndC[0] = epR.endCx; m_pendingEndC[1] = epR.endCy; m_pendingEndC[2] = epR.endCz;
        m_pendingEndB[0] = epR.endBx; m_pendingEndB[1] = epR.endBy; m_pendingEndB[2] = epR.endBz;
        CudaVec3d paR;
        cudaMemcpy(&paR, m_buffers.d_fractureStartPoint, sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
        m_pendingSeedPos[0] = paR.x; m_pendingSeedPos[1] = paR.y; m_pendingSeedPos[2] = paR.z;
        seedRefreshed = true;
    }
    else
    {
        // their stage-4 admission failed on the refreshed post-solve geometry:
        // no march this frame (the official's computeFracturePath early-return).
        m_pendingEndOk = false;
    }
}

const int nTrisD = (int)m_chainTris.size();
std::vector<int> devCrossed;
int devNF = 0, devNB = 0;
int marchStartTriFwd = -1;   // the official per-leg fan pick (forward, [Pa;Pc])
int marchStartTriBwd = -1;   // the official per-leg fan pick (backward, [Pa;Pb])
// THE OFFICIAL ENTRY RULE, PER LEG (their computeSegmentMeshIntersection L459):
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
    // ---- DEVICE GEOMETRY (the march's precondition) ---- OPT-28: the march's geometry input is the LIVE
    // mstate device vector, not a private snapshot.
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
        marchTraceTri, nullptr, nullptr, nullptr, nullptr,
        /*forceOfficialWalk=*/true);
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
        // FULL PER-STEP DUMP (SOFA_CUDA_DEVSTEPS=1): every recorded step of both
        // legs, with the traversal barycoef at %.17g - the number that feeds the
        // split-path element. Diagnostic only.
        if (const char* dsEnv = getenv("SOFA_CUDA_DEVSTEPS"))
            if (dsEnv[0] == '1')
            {
                printf("[devsteps] f=%ld NF=%d NB=%d\n", (long)m_framesRun, devNF, devNB);
                for (int i = 0; i < devNF; ++i)
                    printf("  F[%d] tri=%d e=(%d,%d) bary=%.17g\n", i,
                           (int)dF[(size_t)i].crossedTri,
                           (int)dF[(size_t)i].edgeV0, (int)dF[(size_t)i].edgeV1,
                           (double)dF[(size_t)i].barycoef);
                for (int i = 0; i < devNB; ++i)
                    printf("  B[%d] tri=%d e=(%d,%d) bary=%.17g\n", i,
                           (int)dB[(size_t)i].crossedTri,
                           (int)dB[(size_t)i].edgeV0, (int)dB[(size_t)i].edgeV1,
                           (double)dB[(size_t)i].barycoef);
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
            else if (!tearVerifyWindowAE && splitHandoffPending && (size_t)nTrisD > 0)
            {
                // ---- PRODUCTION MARCH (STAGE B): device-resident.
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
                    (marchStartTriFwd >= 0) ? marchStartTriFwd : -2,
                    (marchStartTriBwd >= 0) ? marchStartTriBwd : -2,
                    -1, nullptr, nullptr, nullptr, nullptr,
                    /*forceOfficialWalk=*/true);
                int hc[2] = { 0, 0 };
                cudaMemcpy(hc, m_buffers.d_crackNCrossed, 2 * sizeof(int), cudaMemcpyDeviceToHost);
                devNF = std::max(0, std::min(hc[0], CRACK_MARCH_MAX_STEPS));
                devNB = std::max(0, std::min(hc[1], CRACK_MARCH_MAX_STEPS));
                m_pendingNForward  = devNF;   // the GPU split path reads these halves
                m_pendingNBackward = devNB;   // straight from d_crackSteps
                // (the step-half readback + devCrossed build above stay window-only:
                if (const char* dsEnv = getenv("SOFA_CUDA_DEVSTEPS"))
                    if (dsEnv[0] == '1')
                    {
                        printf("[devsteps] f=%ld NF=%d NB=%d\n", (long)m_framesRun, devNF, devNB);
                        std::vector<sofa::gpu::cuda::CrackStepGPU> sF((size_t)devNF + 1);
                        std::vector<sofa::gpu::cuda::CrackStepGPU> sB((size_t)devNB + 1);
                        if (devNF > 0)
                            cudaMemcpy(sF.data(), m_buffers.d_crackSteps,
                                       (size_t)devNF * sizeof(sofa::gpu::cuda::CrackStepGPU),
                                       cudaMemcpyDeviceToHost);
                        if (devNB > 0)
                            cudaMemcpy(sB.data(),
                                       static_cast<const sofa::gpu::cuda::CrackStepGPU*>(m_buffers.d_crackSteps) + CRACK_MARCH_MAX_STEPS,
                                       (size_t)devNB * sizeof(sofa::gpu::cuda::CrackStepGPU),
                                       cudaMemcpyDeviceToHost);
                        for (int i = 0; i < devNF; ++i)
                            printf("  F[%d] tri=%d e=(%d,%d) bary=%.17g\n", i,
                                   (int)sF[(size_t)i].crossedTri,
                                   (int)sF[(size_t)i].edgeV0, (int)sF[(size_t)i].edgeV1,
                                   (double)sF[(size_t)i].barycoef);
                        for (int i = 0; i < devNB; ++i)
                            printf("  B[%d] tri=%d e=(%d,%d) bary=%.17g\n", i,
                                   (int)sB[(size_t)i].crossedTri,
                                   (int)sB[(size_t)i].edgeV0, (int)sB[(size_t)i].edgeV1,
                                   (double)sB[(size_t)i].barycoef);
                        fflush(stdout);
                    }
            }
            // ---- STAGE 7 ON DEVICE: the split runs HERE, on the steps this same march just produced.
            bool gpuSplitCommitted = false;
            // COMPARISON MODE (officialDirection with a transplanted chain): the GPU split must NOT commit.
            const bool inciseOnly = inciseOnlyTear.getValue();
            if (!inciseOnly && useGPUTopology.getValue() && m_buffersAllocated && (devNF + devNB) > 0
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
            else if (!inciseOnly && useGPUTopology.getValue())
            {
                // [OFFICIAL T/X-JUNCTION] with both stage-4 picks failed and no
                // march steps, the official takes the no-intersection branch
                // (their L314-416). Try it before classifying this frame as a
                // gate refusal: an X-junction commits the duplicated-point
                // topology, a T-junction only records the seed triangle.
                int junctionCommit = 0;
                if (officialChain.empty() && m_pendingEndOk
                    && m_pendingSeedIdx >= 0 && m_pendingSeedTri >= 0)
                {
                    junctionCommit = tryJunctionCommitOnGPU(marchStartTriFwd,
                                                           marchStartTriBwd);
                    if (junctionCommit != 0)
                    {
                        gpuSplitCommitted = true;
                        ctTrace("T5j f=%ld junction=%d seedV=%d seedTri=%d",
                                (long)m_framesRun, junctionCommit,
                                m_pendingSeedIdx, m_pendingSeedTri);
                    }
                }
                if (junctionCommit != 0)
                {
                    // consumed by the T/X-junction branch; the CPU route must
                    // not run (a T-junction changes nothing; an X-junction has
                    // already committed the official topology).
                }
                else if (!officialChain.empty())
                {
                    // COMPARISON MODE: the split is reserved for the direct incise of the transplanted official chain (by
                    // design - see the gate comment above).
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
                else if (m_pendingEndOk)
                {
                    ++m_gateRefusals;
                    const long chainNow = (long)m_chainVerts.size();
                    if (chainNow != m_lastRefusedChainVerts)
                    {
                        m_gateRefusalRun = 1;
                        m_gateSettledAnnounced = false;
                        msg_error() << "[gpuTopo] gate FAILED: "
                                    << "allocated=" << (int)m_buffersAllocated
                                    << " devSteps=" << (devNF + devNB)
                                    << " endOk=1"
                                    << " seedIdx=" << m_pendingSeedIdx
                                    << " pendingSteps=" << m_pendingSteps.size()
                                    << " chainVerts=" << m_chainVerts.size()
                                    << " - stage 4 ok but the march produced no steps";
                    }
                    else
                    {
                        ++m_gateRefusalRun;
                        if (m_gateRefusalRun == 3 && !m_gateSettledAnnounced)
                        {
                            m_gateSettledAnnounced = true;
                            // Raw stderr, not msg_info: the engine's other
                            fprintf(stderr, "[gpuTopo] gate: crack state SETTLED - the same no-step march has now repeated %d frames at chainVerts=%ld (candidates persist over threshold, the march crosses nothing to incise). This is the documented persistent-candidate state, NOT a new fault - suppressing further gate prints for this state; refusals stay counted, total at teardown. The crack itself is open and the simulation is healthy.\n",
                                    m_gateRefusalRun, chainNow);
                            fflush(stderr);
                        }
                    }
                    m_lastRefusedChainVerts = chainNow;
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
                            const bool hostMarchNeeded = tearingHostMarchGate(m_pendingEndOk, m_marchChecks,
                                                                          std::is_same_v<typename DataTypes::Real, float>)
                                                         && !m_pendingSteps.empty();
                            const bool oneSidedCut = oneSidedFracture.getValue();
                                                         // STAGE B: with the production handoff (empty steps) the host march A/B never runs - it would read
                                                         // sentinel endpoints.
                            const sofa::type::Vec3f endC(m_pendingEndC[0], m_pendingEndC[1], m_pendingEndC[2]);
                            const sofa::type::Vec3f endB(m_pendingEndB[0], m_pendingEndB[1], m_pendingEndB[2]);
                            // Same official per-leg picks as the device legs (above). A pick
                            // < 0 leaves the leg EMPTY - no scan/grid fallback (it would
                            // build a chain the official never builds).
                            if (hostMarchNeeded || oneSidedCut)
                            {
                                if (marchStartTriFwd >= 0)
                                    sofa::component::solidmechanics::fem::elastic::tearing_cpu::computeSegmentMeshIntersection(startP, dirP, m_chainTris, m_chainVerts, m_chainAdj, fwd, marchStartTriFwd, &endC);
                                if (!oneSidedCut && marchStartTriBwd >= 0)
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
                                    // never reads a stale map (this is the bug path â€”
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
                                        // OPT-33: also compare the tables at the DECISION point - the triangle the walk was in when the two
                                        // chains first diverged (the common predecessor of the first differing step).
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
                                        // OPT-33 part 2: ABSORPTION PROBE.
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
                            // THE SPATIAL ORDER: the DEVICE march's crossed sequence (backward reversed then forward; skip
                            // identical adjacent pairs - the seed at the junction).
            const bool cpuTopologyNeeded = !gpuSplitCommitted;
                            if (cpuTopologyNeeded && oneSidedCut)
                            {
                                // Boundary-entry demo: the reverse ray points
                                // out through the free edge and would make the
                                // stock incise truncate the inward fracture.
                                // Use the CPU reference marcher for the single
                                // intended seed-to-tool-path segment.
                                crossed.assign(fwd.begin(), fwd.end());
                            }
                            else if (cpuTopologyNeeded && !devCrossed.empty())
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
// inciseOnlyTear deliberately uses the host chain and SOFA's own
// InciseAlongEdgeList. The device march still supplies the crossed triangles,
// but the topology edit must follow the CPU reference path in this mode.
bool useDevChain = devChainRan && !s_chainAdaptHostLatch
                   && !inciseOnlyTear.getValue() && !oneSidedFracture.getValue();
if (devChainRan && !s_chainAdaptHostLatch && !oneSidedFracture.getValue())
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
if (chainGraze > 0 && !inciseOnlyTear.getValue())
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
                        if (!officialChain.empty())
                        {
                            lineChain = officialChain;
                        }
                        else if (lineChain.empty())
                        {
                            // no official chain this frame (or it was the duplicate) -
                            // our own march result stands, exactly as before.
                        }
                        if (inciseOnlyTear.getValue() && lineChain.size() > 1)
                        {
                            // A ray that grazes a mesh vertex can yield valid edge
                            // crossings on both sides of a skipped triangle pair.
                            // Keep the longest connected edge walk, matching the
                            // CPU reference implementation in Akshit's updated
                            // plugin. InciseAlongEdgeList rejects a disconnected
                            // list, so trimming only its suffix would otherwise
                            // throw away a longer valid segment after the gap.
                            sofa::type::vector<EdgeID> longestSegment;
                            sofa::type::vector<EdgeID> currentSegment;
                            std::set<EdgeID> currentEdges;
                            std::set<BaseMeshTopology::PointID> currentVertices;
                            BaseMeshTopology::PointID walkEnd = BaseMeshTopology::InvalidID;
                            auto connectedEndForNext = [&](std::size_t edgeIndex,
                                                           BaseMeshTopology::PointID a,
                                                           BaseMeshTopology::PointID b)
                            {
                                if (edgeIndex + 1 >= lineChain.size())
                                    return BaseMeshTopology::InvalidID;
                                const auto next = m_triangleTopology->getEdge(lineChain[edgeIndex + 1]);
                                if (next[0] == a || next[1] == a) return a;
                                if (next[0] == b || next[1] == b) return b;
                                return BaseMeshTopology::InvalidID;
                            };
                            auto finishSegment = [&]()
                            {
                                if (currentSegment.size() > longestSegment.size())
                                    longestSegment = currentSegment;
                                currentSegment.clear();
                                currentEdges.clear();
                                currentVertices.clear();
                                walkEnd = BaseMeshTopology::InvalidID;
                            };
                            for (std::size_t i = 0; i < lineChain.size(); ++i)
                            {
                                const auto edge = m_triangleTopology->getEdge(lineChain[i]);
                                const BaseMeshTopology::PointID a = edge[0];
                                const BaseMeshTopology::PointID b = edge[1];
                                bool startsNewSegment = currentSegment.empty();
                                if (!startsNewSegment)
                                {
                                    const bool touchesWalk = a == walkEnd || b == walkEnd;
                                    const BaseMeshTopology::PointID nextVertex =
                                        (a == walkEnd) ? b : a;
                                    // Stop a walk at a repeated edge or vertex.
                                    // Device/host marches can turn back at a seed;
                                    // feeding the resulting out-and-back loop to
                                    // InciseAlongEdgeList duplicates the seam twice.
                                    startsNewSegment = !touchesWalk
                                        || currentEdges.count(lineChain[i]) != 0
                                        || currentVertices.count(nextVertex) != 0;
                                    if (startsNewSegment)
                                        finishSegment();
                                }
                                if (currentSegment.empty())
                                {
                                    currentSegment.push_back(lineChain[i]);
                                    currentEdges.insert(lineChain[i]);
                                    currentVertices.insert(a);
                                    currentVertices.insert(b);
                                    walkEnd = connectedEndForNext(i, a, b);
                                }
                                else
                                {
                                    currentSegment.push_back(lineChain[i]);
                                    currentEdges.insert(lineChain[i]);
                                    currentVertices.insert(a == walkEnd ? b : a);
                                    walkEnd = (a == walkEnd) ? b : a;
                                }
                            }
                            finishSegment();
                            if (longestSegment.size() != lineChain.size()
                                && getenv("SOFA_TEARING_VERBOSE"))
                            {
                                printf("[incise-cpu] sanitized edge walk %zu -> longest simple connected segment %zu\n",
                                       lineChain.size(), longestSegment.size());
                                fflush(stdout);
                            }
                            lineChain.swap(longestSegment);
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
                            // SILENT INCISE: each rejected chain attempt makes SOFA's InciseAlongEdgeList print an "[ERROR] Edges
                            // are not connected" line - a dozen lines per grazing tear.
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
                                if (inciseOnlyTear.getValue())
                                {
                                    printf("[incise-cpu] frame=%ld SUCCESS edges=%zu duplicatedPoints=%zu reachedBorder=%d\n",
                                           (long)m_framesRun, lineChain.size(), ionPts.size(),
                                           (int)ionReach);
                                    fflush(stdout);
                                }
                                // splitMs is captured at the END of this success
                                // block - the TRUE deferred-split wall (chain +
                                // incise + FEM reinit + visual + tracker + glue)
                                // STAGE-AUDIT sub-stages: reinit | visual | tracker
                                const double fr0 = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now().time_since_epoch()).count();
                                // REINIT THE FEM - CRITICAL.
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
                                // ---- THEIR STAGE 5 (processTjunctionTriangle): record ---- The incise just told us whether the path
                                // reached a border (ionReach).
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
                                m_openPairs.clear();
                                if (showFracturePath.getValue() || getenv("SOFA_TEARING_VERBOSE"))
                                // CRACK-OPENING TRACKER: record (newPoint, originVertex)
                                // pairs â€” the exact same diagnostic the official wrapper
                                // records.
                                {
                                    const auto& xNow = mstate->read(core::vec_id::read_access::position)->getValue();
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
                                // CPU InciseAlongEdgeList must publish the same draw state
                                // as the GPU/literal commit paths; otherwise
                                // showFracturePath silently draws nothing in normal
                                // inciseOnly scenes.
                                if (showFracturePath.getValue() && m_pendingSeedIdx >= 0)
                                {
                                    m_drawSeedIdx = m_pendingSeedIdx;
                                    const float dln = std::sqrt(m_pendingDir[0] * m_pendingDir[0]
                                                              + m_pendingDir[1] * m_pendingDir[1]
                                                              + m_pendingDir[2] * m_pendingDir[2]);
                                    if (dln > 1e-12f)
                                    {
                                        m_drawDir[0] = m_pendingDir[0] / dln;
                                        m_drawDir[1] = m_pendingDir[1] / dln;
                                        m_drawDir[2] = m_pendingDir[2] / dln;
                                    }
                                    m_drawHalfLen = fractureMaxLength.getValue();
                                    m_tearDrawValid = true;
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
                // [flap-state] deep dump (dt=1 and dt=200): rest vs current vs velocity of the
                // crack's origin/duplicate points, plus the restPosition buffer size.
                if (w == 1 || w == 200)
                {
                    const auto& x0 = this->getMState()->read(core::vec_id::read_access::restPosition)->getValue();
                    const auto& v = this->getMState()->read(core::vec_id::read_access::velocity)->getValue();
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[flap-state] gpu dt=%d size pos=%d rest=%d\n", w, (int)x.size(), (int)x0.size());
                    fflush(stdout);
                    // THE ACTUAL CRACK PAIRS (new point + its origin): pos/rest/ velocity each.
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

        // WEDGE FIX (render path): sync the position HOST copies HERE, at the END of the animation step -
        // AFTER the solver wrote the new device positions and BEFORE the next GL paint.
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
                // PERIOD CLOSES HERE: merge the in-flight components into the completed sums and add the complete
                // period to the total.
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
        // Close the optional tear-frame timing window after all split/commit
        // work in AnimateEnd. The source port opened this ledger in addForce
        // but never closed it, which made its report say "0 committed tear
        // frames" even when topology had changed. Use the GPU commit flag or
        // the actual SOFA topology counts so host and device commit routes are
        // both represented.
        const long opt24TriEnd = m_triangleTopology
            ? (long)m_triangleTopology->getNbTriangles() : -1;
        const long opt24VtxEnd = (long)this->getMState()->getSize();
        const long opt24EdgeEnd = m_triangleTopology
            ? (long)m_triangleTopology->getNbEdges() : -1;
        const bool tearFrameCommitted = opt24GpuCommitted
            || opt24TriEnd != opt24Tri0
            || opt24VtxEnd != opt24Vtx0
            || opt24EdgeEnd != opt24Edge0;
        tearing_profile::endTearFrame(tearFrameCommitted);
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
void CudaTearingEngineUpdated<DataTypes>::addForce(const core::MechanicalParams* mparams,
                                              DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v)
{
    // STAGE-AUDIT frame budget: our whole addForce + the gap since the previous AnimateEnd exit (the other
    // components addForce - dominated by the FEM - plus the frame setup).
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
void CudaTearingEngineUpdated<DataTypes>::addForceImpl(const core::MechanicalParams* /*mparams*/,
                                             DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v)
{
    // [diagnostic removed during split-point debugging â€” the split + degenerate
    // cleanup is now stable, no NaN, verified batch+GUI]

    // This ForceField contributes no mechanical force. Tearing now runs once
    // from AnimateEndEvent, after contact response has updated the state.
    (void)f;
    (void)x;
    (void)v;
}


template <class DataTypes>
void CudaTearingEngineUpdated<DataTypes>::printProfile()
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
              << "  [COMMIT-AUDIT] the commit's share of that number is the WHOLE\n"
              << "  commit WALL (tri/edge/adjacency/FEM CPU work included), not a\n"
              << "  transfer time. True commit D2H transfers (this frame): "
              << m_buffers.commit_d2h_ms << " ms\n"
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
void CudaTearingEngineUpdated<DataTypes>::draw(const sofa::core::visual::VisualParams* vparams)
{
    // CRACK-PATH OVERLAY (showFracturePath): the official BaseTearingEngine::draw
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
    // Lift crack overlays slightly toward the camera. The incised seam lies on
    // the membrane surface; drawing lines at the exact same depth z-fights
    // against the tissue triangles and can make a successful cut look absent.
    double modelView[16];
    vparams->getModelViewMatrix(modelView);
    sofa::type::Vec3 viewDirection((float)modelView[2], (float)modelView[6], (float)modelView[10]);
    const float viewDirectionNorm = viewDirection.norm();
    if (viewDirectionNorm > 1e-12f)
        viewDirection *= 0.05f / viewDirectionNorm;
    else
        viewDirection = sofa::type::Vec3(0.0f, 0.0f, 0.01f);
    // Pa = the CURRENT position of the tear's seed vertex (follows the sheet,
    // exactly like their x[m_maxStressVertexIndex])
    const sofa::type::Vec3 pa((float)x[(std::size_t)m_drawSeedIdx][0] + viewDirection[0],
                              (float)x[(std::size_t)m_drawSeedIdx][1] + viewDirection[1],
                              (float)x[(std::size_t)m_drawSeedIdx][2] + viewDirection[2]);
    sofa::type::Vec3 dir(m_drawDir[0], m_drawDir[1], m_drawDir[2]);
    const float dn = dir.norm();
    if (dn > 1e-12f) dir /= dn;
    if (!crackMarksOnly.getValue())
    {
        // Green X: bounded crack [Pa - L*dir, Pa + L*dir], plus the short
        // direction marker. Keep these diagnostic guides optional so a scene
        // can show only the actual cut marks.
        const float L = m_drawHalfLen;
        std::vector<sofa::type::Vec3> xp;
        xp.push_back(pa - L * dir);
        xp.push_back(pa);
        xp.push_back(pa);
        xp.push_back(pa + L * dir);
        vparams->drawTool()->drawPoints(xp, 10, sofa::type::RGBAColor(0, 1, 0, 1));
        vparams->drawTool()->drawLines(xp, 1, sofa::type::RGBAColor(0.2, 1, 0, 1));
        std::vector<sofa::type::Vec3> dp;
        dp.push_back(pa);
        dp.push_back(pa + 2.5f * dir);
        vparams->drawTool()->drawPoints(dp, 10, sofa::type::RGBAColor(0, 1, 0.4, 1));
        vparams->drawTool()->drawLines(dp, 1, sofa::type::RGBAColor(0, 1, 0.8, 1));
    }
    // Red spheres are useful as a topology diagnostic, but they make a simple
    // incision look like a row of separate punctures. Keep them only in the
    // detailed debug view; crackMarksOnly is intended to show one clean cut.
    if (!crackMarksOnly.getValue() && !m_openPairs.empty())
    {
        std::vector<sofa::type::Vec3> np;
        for (const auto& pr : m_openPairs)
            if (pr.first >= 0 && (std::size_t)pr.first < x.size())
                np.push_back(sofa::type::Vec3((float)x[(std::size_t)pr.first][0] + viewDirection[0],
                                              (float)x[(std::size_t)pr.first][1] + viewDirection[1],
                                              (float)x[(std::size_t)pr.first][2] + viewDirection[2]));
        if (!np.empty())
            vparams->drawTool()->drawSpheres(np, crackMarksOnly.getValue() ? 0.03 : 0.12,
                                             sofa::type::RGBAColor::red());
    }
    // THE CUT OVERLAY: draw one clean centerline through the duplicated seam
    // vertices. InciseAlongEdgeList returns vertices in topology-edit order;
    // on a triangulated sheet that order zig-zags between the two sides of
    // each crossed edge. Connecting those points directly exaggerates the
    // triangle pattern and makes the cut look like a thick sawtooth. Fit the
    // line axis to the seam's farthest pair, then draw a single segment through
    // the seam centroid from its first to last projected point. The mesh
    // topology and physics are unchanged; this is only the fracture overlay.
    if (m_openPairs.size() >= 2)
    {
        std::vector<sofa::type::Vec3> crackPoints;
        for (const auto& pr : m_openPairs)
            if (pr.first >= 0 && (std::size_t)pr.first < x.size())
            {
                sofa::type::Vec3 p((float)x[(std::size_t)pr.first][0],
                                   (float)x[(std::size_t)pr.first][1],
                                   (float)x[(std::size_t)pr.first][2]);
                // A duplicate and its original are opposite sides of the same
                // cut vertex. Their midpoint lies on the seam centerline and
                // avoids drawing a zigzag through alternating crack faces.
                if (pr.second >= 0 && (std::size_t)pr.second < x.size())
                {
                    p[0] = 0.5f * (p[0] + (float)x[(std::size_t)pr.second][0]);
                    p[1] = 0.5f * (p[1] + (float)x[(std::size_t)pr.second][1]);
                    p[2] = 0.5f * (p[2] + (float)x[(std::size_t)pr.second][2]);
                }
                bool repeated = false;
                for (const auto& existing : crackPoints)
                {
                    const float dx = p[0] - existing[0];
                    const float dy = p[1] - existing[1];
                    const float dz = p[2] - existing[2];
                    if (dx * dx + dy * dy + dz * dz < 1e-10f) { repeated = true; break; }
                }
                if (!repeated) crackPoints.push_back(p);
            }
        // Select the seam's dominant axis from its farthest pair in the
        // membrane plane. Contact can lift split vertices in z; including
        // that out-of-plane motion made the overlay tilt away from the actual
        // 2D cut in the viewer.
        sofa::type::Vec3 crackAxis = dir;
        crackAxis[2] = 0.f;
        float longestDistance2 = 0.f;
        for (std::size_t i = 0; i < crackPoints.size(); ++i)
            for (std::size_t j = i + 1; j < crackPoints.size(); ++j)
            {
                const float dx = crackPoints[j][0] - crackPoints[i][0];
                const float dy = crackPoints[j][1] - crackPoints[i][1];
                const float distance2 = dx * dx + dy * dy;
                if (distance2 > longestDistance2)
                {
                    longestDistance2 = distance2;
                    crackAxis = sofa::type::Vec3(dx, dy, 0.f);
                }
            }
        if (longestDistance2 > 1e-12f)
            crackAxis /= std::sqrt(longestDistance2);
        else if (crackAxis.norm() > 1e-12f)
            crackAxis /= crackAxis.norm();
        else
            crackAxis = sofa::type::Vec3(0.f, 1.f, 0.f);
        const auto alongCrack = [&crackAxis](const sofa::type::Vec3& p)
        {
            return p[0] * crackAxis[0] + p[1] * crackAxis[1] + p[2] * crackAxis[2];
        };
        if (crackPoints.size() >= 2)
        {
            sofa::type::Vec3 centroid(0.f, 0.f, 0.f);
            float minAlong = std::numeric_limits<float>::max();
            float maxAlong = std::numeric_limits<float>::lowest();
            for (const auto& p : crackPoints)
            {
                centroid += p;
                const float along = alongCrack(p);
                minAlong = std::min(minAlong, along);
                maxAlong = std::max(maxAlong, along);
            }
            centroid /= static_cast<float>(crackPoints.size());
            const float centerAlong = alongCrack(centroid);
            // In SOFA's OpenGL model-view convention this axis points toward
            // the camera. Lift the line enough to stay visible over the
            // deformed membrane, while keeping depth testing enabled so nearer
            // geometry (notably the blade) can still occlude it. The scene can
            // tune this visual-only offset; it does not move tissue vertices.
            sofa::type::Vec3 cameraDirection = viewDirection;
            const float cameraDirectionNorm = cameraDirection.norm();
            if (cameraDirectionNorm > 1e-12f)
                cameraDirection /= cameraDirectionNorm;
            else
                cameraDirection = sofa::type::Vec3(0.f, 0.f, 1.f);
            const sofa::type::Vec3 overlayOffset = fractureOverlayOffset.getValue() * cameraDirection;
            const sofa::type::Vec3 p0 = centroid + (minAlong - centerAlong) * crackAxis + overlayOffset;
            const sofa::type::Vec3 p1 = centroid + (maxAlong - centerAlong) * crackAxis + overlayOffset;
            // One thin high-contrast segment marks the topological cut without
            // drawing each triangle's edge-scale zig-zag or puncture markers.
            std::vector<sofa::type::Vec3> seamLine{p0, p1};
            vparams->drawTool()->drawLines(seamLine, crackMarksOnly.getValue() ? 2 : 3,
                                           sofa::type::RGBAColor::magenta());
        }
    }
}

} // namespace sofa::component::solidmechanics::fem::elastic
