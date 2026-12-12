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

#pragma once

#include <sofa/core/behavior/ForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TriangularFEMForceFieldOptim.h>
#include <sofa/component/solidmechanics/fem/elastic/TriangularFEMForceField.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <SofaCUDA/component/topology/container/dynamic/CudaTriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyModifier.h>
#include <sofa/component/topology/container/dynamic/TriangleSetGeometryAlgorithms.h>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/gpu/cuda/CudaBaseVector.h>

#include <array>
#include <vector>
#include <chrono>   // [Linux port] std::chrono used below; was transitive on Windows

#include <sofa/core/behavior/MechanicalState.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/behavior/LinearSolver.h>
#include <sofa/core/behavior/BaseMass.h>
#include <sofa/defaulttype/VecTypes.h>
#include <SofaCUDA/component/collision/response/contact/CudaSphereContactForceField.h>
#include <sofa/core/objectmodel/BaseContext.h>
#include <sofa/core/visual/VisualModel.h>
#include <sofa/core/visual/VisualParams.h>
#include <sofa/component/solidmechanics/spring/TriangularBendingSprings.h>
#include <sofa/component/constraint/projective/FixedProjectiveConstraint.h>

#include "CudaTearingKernels.h"
#include "TearingBenchSummary.h"

namespace sofa::component::solidmechanics::fem::elastic
{

using sofa::gpu::cuda::TearingBuffers;
using sofa::gpu::cuda::TriangleState;
using sofa::gpu::cuda::SPL_MAX_NEW_TRIS_H;
using sofa::gpu::cuda::SPL_PATH_MAX_ELEMS_H;

template <class DataTypes>
class CudaTearingEngineUpdated : public sofa::core::behavior::ForceField<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(CudaTearingEngineUpdated, DataTypes), SOFA_TEMPLATE(sofa::core::behavior::ForceField, DataTypes));

    typedef typename DataTypes::Real  Real;
    typedef typename DataTypes::Coord Coord;
    typedef typename DataTypes::Deriv Deriv;
    typedef typename DataTypes::VecCoord VecCoord;
    typedef typename DataTypes::VecDeriv VecDeriv;

    // [Linux port] DataVecCoord/DataVecDeriv are typedefs of the dependent base
    // ForceField<DataTypes>, and mstate is the SingleStateAccessor<DataTypes> link
    // member - gcc's two-phase lookup does not find dependent-base names
    // unqualified (MSVC permissive mode did). Identical types, identical behavior.
    using typename sofa::core::behavior::ForceField<DataTypes>::DataVecCoord;
    using typename sofa::core::behavior::ForceField<DataTypes>::DataVecDeriv;
    using sofa::core::behavior::SingleStateAccessor<DataTypes>::mstate;

    CudaTearingEngineUpdated();
    ~CudaTearingEngineUpdated() override;

    void init() override;
    void bwdInit() override;
    void reinit() override;

    // ---- STAGE-12 DIFFERENTIAL SELF-TEST ----
    // Dummy chain -> official stage 12+13 (SOFA CPU topology) vs our fused GPU
    // stage (crackInciseKernel) -> compare the resulting topology. Gated on
    // SOFA_TEARING_STAGE12_TEST=1; the official side MUTATES the mesh.
    void stage12SelfTest();

    // ---- STAGE-11 DUMMY DIFFERENTIAL (SOFA_TEARING_STAGE11_TEST=1) ----
    void stage11SelfTest();

    // ---- STAGE-13 DUMMY DIFFERENTIAL (SOFA_TEARING_STAGE13_TEST=1) ----
    void stage13SelfTest();

    void addForce(const core::MechanicalParams* mparams, DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v) override;
    // The real addForce body (the STAGE-AUDIT frame-budget chrono wraps this).
    void addForceImpl(const core::MechanicalParams* mparams, DataVecDeriv& f, const DataVecCoord& x, const DataVecDeriv& v);
    void addDForce(const core::MechanicalParams* mparams, DataVecDeriv& df, const DataVecDeriv& dx) override {}
    // This component detects/commits tears but contributes no mechanical
    // force, so its stiffness tangent is exactly zero.
    void addKToMatrix(sofa::linearalgebra::BaseMatrix*, SReal, unsigned int&) override {}
    SReal getPotentialEnergy(const core::MechanicalParams* mparams, const DataVecCoord& x) const override { return 0.0; }
    void draw(const sofa::core::visual::VisualParams* vparams) override;

Data<Real>  ruptureStress;
    Data<int>   vertexSelectionMethod;
    Data<bool>  enableTearing;
    Data<bool>  enableProfiling;
    Data<bool>  scoreSingleThread; // VERIFICATION: run K3 single-threaded (sequential, no atomics) and prove bit-equality with the parallel kernel + a host reference
    Data<int>   maxTearFrames;   // >0: stop tearing after this many tear events (bounds the cut); 0 = unlimited
    Data<int>   tearStepModulo;   // split-mode pacing, the official InfinyTech3D d_stepModulo (default 20 there): perform at most one split event every N frames. 1 = every frame (the crack-tip propagation regime the knife demo uses).
    // GENERIC TEAR-FREEZE (tool-agnostic): stop tearing once the simulation time passes this many seconds
    // - the point at which the scene's tool interaction is over (e.g.
    Data<float> tearFreezeTime;
    // LITERAL OFFICIAL SEMANTICS (opt-in, default false): execute the VERBATIM
    Data<bool>  literalOfficialSemantics;
    Data<int>   literalNbFractureMax;  // their d_nbFractureMax (default 15 there): the literal loop stops after this many SUCCESSFUL fractures (a failed incise does not count - their semantics)
    // THE TOPOLOGY SWITCH.
    Data<bool>  useGPUTopology;
    // INCISE-ONLY TEARS (the official wrapper's construction): skip the GPU
    Data<bool>  inciseOnlyTear;
    // COMPARISON MODE (tearing_one_tear_each.scn).
    Data<bool>  officialDirection;
    // Optional scene-level fracture-line direction. A zero vector keeps the
    // stress-derived direction; a non-zero vector is normalized and used for
    // the crack march. Useful for controlled tool-cut validation scenes where
    // the intended incision direction is defined by the blade trajectory.
    Data<sofa::type::Vec3f> fractureDirectionOverride;
    // For scenes cutting inward from a free boundary, avoid marching the
    // opposite ray into that boundary; it would truncate the valid inward cut.
    Data<bool> oneSidedFracture;
    Data<float> fractureOverlayOffset;
    // >0 (with officialDirection): the crack line-march keeps only the crossed
    Data<float> fractureMaxLength;
    // Draw the LAST tear in the 3D view - the official BaseTearingEngine::draw
    Data<bool>  showFracturePath;
    Data<bool>  crackMarksOnly;
    // DEMO EXACT-REPLICATION FORCING (the FPS knife demo's "the two tears must
    Data<sofa::type::vector<int>> forcedInciseEdges;
    // [SUGGESTION-2: BLAST-RADIUS MARCH PRECOMPUTE] > 0: before each device
    Data<float> marchBlastRadius;

    // ================= OFFICIAL v25.12 PARAMETER SURFACE (verbatim) ==============
    Data<Real>  stressThreshold;               // their d_stressThreshold (default 55.0)
    // Stage-1 stress source.
    Data<std::string> stressSource;
    Data<int>   step;                          // their d_stepModulo, XML name "step" (default 20)
    Data<int>   nbFractureMax;                 // their d_nbFractureMax (default 15; SUCCESSFUL fractures only)
    Data<bool>  ignoreTriangles;               // their d_ignoreTriangles (default true)
    Data<sofa::type::vector<int>> trianglesToIgnore; // their d_trianglesToIgnore
    Data<std::string> computeVertexStressMethod;     // their OptionsGroup: "WeightedAverageInverseDistance"(0) / "UnweightedAverage"(1) / "WeightedAverageArea"(2)
    Data<bool>  showTearableCandidates;        // their d_showTearableCandidates (default false)
    // THEIR OUTPUTS (d_triangleIdsOverThreshold / d_maxStress)
    Data<sofa::type::vector<int>> triangleIdsOverThreshold;
    Data<Real>  maxStress;
    // THEIR INPUTS (d_input_positions / l_topology): accepted for scene
    // compatibility and VALIDATED at bwdInit (size vs our state, target vs our
    // container); the engine itself reads the node's CUDA state directly.
    sofa::core::objectmodel::SingleLink<CudaTearingEngineUpdated<DataTypes>, sofa::core::topology::BaseMeshTopology, sofa::core::objectmodel::BaseLink::FLAG_STOREPATH> l_topology;
    Data<VecCoord> input_position;

protected:
    // Effective values after official-alias resolution (see init()):
    Real m_effRupture = 0;             // stressThreshold.isSet() ? stressThreshold : ruptureStress
    int  m_effStepModulo = 1;          // step.isSet() ? step : tearStepModulo
    int  m_effVertexMethod = 0;        // computeVertexStressMethod string -> 0/1/2, else vertexSelectionMethod
    int  m_effNbFractureMax = 0;       // nbFractureMax.isSet() ? nbFractureMax : 0 (0 = gate disabled)
    bool m_effIgnoreTriangles = true;  // ignoreTriangles.getValue() (default true, theirs too)
    int  m_fractureSuccess = 0;        // SUCCESSFUL commits only (their m_fractureNumber semantics)
    sofa::type::vector<int> m_userSkip; // their d_trianglesToIgnore user entries
    int  m_stressSourceMode = 0;        // 0 = optimFEM detector (default), 1 = officialFEM (the regular FEM's d_triangleInfo)
    void resolveOfficialParams();

protected:
    typename TriangularFEMForceFieldOptim<DataTypes>::SPtr m_femForceField;
    // The OTHER triangular FEMs in the same node (e.g.
    std::vector<typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceField<DataTypes>*> m_extraFEMs;
    // [MASS-REINIT] the node's BaseMass components (DiagonalMass, UniformMass, MeshMatrixMass).
    std::vector<sofa::core::behavior::BaseMass*> m_extraMasses;
    // PLUGIN-LOCAL subclass (stock TriangleSetTopologyContainer + the GPU
    // pipeline's rebuildAdjacencyFast/AdjacencyPatch/shell-cache additions).
    // Everything it inherits is stock; see CudaTriangleSetTopologyContainer.h.
    sofa::component::topology::container::dynamic::CudaTriangleSetTopologyContainer::SPtr m_triangleTopology;
    sofa::component::topology::container::dynamic::TriangleSetTopologyModifier::SPtr m_triangleModifier;
    // PLUGIN-LOCAL subclass (stock + hang-proofed InciseAlongEdgeList); kept as
    // the stock base pointer - InciseAlongEdgeList is virtual.
    sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>* m_triangleGeo = nullptr;
    // stressSource="officialFEM": upload this frame's stage-1 table
    bool uploadOfficialFemStressTable(int numTris);
    // The blade's penalty contact (same node): the engine hands it the per-vertex
    // contact-weakness weight so the crack-line vertices (carried by 1-2 small
    // triangles after a split) are not FLUNG by the stiff blade contact.
    sofa::component::collision::response::contact::CudaSphereContactForceField* m_contactFF = nullptr;
    bool m_contactFFSearched = false;   // one-time same-node fetch (the official twin's s_officialContactSearched)
    // DEVICE per-vertex contact-weakness weights (refreshContactWeakness's
    float* m_d_contactWeight = nullptr;
    unsigned int m_contactWeightCap = 0;

    TearingBuffers m_buffers;
    bool m_buffersAllocated = false;

    /// Detach the blade contact's per-vertex weight pointer. MUST be called at
    /// every point where the device buffers become stale (topology change,
    /// engine destruction): the contact's addForce runs BEFORE this engine's
    /// addForce in the same frame, so a stale pointer would otherwise be
    /// dereferenced one frame against a buffer that is too small (the mstate
    /// grew after a split -> OOB read) or already freed (scene reload ->
    /// freed-memory read) - either poisons the CUDA context and all visuals
    /// disappear. Passing nullptr makes the contact use the full weight until
    /// the fresh buffer is handed over after the next rebuild.
    void invalidateContactWeight()
    {
        if (m_contactFF)
            m_contactFF->setVertexContactWeight(nullptr);
    }

    // CONTACT-WEAKNESS REFRESH - the official wrapper's twin
    void refreshContactWeakness();

    // Build + upload the device adjacency the replicated march consumes:
    void uploadDeviceAdjacency(const std::vector<int>& hostTris)
    {
        // ---- NEIGHBOUR TABLE (OPT-25) ---- The old build was a std::map over all 3N edges (~240K edge
        // inserts at 80K triangles, measured as the dominant share of the ~123 ms phase-1 realloc).
        static bool s_adjFastChecked = false;
        static bool s_adjFastOK = false;
        const bool wantAB = !s_adjFastChecked;
        std::vector<int> hostNeighborsMap;
        if (wantAB) hostNeighborsMap.resize(3 * (size_t)m_numTriangles, -1);
        std::vector<int> hostNeighbors(3 * (size_t)m_numTriangles, -1);
        {
            std::vector<unsigned long long> keys(3 * (size_t)m_numTriangles);
            for (int i = 0; i < m_numTriangles; ++i)
                for (int e = 0; e < 3; ++e)
                {
                    int a = hostTris[3*i+e], b = hostTris[3*i+((e+1)%3)];
                    if (a > b) std::swap(a, b);
                    keys[(size_t)3*i+e] = ((unsigned long long)(unsigned)a << 44)
                                        | ((unsigned long long)(unsigned)b << 24)
                                        | (unsigned long long)(unsigned)i;
                }
            if (wantAB)
            {
                // ---- the OLD map build, verbatim (A/B reference) ----
                std::map<std::pair<int,int>, std::vector<int>> edgeToTri;
                for (int i = 0; i < m_numTriangles; ++i)
                    for (int e = 0; e < 3; ++e) {
                        int a = hostTris[3*i+e], b = hostTris[3*i+((e+1)%3)];
                        if (a > b) std::swap(a, b);
                        edgeToTri[{a, b}].push_back(i);
                    }
                for (int i = 0; i < m_numTriangles; ++i)
                    for (int e = 0; e < 3; ++e) {
                        int a = hostTris[3*i+e], b = hostTris[3*i+((e+1)%3)];
                        if (a > b) std::swap(a, b);
                        auto it = edgeToTri.find({a, b});
                        if (it != edgeToTri.end())
                            for (int nb : it->second)
                                if (nb != i) { hostNeighborsMap[3*i+e] = nb; break; }
                    }
            }
            std::sort(keys.begin(), keys.end());
            size_t k = 0;
            const size_t nK = keys.size();
            while (k < nK)
            {
                const unsigned long long ea = keys[k] >> 44;
                const unsigned long long eb = (keys[k] >> 24) & 0xFFFFF;
                size_t r = k;
                while (r < nK && (keys[r] >> 44) == ea && ((keys[r] >> 24) & 0xFFFFF) == eb) ++r;
                if (r - k >= 2)
                {
                    const int t1 = (int)(keys[k]     & 0xFFFFFF);
                    const int t2 = (int)(keys[k + 1] & 0xFFFFFF);
                    // t1's slots: neighbour = t2 (the min OTHER); every other
                    // member of the run: neighbour = t1. The run is ascending in
                    // triangle index, matching the map vectors' order.
                    for (size_t q = k; q < r; ++q)
                    {
                        const int tri = (int)(keys[q] & 0xFFFFFF);
                        const int nb  = (tri == t1) ? t2 : t1;
                        // find this triangle's edge slot: exactly one of its 3
                        // sorted edges equals (ea, eb)
                        for (int e = 0; e < 3; ++e)
                        {
                            int a = hostTris[3*tri+e], b = hostTris[3*tri+((e+1)%3)];
                            if (a > b) std::swap(a, b);
                            if ((unsigned long long)(unsigned)a == ea
                                && (unsigned long long)(unsigned)b == eb)
                            { hostNeighbors[3*(size_t)tri+e] = nb; break; }
                        }
                    }
                }
                k = r;
            }
        }
        if (wantAB)
        {
            s_adjFastChecked = true;
            s_adjFastOK = (hostNeighbors == hostNeighborsMap);
            // [STAGE-VERIFY] publish the A/B as its own table row (the row was
            // previously dead: the A/B printed only to stdout, so the report
            // showed "not exercised" even in runs where it had compared the
            // whole table).
            {
                auto& TBadj = sofa::component::tearing::tearingBenchTotals();
                ++TBadj.adjChecked;
                if (!s_adjFastOK) { ++TBadj.adjMismatched; TBadj.adjLatched = true; }
            }
            printf("[adj-fast] A/B nTri=%d: neighbours %s\n", m_numTriangles,
                   s_adjFastOK ? "IDENTICAL (fast path active)" : "DIFFER - keeping map path");
            fflush(stdout);
        }
        const std::vector<int>& nbOut = (wantAB && !s_adjFastOK)
            ? hostNeighborsMap : hostNeighbors;
        const auto tu0 = std::chrono::steady_clock::now();
        cudaMemcpy(m_buffers.d_triangleNeighbors, nbOut.data(),
                   nbOut.size() * sizeof(int), cudaMemcpyHostToDevice);
        // the per-vertex fan (CSR), ascending triangle index per vertex
        std::vector<int> offs(m_numVertices + 1, 0);
        for (int i = 0; i < m_numTriangles; ++i)
            for (int e = 0; e < 3; ++e)
                if (hostTris[3*i+e] < m_numVertices)
                    ++offs[hostTris[3*i+e] + 1];
        for (int v = 1; v <= m_numVertices; ++v) offs[v] += offs[v-1];
        std::vector<int> tris(offs[m_numVertices]);
        std::vector<int> cursor(m_numVertices);
        for (int v = 0; v < m_numVertices; ++v) cursor[v] = offs[v];
        for (int i = 0; i < m_numTriangles; ++i)
            for (int e = 0; e < 3; ++e)
                if (hostTris[3*i+e] < m_numVertices)
                    tris[cursor[hostTris[3*i+e]]++] = i;
        cudaMemcpy(m_buffers.d_vtxTriOff, offs.data(), (m_numVertices + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(m_buffers.d_vtxTri, tris.data(), tris.size() * sizeof(int), cudaMemcpyHostToDevice);
        m_buffers.transport_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tu0).count();
    }
    // [PHASE 4 pick-gpu] NOTE: there is NO pick-fan CSR here.

    const sofa::gpu::cuda::TriangleState* m_cachedStress = nullptr;
    // DOUBLE REGISTRY (CudaVec3dTypes): the FEM's TriangleState<double> device
    // pointer. Non-null only in a double scene; the engine builds its float32
    // mirror from it on device (see ensureDoubleBridgeBuffers).
    const void* m_cachedStressDouble = nullptr;

    int m_numTriangles = 0;
    int m_numVertices  = 0;

struct ProfileData {
        double gpu_total_ms = 0;
        int triangleIndexToBreak = -1;
        int vertexIndexToBreak = -1;
        int gpu_removed = 0;       // triangles removed by the GPU relief cut
        bool tearingOccurred = false;
    } m_profile;

    bool runGPUPhase1(const DataVecCoord& x, const DataVecDeriv& v);

    // [OFFICIAL SKIP GATE] their doUpdate()'s d_trianglesToIgnore
    bool buildPickSkipMaskDevice(int nTm);
    void printProfile();

    int  m_tearCount = 0;   // total tearing events, for maxTearFrames bounding

    // ---- THEIR STAGE 5 (processTjunctionTriangle) ---- The official skips the max-stress triangle on the
    // next detection after a crack-border condition (their splitting L431-438).
    std::vector<std::pair<int,int>> m_TjunctionTris;   // {fractureCount, seedTriangle}
    std::vector<int> m_triangleToSkip;                 // THEIR d_trianglesToIgnore
    int  m_stepCounter = 0; // frame counter for tearStepModulo pacing (the official d_stepModulo)

    // OFFICIAL DIRECTION REPLICA (officialDirection=true): recompute the seed
    bool computeOfficialFractureDirection(int seedTri, const VecCoord& x, const VecCoord& x0,
                                          float& dirX, float& dirY, float& dirZ,
                                          double& outS0, double& outS1, double& outS2);

    // Deferred split: the walk + split-collection in addForce, actual SplitAlongPath
    // in handleEvent(AnimationEndEvent) so the solver's integration doesn't overwrite
    // the new points' positions with its (old-size) x + h*newVel result.
    bool m_pendingSplit = false;
    std::vector<sofa::gpu::cuda::CrackStepGPU> m_pendingSteps;
    // (the old march start-accelerator grid was removed in OPT-22: it was built and
    // maintained but never read.)
    int   m_marchChecks = 0;            // verified-equal split count
    int  m_pendingSeedIdx = -1;   // K4's seed vertex index
    int  m_pendingSeedTri = -1;   // K4's seed triangle index (their m_maxStressTriangleIndex; the literal mode's T-junction branch needs it)
    std::vector<int> m_lastOfficialChain;   // the chain last incised in officialDirection mode - the duplicate-chain guard: the wrapper re-publishes a live capture every frame, so an already-incised chain must not be re-incised when our detection re-fires before their next fracture
    float m_pendingSeedPos[3] = { 0.0f, 0.0f, 0.0f };  // the seed triangle centroid (the line-march start)
    float m_pendingDir[3] = { 0.0f, 0.0f, 0.0f };     // K4's fracture direction (the line-march direction)
    // STAGE 7's march endpoints, carried from the detection frame so the device
    // walk can be launched at AnimateEnd on the SAME geometry the host march
    // uses there (post-solve positions + this seed/endpoints), which is what
    // makes a device-vs-host march A/B meaningful.
    float m_pendingEndC[3] = { 0.0f, 0.0f, 0.0f };
    float m_pendingEndB[3] = { 0.0f, 0.0f, 0.0f };
    bool  m_pendingEndOk = false;
    // THE SETTLED-CRACK CLASSIFIER for the gate-refusal diagnostic (GUI fix):
    long m_gateRefusals = 0;
    long m_lastRefusedChainVerts = -1;
    int  m_gateRefusalRun = 0;
    bool m_gateSettledAnnounced = false;
    int  m_pendingNForward = 0;   // walk counts at tear time (the GPU split reads the
    int  m_pendingNBackward = 0;  // halves straight from d_crackSteps with these)
    // Crack-walk half stride in d_crackSteps: forward half at [0, CAP), backward
    // half at [CAP, 2*CAP) with CAP = CRACK_MARCH_MAX_STEPS - the replicated
    // march's per-leg capacity (the buffer constraint). Both GPU-topology
    // kernels read the halves with this stride.
    static constexpr int CRACK_MARCH_HALF_STRIDE = CRACK_MARCH_MAX_STEPS;
    double m_pendingWalkMs = 0.0;
    int  m_framesSinceTear = 0;   // frames since the last tear event (the tear-open tracker's dt)
    // CRACK-OPENING TRACKER (matches the wrapper's [tear-open] diagnostic): the
    // duplicated crack points (newPoint, originVertex) recorded at the tear;
    // their separation over time is printed at +1/+10/+50/+200 frames.
    std::vector<std::pair<int,int>> m_openPairs;
    // CUT-LINE DRAW POLYLINE captured at the FIRST draw after the tear (the crack region has not deformed
    // yet, so the polyline is the straight tear-time cut).
    std::vector<sofa::type::Vec3> m_cutLineTear;
    // --- last-tear draw state (showFracturePath), captured at tear time ---
    bool  m_tearDrawValid = false;
    int   m_drawSeedIdx = -1;   // the seed VERTEX (their m_maxStressVertexIndex; Pa reads its CURRENT position)
    float m_drawDir[3] = { 0.0f, 0.0f, 0.0f };  // normalized fracture direction at tear time
    float m_drawHalfLen = 0.0f; // the bound used at tear time (fractureMaxLength; <=0 = unbounded)

    // Per-instance run totals for the exit CPU-vs-GPU summary table
    // (TearingBenchSummary.h holds the process-wide shared copy).
    long   m_framesRun = 0;       // runGPUPhase1 invocations
    double m_totalKernelsMs = 0.0;
    double m_totalWalkMs = 0.0;
    double m_totalSplitMs = 0.0;
    // TEAR-FRAME LEDGER: the split total captured when this frame's staging
    // window opened (at the pick); the window commits iff the AnimateEnd close
    // sees the total grown (a committed split = a tear frame).
    double m_tearFrameSplitMark = 0.0;
    // The cached adjacency for the chain-build fallback (rebuilt only after a topology change)
    bool   m_chainCached = false;
    // The topology changed (a tear rewired crack triangles) since the adjacency
    // cache was last brought up to date. When set, the march's cache is
    // updated INCREMENTALLY for just the changed triangles instead of rebuilt
    // from scratch (the stale cache silently marched along pre-tear edges).
    bool   m_chainDirty = false;
    std::vector<std::array<int,3>> m_chainTris;
    std::vector<sofa::type::Vec3f> m_chainVerts;
    std::map<std::pair<int,int>, std::vector<int>> m_chainAdj;
    // OPT-33: the non-manifold edges of the CONTAINER (shell size >= 3 - a tear
    std::map<std::pair<int,int>, std::vector<int>> m_nmEdges;
    bool m_nmDirty = false;
    bool m_nmOverflow = false;

    // OPT-33: rebuild m_nmEdges from the CONTAINER's own getTrianglesAroundEdge
    // shells - the authoritative source the official march reads. Called at
    // init, at every commit tail and before each novel device-march upload.
    // Shells of size < 3 are not recorded (the neighbour table covers them); a
    // shell longer than NM_MAX_CANDS latches m_nmOverflow.
    void rebuildNmOverrideFromContainer();

    // [OFF-SHELL REPLAY] The official stock container's m_trianglesAroundEdge shells mirrored on the host,
    // keyed by the edge's SORTED vertex pair (our edge ids need not match theirs).
    std::map<std::pair<int,int>, std::vector<int>> m_offShells;
    bool m_offShellsValid = false;
    // [OFFICIAL VERTEX-SHELL REPLAY] The official stock container's m_trianglesAroundVertex shells
    // mirrored on the host, in the official's INCREMENTAL creation order.
    std::vector<std::vector<int>> m_offVtxTris;
    bool m_offVtxValid = false;
    // Stage-12 add/remove lists stashed at the split launch and consumed by the
    // commit (host bookkeeping only - never feeds the device pipeline).
    bool m_pendSplitReplay = false;
    int  m_pendSplitNNew = 0, m_pendSplitNRemoved = 0, m_pendSplitNPts = 0;
    int  m_pendSplitNVertsOld = 0;
    std::vector<int> m_pendSplitNewTris, m_pendSplitRemoved, m_pendSplitPts;
    std::vector<int> m_pendSplitOldConn;

    // [OFFICIAL SPRING REPLAY] Armed by splitAlongPathOnGPU immediately before a commit whose stage-12
    // split staging is still valid (see the two call sites).
    struct SpringReplaySeed
    {
        int a, b;          // edge endpoints (pre-tear; as stored in the container)
        int isInit, isAct; // d_edgeInfo is_initialized / is_activated
        int m1, m2;        // spring extremities
        double rest, ks, kd;
    };
    bool m_officialSplitStaged = false;
    bool m_sprReplayArmed = false;
    // True once d_edgeInfo is known to be index-aligned with the host edge array.
    bool m_sprTableAligned = false;
    int  m_sprReplayNNew = 0, m_sprReplayNRemoved = 0, m_sprReplayNPtsRemoved = 0;
    std::vector<int> m_sprReplayOldTris;      // 3 * pre-tear triangle count
    std::vector<int> m_sprReplayNewTris;      // 3 * SPL_MAX_NEW_TRIS_H
    std::vector<int> m_sprReplayRemoved;      // SPL_PATH_MAX_ELEMS_H
    std::vector<int> m_sprReplayRemovedPts;   // 3 * SPL_PATH_MAX_ELEMS_H
    std::vector<SpringReplaySeed> m_sprReplaySeed;
    // Returns false when the replay cannot be trusted (e.g. point removal, a
    // malformed staging list or a missing seed edge) - the caller then falls
    // back to the guarded reinit().
    bool replayOfficialSpringTable();

    void ensureOffShellScratch();
    void seedOffShellsFromContainer();
    void applyOfficialShellUpdates(int oldN, const std::vector<int>& oldConn);
    void applyOfficialPointRemoval(int numVerticesOld);
    void rebuildNmOverrideFromOffShells();
    // [OFFICIAL VERTEX-SHELL REPLAY] per-vertex analogues (see m_offVtxTris).
    void seedOffVtxTrisFromContainer();
    void applyOfficialVtxShellUpdates();
    void applyOfficialVtxPointRemoval(int numVerticesOld);

    // OPT-33: mark the device non-manifold override as needing a rebuild from
    // the container (the topology changed). Called at every m_chainAdj mutation
    // site; the authoritative contents are re-derived from the container, not
    // from m_chainAdj (whose incremental list order is NOT the container's
    // shell order - the march, not the host cache, is the reference).
    void chainAdjNote(int /*a*/, int /*b*/)
    {
        m_nmDirty = true;
    }
    // OPT-23 / [FIX pick-skip]: the official pick's fixed-vertex triangle skip
    std::vector<int> m_pickSkipMask;
    std::size_t      m_pickSkipTriN  = (std::size_t)-1;
    bool             m_pickSkipBuilt = false;
    // [PHASE 4 pick-gpu] true iff d_ignoreFlag currently holds the device-built
    // fixed-triangle flag row (the pick kernel may consult it). The host
    // fallback scan (no fixed constraints -> an all-zero mask) leaves it false
    // and the kernel's useMask drops the flag row - the same semantics the
    // host twin's pickMaskLive gate produces.
    bool             m_pickSkipMaskIsDevice = false;
    // [PHASE 4 pick-gpu] the official pick's A/B evidence counter (verify
    // frames only; production never opens that window for this stage).
    int              m_officialPickChecks = 0;
    // scratch for the per-frame 3-corner fan pack (reused, no reallocs)
    std::vector<int> m_pickFanPack;
    // OPT-26: true only while the device topology tables
    bool m_deviceTablesCurrent = false;

    // [OPT-P2g] set by splitAlongPathOnGPU when the commit-time device triangle
    // diffs were collected; the commit then patches from the compact change records.
    bool m_splitDiffCollected = false;

    // ---- PER-INSTANCE A/B VERIFY STATE (MULTI-INSTANCE FIX) ------------------
    bool m_pickHostLatch      = false;
    int  m_pickChecks         = 0;   // verified-equal pick count (the A/B window)
    bool m_endpointsHostLatch = false;
    int  m_endpointsChecks    = 0;   // verified-equal candidate count (the A/B window)
    bool m_stage11HostLatch   = false;
    int  m_stage11Checks      = 0;   // verified-equal tear count (the A/B window)

    // ---- [MULTI-INSTANCE FIX] the commit-time edge-splice table (OPT-32) -----
    std::vector<unsigned long long> m_edgeKeys;        // ~0ull = never used; else last key (tombstones keep it)
    std::vector<int>                m_edgeFirstTri;    // first-seen triangle of the live pair
    std::vector<unsigned int>       m_edgeLiveStamp;   // 0 = never-used or tombstone
    std::vector<unsigned long long> m_edgeLkeys;       // scan-local dedup (per-commit emissions)
    std::vector<unsigned int>       m_edgeLstamp;      // commit epoch of the local entry
    std::vector<int>                m_edgeTriFirstEdge;// per-triangle first emitted edge position (-1)
    // [ORIENT-INCR] per-slot row orientation of the live pair: 1 => the container row is (min,max), 0 =>
    // (max,min).
    std::vector<unsigned char>      m_edgeOrient;
    std::vector<unsigned int>       m_edgeScanStamp;   // [OPT-3 COMMIT-AUDIT] per-slot scan epoch: == current epoch => this key was already emitted during the CURRENT commit's suffix scan (replaces the separate lkeys/lstamp probe walks in scanEmit)
    unsigned long long              m_edgeEpoch     = 0;
    bool                            m_edgeMainExact = false;   // main table == live pair set

    // [OPT-1 COMMIT-AUDIT 2026-11-15] per-commit scratch vectors, capacity retained across commits (were
    // function locals: 5 allocations + capacity loss on EVERY commit).
    std::vector<int> m_tavEraseIds;    // changed triangle ids (ascending)
    std::vector<int> m_tavEraseOld;    // their OLD corners (3 per id)
    std::vector<int> m_tavInsertIds;   // changed + appended triangle ids
    std::vector<int> m_tavInsertNew;   // their NEW corners (3 per id)
    std::vector<int> m_eavAffected;    // deduped endpoints of dropped suffix edges

    // ---- [MULTI-INSTANCE FIX] the commit-time triangle-diff staging (OPT-P2g)
    // Was CommitDiffStatics<DataTypes> (per-instantiation statics, the same
    // sharing bug): one device counter + record buffer [count | records] and
    // one pinned staging block, PER ENGINE now. Allocated once per engine
    // (ensureCommitDiff), freed in the destructor.
    static constexpr int kDiffRecCap = 32768;   // 4-int records
    int* m_diffDBuf   = nullptr;   // device: [count | records]
    int* m_diffPinned = nullptr;   // host pinned: same layout
    bool m_diffTried  = false;
    bool m_diffOk     = false;
    int* diffDCount() { return m_diffDBuf; }
    int* diffDRecs()  { return m_diffDBuf + 1; }
    bool ensureCommitDiff();       // defined in the .cpp (CUDA allocs)
    void prewarmEdgeTable(std::size_t nTriangles);   // was the free prewarmTearingEdgeTable over the shared statics

    // ---- [ROUND2 OPT-R2b] the commit's pinned connectivity staging ---------
    int* m_connPinned = nullptr;       // host pinned: [3 * newNumTriangles] ints
    std::size_t m_connPinnedCap = 0;   // in ints
    std::vector<int> m_connPageableFallback;
    void prewarmCommitStaging(std::size_t nTriangles);

    // ---- [ROUND3 DIFF-TEST HOOK] env-gated (SOFA_TEARING_DIFF_TEST), default
    // off. Test-only state for the commit's diff-path failure-mode coverage
    // (A1 empty diff / A2 invalid ids / A3 overflow + alloc failure). No mode
    // touches anything when the env var is absent; see the .cpp hook blocks.
    bool m_diffTestEmptyDone = false;   // "empty" mode: one forced empty-diff commit has run
    bool m_diffTestForceEmpty = false;  // active while the re-entrant empty commit runs
    int  m_diffTestFaultN = 0;          // badid/dup/overflow fault counter (0 = armed)

    // Optional same-node components the GPU-topology path must keep consistent
    // (the CPU path relies on SOFA topology events; our path re-inits/remaps them
    // explicitly, by construction).
    sofa::component::solidmechanics::spring::TriangularBendingSprings<DataTypes>* m_bendSprings = nullptr;
    sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>* m_fixedConstraint = nullptr;
    void dampCoasters();

    // ---- LITERAL OFFICIAL SEMANTICS (literalOfficialSemantics=true) ----------
    void literalOfficialFracture();   // their TearingAlgorithms::algoFracturePath (L135-417) + the post-tear bookkeeping our GPU FEM structurally needs
    bool literalComputeSegmentMeshIntersection(
        const Coord& Pa, sofa::Index indexA, const Coord& endPoint,
        bool& endPoint_inTriangle, sofa::Index& endPointTriangle,
        std::vector<sofa::Index>& edges_list, std::vector<double>& coordsEdge_list,
        const VecCoord& input_position,
        std::vector<sofa::Index>* crossedTris = nullptr);   // their computeSegmentMeshIntersection (L420-564); crossedTris = their triangle_list, the crossed-triangle sequence our stage 6 builds its chain from

    // Force every CudaVisualModel below this node to fully rebuild from the CURRENT topology after a tear.
    void refreshVisuals(bool deviceTopologyValid = false);
    // deviceTopologyValid: [GPU-TOPOLOGY-RENDER] the caller states whether THIS commit left the engine's
    // device connectivity tables (d_triangleConnectivity) matching the host container.

    // [OPT-P2a] Fill the persistent flat-hash edge table (the per-instance
    void prewarmEdgeTableExact();

    // ---- GPU TOPOLOGY CHANGE (useGPUTopology=true) ----------------------------
    bool assembleStage11Path(const typename DataTypes::VecCoord& x,
                             const std::vector<sofa::gpu::cuda::CrackStepGPU>& legB,
                             const std::vector<sofa::gpu::cuda::CrackStepGPU>& legC,
                             const double Pa[3], const double Pb[3], const double Pc[3],
                             int indexA,
                             std::vector<sofa::gpu::cuda::SplitPathElemGPU>& path,
                             bool& rmFirstEdge, bool& rmLastEdge);

    int splitAlongPathOnGPU();

    // [OFFICIAL T/X-JUNCTION] the no-intersection branch (their splitting L314-
    int tryJunctionCommitOnGPU(int marchStartTriFwd, int marchStartTriBwd);

    // ---- STAGE 13: THE SHARED DEVICE INCISE (their InciseAlongEdgeList) ----
    double runIncise13OnDevice(const int* chainBase, int effPairs,
                               int numTriPost, int numVtxPost,
                               CudaVec3d* tgtPos, CudaVec3d* tgtVel, CudaVec3d* tgtRest,
                               int counts13[4], bool& inciseRan, bool connPrefilled = false);
    // Shared CPU-side commit: downloads the new connectivity from sourceConn
    void commitGPUTopologyChange(int newNumTriangles, int newNumVertices,
                                 const int* vertexNewIndex,
                                 const int* sourceConn = nullptr);

    // STAGE 11 ON DEVICE: uploads the container's current edge array into buffers.d_edgeOri and rebuilds
    // the device orientation hash.
    void refreshDeviceEdgeTable(int suffixFrom = -1);

public:
    void handleEvent(sofa::core::objectmodel::Event* event) override;
};

} // namespace sofa::component::solidmechanics::fem::elastic
