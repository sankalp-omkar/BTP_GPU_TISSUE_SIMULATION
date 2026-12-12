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

namespace sofa::component::solidmechanics::fem::elastic
{

using sofa::gpu::cuda::TearingBuffers;
using sofa::gpu::cuda::TriangleState;

template <class DataTypes>
class CudaTearingEngine : public sofa::core::behavior::ForceField<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(CudaTearingEngine, DataTypes), SOFA_TEMPLATE(sofa::core::behavior::ForceField, DataTypes));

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

    CudaTearingEngine();
    ~CudaTearingEngine() override;

    void init() override;
    void bwdInit() override;
    void reinit() override;

    // ---- STAGE-12 DIFFERENTIAL SELF-TEST ----
    // Dummy chain -> official stage 12+13 (SOFA CPU topology) vs our fused GPU
    // stage (crackInciseKernel) -> compare the resulting topology. Gated on
    // SOFA_TEARING_STAGE12_TEST=1; the official side MUTATES the mesh.
    void stage12SelfTest();

    // ---- STAGE-11 DUMMY DIFFERENTIAL (SOFA_TEARING_STAGE11_TEST=1) ----
    // Drives the REAL official TearingAlgorithms::pathAdaptationObject (via the
    // public test hook) and OUR shared stage-11 assembly (assembleStage11Path -
    // the exact member the production splitAlongPathOnGPU calls) on synthesized
    // march legs built from real mesh edges/triangles, then compares the full
    // element sequences (type, index, barycoefs) plus the rmFirst/rmLastEdge
    // flags. READ-ONLY: it never mutates the topology.
    void stage11SelfTest();

    // ---- STAGE-13 DUMMY DIFFERENTIAL (SOFA_TEARING_STAGE13_TEST=1) ----
    // Reaches the POST-SPLIT state on controlled chains (official SplitAlongPath
    // on the CPU container), then runs BOTH stage-13 implementations on the SAME
    // chain: OURS = the shared runIncise13OnDevice member (the exact production
    // block: erasures -> gate -> crackInciseKernel -> counts readback); OFFICIAL =
    // TriangleSetGeometryAlgorithms::InciseAlongEdgeList on the restored
    // container. Compares the resulting connectivity (multiset of sorted corner
    // triples), the new vertices' positions/velocities BITWISE (both sides do
    // identity copies of the same ancestor rows), and the counts/status. Case
    // matrix: interior / single-pair / bent / border-end (endBorder branch)
    // chains, the rmFirst/rmLastEdge erasures, the graze flag (ours only),
    // disconnected/1-triangle failure chains (both must reject), and the
    // empty-after-erasure chain. DESTRUCTIVE on the official side (it restores
    // the pre-test state); use a throwaway scene anyway.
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
    // GENERIC TEAR-FREEZE (tool-agnostic): stop tearing once the simulation time
    // passes this many seconds - the point at which the scene's tool interaction
    // is over (e.g. the blade finished its descent+hold). Tool driving itself
    // lives in the separate BladeDriver component; this engine only tears.
    // 0 (default) = never freeze. Replaces the engine's old knife-phase guard
    // (the measured post-cut stress cascade: re-seeding a tear every frame at
    // the oscillating crack front removed half the block in ~55 frames).
    Data<float> tearFreezeTime;
    // LITERAL OFFICIAL SEMANTICS (opt-in, default false): execute the VERBATIM
    // port of the official InfinyTech3D TearingAlgorithms stages 4-9
    // (algoFracturePath + pathAdaptationObject + splitting +
    // computeSegmentMeshIntersection, TearingAlgorithms.inl) on our GPU
    // topology INSTEAD of this engine's repaired chain construction -
    // INCLUDING their quirks (the uninitialized Pb/Pc = (0,0,0) standard-flow
    // march toward the world origin, the doubled-path split, the
    // success-only fracture counter that lets a failed incise re-tear the
    // same spot every frame). Detection stays K1-K5 (the max-stress seed and
    // the instantaneous principal direction - the same inputs their engine
    // consumes from the OPTIM detector FEM). Mutually exclusive with
    // officialDirection (the literal mode does not read their capture).
    Data<bool>  literalOfficialSemantics;
    Data<int>   literalNbFractureMax;  // their d_nbFractureMax (default 15 there): the literal loop stops after this many SUCCESSFUL fractures (a failed incise does not count - their semantics)
    // THE TOPOLOGY SWITCH. false (default): the CPU applies the topology change
    // (SOFA's TriangleSetTopologyModifier::removeTriangles for the deletion mode,
    // TriangleSetGeometryAlgorithms::SplitAlongPath + InciseAlongEdgeList for the
    // splitting mode - unchanged, proven). true: OUR GPU kernels perform the
    // topology change (the compaction / subdivision run on device over
    // d_crackSteps + d_triangleConnectivity), then the CPU-side state is synced
    // (the container's triangles/edges/nbPoints, the MechanicalObject's vectors,
    // the FEM/bending-springs reinit, the fixed-constraint remap, the visual
    // refresh) so EVERY downstream consumer uses our topology change. The
    // formulas replicate the CPU's exactly (the corner-triangle + Delaunay-quad
    // subdivision, the [0.2,0.8] anti-sliver clamp, the 1e-3 squared-cross
    // degenerate filter, the isolated-vertex removal); the only approximations
    // are the parallelisation-driven ones (the order-preserving compaction
    // instead of swap-with-last; the geometric side test instead of the serial
    // incise rotation) - documented in the kernels' comments.
    Data<bool>  useGPUTopology;
    // COMPARISON MODE (tearing_one_tear_each.scn). The optim FEM and the official
    // TriangularFEMForceField store STRUCTURALLY DIFFERENT stress measures (ours:
    // rest-geometry B-matrix, no 1/(bx*cy) normalization - see the addForce kernel;
    // theirs: deformed-geometry B-matrix with the materialMatrix area folded in).
    // Their principal DIRECTIONS therefore deviate (measured ~17 deg on the
    // comparison scene at the tear frame), and the crack march - which follows
    // cross(normal, principalDirection) - walks a DIFFERENT triangle chain than
    // the official engine's, even though both engines pick the SAME seed triangle.
    // true: at every tear event the fracture direction is RECOMPUTED on the host
    // with a double-precision replica of the official FEM's stress formula
    // (their accumulateForceLarge), then turned into the direction exactly as
    // their pipeline does (analytic principal eigenvector -> topology-order frame
    // -> cross(normal, evGlobal)). The GPU crack path then replicates the
    // official CPU tear. false (default): our K4 optim-FEM direction (unchanged
    // behaviour for the knife/other scenes).
    Data<bool>  officialDirection;
    // >0 (with officialDirection): the crack line-march keeps only the crossed
    // triangles whose centroid sits within this length of the max-stress VERTEX
    // along the fracture line - the official BaseTearingEngine::computeEndPoints
    // semantics (the crack segment is [Pa - L*dir, Pa + L*dir]). 0 (default) =
    // march to the mesh boundary (our previous behaviour; the official default
    // d_fractureMaxLength=0 means the same there).
    Data<float> fractureMaxLength;
    // Draw the LAST tear in the 3D view - the official BaseTearingEngine::draw
    // d_showFracturePath semantics, same colors: green X = the bounded crack
    // [Pa - L*dir, Pa + L*dir], long green line = the fracture direction used,
    // red spheres = the incise's inserted points. Makes the crack VISIBLE in
    // the GUI regardless of its (sub-pixel) elastic opening, and with
    // officialDirection the drawn X is IDENTICAL to the official side's.
    Data<bool>  showFracturePath;

    // ================= OFFICIAL v25.12 PARAMETER SURFACE (verbatim) ==============
    // Same XML names and defaults as the bundled InfinyTech3D
    // BaseTearingEngine (official/Tearing/BaseTearingEngine.inl L44-55). Each
    // applies ONLY when the attribute is present in the scene (Data::isSet());
    // when present it OVERRIDES this engine's legacy parameter of the same
    // meaning, when absent the legacy parameter (and the certified default
    // behaviour) is used unchanged. A scene line written for the official
    // plugin therefore keeps its meaning here, with the two documented
    // deviations below.
    // DEVIATION 1 (scale): stressThreshold is consumed against the
    //   TriangularFEMForceFieldOptim DETECTOR's stress scale (our K2 source),
    //   whose measure differs structurally from their TriangularFEMForceField
    //   principal stress (deformed-geometry B-matrix, area-normalized). The
    //   number is portable between scenes of OUR detector, not from their FEM
    //   scenes verbatim; init() logs the effective value either way.
    // DEVIATION 2 (publish gating): maxStress / triangleIdsOverThreshold are
    //   refreshed on candidate frames when showTearableCandidates is enabled;
    //   their engine publishes unconditionally. Gating keeps the certified
    //   default path free of extra device traffic (golden battery receipts are
    //   byte-identical).
    Data<Real>  stressThreshold;               // their d_stressThreshold (default 55.0)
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
    sofa::core::objectmodel::SingleLink<CudaTearingEngine<DataTypes>, sofa::core::topology::BaseMeshTopology, sofa::core::objectmodel::BaseLink::FLAG_STOREPATH> l_topology;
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
    void resolveOfficialParams();

protected:
    typename TriangularFEMForceFieldOptim<DataTypes>::SPtr m_femForceField;
    // The OTHER triangular FEMs in the same node (e.g. the comparison scenes'
    // official TriangularFEMForceField<CudaVec3f> driving the twin's elasticity).
    // The GPU commit writes the container + adjacency DIRECTLY (no SOFA topology
    // events), so those FEMs never hear about the new/rewritten crack triangles -
    // their tables go stale (measured: null determinant in
    // computeStrainDisplacementLocal for every split-created triangle -> the
    // crack points receive no FEM force and free-fall). They are reinited
    // alongside m_femForceField after every commit. Fetched once at init().
    // NOTE: TriangularFEMForceFieldOptim is NOT a TriangularFEMForceField (it
    // derives from BaseLinearElasticityFEMForceField), so it is not in this list.
    std::vector<typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceField<DataTypes>*> m_extraFEMs;
    // PLUGIN-LOCAL subclass (stock TriangleSetTopologyContainer + the GPU
    // pipeline's rebuildAdjacencyFast/AdjacencyPatch/shell-cache additions).
    // Everything it inherits is stock; see CudaTriangleSetTopologyContainer.h.
    sofa::component::topology::container::dynamic::CudaTriangleSetTopologyContainer::SPtr m_triangleTopology;
    sofa::component::topology::container::dynamic::TriangleSetTopologyModifier::SPtr m_triangleModifier;
    // PLUGIN-LOCAL subclass (stock + hang-proofed InciseAlongEdgeList); kept as
    // the stock base pointer - InciseAlongEdgeList is virtual.
    sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>* m_triangleGeo = nullptr;
    // The blade's penalty contact (same node): the engine hands it the per-vertex
    // contact-weakness weight so the crack-line vertices (carried by 1-2 small
    // triangles after a split) are not FLUNG by the stiff blade contact.
    sofa::component::collision::response::contact::CudaSphereContactForceField* m_contactFF = nullptr;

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

    // Build + upload the device adjacency the replicated march consumes:
    //   d_triangleNeighbors : the neighbour triangle across each of a triangle's
    //     3 edges (the hop table), -1 = boundary;
    //   d_vtxTriOff/d_vtxTri : the per-vertex fan (CSR) — the device equivalent
    //     of the container's getTrianglesAroundVertex (the vertex-graze hop,
    //     replicating their getTriangleInDirection). Built at bwdInit AND after
    //     every topology change, AHEAD of any tear.
    void uploadDeviceAdjacency(const std::vector<int>& hostTris)
    {
        // ---- NEIGHBOUR TABLE (OPT-25) ----
        // The old build was a std::map over all 3N edges (~240K edge inserts at
        // 80K triangles, measured as the dominant share of the ~123 ms phase-1
        // realloc). The output it produced is an EXACT deterministic function of
        // hostTris: the map's per-edge vectors were pushed in ascending triangle
        // index (single i-ascending loop), and the consumer takes the FIRST entry
        // != i = the MINIMUM other triangle across that edge. The sort-based
        // rebuild below computes exactly that: one packed uint64 key per
        // (a<b, tri) - (a << 44) | (b << 24) | tri (vertices < 2^20, triangles
        // < 2^24) - sorted; within an equal-edge run the smallest triangle gets
        // the second-smallest as neighbour, every other triangle in the run gets
        // the smallest. A one-time A/B against the map version (first call,
        // byte-compare) guards the switch; a mismatch would print and keep the
        // map path.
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

    const sofa::gpu::cuda::TriangleState* m_cachedStress = nullptr;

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
    void printProfile();

    int  m_tearCount = 0;   // total tearing events, for maxTearFrames bounding

    // ---- THEIR STAGE 5 (processTjunctionTriangle) ----
    // The official skips the max-stress triangle on the next detection after a
    // crack-border condition (their splitting L431-438). We never run their
    // splitting; our equivalent signal is InciseAlongEdgeList's `reachBorder`
    // (the same condition, seen post-incise instead of pre-split — candidate
    // equivalence, not proved; the [stage5-tj] row measures how often it fires).
    std::vector<std::pair<int,int>> m_TjunctionTris;   // {fractureCount, seedTriangle}
    std::vector<int> m_triangleToSkip;                 // THEIR d_trianglesToIgnore
    int  m_stepCounter = 0; // frame counter for tearStepModulo pacing (the official d_stepModulo)

    // OFFICIAL DIRECTION REPLICA (officialDirection=true): recompute the seed
    // triangle's stress with the official CPU FEM's EXACT formula (their
    // TriangularFEMForceField::accumulateForceLarge, double precision), then
    // build the fracture direction exactly as their pipeline does: analytic
    // principal eigenvector -> topology-order frame -> dir = cross(n, evGlobal).
    // Returns false on degenerate inputs (the K4 direction is kept).
    bool computeOfficialFractureDirection(int seedTri, const VecCoord& x, const VecCoord& x0,
                                          float& dirX, float& dirY, float& dirZ,
                                          double& outS0, double& outS1, double& outS2);

    // Deferred split: the walk + split-collection in addForce, actual SplitAlongPath
    // in handleEvent(AnimationEndEvent) so the solver's integration doesn't overwrite
    // the new points' positions with its (old-size) x + h*newVel result.
    bool m_pendingSplit = false;
    std::vector<sofa::gpu::cuda::CrackStepGPU> m_pendingSteps;
    // (the old MARCH start-accelerator grid, m_gridCells/m_gridN*/m_gridMin*/m_gridCS,
    // was REMOVED in OPT-22: it was built and incrementally maintained on every
    // rebuild/update but NEVER READ by any query — the march start triangle comes
    // from the GWA's getTriangleInDirection and the host march always enters with
    // a known start triangle. Dead state; its build+maintenance measured
    // O(mesh)-per-rebuild and per-dirty rebinning for nothing.)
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
    // Inserted point ids for every committed incision, retained so the GUI can
    // draw the complete cut history as connected line segments. m_openPairs is
    // only the latest cut's paired-point diagnostic; using it alone made the
    // visible crack shrink back to a few markers after each new event.
    std::vector<std::vector<int>> m_crackPointChains;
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
    // OPT-33: the non-manifold edges of m_chainAdj (list size >= 3 - a tear
    // seam's edges) in the map's EXACT incremental list order, mirrored to
    // d_nmOverride for the device walk's edge hop (the host march's
    // getTriangleInDirection rule: first entry that is not the current
    // triangle). Maintained incrementally alongside m_chainAdj;
    // m_nmDirty triggers the wholesale re-upload before the device march.
    // A list longer than NM_MAX_CANDS (8) sets m_nmOverflow -> permanent host
    // fallback (the device walk cannot represent it; the certified reference
    // must stay production).
    std::map<std::pair<int,int>, std::vector<int>> m_nmEdges;
    bool m_nmDirty = false;
    bool m_nmOverflow = false;

    // OPT-33: incremental non-manifold-edge bookkeeping for one edge (a,b in
    // sorted order). Called at EVERY m_chainAdj mutation site, immediately
    // after the list for that edge has been updated. Upserts or drops the
    // m_nmEdges record for the edge from the list's CURRENT size:
    //   size >= 3 (a tear-seam edge): store the exact list (the device walk's
    //     hop replays it in order); longer than NM_MAX_CANDS -> latch overflow
    //     (permanent host fallback) instead of truncating - a truncated record
    //     could make the walk pick a triangle the host would not.
    //   size < 3 (manifold or boundary): drop any record.
    // Always marks m_nmDirty so the next march invocation re-uploads
    // d_nmOverride wholesale.
    void chainAdjNote(int a, int b)
    {
        if (a > b) { const int t = a; a = b; b = t; }
        const auto it = m_chainAdj.find({a, b});
        const std::size_t n = (it != m_chainAdj.end()) ? it->second.size() : 0;
        if (n >= 3)
        {
            if (n > (std::size_t)TearingBuffers::NM_MAX_CANDS)
                m_nmOverflow = true;                       // host fallback latches; record left stale/dropped
            else
                m_nmEdges[{a, b}] = it->second;
        }
        else
            m_nmEdges.erase({a, b});
        m_nmDirty = true;
    }
    // OPT-23: the official pick's fixed-vertex triangle skip list, cached between
    // candidate frames (the per-fixed-vertex getTrianglesAroundVertex gather was
    // 13.9 ms per candidate frame at 80K). Rebuilt on a topology commit
    // (m_chainDirty) or a triangle-count change; the fixed set itself never
    // changes at runtime.
    std::vector<int> m_pickSkipFixed;
    std::size_t      m_pickSkipTriN  = (std::size_t)-1;
    bool             m_pickSkipBuilt = false;
    // OPT-26: true only while the device topology tables
    // (connectivity/neighbors/fan) are known to match the CURRENT container -
    // set by the commitGPUTopologyChange commit tails, cleared by every other
    // m_buffersAllocated=false site (incise/literal/X-junction tails, whose
    // SOFA-side topology change leaves the device tables stale). Gates the
    // phase-1 realloc's in-place grow path (growTearingBuffers) vs the full
    // free + realloc + O(mesh) re-upload.
    bool m_deviceTablesCurrent = false;

    // [OPT-P2g] set by splitAlongPathOnGPU immediately before its
    // commitGPUTopologyChange call IFF the commit-time device triangle diffs
    // were collected (launchDiffConnAppend at the two device copy-back sites;
    // the split-only verdict collects the post-split diff only). The commit
    // consumes it: with the flag it patches the container from the compact
    // change records (O(changed)) instead of downloading the full array;
    // without it (host-path commits, init/self-test commits, any diff fault)
    // the full download runs - the unchanged contract. Cleared by the commit.
    bool m_splitDiffCollected = false;

    // ---- PER-INSTANCE A/B VERIFY STATE (MULTI-INSTANCE FIX) ------------------
    // These were function-local / file-static counters and latches: ONE copy
    // per PROCESS, shared by every CudaTearingEngine instance. In a
    // multi-instance scene the first engine's windows closed and its latch
    // state leaked into the others - engines 8+ ran production paths whose
    // certification code had never executed for them (measured: the
    // stale-endpoints march bug - march steps=0, no tearing). Per instance
    // now; the env-gated latches are read once in the constructor (the same
    // one-time getenv the statics performed).
    bool m_pickHostLatch      = false;
    int  m_pickChecks         = 0;   // verified-equal pick count (the A/B window)
    bool m_endpointsHostLatch = false;
    int  m_endpointsChecks    = 0;   // verified-equal candidate count (the A/B window)
    bool m_stage11HostLatch   = false;
    int  m_stage11Checks      = 0;   // verified-equal tear count (the A/B window)

    // ---- [MULTI-INSTANCE FIX] the commit-time edge-splice table (OPT-32) -----
    // Was EdgeTableStatics<DataTypes>: per-INSTANTIATION statics = one copy per
    // process for every engine of the same DataTypes, so a second engine
    // spliced against the FIRST engine's table (measured: corrupted edge rows,
    // 2 splice MISMATCHes in the 45-engine scene - the "self-healing" claim in
    // the old comment did not hold). Plain members now; the commit/prewarm
    // bodies bind the same local names to them, so the code below unchanged.
    std::vector<unsigned long long> m_edgeKeys;        // ~0ull = never used; else last key (tombstones keep it)
    std::vector<int>                m_edgeFirstTri;    // first-seen triangle of the live pair
    std::vector<unsigned int>       m_edgeLiveStamp;   // 0 = never-used or tombstone
    std::vector<unsigned long long> m_edgeLkeys;       // scan-local dedup (per-commit emissions)
    std::vector<unsigned int>       m_edgeLstamp;      // commit epoch of the local entry
    std::vector<int>                m_edgeTriFirstEdge;// per-triangle first emitted edge position (-1)
    unsigned long long              m_edgeEpoch     = 0;
    bool                            m_edgeMainExact = false;   // main table == live pair set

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

    // Optional same-node components the GPU-topology path must keep consistent
    // (the CPU path relies on SOFA topology events; our path re-inits/remaps them
    // explicitly, by construction).
    sofa::component::solidmechanics::spring::TriangularBendingSprings<DataTypes>* m_bendSprings = nullptr;
    sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>* m_fixedConstraint = nullptr;
    void dampCoasters();

    // ---- LITERAL OFFICIAL SEMANTICS (literalOfficialSemantics=true) ----------
    // The verbatim port of the official InfinyTech3D TearingAlgorithms stages
    // 4-9 (TearingAlgorithms.inl) onto our GPU topology. Their
    // pathAdaptationObject and splitting are inlined inside
    // literalOfficialFracture so the exact SOFA container types bind; each
    // block carries their source line references. The quirks are preserved on
    // purpose (see the Data's documentation above).
    void literalOfficialFracture();   // their TearingAlgorithms::algoFracturePath (L135-417) + the post-tear bookkeeping our GPU FEM structurally needs
    bool literalComputeSegmentMeshIntersection(
        const Coord& Pa, sofa::Index indexA, const Coord& endPoint,
        bool& endPoint_inTriangle, sofa::Index& endPointTriangle,
        std::vector<sofa::Index>& edges_list, std::vector<double>& coordsEdge_list,
        const VecCoord& input_position,
        std::vector<sofa::Index>* crossedTris = nullptr);   // their computeSegmentMeshIntersection (L420-564); crossedTris = their triangle_list, the crossed-triangle sequence our stage 6 builds its chain from

    // Force every CudaVisualModel below this node to fully rebuild from the
    // CURRENT topology after a tear. CudaVisualModel's handleTopologyChange only
    // sets its rebuild flag on TRIANGLESREMOVED/QUADSREMOVED — TRIANGLESADDED is
    // not handled — so after a split whose degenerate cleanup removed nothing, the
    // visual's triangle list / velems / nbVertex go STALE and the render shows
    // garbage (stretched chaotic triangles in the cut region). An explicit rebuild
    // after every tear keeps the render consistent regardless of which events fired.
    void refreshVisuals();

    // [OPT-P2a] Fill the persistent flat-hash edge table (the per-instance
    // m_edge* members) EXACTLY at bwdInit, so the FIRST topology commit takes the
    // OPT-17b splice
    // (measured 1.8 ms at 80K, N=30) instead of the full re-derivation
    // (measured 27.3 ms mean-of-worst, 44% of the tear frame). The scan
    // reproduces the commit's full re-derivation byte-for-byte into a TEMP
    // array; the container's load-time d_edge uses a different edge convention
    // (same set, different order/orientation), so on a set-equal match the
    // tables are adopted AND d_edge is reordered to the commit-canonical
    // convention + the edge shells rebuilt. A true set mismatch leaves
    // everything untouched (first commit takes today's full path).
    void prewarmEdgeTableExact();

    // ---- GPU TOPOLOGY CHANGE (useGPUTopology=true) ----------------------------
    // The split-mode change executed on device: topoSplitKernel replicates
    // SplitAlongPath + InciseAlongEdgeList (corner triangles + Delaunay quads,
    // interior-crack-vertex duplication with the geometric side test) - the full
    // split chain on device (stage 12 -> adjacency rebuild -> stage 13).
    // Returns a STATUS, not a bool:
    //   0 = nothing was committed - the device is untouched, the CPU route for
    //       this tear may run (a guard tripped, the path assembly failed, or the
    //       stage-12 kernel errored before writing anything);
    //   1 = full tear committed (split + incise) - the CPU route must NOT run;
    //   2 = SPLIT-ONLY commit - the official KEEPS the split when the incise
    //       fails or is skipped (their `result > 0` gate + InciseAlongEdgeList
    //       returning false): the container holds the stage-12 state, no tear
    //       is counted, and the CPU route must NOT run (it would re-split).
    // ---- STAGE 11: THE SHARED HOST PATH ASSEMBLY (their pathAdaptationObject
    // + the two rmFirst/rmLastEdge "Temporary Fix" hacks) ----
    // Builds the split path from the two march legs. THE PRODUCTION PATH
    // BUILDER: splitAlongPathOnGPU calls this member, and so does the stage-11
    // self-test - the tested code is exactly the production code.
    //   legB/legC - the raw device march halves (crossing records with
    //               barycoef >= 0; the terminal record with barycoef < 0 carries
    //               edgeV0 = endPoint_inTriangle, edgeV1 = endPointTriangle).
    //   x         - the live positions (the leg-end barycoefs + hack centers).
    // Returns false on a guard failure (bad edge/triangle id, or a degenerate
    // <= 1-element path) - the caller aborts the split, as before.
    // rmFirstEdge/rmLastEdge mirror their flags (the new_edges erasures).
    bool assembleStage11Path(const typename DataTypes::VecCoord& x,
                             const std::vector<sofa::gpu::cuda::CrackStepGPU>& legB,
                             const std::vector<sofa::gpu::cuda::CrackStepGPU>& legC,
                             const float Pa[3], const float Pb[3], const float Pc[3],
                             int indexA,
                             std::vector<sofa::gpu::cuda::SplitPathElemGPU>& path,
                             bool& rmFirstEdge, bool& rmLastEdge);

    int splitAlongPathOnGPU();

    // ---- STAGE 13: THE SHARED DEVICE INCISE (their InciseAlongEdgeList) ----
    // THE PRODUCTION STAGE-13 RUNNER: splitAlongPathOnGPU calls this member on
    // every real tear, and the stage-13 dummy differential drives the SAME
    // member - the tested code is exactly the production code. It is the exact
    // production block: the caller applies the rmFirst/rmLastEdge erasures to
    // the chain pointer/count (their L306-309), then this member gates (their
    // `result > 0` proxy + the kernel's MAXCHAIN bound), launches
    // crackInciseKernel on the post-split mesh and reads the 4 counts back.
    //   chainBase        - the device chain, already erasure-offset
    //                      (d_splitChain + 3 for rmFirstEdge); layout
    //                      (v0, v1, flag) per pair, flag 0 valid / 1 graze;
    //                      the kernel reads only the nPairs parameter (no
    //                      header), so the offset skips the erased pair;
    //   effPairs         - the pair count after the erasures;
    //   numTriPost/numVtxPost - the POST-SPLIT mesh the incise reads (the new
    //                      vertices append at numVtxPost + j);
    //   tgtPos/tgtVel/tgtRest - the mstate device rows (held deviceWrite scope
    //                      ACROSS stages 12+13, exactly as production holds it);
    //   counts13         - out: [0]=numTriangles (invariant), [1]=new vertices,
    //                      [2]=0 ok / -1 fail / -2 graze, [3]=0;
    //   inciseRan        - out: true iff the kernel launched (ms >= 0).
    // Returns the kernel's wall ms (0.0 when the gate rejects - counts13 stays
    // {0,0,0,0} and inciseRan false, the production verdict-(b) semantics).
    double runIncise13OnDevice(const int* chainBase, int effPairs,
                               int numTriPost, int numVtxPost,
                               CudaVec3f* tgtPos, CudaVec3f* tgtVel, CudaVec3f* tgtRest,
                               int counts13[4], bool& inciseRan);
    // Shared CPU-side commit: downloads the new connectivity from sourceConn
    // (nullptr = d_connStage, the stage-13 output; the stage-12-only commit
    // passes d_triangleConnectivity), rewrites the container (d_triangle + d_edge
    // + nbPoints), rebuilds all cached adjacency via rebuildAdjacencyFast() (the
    // OPT-6 flat-hash rebuild; SOFA_TEARING_TOPO_FAST=0 restores initTopology()),
    // re-inits FEM + bending springs and refreshes the visual. vertexNewIndex
    // (nullable) is the removal-mode remap, used for the fixed-constraint's
    // index list.
    void commitGPUTopologyChange(int newNumTriangles, int newNumVertices,
                                 const int* vertexNewIndex,
                                 const int* sourceConn = nullptr);

    // STAGE 11 ON DEVICE: uploads the container's current edge array into
    // buffers.d_edgeOri and rebuilds the device orientation hash. An edge's
    // (e0,e1) is first-seen history the commit's edge splice preserves - not
    // re-derivable from the current triangle list - so the device table must
    // be refreshed whenever d_edge changes: before the first stage-11 device
    // path run and after every GPU commit. [OPT-P2b] suffixFrom >= 0 uploads
    // ONLY d_edge[suffixFrom..) (the splice keeps the prefix byte-identical);
    // the default -1 uploads the whole array (the contract for any non-splice
    // rewrite).
    void refreshDeviceEdgeTable(int suffixFrom = -1);

public:
    void handleEvent(sofa::core::objectmodel::Event* event) override;
};

} // namespace sofa::component::solidmechanics::fem::elastic
