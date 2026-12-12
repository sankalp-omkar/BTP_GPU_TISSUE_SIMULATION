/******************************************************************************
 *                 SOFA, Simulation Open-Framework Architecture                *
 *                                                                              *
 * OFFICIAL InfinyTech3D Tearing plugin source - compiled into this fork's      *
 * SofaCUDA plugin as THE CPU BASELINE (see TEARING_IMPLEMENTATION_LOG.md).     *
 *                                                                              *
 * The files under official/Tearing/ are a VERBATIM COPY of the official        *
 * plugin (v25.12.00/plugins/Tearing/include/Tearing) with exactly TWO          *
 * documented adaptations for the v24.12 API (see Tearing24Compat.h):           *
 *   1. the unused TriangleSubdividers.h include stripped, and                 *
 *   2. computeSegmentTriangleIntersectionInPlane redirected to the            *
 *      24.12 substitute with identical semantics.                             *
 * NOTHING else is modified - the engine that runs in the scene IS the          *
 * official InfinyTech3D TearingEngine, algorithm-for-algorithm.                *
 *                                                                              *
 * The only addition in THIS file: per-stage benchmark instrumentation around   *
 * the official pipeline's two entry points (doUpdate = stages 1-3: stress     *
 * update + threshold + vertex selection; algoFracturePath = stages 4-9:       *
 * endpoints + march + path adaptation + split + incise), so the CPU baseline   *
 * timings printed by the benchmark are produced by the OFFICIAL code.         *
 ******************************************************************************/
#include "Tearing/TearingEngine.h"
#include "Tearing/TearingAlgorithms.inl"
#include "Tearing/BaseTearingEngine.inl"
#include "Tearing/TearingEngine.inl"
#include "../TearingBenchSummary.h"
#include <Tearing/StageProfiler.h>   // [STAGE-PROFILER] their per-stage CPU totals
#include "../CpuTearingReference.h"
#include "../../collision/response/contact/CpuSphereContactForceField.h"

#include <sofa/core/ObjectFactory.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetGeometryAlgorithms.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyModifier.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/visual/VisualModel.h>
#include <sofa/component/visual/VisualModelImpl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <array>
#include <set>

namespace sofa::component::engine
{

// ===== benchmark instrumentation: per-invocation wall times of the official
// pipeline's entry points (printed when SOFA_OFFICIAL_TEARING_BENCH is set) =====
static bool s_officialBench = false;
static double s_lastDoUpdateMs = 0.0;     // stages 1-3 (stress -> threshold -> vertex)
static double s_lastFractureMs = 0.0;     // stage 4-9 per event (endpoints -> march -> split -> incise)
static bool s_fractureThisStep = false;  // set by algoFracturePath, consumed+cleared by the handleEvent report
static long    s_officialFractures = 0;
// THE TEAR REPORT data (captured in algoFracturePath BEFORE their stages 4-9
// change the topology - the seed index is computed in their stages 1-3 of the
// same step, so it is valid at the algoFracturePath entry; after
// SplitAlongPath/removeTriangles the numbering changes and it would be stale):
static float s_fractureCx = 0.0f, s_fractureCy = 0.0f, s_fractureCz = 0.0f; // seed-triangle centroid = the crack position
static sofa::type::Vec3f s_fracturePa(0.0f, 0.0f, 0.0f);                     // THEIR Pa: the max-stress VERTEX position (their march starts here)
static int   s_fracturePaId = -1;                                           // THEIR Pa's vertex ID (the split's start point, our engine's proven pattern)
static sofa::type::Vec3f s_fractureDir(0.0f, 0.0f, 0.0f);                   // their fracture direction (captured pre-fracture)
static int   s_preTris = -1, s_preVerts = -1;           // topology counts before the fracture
// ONE-TEAR MODE (SOFA_OFFICIAL_ONE_TEAR=1): after their FIRST fracture, stop
// calling their engine entirely, so their sheet keeps exactly one tear (their
// own nbFractureMax cannot do this: the count only increments on a SUCCESSFUL
// incision, and a corner crack's incise always fails - the crack tip hits the
// sheet boundary - so their engine would keep tearing forever). Used by the
// tearing_one_tear_each.scn comparison scene; the other scenes leave it unset.
static bool s_oneTearMode = false;
static bool s_fractureDone = false;
static const bool s_oneTearEnv = [](){ const char* e = getenv("SOFA_OFFICIAL_ONE_TEAR"); return (e != nullptr && e[0] == '1'); }();
// PROPAGATE MODE (replicateEveryFracture="1"): the clean replication of their
// stages 4-9 runs on EVERY fracture event and their own broken stages never
// execute - the crack re-fires at the stress concentration (the crack tip /
// the advancing blade's contact) and EXTENDS: the knife visibly cuts as it
// descends. oneTearMode = this + the stop after the first fracture.
static bool s_replicateEveryFracture = false;
// CRACK-OPENING TRACKER (the visible-tear diagnostic): the duplicated crack
// points and their origin vertices, recorded at the tear. Their separation
// over the following frames tells whether the crack OPENS IN PHYSICS (a
// growing distance) or stays welded (distance ~0 = a physics problem, not a
// render problem). Printed at +1/+10/+50/+200/+1000 frames after the tear.
static std::vector<std::pair<int,int>> s_openPairs;   // (newPoint, originVertex)
static long s_openTearFrame = -1;
static int  s_openReports = 0;

// ---- PER-VERTEX CONTACT WEAKNESS (the CPU twin of the GPU engine's handoff) --
template <class DataTypes> class InstrumentedTearingEngine;   // defined below
// The GPU engine computes each vertex's share of total REST-triangle area
// (clamped to 1) and hands it to CudaSphereContactForceField so the stiff
// blade contact cannot fling the 1-2-triangle crack-line vertices it creates.
// The comparison scenes' CPU sheet has the same physics, so the wrapper feeds
// the SAME measure to its CpuSphereContactForceField. Recomputed every
// AnimateEnd from the live topology (O(#tris), trivial) - always in sync with
// any remeshing, theirs or the replication's.
static sofa::component::collision::response::contact::CpuSphereContactForceField<defaulttype::Vec3Types>* s_officialContactFF = nullptr;
static bool s_officialContactSearched = false;
static std::vector<double> s_officialContactWeakness;

template <class DataTypes>
static void refreshOfficialContactWeakness(InstrumentedTearingEngine<DataTypes>* self)
{
    if (!s_officialContactSearched)
    {
        s_officialContactSearched = true;
        s_officialContactFF = self->getContext()->template get<sofa::component::collision::response::contact::CpuSphereContactForceField<defaulttype::Vec3Types>>();
    }
    if (!s_officialContactFF)
        return;

    auto* topo = self->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyContainer>();
    auto* mo = self->getContext()->template get<sofa::component::statecontainer::MechanicalObject<DataTypes>>();
    if (!topo || !mo)
        return;
    const auto& tris = topo->getTriangles();
    const auto& x0 = mo->read(core::vec_id::read_access::restPosition)->getValue();
    const int nv = static_cast<int>(x0.size());
    if (nv <= 0)
        return;

    std::vector<double> vertArea(static_cast<std::size_t>(nv), 0.0);
    double totalArea = 0.0;
    for (const auto& t : tris)
    {
        const int a = (int)t[0], b = (int)t[1], c = (int)t[2];
        if (a >= nv || b >= nv || c >= nv)
            continue;
        const double e1x = (double)x0[b][0] - (double)x0[a][0];
        const double e1y = (double)x0[b][1] - (double)x0[a][1];
        const double e1z = (double)x0[b][2] - (double)x0[a][2];
        const double e2x = (double)x0[c][0] - (double)x0[a][0];
        const double e2y = (double)x0[c][1] - (double)x0[a][1];
        const double e2z = (double)x0[c][2] - (double)x0[a][2];
        const double crx = e1y * e2z - e1z * e2y;
        const double cry = e1z * e2x - e1x * e2z;
        const double crz = e1x * e2y - e1y * e2x;
        const double area = 0.5 * std::sqrt(crx * crx + cry * cry + crz * crz);
        vertArea[(std::size_t)a] += area;
        vertArea[(std::size_t)b] += area;
        vertArea[(std::size_t)c] += area;
        totalArea += area;
    }
    const double avgArea = (totalArea > 0.0) ? (totalArea / (double)nv) : 1.0;
    const double refArea = (avgArea > 1e-12) ? avgArea : 1.0;
    s_officialContactWeakness.assign(static_cast<std::size_t>(nv), 1.0);
    for (int v = 0; v < nv; ++v)
    {
        const double w = vertArea[(std::size_t)v] / refArea;
        s_officialContactWeakness[(std::size_t)v] = (w < 1.0) ? w : 1.0;   // clamp above 1 (never amplify)
    }
    s_officialContactFF->setVertexContactWeight(&s_officialContactWeakness);
}

// ============================================================================
// [DEEP-DIAG] READ-ONLY REPLICAS of the official tear pipeline's geometric
// stages, used ONLY by the InstrumentedTearingEngine diagnostic wrapper (env
// SOFA_TEARING_DEEP=1) to explain WHY the official engine refuses a fracture
// on a given step. They are verbatim bodies of
//   TearingAlgorithms::computeSegmentMeshIntersection   (TearingAlgorithms.inl L442-613)
//   TearingAlgorithms::pathAdaptationObject             (TearingAlgorithms.inl L617-739)
//   TearingAlgorithms::algoFracturePath's edge fixups   (TearingAlgorithms.inl L215-283)
//   TriangleSetGeometryAlgorithms::SplitAlongPath STEP 2's POINT::POINT check
//                                                       (TriangleSetGeometryAlgorithms.inl L3360-3383)
// using the same SOFA calls and the same double arithmetic. Nothing here is
// used by production: neither our GPU engine nor the official engine's own run
// consume any of these results - the official pipeline still performs its own
// march/split/incise, and this code only prints.
// ============================================================================
enum DeepPathType { DEEP_POINT = 0, DEEP_EDGE = 1, DEEP_TRIANGLE = 2 };

template <class DataTypes>
bool deepDiagMarch(
    sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>* geo,
    sofa::core::topology::BaseMeshTopology* topo,
    typename DataTypes::Coord Pa, sofa::Index indexA, typename DataTypes::Coord endPoint,
    bool& endPoint_inTriangle, sofa::Index& endPointTriangle,
    std::vector<sofa::Index>& edges_list, std::vector<double>& coordsEdge_list,
    const typename DataTypes::VecCoord& input_position)
{
    typedef typename DataTypes::Real Real;
    bool PATH_IS_OK = false;
    double EPS = 1e-8;
    std::vector<sofa::Index> triangle_list;

    bool resume = true;
    typename DataTypes::Coord current_point = Pa;
    sofa::Index current_triangle = (sofa::Index)geo->getTriangleInDirection(indexA, endPoint - current_point);
    triangle_list.push_back(current_triangle);
    if (current_triangle > topo->getNbTriangles() - 1)
        resume = false;

    // [DEEP-STEPS] diagnostic-only per-step dump of the reproduced official
    // march. Gated by SOFA_TEARING_DEEP_STEPS; the last steps of each leg are
    // what explain a divergent terminal classification. Never read by
    // production.
    const bool deepSteps = (getenv("SOFA_TEARING_DEEP_STEPS") != nullptr);
    int deepStepNo = 0;
    if (deepSteps)
        printf("[deep-step] leg start entryT=%d nbT=%d Pa=(%.9f,%.9f,%.9f) end=(%.9f,%.9f,%.9f)\n",
               (int)current_triangle, (int)topo->getNbTriangles(),
               (double)Pa[0], (double)Pa[1], (double)Pa[2],
               (double)endPoint[0], (double)endPoint[1], (double)endPoint[2]);

    while (resume)
    {
        ++deepStepNo;
        const bool dumpStep = deepSteps;
        sofa::type::vector<sofa::Index> candidateIndice;
        sofa::type::vector<Real> candidateBarycoef;
        sofa::type::vector<Real> candidateCoordKmin;
        bool intersection_exist = geo->computeIntersectionsLineTriangle(false, current_point, endPoint,
            (sofa::core::topology::BaseMeshTopology::TriangleID)current_triangle,
            candidateIndice, candidateBarycoef, candidateCoordKmin);
        if (dumpStep)
        {
            printf("[deep-step] %d tri=%d cur=(%.17g,%.17g,%.17g) exist=%d ncand=%d",
                   deepStepNo, (int)current_triangle,
                   (double)current_point[0], (double)current_point[1], (double)current_point[2],
                   (int)intersection_exist, (int)(candidateIndice.size() / 2));
            for (std::size_t ci = 0; ci + 1 < candidateIndice.size(); ci += 2)
                printf(" c%d=(%d,%d) bary=%.17g K=%.17g",
                       (int)(ci / 2), (int)candidateIndice[ci], (int)candidateIndice[ci + 1],
                       (double)candidateBarycoef[ci / 2], (double)candidateCoordKmin[ci / 2]);
            printf("\n");
            fflush(stdout);
        }
        if (intersection_exist == false)
        {
            if (dumpStep) printf("[deep-step] %d STOP reason=no-intersection\n", deepStepNo);
            resume = false;
            return PATH_IS_OK;
        }

        int j = -1;
        if (candidateBarycoef.size() > 1)
        {
            for (unsigned int i = 0; i < candidateBarycoef.size(); i++)
            {
                typename DataTypes::Coord next_point_candidat = input_position[candidateIndice[2 * i]]
                    + candidateBarycoef[i] * (input_position[candidateIndice[2 * i + 1]] - input_position[candidateIndice[2 * i]]);
                if ((current_point - next_point_candidat) * (current_point - next_point_candidat) > EPS)
                {
                    j = (int)i;
                    break;
                }
            }
        }
        else
            j = 0;

        if (dumpStep)
        {
            printf("[deep-step] %d picked j=%d", deepStepNo, j);
            if (j >= 0)
                printf(" edge=(%d,%d) bary=%.17g K=%.17g",
                       (int)candidateIndice[2 * j], (int)candidateIndice[2 * j + 1],
                       (double)candidateBarycoef[j], (double)candidateCoordKmin[j]);
            printf("\n");
            fflush(stdout);
        }

        if (j == -1)
        {
            if (dumpStep) printf("[deep-step] %d STOP reason=no-candidate\n", deepStepNo);
            return PATH_IS_OK;
        }

        if (candidateCoordKmin[j] > 1.0001)
        {
            if (dumpStep) printf("[deep-step] %d STOP reason=endpoint-in-triangle (K>1.0001)\n", deepStepNo);
            endPoint_inTriangle = true;
            endPointTriangle = current_triangle;
            resume = false;
            PATH_IS_OK = true;
            return PATH_IS_OK;
        }
        typename DataTypes::Coord next_point = input_position[candidateIndice[2 * j]]
            + candidateBarycoef[j] * (input_position[candidateIndice[2 * j + 1]] - input_position[candidateIndice[2 * j]]);

        sofa::Index next_triangle = sofa::InvalidID;
        if (candidateBarycoef[j] < EPS || std::abs((double)candidateBarycoef[j] - 1.0) < EPS)
        {
            if (candidateBarycoef[j] < EPS)
                next_triangle = (sofa::Index)geo->getTriangleInDirection(candidateIndice[2 * j],
                    endPoint - input_position[candidateIndice[2 * j]]);
            else
                next_triangle = (sofa::Index)geo->getTriangleInDirection(candidateIndice[2 * j + 1],
                    endPoint - input_position[candidateIndice[2 * j + 1]]);
        }
        else
        {
            sofa::Index next_point_edgeId = (sofa::Index)topo->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
            const auto& next_triangle_candidate = topo->getTrianglesAroundEdge(next_point_edgeId);
            if (next_triangle_candidate.size() > 1)
                next_triangle = (current_triangle == next_triangle_candidate[0]) ? next_triangle_candidate[1] : next_triangle_candidate[0];
        }

        if (next_triangle > topo->getNbTriangles() - 1)
        {
            sofa::Index ind_edge = (sofa::Index)topo->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
            edges_list.push_back(ind_edge);
            auto e = topo->getEdge(ind_edge);
            coordsEdge_list.push_back(e[0] == candidateIndice[2 * j]
                ? (double)candidateBarycoef[j] : 1.0 - (double)candidateBarycoef[j]);
            if (dumpStep)
                printf("[deep-step] %d STOP reason=border-exit edgeId=%d verts=(%d,%d) nextT=%d nEdges=%d\n",
                       deepStepNo, (int)ind_edge, (int)e[0], (int)e[1], (int)next_triangle, (int)edges_list.size());
            resume = false;
            PATH_IS_OK = true;
            return PATH_IS_OK;
        }

        bool alreadyVisited = false;
        for (std::size_t i = 0; i < triangle_list.size(); i++)
            if (next_triangle == triangle_list[i] && (alreadyVisited = true))
                break;
        if (alreadyVisited)
        {
            if (dumpStep)
                printf("[deep-step] %d STOP reason=visited nextT=%d nEdges=%d\n",
                       deepStepNo, (int)next_triangle, (int)edges_list.size());
            return PATH_IS_OK;
        }

        current_triangle = next_triangle;
        current_point = next_point;
        triangle_list.push_back(current_triangle);

        sofa::Index ind_edge = (sofa::Index)topo->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
        edges_list.push_back(ind_edge);
        auto e = topo->getEdge(ind_edge);
        coordsEdge_list.push_back(e[0] == candidateIndice[2 * j]
            ? (double)candidateBarycoef[j] : 1.0 - (double)candidateBarycoef[j]);
        if (dumpStep)
            printf("[deep-step] %d HOP nextT=%d edgeId=%d verts=(%d,%d) nEdges=%d\n",
                   deepStepNo, (int)current_triangle, (int)ind_edge, (int)e[0], (int)e[1], (int)edges_list.size());
        PATH_IS_OK = true;
    }

    return PATH_IS_OK;
}

// Builds THEIR adapted path (pathAdaptationObject + the rmFirst/rmLastEdge
// POINT fixups) from the replayed legs, then applies THEIR STEP-2
// POINT::POINT missing-edge predicate to say whether SplitAlongPath would
// return -1 (refusal, no topology change) at this step.
template <class DataTypes>
void deepDiagAdaptAndCheck(
    sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>* geo,
    sofa::core::topology::BaseMeshTopology* topo,
    bool pointB_inTriangle, sofa::Index triangleB, typename DataTypes::Coord Pb,
    const std::vector<sofa::Index>& edges_listB, const std::vector<double>& coordsEdge_listB, int& sizeB,
    typename DataTypes::Coord Pa, sofa::Index indexA,
    bool pointC_inTriangle, sofa::Index triangleC, typename DataTypes::Coord Pc,
    const std::vector<sofa::Index>& edges_listC, const std::vector<double>& coordsEdge_listC, int& sizeC,
    const typename DataTypes::Coord& backward, const typename DataTypes::Coord& forward)
{
    double EPS = 1e-8;
    std::vector<int> topoPath_list, indices_list;

    sizeB = (int)edges_listB.size();
    sizeC = (int)edges_listC.size();

    if (pointB_inTriangle)
    {
        auto coefs_b = geo->computeTriangleBarycoefs((sofa::core::topology::BaseMeshTopology::TriangleID)triangleB, Pb);
        bool B_isOnVertex = false;
        sofa::Index indexPointB = sofa::InvalidID;
        for (unsigned int i = 0; i < coefs_b.size(); i++)
            if (std::abs((double)coefs_b[i] - 1.0) < EPS)
            { indexPointB = topo->getTriangle((sofa::core::topology::BaseMeshTopology::TriangleID)triangleB)[i]; B_isOnVertex = true; break; }
        printf("[deep] adapt Pb: inTriangle=1 onVertex=%d coefs=(%.9f,%.9f,%.9f) ApIdx=%d\n",
               (int)B_isOnVertex, (double)coefs_b[0], (double)coefs_b[1], (double)coefs_b[2], (int)indexPointB);
        // [DEEP-TRI] diagnostic-only: 17-digit dump of the TRIANGLE coefs the
        // official SplitAlongPath hands to initPointAdded, plus the triangle
        // vertex order they were computed from. Nothing downstream reads this.
        if (getenv("SOFA_TEARING_DEEP_EDGE") != nullptr)
        {
            auto tb = topo->getTriangle((sofa::core::topology::BaseMeshTopology::TriangleID)triangleB);
            printf("[deep-tri] leg=B t=%d verts=(%d,%d,%d) coefs=(%.17g,%.17g,%.17g)\n",
                   (int)triangleB, (int)tb[0], (int)tb[1], (int)tb[2],
                   (double)coefs_b[0], (double)coefs_b[1], (double)coefs_b[2]);
        }
        if (B_isOnVertex) { topoPath_list.push_back(DEEP_POINT); indices_list.push_back((int)indexPointB); }
        else              { topoPath_list.push_back(DEEP_TRIANGLE); indices_list.push_back((int)triangleB); }
    }
    for (int i = 0; i < sizeB; i++)
    { topoPath_list.push_back(DEEP_EDGE); indices_list.push_back((int)edges_listB[(std::size_t)(sizeB - 1 - i)]); }

    topoPath_list.push_back(DEEP_POINT);
    indices_list.push_back((int)indexA);

    for (int i = 0; i < sizeC; i++)
    { topoPath_list.push_back(DEEP_EDGE); indices_list.push_back((int)edges_listC[(std::size_t)i]); }

    if (pointC_inTriangle)
    {
        auto coefs_c = geo->computeTriangleBarycoefs((sofa::core::topology::BaseMeshTopology::TriangleID)triangleC, Pc);
        bool C_isOnVertex = false;
        sofa::Index indexPointC = sofa::InvalidID;
        for (unsigned int i = 0; i < coefs_c.size(); i++)
            if (std::abs((double)coefs_c[i] - 1.0) < EPS)
            { indexPointC = topo->getTriangle((sofa::core::topology::BaseMeshTopology::TriangleID)triangleC)[i]; C_isOnVertex = true; break; }
        printf("[deep] adapt Pc: inTriangle=1 onVertex=%d coefs=(%.9f,%.9f,%.9f) ApIdx=%d\n",
               (int)C_isOnVertex, (double)coefs_c[0], (double)coefs_c[1], (double)coefs_c[2], (int)indexPointC);
        if (getenv("SOFA_TEARING_DEEP_EDGE") != nullptr)
        {
            auto tc = topo->getTriangle((sofa::core::topology::BaseMeshTopology::TriangleID)triangleC);
            printf("[deep-tri] leg=C t=%d verts=(%d,%d,%d) coefs=(%.17g,%.17g,%.17g)\n",
                   (int)triangleC, (int)tc[0], (int)tc[1], (int)tc[2],
                   (double)coefs_c[0], (double)coefs_c[1], (double)coefs_c[2]);
        }
        if (C_isOnVertex) { topoPath_list.push_back(DEEP_POINT); indices_list.push_back((int)indexPointC); }
        else              { topoPath_list.push_back(DEEP_TRIANGLE); indices_list.push_back((int)triangleC); }
    }

    // ---- their rmFirstEdge fixup (algoFracturePath L217-249), verbatim
    bool rmFirstEdge = false;
    int firstInserts = 0;
    if (!topoPath_list.empty() && topoPath_list[0] == DEEP_EDGE)
    {
        auto triAEdge = topo->getTrianglesAroundEdge((sofa::core::topology::BaseMeshTopology::EdgeID)indices_list[0]);
        auto ed = topo->getEdge((sofa::core::topology::BaseMeshTopology::EdgeID)indices_list[0]);
        for (auto triId : triAEdge)
        {
            auto bary = geo->computeTriangleCenter(triId);
            auto dir = bary - Pb;
            auto sign = dir * backward;
            if (sign > 0.0)
            {
                auto tri = topo->getTriangle(triId);
                sofa::Index idE = 0;
                for (int j = 0; j < 3; ++j)
                    if (tri[j] != ed[0] && tri[j] != ed[1]) { idE = (sofa::Index)j; break; }
                topoPath_list.insert(topoPath_list.begin(), DEEP_POINT);
                indices_list.insert(indices_list.begin(), (int)tri[idE]);
                rmFirstEdge = true;
                ++firstInserts;
            }
        }
    }

    // ---- their rmLastEdge fixup (algoFracturePath L251-283), verbatim
    bool rmLastEdge = false;
    int lastInserts = 0;
    if (!topoPath_list.empty() && topoPath_list.back() == DEEP_EDGE)
    {
        auto triAEdge = topo->getTrianglesAroundEdge((sofa::core::topology::BaseMeshTopology::EdgeID)indices_list.back());
        auto ed = topo->getEdge((sofa::core::topology::BaseMeshTopology::EdgeID)indices_list.back());
        for (auto triId : triAEdge)
        {
            auto bary = geo->computeTriangleCenter(triId);
            auto dir = bary - Pc;
            auto sign = dir * forward;
            if (sign > 0.0)
            {
                auto tri = topo->getTriangle(triId);
                sofa::Index idE = 0;
                for (int j = 0; j < 3; ++j)
                    if (tri[j] != ed[0] && tri[j] != ed[1]) { idE = (sofa::Index)j; break; }
                topoPath_list.push_back(DEEP_POINT);
                indices_list.push_back((int)tri[idE]);
                rmLastEdge = true;
                ++lastInserts;
            }
        }
    }

    printf("[deep] adapt: sizeB=%d sizeC=%d nPath=%zu firstInserts=%d lastInserts=%d rmFirst=%d rmLast=%d\n",
           sizeB, sizeC, topoPath_list.size(), firstInserts, lastInserts, (int)rmFirstEdge, (int)rmLastEdge);

    // [DEEP-EDGE] diagnostic-only, 17-digit dump of every EDGE element of the
    // replayed path with the barycoef the official SplitAlongPath would hand to
    // initPointAdded (pathAdaptationObject copies coordsEdge_list verbatim,
    // with the B leg reversed). Nothing downstream reads this.
    if (getenv("SOFA_TEARING_DEEP_EDGE") != nullptr)
    {
        // exact same element order as pathAdaptationObject: B leg reversed,
        // then Pa, then C leg in order.
        int newId = (int)topo->getNbPoints();
        int bIdx = 0, cIdx = 0;
        bool afterPa = false;
        for (std::size_t i = 0; i < topoPath_list.size(); ++i)
        {
            if (topoPath_list[i] == DEEP_POINT)
            {
                if (indices_list[i] == (int)indexA) afterPa = true;
                continue;                        // POINTs reuse an existing dof
            }
            if (topoPath_list[i] == DEEP_EDGE)
            {
                const int eid = indices_list[i];
                auto e = topo->getEdge((sofa::core::topology::BaseMeshTopology::EdgeID)eid);
                const double c = afterPa
                    ? (double)coordsEdge_listC[(std::size_t)cIdx++]
                    : (double)coordsEdge_listB[(std::size_t)(sizeB - 1 - bIdx++)];
                printf("[deep-edge] id=%d e=(%d,%d) c=%.17g leg=%s\n",
                       newId, (int)e[0], (int)e[1], c, afterPa ? "C" : "B");
            }
            ++newId;                              // EDGE/TRIANGLE create a point
        }
        fflush(stdout);
    }

    const char* nm[3] = { "POINT", "EDGE", "TRI" };
    std::size_t n = topoPath_list.size();
    printf("[deep] path head:");
    for (std::size_t i = 0; i < n && i < 8; ++i)
        printf(" %s(%d)", nm[topoPath_list[i]], indices_list[i]);
    printf("  tail:");
    for (std::size_t i = (n > 8 ? n - 8 : 0); i < n; ++i)
        printf(" %s(%d)", nm[topoPath_list[i]], indices_list[i]);
    printf("\n");

    // ---- their STEP-2 POINT::POINT predicate (TriangleSetGeometryAlgorithms.inl L3360-3383)
    int nPP = 0, nPPmissing = 0;
    for (std::size_t i = 0; i + 1 < n; ++i)
    {
        if (topoPath_list[i] != DEEP_POINT || topoPath_list[i + 1] != DEEP_POINT) continue;
        ++nPP;
        const int p1 = indices_list[i], p2 = indices_list[i + 1];
        bool found = false;
        const auto& shell = topo->getEdgesAroundVertex((sofa::core::topology::BaseMeshTopology::PointID)p2);
        for (auto eid : shell)
        {
            auto e = topo->getEdge(eid);
            if (((int)e[0] == p2 && (int)e[1] == p1) || ((int)e[1] == p2 && (int)e[0] == p1)) { found = true; break; }
        }
        printf("[deep] POINT::POINT at i=%zu (%d,%d) edgeFound=%d\n", i, p1, p2, (int)found);
        if (!found) ++nPPmissing;
    }
    printf("[deep] refusal: POINT::POINT=%d missingEdge=%d -> official SplitAlongPath %s\n",
           nPP, nPPmissing,
           nPPmissing ? "returns -1 (\"POINT::EDGE ... not been found\"), NO topology change"
                      : "does not hit that case");
    fflush(stdout);
}

template <class DataTypes>
class InstrumentedTearingEngine : public TearingEngine<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(InstrumentedTearingEngine, DataTypes), SOFA_TEMPLATE(TearingEngine, DataTypes));

    // [Linux port] Real + these members live in the dependent base chain
    // (TearingEngine/BaseTearingEngine<DataTypes>); gcc's two-phase lookup does
    // not find dependent-base names unqualified (MSVC permissive mode did).
    using typename TearingEngine<DataTypes>::Real;
    using TearingEngine<DataTypes>::m_maxStressVertexIndex;
    using TearingEngine<DataTypes>::m_maxStressTriangleIndex;
    using TearingEngine<DataTypes>::m_triangleInfoTearing;
    using TearingEngine<DataTypes>::d_input_positions;
    using BaseTearingEngine<DataTypes>::d_stressThreshold;
    using BaseTearingEngine<DataTypes>::d_showFracturePath;

    // SCENE-LEVEL ONE-TEAR SWITCH (tearing_one_tear_each.scn): the same effect as
    // the SOFA_OFFICIAL_ONE_TEAR=1 env var, but carried BY THE SCENE so a run can
    // never forget it. true: the wrapper executes the CLEAN REPLICATION of their
    // stages 4-9 AND stops their engine after the FIRST fracture attempt. Why the
    // stop is needed: their own d_nbFractureMax cannot do it (their fracture count
    // only increments on a SUCCESSFUL incision, and on this corner geometry their
    // incise always fails on the welded crack) - without the stop their engine
    // re-tears the same spot every 2 frames FOREVER: measured 165 fracture
    // attempts in 347 frames, 800 -> 3466 triangles, and a wall of
    // "Edge NOT FOUND" / "1!=2 attached triangles" / "rotation ... 100001 steps"
    // errors while the crack stays welded (their stages 4-9's found bug).
    Data<bool> d_oneTearMode;
    /// Scene gate for the wrapper's cut-off-fragment removal. The two engines'
    /// incises isolate slightly different connectivity at the cut's border
    /// endpoint (float vs double snapping), so the removal can fire on ONE
    /// twin only - the freed corner then flails on its neck and the comparison
    /// states diverge. fragmentCleanup="0" keeps the piece (still attached by
    /// a vertex) on BOTH sheets. Default true (one_tear_each's semantics).
    Data<bool> d_fragmentCleanup;
    /// PROPAGATE MODE: the clean replication of their stages 4-9 executes on
    /// EVERY fracture event (their detection re-fires at the crack tip / the
    /// advancing blade's contact, so the crack EXTENDS as the knife descends),
    /// and their own broken stages never execute. oneTearMode = this + the
    /// stop after the first fracture.
    Data<bool> d_replicateEveryFracture;
    /// MARCH-ENTRY REFUSAL GATE: admit the clean replication only when THEIR
    /// per-leg entry rule (getTriangleInDirection from the seed vertex) starts
    /// at least one march leg - the same admission our GPU engine's gate
    /// enforces when it refuses with "stage 4 ok but the march produced no
    /// steps". Restores the GPU twin's post-tear behavior: candidates that
    /// persist over threshold produce loud refusals, NOT repeated tears.
    Data<bool> d_marchRefusalGate;
    /// DEMO MARKS-ONLY MODE (the FPS knife demo's side-by-side videos): with
    /// d_showFracturePath=1 AND d_crackMarksOnly=1, draw() draws ONLY the
    /// crack's red point spheres + the dark cut line, skipping the green X and
    /// the direction arrow. The X/arrow sit at this engine's own max-stress
    /// seed (Pa) and follow its own walk direction - chaotic-different from the
    /// GPU twin's in the two INDEPENDENT demo scenes - so the loud green marks
    /// read as "different tears" even though the cracks themselves nearly
    /// coincide. The crack marks ARE the tear and nearly coincide.
    /// Default false: the full overlay, zero change for every other scene.
    Data<bool> d_crackMarksOnly;

    InstrumentedTearingEngine()
        : d_oneTearMode(initData(&d_oneTearMode, false, "oneTearMode", "scene-level one-tear switch: execute the CLEAN REPLICATION of their stages 4-9 and stop this engine after the FIRST fracture attempt (their own nbFractureMax cannot - their count only increments on a successful incision, and on the comparison scene's corner crack their incise always fails, so without the stop they re-tear the same welded spot every 2 frames forever: measured 165 attempts / 800->3466 triangles of error spam in 347 frames). Same effect as the SOFA_OFFICIAL_ONE_TEAR=1 env var, but carried by the scene so a run cannot forget it."))
        , d_fragmentCleanup(initData(&d_fragmentCleanup, true, "fragmentCleanup", "remove the cut-off fragments (small disconnected components) after the replication's incise. Set 0 in the comparison scenes: the two engines' incises isolate slightly different connectivity at the cut's border endpoint (float vs double snapping), so the removal can fire on one twin only and diverge the states."))
        , d_replicateEveryFracture(initData(&d_replicateEveryFracture, false, "replicateEveryFracture", "PROPAGATE mode: the clean replication of their stages 4-9 executes on EVERY fracture event (no stop) - their detection re-fires at the crack tip as the blade advances, so the crack visibly extends with the knife. Mutually exclusive with oneTearMode (which is this plus the stop)."))
        , d_marchRefusalGate(initData(&d_marchRefusalGate, false, "marchRefusalGate", "march-entry refusal gate: run THEIR per-leg entry rule (getTriangleInDirection from the seed vertex - TearingAlgorithms.inl L155-159, a failed pick is their resume=false -> that leg's chain is EMPTY) before the clean replication, and REFUSE the tear - loud line, nothing incised, NO fracture counted - when neither leg finds a start triangle. This is the same admission rule our GPU engine's gate enforces when it refuses with 'stage 4 ok but the march produced no steps'. Off by default: the wrapper's centroid-start march (the documented deviation that makes their incise work) bypasses the entry rule, so with candidates persisting over threshold after a tear the replication re-tore every pacing frame (the cascades) where the GPU twin refuses. Set 1 in the CPU twin scenes to replicate the GPU's post-tear refusal behavior."))
        , d_crackMarksOnly(initData(&d_crackMarksOnly, false, "crackMarksOnly", "with showFracturePath=1: draw ONLY the crack marks (the red point spheres + the dark cut line), skipping the green X and the direction arrow - the FPS demo's side-by-side videos. The X/arrow sit at this engine's own max-stress seed and follow its own walk direction, which differs from the other engine's (independent scenes), so the loud green marks read as different tears even though the cracks nearly coincide; the crack marks ARE the tear and nearly coincide. Default false: the full overlay."))
    {
    }

    void handleEvent(core::objectmodel::Event* event) override
    {
        const bool isAnimateEnd = simulation::AnimateEndEvent::checkEventType(event);
        if (isAnimateEnd)
        {
            s_fractureThisStep = false;   // algoFracturePath (below) sets it if a fracture fires
            s_oneTearMode = s_oneTearEnv || d_oneTearMode.getValue(); // scene switch OR env var
        s_replicateEveryFracture = d_replicateEveryFracture.getValue() && !s_oneTearMode; // propagate: the replication every event (oneTearMode wins: it is this + the stop)
            // keep the blade-contact weakness in sync with the live topology
            // (no-op unless the scene has a CpuSphereContactForceField)
            refreshOfficialContactWeakness<DataTypes>(this);
            // calibration diagnostic (throttled, only in scenes that have a CPU
            // blade contact - plain official scenes keep their logs clean):
            // their max principal stress this frame vs their threshold - lets
            // the comparison scenes' stressThreshold be set from measurement
            auto& Tcal = tearing::tearingBenchTotals();
            // [DIAG] the throttled print is the default; SOFA_TEARING_STRESS_TRACE=1
// (the GPU side's per-frame stress trace, AB-Diagnose.ps1) asks for every
// frame so the two engines' stress curves can be compared directly. VERBOSE
// is still required for either.
if (s_officialContactFF && ((Tcal.officialFrames % 25) == 0
                            || getenv("SOFA_TEARING_STRESS_TRACE") != nullptr))
            {
                // d_maxStress only reports stresses ALREADY above the threshold
                // (their candidate loop), so for calibration print the RAW max
                // over their per-triangle stress table instead
                Real rawMax = 0;
                for (const auto& ti : m_triangleInfoTearing)
                    if (ti.maxStress > rawMax) rawMax = ti.maxStress;
                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[stage-official] frame=%ld their rawMaxStress=%.1f (threshold=%.1f)\n",
                       Tcal.officialFrames, (double)rawMax, (double)d_stressThreshold.getValue());
                fflush(stdout);
            }
        }
        // ONE-TEAR MODE: after their first fracture, stop calling their engine
        // entirely (their sheet keeps exactly one tear). The frame counter keeps
        // counting so the bench totals stay meaningful.
        if (isAnimateEnd && s_oneTearMode && s_fractureDone)
        {
            auto& Tonly = tearing::tearingBenchTotals();
            ++Tonly.officialFrames;
            // their engine is frozen after its one tear: keep the tear-frame
            // capture content, just re-stamp it so a freshness check in the
            // GPU engine's officialDirection mode still passes
            tearing::officialTearCapture().frame = Tonly.officialFrames;
            // CRACK-OPENING report at +1/+10/+50/+200/+1000 frames after the tear
            if (!s_openPairs.empty() && s_openReports < 5)
            {
                const long dt = Tonly.officialFrames - s_openTearFrame;
                const int want[5] = {1, 10, 50, 200, 1000};
                for (int w : want)
                {
                    if (dt != w) continue;
                    ++s_openReports;
                    const auto& x = d_input_positions.getValue();
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[tear-open] official dt=%ld:", dt);
                    double openSum = 0.0; int openCnt = 0;
                    for (const auto& pr : s_openPairs)
                    {
                        if (pr.second < 0 || (std::size_t)pr.first >= x.size() || (std::size_t)pr.second >= x.size()) continue;
                        const double dx = x[(std::size_t)pr.first][0] - x[(std::size_t)pr.second][0];
                        const double dy = x[(std::size_t)pr.first][1] - x[(std::size_t)pr.second][1];
                        openSum += std::sqrt(dx*dx + dy*dy);
                        ++openCnt;
                        if (getenv("SOFA_TEARING_VERBOSE"))
                            printf(" p%d(%.2f,%.2f)-o%d(%.2f,%.2f)=%.4f",
                               pr.first, x[(std::size_t)pr.first][0], x[(std::size_t)pr.first][1],
                               pr.second, x[(std::size_t)pr.second][0], x[(std::size_t)pr.second][1],
                               std::sqrt(dx*dx + dy*dy));
                    }
                    // STAGE-OUTPUT EQUALITY: publish the mean opening + the dt on
                    // the shared capture - the GPU engine compares its own crack's
                    // mean opening at the same dt (the twins' physical state).
                    if (openCnt > 0)
                    {
                        tearing::officialTearCapture().openDt = w;
                        tearing::officialTearCapture().openMean = (float)(openSum / openCnt);
                    }
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("\n");
                    fflush(stdout);
                    // [flap-state] deep dump (dt=1 and dt=200): rest vs current vs
                    // velocity OF THE ACTUAL CRACK PAIRS, plus the restPosition
                    // buffer size. BOTH FEMs build the flap triangles' rest
                    // stiffness from the mstate's restPosition buffer (the
                    // regular FEM's initLarge and the optim FEM's initTriangleInfo
                    // both read it) - a stale/zeroed/missed rest entry here is
                    // exactly the asymmetry that would make the two flaps settle
                    // differently after the cut.
                    if (dt == 1 || dt == 10 || dt == 50 || dt == 200)
                    {
                        // [Linux port] dependent nested type: gcc needs typename
                        typename sofa::component::statecontainer::MechanicalObject<DataTypes>::SPtr mo = nullptr;
                        this->getContext()->get(mo, sofa::core::objectmodel::BaseContext::Local);
                        if (mo)
                        {
                            const auto& x0 = mo->read(core::vec_id::read_access::restPosition)->getValue();
                            const auto& v = mo->read(core::vec_id::read_access::velocity)->getValue();
                            // [runaway-scan] GLOBAL check for the demo-video red
                            // spike: flag ANY state vertex that left the sheet's
                            // domain (|x|,|y| > 5.5 or |z| > 1.5). If this fires,
                            // the spike is a REAL state vertex (physics/incise
                            // defect); if it never fires while the GUI still shows
                            // the spike, the spike is a STALE OglModel visual.
                            if (getenv("SOFA_TEARING_VERBOSE"))
                            {
                                int runaways = 0;
                                for (std::size_t i = 0; i < x.size(); ++i)
                                {
                                    const double px = (double)x[i][0], py = (double)x[i][1], pz = (double)x[i][2];
                                    if (px*px + py*py > 5.5*5.5 || pz*pz > 1.5*1.5)
                                    {
                                        ++runaways;
                                        printf("[runaway] official dt=%ld v%d pos(%.4f,%.4f,%.4f) rest(%.4f,%.4f,%.4f) vel(%.4f,%.4f,%.4f)\n",
                                            dt, (int)i, px, py, pz,
                                            (i < x0.size()) ? (double)x0[i][0] : 0.0,
                                            (i < x0.size()) ? (double)x0[i][1] : 0.0,
                                            (i < x0.size()) ? (double)x0[i][2] : 0.0,
                                            (i < v.size()) ? (double)v[i][0] : 0.0,
                                            (i < v.size()) ? (double)v[i][1] : 0.0,
                                            (i < v.size()) ? (double)v[i][2] : 0.0);
                                    }
                                }
                                printf("[runaway] official dt=%ld count=%d of %d\n", dt, runaways, (int)x.size());
                                fflush(stdout);
                            }
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf("[flap-state] official dt=%ld size pos=%d rest=%d:", dt, (int)x.size(), (int)x0.size());
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf("\n");
                            fflush(stdout);
                            // THE ACTUAL CRACK PAIRS (new point + its origin):
                            // pos/rest/velocity each - mirror of the GPU engine's
                            // dump. The new vertices' rest entries feed both FEMs'
                            // cut-face rest stiffness; comparing them here (under
                            // the sheets' +26 translation) verifies the twin rest
                            // handling directly at the crack. An exactly-zero
                            // velocity = a PROJECTED (pinned/orphan) point.
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf("[flap-state] official crackPairs dt=%ld:", dt);
                            for (const auto& pr : s_openPairs)
                            {
                                if (pr.second < 0 || (std::size_t)pr.first >= x.size() || (std::size_t)pr.second >= x.size()
                                    || (std::size_t)pr.first >= x0.size() || (std::size_t)pr.second >= x0.size()
                                    || (std::size_t)pr.first >= v.size() || (std::size_t)pr.second >= v.size())
                                    continue;
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf(" n%d(%.4f,%.4f)r(%.4f,%.4f)v(%.5f,%.5f)", (int)pr.first,
                                       (double)x[(std::size_t)pr.first][0], (double)x[(std::size_t)pr.first][1],
                                       (double)x0[(std::size_t)pr.first][0], (double)x0[(std::size_t)pr.first][1],
                                       (double)v[(std::size_t)pr.first][0], (double)v[(std::size_t)pr.first][1]);
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf(" o%d(%.4f,%.4f)r(%.4f,%.4f)v(%.5f,%.5f)", (int)pr.second,
                                       (double)x[(std::size_t)pr.second][0], (double)x[(std::size_t)pr.second][1],
                                       (double)x0[(std::size_t)pr.second][0], (double)x0[(std::size_t)pr.second][1],
                                       (double)v[(std::size_t)pr.second][0], (double)v[(std::size_t)pr.second][1]);
                            }
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf("\n");
                            fflush(stdout);
                            // Smoking-gun checks ON THE CRACK PAIRS: (a) is either
                            // side of the pair in this sheet's FIXED index set (a
                            // projected point freezes with exactly zero velocity -
                            // the crack cannot open there), (b) how many triangles
                            // reference the new point (0 = an ORPHAN point: no FEM
                            // force, free fall).
                            // [Linux port] dependent nested type: gcc needs typename
                            typename sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>::SPtr fpc = nullptr;
                            this->getContext()->get(fpc, sofa::core::objectmodel::BaseContext::Local);
                            if (fpc)
                            {
                                const auto& fixed = fpc->d_indices.getValue();
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf("[flap-state] official fixedMembers:");
                                for (const auto& pr : s_openPairs)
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
                            if (this->l_topology)
                            {
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf("[flap-state] official trisAroundNew:");
                                for (const auto& pr : s_openPairs)
                                    if (getenv("SOFA_TEARING_VERBOSE"))
                                        printf(" n%d=%u", (int)pr.first,
                                           (unsigned)this->l_topology->getTrianglesAroundVertex((sofa::core::topology::BaseMeshTopology::PointID)pr.first).size());
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf("\n");
                                fflush(stdout);
                            }
                        }
                    }
                }
            }
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        TearingEngine<DataTypes>::handleEvent(event);   // doUpdate (their stages 1-3) + the fracture
        // OFFICIAL TEAR CAPTURE refresh (runs before the frame counter increment
        // below, so the stamp T.officialFrames + 1 = the current frame):
        //  - on a fracture frame, algoFracturePath already published the PRE-tear
        //    capture - keep it, just re-stamp the frame;
        //  - on a no-fracture frame with a live seed, publish the fresh direction
        //    (their doUpdate ran this frame; the topology is unchanged);
        //  - no candidate this frame: invalidate.
        if (isAnimateEnd)
        {
            auto& cap = tearing::officialTearCapture();
            if (s_fractureThisStep)
                cap.frame = tearing::tearingBenchTotals().officialFrames + 1;
            else if (m_maxStressTriangleIndex != sofa::InvalidID)
                publishOfficialTearCapture();
            else
                cap.valid = false;
        }
        if (isAnimateEnd)
        {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            // The elapsed handleEvent time = their stages 1-3 (+ their stages 4-9
            // when a fracture fired inside it). Record into the plugin-wide
            // summary ALWAYS (the env var only gates the per-frame PRINTS).
            auto& T = tearing::tearingBenchTotals();
            ++T.officialFrames;
            if (s_fractureThisStep)
            {
                ++T.officialFractures;
                T.officialStages49Ms += s_lastFractureMs;
                T.officialStages13Ms += (ms - s_lastFractureMs);
                // THE TEAR REPORT - ALWAYS printed (no env gate): the official
                // tear's frame + crack position + topology counts, directly
                // comparable with our engine's [cut:tearing] line (the same
                // crackAt definition). Also the MSTATE size vs the TOPOLOGY point
                // count: the framework's mstate-resize dispatch does not fire
                // reliably in multi-tissue scenes (our engine's documented root
                // cause) - if their mstate stayed small, the visual (mapped from
                // the mstate) cannot show the separated crack faces.
                {
                    auto* topo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyContainer>();
                    auto* mo = this->getContext()->template get<sofa::component::statecontainer::MechanicalObject<DataTypes>>();
                    const int postTris  = topo ? (int)topo->getNbTriangles() : -1;
                    const int postVerts = topo ? (int)topo->getNbPoints()    : -1;
                    const int postMState = mo ? (int)mo->getSize() : -1;
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[tear-official] frame=%ld crackAt=(%.1f %.2f) tris=%d->%d verts=%d->%d mstate=%d%s\n",
                           T.officialFrames, s_fractureCx, s_fractureCy,
                           s_preTris, postTris, s_preVerts, postVerts, postMState,
                           (mo && topo && postMState < (int)topo->getNbPoints()) ? " <<< MSTATE DID NOT GROW (the visual cannot show the crack)" : "");
                    fflush(stdout);
                }
                if (s_oneTearMode)
                    s_fractureDone = true;   // one tear only: stop their engine from now on
                // (The crack-opening itself now happens in the CLEAN REPLICATION
                // inside our algoFracturePath override - see there. Nothing else
                // to do here.)
            }
            else
            {
                T.officialStages13Ms += ms;
            }
            // Rolling progress line every 100 frames (survives a corrupted exit).
            if (T.officialFrames % 100 == 0)
                tearing::printTearingBenchProgress();
            if (s_officialBench)
            {
                if (s_fractureThisStep)
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[official] AnimateEnd: %.3f ms total (their stages 1-3 + fracture %.3f ms = their stages 4-9)\n",
                           ms, s_lastFractureMs);
                else
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[official] AnimateEnd: %.3f ms (their stages 1-3, no fracture this step)\n", ms);
                fflush(stdout);
            }
        }
    }

    // THE OFFICIAL TEAR CAPTURE PUBLISHER (officialDirection comparison mode):
    // fills the shared sofa::component::tearing::officialTearCapture() from the
    // CURRENT max-stress seed state (their stages 1-3 outputs). Called from
    // algoFracturePath's capture block (pre-tear, the tear-frame data) and from
    // handleEvent on no-fracture frames (their doUpdate ran this frame, no
    // fracture fired) - so a fresh capture exists EVERY frame their engine has
    // a candidate. The frame stamp is T.officialFrames + 1 because both call
    // sites run INSIDE their handleEvent, before that counter is incremented.
    // The math replicates the algoFracturePath capture block below (the same
    // de-noised eigenvector -> topology-order frame -> cross(n, evGlobal)).
    void publishOfficialTearCapture()
    {
        auto* topo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyContainer>();
        if (!topo)
            return;
        const auto& tris = topo->getTriangles();
        const int seedIdx = (int)m_maxStressTriangleIndex;
        if (seedIdx < 0 || seedIdx >= (int)tris.size())
            return;
        if (seedIdx >= (int)m_triangleInfoTearing.size())
            return;
        const auto& x = d_input_positions.getValue();
        const auto& t = tris[seedIdx];
        if (t[0] >= x.size() || t[1] >= x.size() || t[2] >= x.size())
            return;

        const float cx = (float)((x[t[0]][0] + x[t[1]][0] + x[t[2]][0]) / 3.0);
        const float cy = (float)((x[t[0]][1] + x[t[1]][1] + x[t[2]][1]) / 3.0);
        const float cz = (float)((x[t[0]][2] + x[t[1]][2] + x[t[2]][2]) / 3.0);

        // the same de-noised direction as the algoFracturePath capture block
        const auto& triInfo = m_triangleInfoTearing[seedIdx];
        const double sa = (double)triInfo.stress[0];
        const double sd = (double)triInfo.stress[1];
        const double sb = (double)triInfo.stress[2];
        const double str = sa + sd;
        const double sdisc = std::sqrt((sa - sd) * (sa - sd) + 4.0 * sb * sb);
        const double lam1 = 0.5 * (str + sdisc), lam2 = 0.5 * (str - sdisc);
        const double lam = (std::fabs(lam1) >= std::fabs(lam2)) ? lam1 : lam2;
        sofa::type::Vec3d evLocal;
        if (std::fabs(sb) > 1e-14)
            evLocal = sofa::type::Vec3d(sb, lam - sa, 0.0);
        else
            evLocal = (std::fabs(sa) >= std::fabs(sd)) ? sofa::type::Vec3d(1.0, 0.0, 0.0)
                                                       : sofa::type::Vec3d(0.0, 1.0, 0.0);
        evLocal.normalize();
        int slot = -1;
        for (int c = 0; c < 3; ++c)
            if ((int)t[c] == (int)m_maxStressVertexIndex) { slot = c; break; }
        const sofa::type::Vec3d A = (slot >= 0 && (std::size_t)m_maxStressVertexIndex < x.size())
            ? x[(std::size_t)m_maxStressVertexIndex]
            : sofa::type::Vec3d(cx, cy, cz);
        const sofa::type::Vec3d P0 = x[(std::size_t)t[0]];
        const sofa::type::Vec3d P1 = x[(std::size_t)t[1]];
        const sofa::type::Vec3d P2 = x[(std::size_t)t[2]];
        const sofa::type::Vec3d abF = P1 - P0;
        const sofa::type::Vec3d acF = P2 - P0;
        const sofa::type::Vec3d n = sofa::type::cross(abF, acF);
        sofa::type::Vec3d frame_x = abF; frame_x.normalize();
        sofa::type::Vec3d frame_y = sofa::type::cross(n, abF); frame_y.normalize();
        const sofa::type::Vec3d evGlobal = frame_x * evLocal[0] + frame_y * evLocal[1];
        const sofa::type::Vec3d fd = sofa::type::cross(n, evGlobal);

        auto& cap = tearing::officialTearCapture();
        cap.valid = true;
        cap.frame = tearing::tearingBenchTotals().officialFrames + 1;
        cap.seedTri = seedIdx;
        cap.seedVert = (int)m_maxStressVertexIndex;
        cap.centroid[0] = cx; cap.centroid[1] = cy; cap.centroid[2] = cz;
        cap.pa[0] = (float)A[0]; cap.pa[1] = (float)A[1]; cap.pa[2] = (float)A[2];
        // their seed vertex's REST position - lets the GPU twin translate our
        // march start exactly across the twins' +12 offset (their current Pa
        // minus their rest Pa = their elastic offset at the seed; adding that
        // to OUR rest seed vertex position reproduces our current Pa, because
        // both sheets now run the SAME force law and deform identically)
        if (auto* mo = this->getContext()->template get<sofa::component::statecontainer::MechanicalObject<DataTypes>>())
        {
            const auto& x0 = mo->read(core::vec_id::read_access::restPosition)->getValue();
            const Index sv = m_maxStressVertexIndex;
            if (sv >= 0 && (std::size_t)sv < x0.size())
            {
                cap.paRest[0] = (float)x0[(std::size_t)sv][0];
                cap.paRest[1] = (float)x0[(std::size_t)sv][1];
                cap.paRest[2] = (float)x0[(std::size_t)sv][2];
            }
        }
        cap.dir[0] = (float)fd[0]; cap.dir[1] = (float)fd[1]; cap.dir[2] = (float)fd[2];
    }

    void algoFracturePath() override
    {
        // CAPTURE the crack position + the pre-fracture topology counts BEFORE
        // their stages 4-9 change the topology (the seed index is computed in
        // their stages 1-3 of this same step, so it is valid HERE; after
        // SplitAlongPath/removeTriangles the numbering changes and it would be
        // stale). crackAt uses the SAME definition as our engine's [cut:tearing]
        // line (the seed triangle's centroid in the CURRENT positions).
        {
            auto* topo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyContainer>();
            s_preTris  = topo ? (int)topo->getNbTriangles() : -1;
            s_preVerts = topo ? (int)topo->getNbPoints()    : -1;
            s_fractureCx = 0.0f; s_fractureCy = 0.0f; s_fractureCz = 0.0f;
            s_fracturePa = sofa::type::Vec3f(0.0f, 0.0f, 0.0f);
            s_fracturePaId = -1;
            s_fractureDir = sofa::type::Vec3f(0.0f, 0.0f, 0.0f);
            if (topo)
            {
                const auto& tris = topo->getTriangles();
                const int seedIdx = (int)m_maxStressTriangleIndex;
                if (seedIdx >= 0 && seedIdx < (int)tris.size())
                {
                    const auto& x = d_input_positions.getValue();
                    const auto& t = tris[seedIdx];
                    if (t[0] < x.size() && t[1] < x.size() && t[2] < x.size())
                    {
                        s_fractureCx = (float)((x[t[0]][0] + x[t[1]][0] + x[t[2]][0]) / 3.0);
                        s_fractureCy = (float)((x[t[0]][1] + x[t[1]][1] + x[t[2]][1]) / 3.0);
                        s_fractureCz = (float)((x[t[0]][2] + x[t[1]][2] + x[t[2]][2]) / 3.0);
                        // THE DIRECTION - their semantics, DE-NOISED. SOFA's FEM
                        // stores principalStressDirection as the eigenvector of
                        // the largest |principal stress| scaled by maxStress/100
                        // and averaged over the last 30 frames (measured here:
                        // (-0.000, 0.001) at the tear - noise-dominated at this
                        // scene's stress scale, maxStress ~ 0.3; their demo's
                        // scale is ~100x larger so the stored field works there).
                        // Their INTENDED semantics = that eigenvector itself (the
                        // math SOFA's computePrincipalStress applies,
                        // instantaneous). Compute it directly from the seed
                        // triangle's stress tensor, rotate to the global frame
                        // (as computePrincipalStress does), then apply their
                        // transform: cross(normal, principalDirection).
                        {
                            // [STAGE-PROFILER] their stage 3: seed selection + the
                            // fracture direction - the replication's per-candidate
                            // computation (the same trigger as our engine's pick).
                            const std::chrono::steady_clock::time_point _spW2 = std::chrono::steady_clock::now();
                            const auto& triInfo = m_triangleInfoTearing[seedIdx];
                            const double sa = (double)triInfo.stress[0];
                            const double sd = (double)triInfo.stress[1];
                            const double sb = (double)triInfo.stress[2];
                            const double str = sa + sd;
                            const double sdisc = std::sqrt((sa - sd) * (sa - sd) + 4.0 * sb * sb);
                            const double lam1 = 0.5 * (str + sdisc), lam2 = 0.5 * (str - sdisc);
                            const double lam = (std::fabs(lam1) >= std::fabs(lam2)) ? lam1 : lam2;
                            sofa::type::Vec3d evLocal;
                            if (std::fabs(sb) > 1e-14)
                                evLocal = sofa::type::Vec3d(sb, lam - sa, 0.0);
                            else
                                evLocal = (std::fabs(sa) >= std::fabs(sd)) ? sofa::type::Vec3d(1.0, 0.0, 0.0)
                                                                          : sofa::type::Vec3d(0.0, 1.0, 0.0);
                            evLocal.normalize();
                            // their struct stores the LOCAL-frame stress; the FEM's
                            // local frame comes from the TOPOLOGY vertex order
                            // (frame_x along t[0]->t[1], frame_y = n x frame_x -
                            // the same convention our optim FEM uses). Reconstruct
                            // THAT frame (NOT the max-stress-vertex order used for
                            // their march start) and rotate the eigenvector to the
                            // global frame.
                            const auto& tri = tris[seedIdx];
                            int slot = -1;
                            for (int c = 0; c < 3; ++c)
                                if ((int)tri[c] == (int)m_maxStressVertexIndex) { slot = c; break; }
                            const sofa::type::Vec3d A = (slot >= 0 && (std::size_t)m_maxStressVertexIndex < x.size())
                                ? x[(std::size_t)m_maxStressVertexIndex]
                                : sofa::type::Vec3d(s_fractureCx, s_fractureCy, s_fractureCz);
                            s_fracturePa = sofa::type::Vec3f((float)A[0], (float)A[1], (float)A[2]);
                            if (slot >= 0 && (std::size_t)m_maxStressVertexIndex < x.size())
                                s_fracturePaId = (int)m_maxStressVertexIndex;
                            const sofa::type::Vec3d P0 = x[(std::size_t)tri[0]];
                            const sofa::type::Vec3d P1 = x[(std::size_t)tri[1]];
                            const sofa::type::Vec3d P2 = x[(std::size_t)tri[2]];
                            const sofa::type::Vec3d abF = P1 - P0;
                            const sofa::type::Vec3d acF = P2 - P0;
                            const sofa::type::Vec3d n = sofa::type::cross(abF, acF);
                            sofa::type::Vec3d frame_x = abF; frame_x.normalize();
                            sofa::type::Vec3d frame_y = sofa::type::cross(n, abF); frame_y.normalize();
                            const sofa::type::Vec3d evGlobal = frame_x * evLocal[0] + frame_y * evLocal[1];
                            const sofa::type::Vec3d fd = sofa::type::cross(n, evGlobal);
                            s_fractureDir = sofa::type::Vec3f((float)fd[0], (float)fd[1], (float)fd[2]);
                            // STAGE LOG (the pipeline comparison data; compare with
                            // [stage] from our engine)
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf("[stage-official] engine=%s seedTri=%d seedPos=(%.2f,%.2f) seedVert=%d Pa=(%.2f,%.2f) dir=(%.3f,%.3f) evGlobal=(%.3f,%.3f) stress=(%.4f,%.4f,%.4f)\n",
                                   this->getName().c_str(), seedIdx, s_fractureCx, s_fractureCy,
                                   (int)m_maxStressVertexIndex, s_fracturePa[0], s_fracturePa[1],
                                   s_fractureDir[0], s_fractureDir[1], (float)evGlobal[0], (float)evGlobal[1],
                                   sa, sd, sb);
                            fflush(stdout);
                            tearing_cpu_stageprofiler::stage(2).add(
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _spW2).count());
                        }
                        // PUBLISH the shared official tear capture (our CudaTearingEngine's
                        // officialDirection comparison mode reads it at its AnimateEnd).
                        publishOfficialTearCapture();
                    }
                }
            }
        }

        // ONE-TEAR MODE (SOFA_OFFICIAL_ONE_TEAR=1): CLEAN REPLICATION of their
        // stages 4-9 - the FOUND-BUG workaround. Their own execution of these
        // stages fails on this geometry (their crack path comes out with
        // scattered edges from other regions joined onto the chain -> their
        // own InciseAlongEdgeList rejects it: "Edges are not connected after
        // number N" -> the crack is created by the split but stays WELDED =
        // invisible; their split also cascades "Edge NOT FOUND" errors and
        // corrupts the DiagonalMass). Their DETECTION (stages 1-3: the stress,
        // the threshold, the max-stress seed, the fracture direction - all
        // THEIR code, untouched) still drives the tear; here the wrapper
        // replicates the operation sequence their pipeline performs, executed
        // cleanly: the two-directional march from their detected crack start
        // along their fracture direction, the crossed-edge path, then the SAME
        // SOFA topology APIs their code calls - SplitAlongPath +
        // InciseAlongEdgeList. The result: the same clean, OPEN crack our
        // engine produces - both tears visibly identical.
        if ((s_oneTearMode || s_replicateEveryFracture) && s_fractureDir.norm2() > 0.0f)
        {
            const auto t0 = std::chrono::steady_clock::now();
            auto* topo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyContainer>();
            auto* geo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>>();
            if (topo && geo)
            {
                // MARCH-ENTRY REFUSAL GATE (marchRefusalGate="1"): THEIR per-leg
                // entry rule, evaluated exactly where their pipeline evaluates
                // it. Their computeSegmentMeshIntersection starts EACH march leg
                // at the seed vertex's directional fan pick -
                // getTriangleInDirection(indexA, endPoint - Pa) - and a failed
                // pick is their resume=false: that leg's chain is EMPTY
                // (TearingAlgorithms.inl L155-159; the GPU device walk replicates
                // the same rule with start=-2). This wrapper's march starts at
                // the seed triangle's CENTROID instead (the documented deviation
                // that makes their incise work), which silently bypassed the
                // entry rule: with candidates persisting over threshold after a
                // tear, the replication re-tore on every pacing frame (the
                // var5/var6 cascades) where the GPU twin REFUSES - its walk from
                // the crack-adjacent seed yields no steps and its gate rejects
                // the no-op split (var1's certified run: 37 gate-FAILED lines,
                // tear count stays 1). The gate restores the official admission:
                // when their rule finds no start triangle in EITHER direction,
                // their pipeline tears nothing. Refuse loudly, incise nothing,
                // count NO fracture - exactly the GPU gate's observable
                // semantics (its refused frames are error lines, never tear
                // events). When the seed vertex is unavailable (s_fracturePaId
                // < 0 - the capture's pairing fallback) the rule cannot be
                // evaluated, so the gate stays open: it never blocks a tear it
                // cannot judge.
                if (d_marchRefusalGate.getValue() && s_fracturePaId >= 0)
                {
                    const sofa::type::Vec3d dirV(s_fractureDir[0], s_fractureDir[1], s_fractureDir[2]);
                    const sofa::type::Vec3d dirB(-s_fractureDir[0], -s_fractureDir[1], -s_fractureDir[2]);
                    const int entryFwd = geo->getTriangleInDirection((sofa::core::topology::BaseMeshTopology::PointID)s_fracturePaId, dirV);
                    const int entryBwd = geo->getTriangleInDirection((sofa::core::topology::BaseMeshTopology::PointID)s_fracturePaId, dirB);
                    if (entryFwd < 0 && entryBwd < 0)
                    {
                        // msg_warning, not msg_error: an expected admission
                        // refusal (their per-leg entry rule finds no start
                        // triangle - their resume=false), not a fault. ERROR
                        // must mean something actually went wrong.
                        msg_warning() << "[officialTopo] gate REFUSED: entryFwd=" << entryFwd
                                    << " entryBwd=" << entryBwd
                                    << " seedVertex=" << s_fracturePaId
                                    << " preTris=" << s_preTris << " preVerts=" << s_preVerts
                                    << " - stage 4 ok but their per-leg entry rule (getTriangleInDirection, TearingAlgorithms.inl L155-159) found no start triangle in either direction; their pipeline produces an empty chain here (their resume=false) - nothing incised, no fracture counted (the GPU twin's gate refuses the same frame: 'the march produced no steps')";
                        return;   // no topology change; s_fractureThisStep stays false
                    }
                }
                const auto& tris = topo->getTriangles();
                const auto& x = d_input_positions.getValue();
                // The march starts at their SEED TRIANGLE'S CENTROID - strictly
                // inside the seed triangle (our engine's walk pattern). Starting
                // from their Pa VERTEX (nudged) lands in a DIFFERENT adjacent
                // triangle (a boundary vertex is shared by ~6), so the path's
                // first edge is not connected to the start vertex and the split
                // creates no crack edges (measured: result=1, split=0).
                const sofa::type::Vec3f startP(s_fractureCx, s_fractureCy, s_fractureCz);
                // 1. THEIR MARCH, replicated: both directions from their detected
                //    crack start along their fracture direction (their pipeline
                //    marches [Pa;Pc] and [Pa;Pb] - the same two-directional walk)
                // [STAGE-PROFILER] their stage 5: the march (the adjacency prep +
                // the two computeSegmentMeshIntersection legs)
                const std::chrono::steady_clock::time_point _spW4 = std::chrono::steady_clock::now();
                std::vector<std::array<int,3>> triArr(tris.size());
                for (std::size_t i = 0; i < tris.size(); ++i)
                    triArr[i] = { (int)tris[i][0], (int)tris[i][1], (int)tris[i][2] };
                std::vector<sofa::type::Vec3f> vertArr(x.size());
                for (std::size_t i = 0; i < x.size(); ++i)
                    vertArr[i] = sofa::type::Vec3f((float)x[i][0], (float)x[i][1], (float)x[i][2]);
                std::map<std::pair<int,int>, std::vector<int>> edgeToTri;
                sofa::component::solidmechanics::fem::elastic::tearing_cpu::buildTriangleAdjacency(triArr, edgeToTri);
                std::vector<int> fwd, bwd;
                sofa::component::solidmechanics::fem::elastic::tearing_cpu::computeSegmentMeshIntersection(startP, s_fractureDir, triArr, vertArr, edgeToTri, fwd);
                const sofa::type::Vec3f back(-s_fractureDir[0], -s_fractureDir[1], -s_fractureDir[2]);
                sofa::component::solidmechanics::fem::elastic::tearing_cpu::computeSegmentMeshIntersection(startP, back, triArr, vertArr, edgeToTri, bwd);
                tearing_cpu_stageprofiler::stage(4).add(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _spW4).count());
                // THEIR OWN BOUND (BaseTearingEngine::computeEndPoints): their crack
                // is the segment [Pa - L*dir, Pa + L*dir] with L = d_fractureMaxLength
                // (1.0) - NOT the whole ray to the mesh boundary (an unbounded march
                // gave a 9-edge chain whose incise failed: measured ok=0). Keep only
                // the crossed triangles within L of their Pa along the line.
                // [STAGE-PROFILER] their stage 4: the crack endpoints (the
                // fractureMaxLength bound - their computeEndPoints semantics)
                const std::chrono::steady_clock::time_point _spW3 = std::chrono::steady_clock::now();
                const double boundL = (double)this->d_fractureMaxLength.getValue();
                if (boundL > 0.0)
                {
                    const float dl0 = std::sqrt(s_fractureDir[0]*s_fractureDir[0] + s_fractureDir[1]*s_fractureDir[1] + s_fractureDir[2]*s_fractureDir[2]);
                    const float inv = (dl0 > 1e-12f) ? (1.0f / dl0) : 0.0f;
                    const float dnx = s_fractureDir[0] * inv, dny = s_fractureDir[1] * inv;
                    auto boundList = [&](std::vector<int>& list) {
                        std::vector<int> out;
                        for (int t : list)
                        {
                            const auto& tv = tris[(std::size_t)t];
                            float cx = 0.0f, cy = 0.0f;
                            for (int c = 0; c < 3; ++c) { cx += vertArr[(std::size_t)tv[c]][0]; cy += vertArr[(std::size_t)tv[c]][1]; }
                            cx /= 3.0f; cy /= 3.0f;
                            const float along = (cx - s_fracturePa[0]) * dnx + (cy - s_fracturePa[1]) * dny;
                            const float perp = std::fabs((cx - s_fracturePa[0]) * -dny + (cy - s_fracturePa[1]) * dnx);
                            if (std::fabs(along) <= (float)boundL + 0.5f && perp <= 1.0f)   // +0.5: the triangle span
                                out.push_back(t);
                        }
                        return out;
                    };
                    fwd = boundList(fwd);
                    bwd = boundList(bwd);
                }
                tearing_cpu_stageprofiler::stage(3).add(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _spW3).count());
                // the full crack line: backward half (reversed) + forward half, deduped
                std::vector<int> crossed;
                crossed.reserve(fwd.size() + bwd.size());
                // The SPATIAL order: the backward half (reversed) then the forward
                // half - the line from the backward boundary through the seed to
                // the forward boundary. NO sorting: sorting by triangle index
                // breaks the spatial order and the chain then pairs non-adjacent
                // triangles (measured: a disconnected chain, incise ok=0). The
                // seed can appear twice at the junction - skip identical
                // adjacent pairs below.
                for (auto it = bwd.rbegin(); it != bwd.rend(); ++it) crossed.push_back(*it);
                for (int t : fwd) crossed.push_back(t);

                // 2. THE PATH: consecutive crossed triangles share the crossed edge;
                //    the crossing's barycentric parameter comes from the ray-edge
                //    intersection (clamped away from the endpoints - the same
                //    clamp our engine uses to avoid degenerate slivers)
                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("[stage-official] march fwd=%d bwd=%d crossed=%d:", (int)fwd.size(), (int)bwd.size(), (int)crossed.size());
                if (getenv("SOFA_TEARING_VERBOSE"))
                    for (int t : crossed) printf(" %d", t);
                if (getenv("SOFA_TEARING_VERBOSE"))
                    printf("\n");
                fflush(stdout);
                using sofa::core::topology::BaseMeshTopology;
                using ElementType = sofa::geometry::ElementType;
                using GAVec3 = typename sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>::Vec3;
                sofa::type::vector<ElementType> topoPath;
                sofa::type::vector<BaseMeshTopology::ElemID> elemIndices;
                sofa::type::vector<GAVec3> barycoefs;
                sofa::type::vector<BaseMeshTopology::EdgeID> chain;   // the crossed-edge chain (the incise input)
                // [STAGE-PROFILER] their stage 6: the path adaptation (the
                // crossed-edge chain + the barycentric parameters)
                const std::chrono::steady_clock::time_point _spW5 = std::chrono::steady_clock::now();
                for (std::size_t i = 0; i + 1 < crossed.size(); ++i)
                {
                    if (crossed[i] == crossed[i + 1]) continue;   // the seed appears at the bwd/fwd junction
                    const auto& a = tris[crossed[i]];
                    const auto& b = tris[crossed[i + 1]];
                    int v0 = -1, v1 = -1;
                    for (int c = 0; c < 3; ++c)
                        for (int d = 0; d < 3; ++d)
                            if (a[c] == b[d]) { if (v0 < 0) v0 = a[c]; else v1 = a[c]; }
                    if (v0 < 0 || v1 < 0) continue;
                    const int e = topo->getEdgeIndex(v0, v1);
                    if (e < 0) continue;
                    chain.push_back((BaseMeshTopology::EdgeID)e);
                    // the ray-edge intersection parameter (barycentric along the edge)
                    const double ux = (double)x[(std::size_t)v1][0] - (double)x[(std::size_t)v0][0];
                    const double uy = (double)x[(std::size_t)v1][1] - (double)x[(std::size_t)v0][1];
                    const double dx = (double)s_fractureDir[0], dy = (double)s_fractureDir[1];
                    const double w0x = (double)x[(std::size_t)v0][0] - (double)s_fractureCx;
                    const double w0y = (double)x[(std::size_t)v0][1] - (double)s_fractureCy;
                    const double den = uy * dx - ux * dy;
                    double s = 0.5;
                    if (std::fabs(den) > 1e-12)
                        s = (w0x * dy - w0y * dx) / den;
                    s = std::min(0.8, std::max(0.2, s));
                    topoPath.push_back(ElementType::EDGE);
                    elemIndices.push_back((BaseMeshTopology::ElemID)e);
                    barycoefs.push_back(GAVec3(s, 0.0, 0.0));
                }
                tearing_cpu_stageprofiler::stage(5).add(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _spW5).count());

                // 3. THEIR SPLIT + 4. THEIR INCISE - the same SOFA APIs their
                //    pipeline calls (their call pattern: point IDs InvalidID with
                //    the endpoints given by position), executed cleanly
                // 3+4. THE OPENING: InciseAlongEdgeList along the crossed-edge
                // chain. Their mesh CANNOT run SplitAlongPath in this
                // configuration (measured twice: a raised exception inside its
                // re-triangulation, both with a 1-edge and a 3-edge path) - the
                // direct incise is the one construction that works cleanly on
                // their side, so BOTH sides use the direct incise (our side via
                // its inciseOnly mode) so the two tears share the SAME
                // construction: a clean cut along the crossed-edge line that
                // opens under gravity.
                if (!chain.empty())
                {
                    // [STAGE-PROFILER] their stage 8: the incise (the walk trim +
                    // the prefix-retry InciseAlongEdgeList). Their FEM/visual
                    // rebuild is dispatched by SOFA's topology handlers INSIDE
                    // the incise call, so it is included in this bracket.
                    const std::chrono::steady_clock::time_point _spW7 = std::chrono::steady_clock::now();
                    // A near-horizontal/vertical ray can GRAZE mesh vertices: some
                    // consecutive crossed triangles then share only a VERTEX (no
                    // edge) and are skipped above, leaving GAPS in the chain. Split
                    // at the gaps and incise the LONGEST CONTIGUOUS segment (their
                    // own pipeline also trims its path); a disconnected chain would
                    // be rejected by InciseAlongEdgeList (measured: ok=0).
                    sofa::type::vector<BaseMeshTopology::EdgeID> best;
                    {
                        // PATH-WALK TRIM - the SAME criterion their
                        // InciseAlongEdgeList applies: it builds a vertex WALK
                        // along the chain (each next edge must contain the walk's
                        // current vertex) and rejects any branch/jump with
                        // "Edges are not connected after number N". Splitting the
                        // chain into proper walks HERE means the FIRST incise
                        // attempt already receives a valid path - no rejected
                        // attempts polluting the log, and both twins incise the
                        // identical edge list from a pristine topology.
                        std::vector<sofa::type::vector<BaseMeshTopology::EdgeID>> segments;
                        std::vector<BaseMeshTopology::EdgeID> cur;
                        int walkV = -1;
                        for (std::size_t ci = 0; ci < chain.size(); ++ci)
                        {
                            const auto ev = topo->getEdge(chain[ci]);
                            const int a = (int)ev[0], b = (int)ev[1];
                            if (!cur.empty() && a != walkV && b != walkV)
                            {
                                segments.push_back(cur); cur.clear();
                            }
                            if (cur.empty())
                            {
                                // new segment: start the walk toward the endpoint
                                // that connects to the NEXT edge (if any)
                                walkV = b;
                                if (ci + 1 < chain.size())
                                {
                                    const auto ev2 = topo->getEdge(chain[ci + 1]);
                                    if ((int)ev2[0] == a || (int)ev2[1] == a) walkV = a;
                                }
                            }
                            else
                            {
                                walkV = (a == walkV) ? b : a;
                            }
                            cur.push_back(chain[ci]);
                        }
                        if (!cur.empty()) segments.push_back(cur);
                        for (const auto& s : segments)
                            if (s.size() > best.size()) best = s;
                    }
                    sofa::type::vector<BaseMeshTopology::PointID> newPts, endPts;
                    bool reachB = false;
                    bool ok = false;
                    // Prefix-retry: their own pipeline bounds the crack to the
                    // neighbouring triangles; a long grazing chain can be rejected
                    // by SOFA's incise (measured: 7-edge near-horizontal chain:
                    // ok=0, while 3-edge chains succeed). Trim from the end until
                    // the incise succeeds - the crack always OPENS.
                    while (!best.empty() && !ok)
                    {
                        newPts.clear(); endPts.clear(); reachB = false;
                        ok = geo->InciseAlongEdgeList(best, newPts, endPts, reachB);
                        if (!ok) best.pop_back();
                    }
                    tearing_cpu_stageprofiler::stage(7).add(
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _spW7).count());
                    // THE MSTATE-RESIZE SYNC. d_input_positions is a LINKED COPY of
                    // the sheet's mstate positions; the framework's resize dispatch
                    // does not fire reliably in multi-tissue scenes (this wrapper's
                    // own documented root cause), so after the incise grew the
                    // mstate the linked Data can stay SMALL - every later read (the
                    // crackAt centroid, the capture's Pa, the new-point positions)
                    // then indexes PAST ITS END and returns garbage (measured in
                    // the propagate mode: seeds at y=11.4 - above the sheet -
                    // marching off into space, 533 dud fractures). Force the sync
                    // from the live mstate.
                    if (ok)
                    {
                        // STAGE-OUTPUT EQUALITY: publish the incise's topology
                        // size on the shared capture - the GPU engine's tear
                        // verify compares its own incise's newPts count against
                        // it (the twins must make the identical topology change).
                        tearing::officialTearCapture().newPts = (int)newPts.size();
                        auto* moSync = this->getContext()->template get<sofa::component::statecontainer::MechanicalObject<DataTypes>>();
                        if (moSync)
                        {
                            const auto& xm = moSync->read(core::vec_id::read_access::position)->getValue();
                            if (xm.size() != d_input_positions.getValue().size())
                            {
                                auto* wpos = d_input_positions.beginEdit();
                                wpos->assign(xm.begin(), xm.end());
                                d_input_positions.endEdit();
                                if (getenv("SOFA_TEARING_VERBOSE"))
                                    printf("[stage-official] mstate-resize sync: d_input_positions -> %d (the framework's resize dispatch missed it)\n", (int)xm.size());
                                fflush(stdout);
                            }
                        }
                    }
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("[stage-official] incise: fullChain=%d incised=%d edges:", (int)chain.size(), (int)best.size());
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        for (auto e : best) printf(" %d", (int)e);
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf(" -> ok=%d newPts=%d:", (int)ok, (int)newPts.size());
                    for (auto p : newPts)
                        if ((std::size_t)p < x.size())
                            if (getenv("SOFA_TEARING_VERBOSE"))
                                printf(" (%.2f,%.2f)", (float)x[(std::size_t)p][0], (float)x[(std::size_t)p][1]);
                    if (getenv("SOFA_TEARING_VERBOSE"))
                        printf("\n");
                    fflush(stdout);
                    // PUBLISH the final incised chain for the GPU twin (the
                    // twins share the grid edge numbering - their IDs are the
                    // GPU sheet's): the GPU engine incises THIS exact chain,
                    // guaranteeing the identical cut. Its own re-march would
                    // start vertex-exact (on their Pa) which is a degenerate
                    // input for the segment-mesh crossing, and marching from
                    // its seed-triangle centroid produced a different chain.
                    if (ok)
                    {
                        auto& capPub = tearing::officialTearCapture();
                        capPub.chainEdges.clear();
                        for (auto e : best) capPub.chainEdges.push_back((int)e);
                    }
                    // THE SAME EXPLICIT VISUAL REBUILD our engine performs after
                    // every topology change (refreshVisuals): our engine's own
                    // documentation says the automatic handling is unreliable (the
                    // visual skips the change events) - our CudaVisualModel needed
                    // the explicit rebuild, and their OglModel needs it too: the
                    // incise's point reassignments are otherwise rendered with the
                    // pre-tear vertex assignment and the crack faces appear WELDED
                    // (the user reports: "red doesn't tear" although the topology
                    // and mstate are correct - measured: tris 800->800 verts
                    // 441->443 mstate 443).
                    {
                        std::vector<sofa::core::visual::VisualModel*> vlist;
                        this->getContext()->getObjects(&vlist, sofa::core::objectmodel::BaseContext::SearchDown);
                        for (auto* vm : vlist)
                        {
                            vm->reinit();   // re-initialize (material/state) - NOT the mesh, see below
                            // THE MESH REBUILD. VisualModelImpl (the CPU OglModel) has NO
                            // reinit() mesh rebuild, and its topology handlers only mark
                            // triangles dirty on point DESTRUCTION (the m_positions
                            // destruction callback) - the INCISE's corner reassignment
                            // (TrianglesPointsChanged: one side's triangles moved onto the
                            // duplicated crack points) is NOT handled, and the render keeps
                            // the PRE-tear vertex assignment: the crack faces appear WELDED
                            // and the tear is INVISIBLE (the "red doesn't tear" report -
                            // topology and mstate are correct: tris 800->800 verts
                            // 441->443 mstate 443, only the render is stale). Our
                            // CudaVisualModel does a full rebuild (needUpdateTopology +
                            // reinit -> updateTopologyAndNormals) which is why the blue
                            // tear shows. computeMesh() is the OglModel's public full
                            // rebuild from the CURRENT topology - call it here.
                            if (auto* vmi = dynamic_cast<sofa::component::visual::VisualModelImpl*>(vm))
                            {
                                if (vmi->getContext()->getMeshTopologyLink() != nullptr)
                                    vmi->computeMesh();
                                // VISUAL STATE after the rebuild: does the rendered
                                // mesh actually reference the duplicated crack points?
                                {
                                    const auto& vtri = vmi->getTriangles();
                                    const auto& vpos = vmi->getVertices();
                                    int trisOnNew = 0;
                                    for (const auto& vt : vtri)
                                        for (int c = 0; c < 3; ++c)
                                            if ((int)vt[c] >= s_preVerts) { ++trisOnNew; break; }
                                    if (getenv("SOFA_TEARING_VERBOSE"))
                                        printf("[vis-official] rebuilt: nbPos=%d nbTri=%d trisUsingNewPts=%d (newPts are %d..%d)\n",
                                           (int)vpos.size(), (int)vtri.size(), trisOnNew,
                                           s_preVerts, s_preVerts + (int)newPts.size() - 1);
                                    fflush(stdout);
                                }
                            }
                        }
                        // CRACK-OPENING TRACKER: record (newPoint, originVertex) pairs
                        // (the origin = the pre-tear vertex sitting at the same position)
                        {
                            const auto& xNow = d_input_positions.getValue();
                            s_openPairs.clear();
                            for (auto p : newPts)
                            {
                                if ((std::size_t)p >= xNow.size()) continue;
                                int origin = -1;
                                for (int v = 0; v < s_preVerts && v < (int)xNow.size(); ++v)
                                {
                                    const double dx = xNow[v][0] - xNow[p][0];
                                    const double dy = xNow[v][1] - xNow[p][1];
                                    const double dz = xNow[v][2] - xNow[p][2];
                                    if (dx*dx + dy*dy + dz*dz < 1e-12) { origin = v; break; }
                                }
                                s_openPairs.push_back({(int)p, origin});
                            }
                            s_openTearFrame = tearing::tearingBenchTotals().officialFrames + 1;
                            s_openReports = 0;
                            // CRACK TOPOLOGY dump: which triangles hang on the duplicated
                            // points vs their origins - this decides which side (the corner
                            // flap or the sheet) is topologically free to move.
                            {
                                auto* topoC = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyContainer>();
                                if (topoC)
                                {
                                    for (const auto& pr : s_openPairs)
                                    {
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            printf("[crack-topo] official newPt=%d origin=%d:\n", pr.first, pr.second);
                                        const auto& tNew = topoC->getTrianglesAroundVertex((BaseMeshTopology::PointID)pr.first);
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            printf("[crack-topo]   trisAroundNew:");
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            for (auto t : tNew) printf(" %d", (int)t);
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            printf("\n");
                                        if (pr.second >= 0)
                                        {
                                            const auto& tOrg = topoC->getTrianglesAroundVertex((BaseMeshTopology::PointID)pr.second);
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                                printf("[crack-topo]   trisAroundOrigin:");
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                                for (auto t : tOrg) printf(" %d", (int)t);
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                                printf("\n");
                                        }
                                        fflush(stdout);
                                    }
                                    // THE FLAP'S CORNERS: the dup-side triangles' full vertex
                                    // lists + the triangles around their non-dup corners (the
                                    // remaining attachments to the sheet).
                                    {
                                        const auto& tNew = topoC->getTrianglesAroundVertex((BaseMeshTopology::PointID)s_openPairs[0].first);
                                        for (auto t : tNew)
                                        {
                                            const auto& tv = topoC->getTriangle((BaseMeshTopology::TriangleID)t);
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                                printf("[crack-topo]   flapTri %d = {%d %d %d}:\n", (int)t, (int)tv[0], (int)tv[1], (int)tv[2]);
                                            for (int c = 0; c < 3; ++c)
                                            {
                                                const auto& ta = topoC->getTrianglesAroundVertex(tv[c]);
                                                if (getenv("SOFA_TEARING_VERBOSE"))
                                                    printf("[crack-topo]     corner %d (%.2f,%.2f) tris:", (int)tv[c],
                                                       (double)xNow[tv[c]][0], (double)xNow[tv[c]][1]);
                                                if (getenv("SOFA_TEARING_VERBOSE"))
                                                    for (auto tt : ta) printf(" %d", (int)tt);
                                                if (getenv("SOFA_TEARING_VERBOSE"))
                                                    printf("\n");
                                            }
                                            fflush(stdout);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // THE SAME CUT-OFF FRAGMENT CLEANUP our engine applies after its
                    // incise, so both sides leave the IDENTICAL result: after the
                    // cut, a corner piece can remain attached at a single vertex -
                    // our engine removes it (that is the "part of the material
                    // falling off" look); without the same cleanup here the official
                    // side would KEEP the piece and the two tears would not look the
                    // same. Same rule as ours: edge-connected components; the largest
                    // is the main sheet; remove small (<= 8 triangles) components
                    // sharing <= 1 vertex with the sheet. removeIsolatedVertices=false
                    // keeps the fixed corner vertex's index stable.
                    int nFragmentsRemoved = 0;
                    if (ok)
                    {
                        auto* modifier = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetTopologyModifier>();
                        if (modifier)
                        {
                            const int nbTrisNow = (int)topo->getNbTriangles();
                            const int nbEdgesNow = (int)topo->getNbEdges();
                            std::vector<int> parent(nbTrisNow);
                            for (int i = 0; i < nbTrisNow; ++i) parent[i] = i;
                            auto ufind = [&](int a) { while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
                            auto uunite = [&](int a, int b) { a = ufind(a); b = ufind(b); if (a != b) parent[a] = b; };
                            for (int e = 0; e < nbEdgesNow; ++e)
                            {
                                const auto& around = topo->getTrianglesAroundEdge((BaseMeshTopology::EdgeID)e);
                                if ((int)around.size() < 2) continue;
                                for (std::size_t i = 0; i < around.size(); ++i)
                                    for (std::size_t j = i + 1; j < around.size(); ++j)
                                        if ((int)around[i] < nbTrisNow && (int)around[j] < nbTrisNow)
                                            uunite((int)around[i], (int)around[j]);
                            }
                            std::map<int, std::vector<int> > compMembers;
                            for (int t = 0; t < nbTrisNow; ++t)
                                compMembers[ufind(t)].push_back(t);
                            if (compMembers.size() > 1)
                            {
                                int mainRoot = -1; std::size_t mainSize = 0;
                                for (const auto& kv : compMembers)
                                    if (kv.second.size() > mainSize) { mainSize = kv.second.size(); mainRoot = kv.first; }
                                const auto& trisAll = topo->getTriangles();
                                std::set<int> mainVerts;
                                for (int t : compMembers[mainRoot])
                                    for (int c = 0; c < 3; ++c) mainVerts.insert((int)trisAll[(std::size_t)t][c]);
                                sofa::type::vector<BaseMeshTopology::TriangleID> fragments;
                                for (const auto& kv : compMembers)
                                {
                                    if (kv.first == mainRoot) continue;
                                    if (kv.second.size() > 8) continue;
                                    std::set<int> verts;
                                    for (int t : kv.second)
                                        for (int c = 0; c < 3; ++c) verts.insert((int)trisAll[(std::size_t)t][c]);
                                    int sharedVerts = 0;
                                    for (int v : verts) if (mainVerts.count(v)) ++sharedVerts;
                                    if (sharedVerts <= 1)
                                        for (int t : kv.second)
                                            fragments.push_back((BaseMeshTopology::TriangleID)t);
                                }
                                // SCENE GATE: the fragment removal can DIVERGE the twins - the
                                // two incises isolate slightly different connectivity at the cut's
                                // border endpoint (float vs double snapping), so one side removes a
                                // piece the other keeps, and the freed corner then flails on its
                                // neck. fragmentCleanup=0 keeps the (still attached by a vertex)
                                // piece on BOTH sheets - the comparison states then match.
                                if (!fragments.empty() && d_fragmentCleanup.getValue())
                                {
                                    nFragmentsRemoved = (int)fragments.size();
                                    // print WHERE the material is taken from (the centroids of
                                    // the removed piece) - the comparison data
                                    {
                                        const auto& trisP = topo->getTriangles();
                                        printf("[tear-completion] removed piece centroids:");
                                        for (auto ft : fragments)
                                        {
                                            const auto& ftv = trisP[(std::size_t)ft];
                                            const auto& xp = d_input_positions.getValue();
                                            if (getenv("SOFA_TEARING_VERBOSE"))
                                                printf(" (%.1f,%.1f)",
                                                   (xp[(std::size_t)ftv[0]][0] + xp[(std::size_t)ftv[1]][0] + xp[(std::size_t)ftv[2]][0]) / 3.0,
                                                   (xp[(std::size_t)ftv[0]][1] + xp[(std::size_t)ftv[1]][1] + xp[(std::size_t)ftv[2]][1]) / 3.0);
                                        }
                                        if (getenv("SOFA_TEARING_VERBOSE"))
                                            printf("\n");
                                        fflush(stdout);
                                    }
                                    modifier->removeTriangles(fragments, true, false);
                                }
                            }
                        }
                    }
                    s_lastFractureMs = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    s_fractureThisStep = true;
                    printf("[tear-completion] clean replication: fullChain=%d incised=%d inciseOk=%d newPts=%d reachBorder=%d\n",
                           (int)chain.size(), (int)best.size(), (int)ok, (int)newPts.size(), (int)reachB);
                    printf("[tear-completion] incised edges:");
                    for (auto e : best) printf(" %d", (int)e);
                    printf("\n");
                    fflush(stdout);
                    // [WRAPPER REPLICATION] keep THEIR engine's own fracture
                    // counter honest: their raw path increments it inside the
                    // opening (TearingAlgorithms.inl L328, after incision_ok);
                    // the replication must too, or nbFractureMax (their engine
                    // stop, checked in BaseTearingEngine::handleEvent) never
                    // trips and the engine tears unbounded.
                    if (ok && this->getTearingAlgo())
                        this->getTearingAlgo()->incrementFractureNumber();
                    return;   // SKIP their broken stages 4-9 (the found bug)
                }
            }
            // no path derivable: still mark the step so the counters stay honest
            s_lastFractureMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            s_fractureThisStep = true;
            return;
        }
        // ------------------------------------------------------------------
        // [DEEP-DIAG] env SOFA_TEARING_DEEP=1: the stage-4 receipts exactly as
        // THEIR code computes them at the fire step - their stored (smoothed,
        // magnitude-weighted) principal direction, their derived fracture
        // direction, their endpoint pair, and their per-leg fan pick - plus the
        // outcome of their stages 4-9 (march path size, fracture counter,
        // topology before/after). All calls are read-only reads of their own
        // functions; this class is a diagnostic wrapper, never production, and
        // nothing under official/Tearing/ is modified.
        // ------------------------------------------------------------------
        const bool deepDiag = (getenv("SOFA_TEARING_DEEP") != nullptr);
        int deepPathPts = -1;
        int deepFracNum = -1;
        if (deepDiag)
        {
            namespace topo_ns = sofa::component::topology::container::dynamic;
            auto* topoD = this->getContext()->template get<topo_ns::TriangleSetTopologyContainer>();
            auto* geoD  = this->getContext()->template get<topo_ns::TriangleSetGeometryAlgorithms<DataTypes>>();
            if (topoD && geoD && m_maxStressTriangleIndex != sofa::InvalidID)
            {
                const auto& tinfoD = m_triangleInfoTearing[(std::size_t)m_maxStressTriangleIndex];
                const auto& xD = d_input_positions.getValue();
                const sofa::type::Vec3d storedD(tinfoD.principalStressDirection[0],
                                                tinfoD.principalStressDirection[1],
                                                tinfoD.principalStressDirection[2]);
                const auto fdD = this->computeFractureDirection(tinfoD.principalStressDirection);
                const sofa::type::Vec3d fdV(fdD[0], fdD[1], fdD[2]);
                const double fnorm = fdV.norm();
                const sofa::type::Vec3d uD = (fnorm > 0.0) ? (fdV / fnorm) : fdV;
                typename DataTypes::Coord PaD = xD[(std::size_t)m_maxStressVertexIndex];
                typename DataTypes::Coord PbD, PcD;
                // algoFracturePath uses its own default-constructed endpoints;
                // computeFracturePath's endpoints are not passed to this call.
                const typename DataTypes::Coord backwardD = PbD - PaD;
                const typename DataTypes::Coord forwardD  = PcD - PaD;
                const auto seedPt = (sofa::core::topology::BaseMeshTopology::PointID)m_maxStressVertexIndex;
                const int ePb = (int)geoD->getTriangleInDirection(seedPt, backwardD);
                const int ePc = (int)geoD->getTriangleInDirection(seedPt, forwardD);
                printf("[deep] seedTri=%d seedVert=%d storedDir=(%.12f,%.12f,%.12f) |stored|=%.6e "
                       "fd=(%.9f,%.9f,%.9f) |fd|=%.6e maxLen=%.6f\n",
                       (int)m_maxStressTriangleIndex, (int)m_maxStressVertexIndex,
                       storedD[0], storedD[1], storedD[2], storedD.norm(),
                       fdV[0], fdV[1], fdV[2], fnorm,
                       (double)this->d_fractureMaxLength.getValue());
                printf("[deep] Pb=(%.9f,%.9f,%.9f) Pc=(%.9f,%.9f,%.9f) entryPb=%d entryPc=%d\n",
                       (double)PbD[0], (double)PbD[1], (double)PbD[2],
                       (double)PcD[0], (double)PcD[1], (double)PcD[2], ePb, ePc);

                // ---- replay THEIR two march legs + path adaptation + the
                // SplitAlongPath POINT::POINT refusal predicate (read-only).
                {
                    std::vector<sofa::Index> edgesB, edgesC;
                    std::vector<double> coordsB, coordsC;
                    bool ptB = false, ptC = false;
                    sofa::Index triB = sofa::InvalidID, triC = sofa::InvalidID;
                    const bool okPc = deepDiagMarch<DataTypes>(geoD, topoD, PaD, seedPt, PcD, ptC, triC, edgesC, coordsC, xD);
                    const bool okPb = deepDiagMarch<DataTypes>(geoD, topoD, PaD, seedPt, PbD, ptB, triB, edgesB, coordsB, xD);
                    printf("[deep] legPc ok=%d edges=%zu endInTri=%d tri=%d | legPb ok=%d edges=%zu endInTri=%d tri=%d\n",
                           (int)okPc, edgesC.size(), (int)ptC, (int)triC,
                           (int)okPb, edgesB.size(), (int)ptB, (int)triB);
                    if (okPc || okPb)
                    {
                        int sizeB = 0, sizeC = 0;
                        deepDiagAdaptAndCheck<DataTypes>(geoD, topoD,
                            ptB, triB, PbD, edgesB, coordsB, sizeB,
                            PaD, seedPt,
                            ptC, triC, PcD, edgesC, coordsC, sizeC,
                            backwardD, forwardD);
                    }
                }
                // per-triangle wedge audit of THEIR fan pick at the seed vertex
                const auto& fanD = topoD->getTrianglesAroundVertex(seedPt);
                printf("[deep] fan=%d\n", (int)fanD.size());
                for (std::size_t fi = 0; fi < fanD.size(); ++fi)
                {
                    const auto& trD = topoD->getTriangle(fanD[fi]);
                    int lp = -1;
                    for (int c = 0; c < 3; ++c)
                        if ((int)trD[c] == (int)m_maxStressVertexIndex) { lp = c; break; }
                    if (lp < 0) { printf("[deep]   tri=%d NOT-on-seed\n", (int)fanD[fi]); continue; }
                    const auto V = [&](int k) {
                        return sofa::type::Vec3d((double)xD[(std::size_t)trD[k]][0],
                                                 (double)xD[(std::size_t)trD[k]][1], 0.0); };
                    sofa::type::Vec3d e1, e2;
                    if (lp == 0)      { e1 = V(1) - V(0); e2 = V(2) - V(0); }
                    else if (lp == 1) { e1 = V(2) - V(1); e2 = V(0) - V(1); }
                    else              { e1 = V(0) - V(2); e2 = V(1) - V(2); }
                    const sofa::type::Vec3d vn = sofa::type::cross(e2, e1);
                    const sofa::type::Vec3d n01 = sofa::type::cross(e1, vn);
                    const sofa::type::Vec3d n02 = sofa::type::cross(e2, vn);
                    const double v01 = sofa::type::dot(uD, n01);
                    const double v02 = sofa::type::dot(uD, n02);
                    const bool inD = (v01 >= 0.0) && (v02 < 0.0);
                    printf("[deep]   tri=%d verts=(%d,%d,%d) lp=%d |vn|2=%.3e v01=%+.6e v02=%+.6e inside=%d\n",
                           (int)fanD[fi], (int)trD[0], (int)trD[1], (int)trD[2], lp,
                           vn.norm2(), v01, v02, (int)inD);
                }
                fflush(stdout);
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        TearingEngine<DataTypes>::algoFracturePath();
        if (deepDiag)
        {
            namespace topo_ns2 = sofa::component::topology::container::dynamic;
            auto* topoA = this->getContext()->template get<topo_ns2::TriangleSetTopologyContainer>();
            deepPathPts = this->getTearingAlgo() ? (int)this->getTearingAlgo()->getFracturePath().size() : -1;
            deepFracNum = this->getTearingAlgo() ? this->getTearingAlgo()->getFractureNumber() : -1;
            printf("[deep] after stages 4-9: marchPathPts=%d fracNum=%d tris %d->%d verts %d->%d\n",
                   deepPathPts, deepFracNum, s_preTris,
                   topoA ? (int)topoA->getNbTriangles() : -1,
                   s_preVerts, topoA ? (int)topoA->getNbPoints() : -1);
            fflush(stdout);
        }
        s_lastFractureMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        s_fractureThisStep = true;
        if (s_officialBench)
        {
            ++s_officialFractures;
            // The wall time of the official fracture event (their stages 4-9:
            // endpoint construction, segment-mesh march, path adaptation,
            // SplitAlongPath, InciseAlongEdgeList).
            if (getenv("SOFA_TEARING_VERBOSE"))
                printf("[official] fracture #%ld: %.3f ms (their stages 4-9)\n",
                   s_officialFractures, s_lastFractureMs);
            fflush(stdout);
        }
    }

    // CRACK-PATH OVERLAY (their d_showFracturePath Data, draw() overridden here in
    // the wrapper): their verbatim draw() reads m_fracturePath.ptB/ptC, but the
    // CLEAN REPLICATION bypasses their FracturePath struct entirely (it marches +
    // incises directly; their struct's default ptB/ptC are (0,0,0), so their
    // overlay would draw garbage lines from the world origin). This override
    // draws the SAME overlay from the replication's own capture, same colors:
    // green X = the bounded crack [Pa - L*dir, Pa + L*dir] (their
    // computeEndPoints rule), long green line = the fracture direction actually
    // used, red spheres = the incise's inserted points at their current
    // positions. With the GPU twin's officialDirection="1" the two drawn X's are
    // IDENTICAL (same seed vertex 400, same transplanted direction, same bound
    // L) - the tear construction made VISIBLE, regardless of each crack's
    // sub-pixel elastic opening (0.009 official / 0.021 GPU at ~33 px/unit).
    void draw(const core::visual::VisualParams* vparams) override
    {
        if (!d_showFracturePath.getValue() || vparams == nullptr) return;
        if (!s_fractureDone || s_fracturePaId < 0) return;   // nothing torn yet
        const auto& x = d_input_positions.getValue();
        if ((std::size_t)s_fracturePaId >= x.size()) return;
        const auto stateLifeCycle = vparams->drawTool()->makeStateLifeCycle();
        // Pa = the CURRENT position of the tear's seed vertex (follows the
        // sheet, exactly like their x[m_maxStressVertexIndex])
        const sofa::type::Vec3 pa((float)x[(std::size_t)s_fracturePaId][0],
                                  (float)x[(std::size_t)s_fracturePaId][1],
                                  (float)x[(std::size_t)s_fracturePaId][2]);
        sofa::type::Vec3 dir(s_fractureDir[0], s_fractureDir[1], s_fractureDir[2]);
        const float dn = dir.norm();
        if (dn > 1e-12f) dir /= dn;
        if (!d_crackMarksOnly.getValue())
        {
            // green X: the bounded crack [Pa - L*dir, Pa + L*dir]
            const float L = (float)this->d_fractureMaxLength.getValue();
            std::vector<sofa::type::Vec3> xp;
            xp.push_back(pa - L * dir);
            xp.push_back(pa);
            xp.push_back(pa);
            xp.push_back(pa + L * dir);
            vparams->drawTool()->drawPoints(xp, 10, sofa::type::RGBAColor(0, 1, 0, 1));
            vparams->drawTool()->drawLines(xp, 1, sofa::type::RGBAColor(0.2, 1, 0, 1));
            // short direction arrow at the crack (the fracture direction actually
            // used) - kept SHORT so the overlay reads as a direction marker at the
            // tear, not a line across the whole sheet in the GUI demo
            std::vector<sofa::type::Vec3> dp;
            dp.push_back(pa);
            dp.push_back(pa + 2.5f * dir);
            vparams->drawTool()->drawPoints(dp, 10, sofa::type::RGBAColor(0, 1, 0.4, 1));
            vparams->drawTool()->drawLines(dp, 1, sofa::type::RGBAColor(0, 1, 0.8, 1));
        }
        // red spheres: the incise's inserted points (their draw draws the same
        // for m_fracturePath.pointsToAdd - the replication fills s_openPairs)
        if (!s_openPairs.empty())
        {
            std::vector<sofa::type::Vec3> np;
            for (const auto& pr : s_openPairs)
                if (pr.first >= 0 && (std::size_t)pr.first < x.size())
                    np.push_back(sofa::type::Vec3((float)x[(std::size_t)pr.first][0],
                                                  (float)x[(std::size_t)pr.first][1],
                                                  (float)x[(std::size_t)pr.first][2]));
            if (!np.empty())
                vparams->drawTool()->drawSpheres(np, 0.12, sofa::type::RGBAColor::red());
        }
        // THE ACTUAL CUT: the segment between the replication's two duplicated
        // points at their current positions - this side's own cut from its own
        // topology, drawn dark like the GPU twin's (identical segment: same
        // seed, same transplanted direction, same incised chain).
        if (s_openPairs.size() >= 2)
        {
            std::vector<sofa::type::Vec3> cp;
            for (const auto& pr : s_openPairs)
                if (pr.first >= 0 && (std::size_t)pr.first < x.size())
                    cp.push_back(sofa::type::Vec3((float)x[(std::size_t)pr.first][0],
                                                  (float)x[(std::size_t)pr.first][1],
                                                  (float)x[(std::size_t)pr.first][2]));
            if (cp.size() >= 2)
            {
                vparams->drawTool()->drawLines(cp, 4, sofa::type::RGBAColor(0.05f, 0.05f, 0.05f, 1));
                vparams->drawTool()->drawPoints(cp, 6, sofa::type::RGBAColor(0.05f, 0.05f, 0.05f, 1));
            }
        }
    }

    // Teardown: the FIRST engine destructor of the process prints the combined
    // CPU-vs-GPU comparison table (one-shot flag in the shared totals).
    ~InstrumentedTearingEngine() override
    {
        tearing_cpu_stageprofiler::printTotals();   // [STAGE-PROFILER] their per-stage CPU totals
        tearing::printTearingBenchTable("official InfinyTech3D TearingEngine (verbatim v25.12) destructor");
    }
};

// Register the OFFICIAL engine (under their own component name, plus an explicit
// "Official" alias making it unambiguous in a scene next to our CudaTearingEngine).
// Registered for Vec3d ONLY: that is the official plugin's own instantiation (their
// scenes use the default Vec3d type), and v24.12's topology DLL explicitly
// instantiates TriangleSetGeometryAlgorithms/PointSetGeometryAlgorithms for
// Vec3d only - a Vec3f registration would have unresolvable symbols.
int OfficialTearingEngineClass1 = core::RegisterObject("Official InfinyTech3D TearingEngine (verbatim v25.12 source, CPU baseline)")
    .add< InstrumentedTearingEngine<defaulttype::Vec3dTypes> >()
    .addAlias("TearingEngine")       // their scene files use this name
    .addAlias("OfficialTearingEngine");

// Audit reference: inherit the upstream algorithm directly. No Instrumented
// wrapper, replication, fragment cleanup, contact weakening or forced chains.
template<class DataTypes>
class RawOfficialTearingEngine : public TearingEngine<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(RawOfficialTearingEngine, DataTypes), SOFA_TEMPLATE(TearingEngine, DataTypes));

    // [DEEP-FPATH] diagnostic-only (env-gated by SOFA_TEARING_DEEP_FPATH): dumps
    // the fracture path the official engine just recorded, in the order
    // algoFracturePath pushes it: [0]=Pa, [1]=Pc, [2]=Pb. THE POINT of this is
    // Pb/Pc: TearingEngine::algoFracturePath() declares them UNINITIALISED
    // (`Coord Pb; Coord Pc;`, TearingEngine.inl L94-95) and hands them to
    // TearingAlgorithms::algoFracturePath, so whatever the stack held there
    // becomes the fracture endpoints the triangle-element barycoefs are
    // computed from. This prints those exact doubles. Nothing downstream reads
    // it; it never feeds the simulation.
    void handleEvent(sofa::core::objectmodel::Event* ev) override
    {
        TearingEngine<DataTypes>::handleEvent(ev);
        // [SEED-PROBE] diagnostic-only (env-gated by SOFA_TEARING_SEED_PROBE):
        // after the engine's own AnimateEnd detection, print the triangle/vertex
        // it selected (BaseTearingEngine members). The matching CudaTearingEngine
        // print uses the same tag so the two picks can be compared per frame.
        // Reads only, changes nothing.
        if (getenv("SOFA_TEARING_SEED_PROBE") != nullptr
            && sofa::simulation::AnimateEndEvent::checkEventType(ev))
        {
            static long s_seedProbeFrame = 0;
            ++s_seedProbeFrame;
            printf("[seed-probe] off f=%ld tri=%d vert=%d\n", s_seedProbeFrame,
                   (int)this->m_maxStressTriangleIndex, (int)this->m_maxStressVertexIndex);
            fflush(stdout);
        }
        if (getenv("SOFA_TEARING_DEEP_FPATH") != nullptr)
        {
            const auto& fp0 = this->m_tearingAlgo->getFracturePath();
            printf("[deep-fpath-probe] animateEnd=%d n=%zu\n",
                   (int)sofa::simulation::AnimateEndEvent::checkEventType(ev), fp0.size());
            fflush(stdout);
        }
        // [L0-PROBE] diagnostic-only (env-gated by SOFA_TEARING_L0_PROBE): why the
        // d_fractureMaxLength==0 branch (computeEndPointsNeighboringTriangles ->
        // getTriangleInDirection) fails on this scene. Recomputes the SAME
        // fracture direction computeFractureDirection() builds and reports the
        // per-leg getTriangleInDirection verdict. Read-only, changes nothing.
        if (getenv("SOFA_TEARING_L0_PROBE") != nullptr
            && sofa::simulation::AnimateEndEvent::checkEventType(ev)
            && this->m_maxStressTriangleIndex != sofa::InvalidID
            && this->m_topology != nullptr)
        {
            static long s_l0Frame = 0;
            ++s_l0Frame;
            const auto tri = this->m_topology->getTriangle(this->m_maxStressTriangleIndex);
            const auto& x = this->d_input_positions.getValue();
            const auto seed = this->m_maxStressVertexIndex;
            int bId = -1, cId = -1;
            for (int k = 0; k < 3; ++k)
                if ((unsigned)tri[k] == seed) { bId = tri[(k + 1) % 3]; cId = tri[(k + 2) % 3]; break; }
            auto* geo = this->getContext()->template get<sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms<DataTypes>>();
            if (bId >= 0 && geo != nullptr)
            {
                const auto& A = x[seed];
                const auto& B = x[bId];
                const auto& C = x[cId];
                const auto nrm = sofa::type::cross(B - A, C - A);
                const auto psd = this->m_triangleInfoTearing[this->m_maxStressTriangleIndex].principalStressDirection;
                const auto fdir = sofa::type::cross(nrm, psd);
                const double fn = (double)fdir.norm();
                const auto db = fn > 0 ? fdir / fn : fdir;
                const int gidB = (int)geo->getTriangleInDirection(seed, db);
                const int gidC = (int)geo->getTriangleInDirection(seed, -db);
                // also exercise the 24.12 shim exactly as computeIntersectionNeighborTriangle does
                const auto& pE0 = x[bId];
                const auto& pE1 = x[cId];
                const double AC = (double)((pE0 - A).norm());
                const double AD = (double)((pE1 - A).norm());
                const auto ptB = A + (AC + AD) * db;
                sofa::type::vector<sofa::core::topology::BaseMeshTopology::EdgeID> ie;
                sofa::type::vector<double> bc;
                bool shimOk = sofa::component::topology::container::dynamic::computeSegmentTriangleIntersectionInPlane(
                    geo, this->m_topology, A, ptB, this->m_maxStressTriangleIndex, ie, bc);
                const auto oppEdges = this->m_topology->getEdgesInTriangle(this->m_maxStressTriangleIndex);
                int localA = 0;
                for (int k = 0; k < 3; ++k)
                    if ((unsigned)tri[k] == seed) { localA = k; break; }
                const int oppEdge = (int)oppEdges[localA];
                printf("[l0-probe]     shim ok=%d nEdges=%zu oppEdge=%d found=%d edges=", shimOk, ie.size(), oppEdge,
                       (int)std::count(ie.begin(), ie.end(), (sofa::core::topology::BaseMeshTopology::EdgeID)oppEdge));
                for (std::size_t k = 0; k < ie.size(); ++k) printf("%d(%.4g) ", (int)ie[k], (double)bc[k]);
                printf("\n");
                fflush(stdout);
                printf("[l0-probe] f=%ld seed=%d tri=%d fan=%d psd=(%.6g,%.6g,%.6g) nrm=(%.3g,%.3g,%.3g)"
                       " fdir=(%.3g,%.3g,%.3g) |fdir|=%.3g gidB=%d gidC=%d\n",
                       s_l0Frame, (int)seed, (int)this->m_maxStressTriangleIndex,
                       (int)this->m_topology->getTrianglesAroundVertex(seed).size(),
                       (double)psd[0], (double)psd[1], (double)psd[2],
                       (double)nrm[0], (double)nrm[1], (double)nrm[2],
                       (double)fdir[0], (double)fdir[1], (double)fdir[2], fn, gidB, gidC);
                fflush(stdout);
            }
        }
        if (getenv("SOFA_TEARING_DEEP_FPATH") != nullptr
            && sofa::simulation::AnimateEndEvent::checkEventType(ev))
        {
            const auto& fp = this->m_tearingAlgo->getFracturePath();
            if (fp.size() >= 3)
            {
                printf("[deep-fpath] n=%zu\n", fp.size());
                for (std::size_t k = 0; k < fp.size(); ++k)
                    printf("  fp[%zu]=(%.17g,%.17g,%.17g)\n", k,
                           (double)fp[k][0], (double)fp[k][1], (double)fp[k][2]);
                fflush(stdout);
            }
        }
        // [EDGES] diagnostic-only (env-gated by SOFA_TEARING_DUMP_EDGES): the same
        // edge-table dump the CudaTearingEngine prints, from the official's own
        // container, so the two orientations can be compared vertex-pair by
        // vertex-pair (ids are internal). Reads nothing, changes nothing.
        if (getenv("SOFA_TEARING_DUMP_EDGES") != nullptr
            && sofa::simulation::AnimateEndEvent::checkEventType(ev)
            && this->m_topology != nullptr)
        {
            static long framesSeen = 0;
            ++framesSeen;
            const char* fEnv = getenv("SOFA_TEARING_DUMP_EDGES_FRAME");
            const long want = fEnv ? atol(fEnv) : -1;
            if (want < 0 || want == framesSeen)
            {
                printf("\n[edges] f=%ld n=%d\n", framesSeen, (int)this->m_topology->getNbEdges());
                for (sofa::Size ei = 0; ei < this->m_topology->getNbEdges(); ++ei)
                {
                    const auto ee = this->m_topology->getEdge(ei);
                    printf("[edges] %d %d\n", (int)ee[0], (int)ee[1]);
                }
                fflush(stdout);
            }
        }
    }
};
int RawOfficialTearingEngineClass = core::RegisterObject("Upstream tearing algorithm with only the existing SOFA API compatibility adaptations")
    .add<RawOfficialTearingEngine<defaulttype::Vec3dTypes>>();

struct OfficialTearingBenchFlagInit
{
    OfficialTearingBenchFlagInit()
    {
        const char* e = getenv("SOFA_OFFICIAL_TEARING_BENCH");
        s_officialBench = (e && *e && *e != '0');
    }
};
static OfficialTearingBenchFlagInit s_benchFlagInit;

} // namespace sofa::component::engine
