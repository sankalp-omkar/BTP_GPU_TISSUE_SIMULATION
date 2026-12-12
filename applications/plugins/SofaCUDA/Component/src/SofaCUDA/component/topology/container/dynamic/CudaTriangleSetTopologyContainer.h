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

// PLUGIN-LOCAL SUBCLASS (SOFA-THEARING GPU PORT, OPT-6/7/12/16/17a/20/21).
//
// WHY THIS CLASS EXISTS: every topology-container optimisation of the GPU
// tearing pipeline used to live directly inside SOFA's
// TriangleSetTopologyContainer (.h/.cpp). That modified SOFA internals - a
// regression risk for every other module. This subclass carries ALL of those
// additions instead, so the SOFA sources stay byte-identical to upstream
// v24.12. Everything here is opt-in: stock SOFA never instantiates this
// class; only the SofaCUDA tearing scenes do (the engine resolves the
// container through getContext()->get<CudaTriangleSetTopologyContainer>()).
// Every method's contract is byte-identical to the reference container
// behavior (initTopology() / the stock create*Array loops) - see the
// comments below and in the .cpp for the exactness arguments.

#include <unordered_map>

#include <SofaCUDA/component/config.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>

namespace sofa::component::topology::container::dynamic
{

class SOFACUDA_COMPONENT_API CudaTriangleSetTopologyContainer
    : public TriangleSetTopologyContainer
{
public:
    SOFA_CLASS(CudaTriangleSetTopologyContainer, TriangleSetTopologyContainer);

    /// Fast full rebuild of the triangle-adjacency buffers (OPT-6):
    /// byte-identical result to initTopology() - the same four buffers
    /// (m_edgesAroundVertex, m_edgesInTriangle, m_trianglesAroundVertex,
    /// m_trianglesAroundEdge), in the same order - but computed in flat
    /// passes with an open-addressing hash instead of std::multimap
    /// (createEdgesInTriangleArray's 2*E node allocations + 3*T equal_range
    /// scans dominate initTopology at lakh scales: measured ~105 ms vs
    /// ~20 ms per rebuild at 80K triangles). Requires the current
    /// d_triangle + d_edge arrays (same contract as initTopology); falls
    /// back to initTopology() itself on any input inconsistency (a triangle
    /// edge missing from d_edge), reproducing initTopology's error path
    /// exactly. Opt-in: nothing in SOFA calls this; the SofaCUDA tearing
    /// engine's GPU commit path uses it. SOFA_TEARING_TOPO_AB=1 makes each
    /// call ALSO run the reference initTopology() on the same inputs and
    /// compare every buffer byte-for-byte (loud report; the reference
    /// result stays authoritative in that mode).
    void rebuildAdjacencyFast();

    /// OPT-17a: incremental adjacency update for the GPU commit path. The
    /// tearing commit preserves triangle ids (crack-adjacent triangles are
    /// REWRITTEN IN PLACE, new triangles are appended - never compacted), so
    /// instead of clearing + refilling every trianglesAroundVertex shell, the
    /// engine supplies the diff: for each changed triangle, its id + OLD
    /// corners (erase phase) and id + NEW corners (insert phase, sorted to
    /// keep every shell ascending - byte-identical to the full build). The
    /// edgesAroundVertex build (OPT-20) is also incremental when the engine's
    /// edge splice ran: ids [0, eavCut) are unchanged, so every shell entry
    /// >= eavCut is stale and (shells being sorted ascending) forms a tail -
    /// truncate each stale tail, append the re-derived suffix edges in id
    /// order. OPT-20b: only the shells in eavAffected (the deduped endpoints
    /// of the dropped old suffix edges - the only shells that can hold a
    /// stale entry) are visited; null -> the O(V) full scan.
    /// eavCut < 0 (no splice) or any size inconsistency falls back to the full
    /// clear+fill, which remains the contract. The lazy eit/tae clear is
    /// unchanged from the no-arg version. Any broken precondition (outer size
    /// != nbPointsBefore, a shrinking triangle array, an erase id missing from
    /// a shell, an inconsistent edge) falls back to the full
    /// rebuildAdjacencyFast()/initTopology(), which remain the contract.
    /// SOFA_TEARING_TOPO_PATCH_VERIFY=1 additionally rebuilds tav AND eav the
    /// full way into temps and byte-compares them (loud).
    struct AdjacencyPatch
    {
        bool active = false;                    // engine collected diff data
        std::size_t nbPointsBefore = 0;         // expected m_trianglesAroundVertex.size() (pre-commit)
        std::size_t oldTriangleCount = 0;       // d_triangle size before the commit
        const int* eraseIds = nullptr;          // [eraseCount] changed triangle ids (preserved)
        const int* eraseOldCorners = nullptr;   // [eraseCount * 3] their OLD corners
        std::size_t eraseCount = 0;
        const int* insertIds = nullptr;         // [insertCount] changed + appended ids
        const int* insertNewCorners = nullptr;  // [insertCount * 3] their NEW corners
        std::size_t insertCount = 0;
        int eavCut = -1;                        // edge-splice boundary d (ids [0,d) kept); -1 = no splice -> full eav fill
        const int* eavAffected = nullptr;       // [eavAffectedCount] deduped vertices whose shells may hold entries >= eavCut
        std::size_t eavAffectedCount = 0;       // may be 0 with cut >= 0 (no stale shells); null -> truncate ALL shells
    };
    void rebuildAdjacencyFast(const AdjacencyPatch& patch);

    /// OPT-21: per-element shell caches (lazy mode only). The full
    /// trianglesAroundEdge / edgesInTriangle arrays are left EMPTY in lazy
    /// mode; the const per-element getters compute the requested shell on
    /// demand (byte-identical to the reference create loops - see the .cpp
    /// for the exactness argument) and memoize it here until the next
    /// topology change bumps m_shellEpoch. This removes the per-tear
    /// O(mesh) create (~4-5 ms at 80K, paid by the path/endpoints stages
    /// through the old create-on-empty getter) AND the per-tear O(mesh)
    /// destroy (the patch branch's clear() of the built arrays, measured
    /// 2.9-8.5 ms) - the consumers read a few dozen shells per tear.
    /// Inherited OPT-12 assumption: on the GPU pipeline only the tearing
    /// engine mutates the topology, and every mutation is followed by
    /// rebuildAdjacencyFast()/initTopology(), which bump the epoch.
    mutable unsigned long long m_shellEpoch = 0;
    mutable unsigned long long m_shellCacheEpoch = ~0ull;
    mutable std::unordered_map<EdgeID, TrianglesAroundEdge> m_taeShellCache;
    mutable std::unordered_map<TriangleID, EdgesInTriangle> m_eitShellCache;
    /// On-demand builders (const). Return false on any inconsistency
    /// (out-of-range id, missing pair, unbuilt prerequisite) - the caller
    /// then falls back to the full reference create, which remains the
    /// contract.
    bool computeTrianglesAroundEdgeShell(EdgeID id, TrianglesAroundEdge& out) const;
    bool computeEdgesInTriangleShell(TriangleID id, EdgesInTriangle& out) const;

    /// OPT-21: the shell caches assume the tearing engine is the ONLY mutator
    /// (every mutation followed by rebuildAdjacencyFast/initTopology, which
    /// bump m_shellEpoch). The OFFICIAL CPU modifier mutates the container
    /// incrementally WITHOUT a rebuild (its shells are materialized arrays
    /// updated in place), so mixing the two on one container requires the
    /// old create-on-empty semantics. Default OFF; the tearing engine opts in
    /// once at init (after the differential self-tests, which drive the
    /// official modifier on this very container).
    bool m_shellCacheEnabled = false;
    void enableShellCache(bool on) { m_shellCacheEnabled = on; }

    /// BaseMeshTopology API
    /// @{
    const TrianglesAroundVertex& getTrianglesAroundVertex(PointID id) override;
    const EdgesAroundVertex& getEdgesAroundVertex(PointID id) override;
    const EdgesInTriangle& getEdgesInTriangle(TriangleID id) override;
    const TrianglesAroundEdge& getTrianglesAroundEdge(EdgeID id) override;
    /// @}

    /// Dynamic Topology API
    /// @{
    /// OPT-21: the subclass's initTopology bumps the shell-cache epoch (the
    /// stock base version is otherwise unchanged in behavior).
    void initTopology();
    /// @}

    /// OPT-12 lazy mode: create-on-empty array getters (the full arrays are
    /// left empty by the lazy rebuild until a consumer needs them). Non-virtual
    /// in the base - hidden here; all in-pipeline callers go through this
    /// subclass type (the engine) or the per-element virtual getters.
    const sofa::type::vector< EdgesInTriangle > &getEdgesInTriangleArray();
    const sofa::type::vector< TrianglesAroundEdge > &getTrianglesAroundEdgeArray();

protected:
    /// OPT-16c/OPT-12 diagnostic counters: the stock create*Array bodies stay
    /// in SOFA (pristine); the plugin counts their invocations through these
    /// virtual overrides (the base create*Array are called through `this` in
    /// SOFA's own code, so the dispatch reaches the overrides).
    void createTrianglesAroundVertexArray() override;
    void createTrianglesAroundEdgeArray() override;
    void createEdgesInTriangleArray() override;
};

} // namespace sofa::component::topology::container::dynamic
