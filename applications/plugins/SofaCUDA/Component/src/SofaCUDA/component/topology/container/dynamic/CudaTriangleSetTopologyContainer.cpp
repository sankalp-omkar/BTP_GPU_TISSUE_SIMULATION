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

// PLUGIN-LOCAL SUBCLASS IMPLEMENTATION (SofaCUDA GPU tearing port).
// The rebuildAdjacencyFast / patch / shell-cache / lazy-getter code below was
// carried verbatim out of SOFA's TriangleSetTopologyContainer.cpp (renamed to
// the subclass) so the SOFA sources stay byte-identical to upstream v24.12.

#include <SofaCUDA/component/topology/container/dynamic/CudaTriangleSetTopologyContainer.h>
#include <SofaCUDA/component/config.h>

#include <sofa/core/ObjectFactory.h>

// rebuildAdjacencyFast (OPT-6) support: flat-hash rebuild + the A/B compare.
#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <chrono>   // OPT-16c phase probe
#include <algorithm>

// OPT-12 diagnostic counters: how often each lazy shell array is (re)built
// (create*Array calls + the in-place rebuild in rebuildAdjacencyFast).
// File-local: MSVC forbids static data members in dll-interface classes.
namespace { long g_countTAV = 0, g_countTAE = 0, g_countEIT = 0, g_countEAV = 0; }
#define s_countTAV g_countTAV
#define s_countTAE g_countTAE
#define s_countEIT g_countEIT
#define s_countEAV g_countEAV

// OPT-16c diagnostic: per-element shell reads between commits (see
// getTrianglesAroundVertex here and getEdgesAroundVertex in
// EdgeSetTopologyContainer.cpp); printed by the [topo-phases] line.
long g_readsTAV = 0;
long g_readsEAV = 0;   // defined HERE (single TU; the SOFA file is pristine again)
#define s_readsTAV g_readsTAV

namespace sofa::component::topology::container::dynamic
{

void CudaTriangleSetTopologyContainer::rebuildAdjacencyFast()
{
    // OPT-17a: the no-arg form is the full build (the patch overload's contract
    // and fallback).
    AdjacencyPatch empty;
    rebuildAdjacencyFast(empty);
}

void CudaTriangleSetTopologyContainer::rebuildAdjacencyFast(const AdjacencyPatch& patch)
{
    ++m_shellEpoch;   // OPT-21: any topology change invalidates the shell caches
    // ---------------------------------------------------------------------------
    // OPT-6. Byte-identical alternative to initTopology() for the four buffers
    // it (re)creates: m_edgesAroundVertex (EdgeSetTopologyContainer::initTopology
    // -> createEdgesAroundVertexArray), m_edgesInTriangle,
    // m_trianglesAroundVertex, m_trianglesAroundEdge. Each pass below mirrors
    // the corresponding create*Array loop order exactly:
    //   edgesAroundVertex:    edges ascending, pushed into both endpoint shells
    //   edgesInTriangle:      per triangle corner, the lowest edge index whose
    //                         unordered pair matches (the multimap scan walks
    //                         edge indices ascending, and unordered pairs are
    //                         unique in a first-seen edge list - the flat hash
    //                         keeps the lowest index on duplicate keys, so the
    //                         two rules agree even for degenerate duplicates)
    //   trianglesAroundVertex: triangles ascending, pushed into the 3 corners
    //   trianglesAroundEdge:  triangles ascending; left-of-edge (edge[0] ==
    //                         t[(j+1)%3]) inserted at FRONT, right pushed BACK
    //                         - replicated literally (shells are tiny).
    // Any input inconsistency (edge/triangle index >= nbPoints, a triangle
    // edge absent from d_edge) aborts the fast path and calls initTopology(),
    // reproducing its behavior (warnings, error path, Invalid state) exactly.
    // OPT-7: the dynamic shells are pre-counted and built IN PLACE (one exact
    // reserve per shell, no temp vectors + assign() deep copy) - byte-identical
    // output, still verified per-call by SOFA_TEARING_TOPO_AB=1.
    // ---------------------------------------------------------------------------
    static const bool abMode = [](){ const char* e = getenv("SOFA_TEARING_TOPO_AB"); return e && e[0] == '1'; }();
    // OPT-16c probe: wall time of each rebuild phase (counting / shells / fills).
    const bool tpPhase = getenv("SOFA_TEARING_TOPO_PHASES") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    auto tpMs = [&tp0]()
    { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count(); };
    // OPT-12 LAZY MODE (default ON; SOFA_TEARING_TOPO_LAZY=0 restores the full
    // in-place build): measured with the shell-build counters
    // (SOFA_TEARING_TOPO_STATS=1) that after the GPU commit, NOTHING in the
    // production pipeline reads m_edgesInTriangle or m_trianglesAroundEdge
    // before the next commit (their lazy create*Array counters never moved).
    // The edge-hash build + the per-triangle edge lookups + the
    // trianglesAroundEdge front/back pass are ~4-5 ms/tear at 80K for data
    // nobody consumes on the hot path. In lazy mode these two arrays are
    // left EMPTY and the const per-element getters create them on first use
    // (the exact reference create*Array code, so the content is the contract)
    // - correct for any consumer, free when there is none. AB mode forces the
    // full build so the byte-comparison still covers everything.
    static const bool lazyMode = [](){ const char* e = getenv("SOFA_TEARING_TOPO_LAZY"); return !e || e[0] != '0'; }();
    const bool buildAll = !lazyMode || abMode;

    const helper::ReadAccessor< Data< sofa::type::vector<Triangle> > > m_triangle = d_triangle;
    const helper::ReadAccessor< Data< sofa::type::vector<Edge> > > m_edgeR = d_edge;
    const std::size_t numTriangles = m_triangle.size();
    const std::size_t numEdges = m_edgeR.size();
    const std::size_t nbPoints = (std::size_t)getNbPoints();

    // The engine calls this right after writing d_triangle/d_edge; empty
    // inputs go to initTopology() (its creators handle the empty warnings).
    if (numTriangles == 0 || numEdges == 0 || nbPoints == 0)
    {
        initTopology();
        return;
    }

    // ---------------------------------------------------------------------------
    // OPT-17a: incremental trianglesAroundVertex patch (lazy mode only; the
    // full/AB build below is unchanged and remains the contract + fallback).
    // Triangle ids are preserved by the commit (in-place rewrites + appends),
    // so the engine's diff (erase id@oldCorners / insert id@newCorners) is
    // applied to the PREVIOUS shells: erase keeps the ascending order, the
    // sorted insert (upper_bound) restores it - every patched shell is
    // byte-identical to what the full triangle loop would produce. Unpatched
    // shells keep their previous content, which the full build would rebuild
    // to the identical bytes (their triangles are untouched by this tear).
    // ---------------------------------------------------------------------------
    static const bool patchVerify =
        [](){ const char* e = getenv("SOFA_TEARING_TOPO_PATCH_VERIFY"); return e && e[0] == '1'; }();
    if (!buildAll && patch.active)
    {
        const bool patchPre =
            patch.nbPointsBefore > 0
            && m_trianglesAroundVertex.size() == patch.nbPointsBefore
            && nbPoints >= patch.nbPointsBefore
            && patch.oldTriangleCount <= numTriangles;
        if (patchPre)
        {
            // Lazy arrays stay empty - same contract as the full lazy build
            // (only the const create-on-empty getters may rebuild them).
            m_trianglesAroundEdge.clear();
            m_edgesInTriangle.clear();
            const double tpClears = tpPhase ? tpMs() : 0.0;

            // eav: OPT-20 - the engine's edge splice (OPT-17b) keeps edge ids
            // [0, cut) byte-identical and re-derives only the suffix, so every
            // shell entry >= cut is stale (its edge was dropped), and shells
            // being sorted ascending (the full-pass invariant) those entries
            // form a tail. Truncate each stale tail, then append the
            // re-derived suffix edges in id order: every shell ends up with
            // the same elements in the same ascending order as the full
            // clear+fill below, which remains the contract for eavCut < 0
            // (no splice) or any size inconsistency.
            // OPT-20b: a shell can hold an entry >= cut ONLY if its vertex is
            // an endpoint of a dropped OLD suffix edge [cut, oldCount) - the
            // engine publishes exactly that (deduped) vertex list, so the
            // truncation visits O(changed) shells instead of all nbPoints.
            // A null list falls back to the O(V) full scan; any
            // out-of-range entry in the list (engine bug) falls back to the
            // full fill - never a silent wrong answer.
            const int eavCut = patch.eavCut;
            bool ok;
            bool eavAffectedOk = true;
            if (patch.eavAffected)
            {
                for (std::size_t i = 0; i < patch.eavAffectedCount; ++i)
                    if (patch.eavAffected[i] < 0
                        || (std::size_t)patch.eavAffected[i] >= patch.nbPointsBefore)
                    { eavAffectedOk = false; break; }
            }
            const bool eavPatchable =
                eavCut >= 0
                && (std::size_t)eavCut <= numEdges
                && m_edgesAroundVertex.size() == patch.nbPointsBefore
                && eavAffectedOk;
            if (eavPatchable)
            {
                if (m_edgesAroundVertex.capacity() < nbPoints)
                    m_edgesAroundVertex.reserve(nbPoints + 8192);
                m_edgesAroundVertex.resize(nbPoints);   // appends empty shells
                if (patch.eavAffected)
                {
                    for (std::size_t i = 0; i < patch.eavAffectedCount; ++i)
                    {
                        auto& sh = m_edgesAroundVertex[patch.eavAffected[i]];
                        auto it = std::lower_bound(sh.begin(), sh.end(), (EdgeID)eavCut);
                        if (it != sh.end()) sh.erase(it, sh.end());
                    }
                }
                else
                {
                    for (std::size_t v = 0; v < patch.nbPointsBefore; ++v)
                    {
                        auto& sh = m_edgesAroundVertex[v];
                        auto it = std::lower_bound(sh.begin(), sh.end(), (EdgeID)eavCut);
                        if (it != sh.end()) sh.erase(it, sh.end());
                    }
                }
                ok = true;
                for (std::size_t e = (std::size_t)eavCut; e < numEdges && ok; ++e)
                {
                    const Edge& ed = m_edgeR[e];
                    if ((std::size_t)ed[0] >= nbPoints || (std::size_t)ed[1] >= nbPoints) { ok = false; break; }
                    m_edgesAroundVertex[ed[0]].push_back((EdgeID)e);
                    m_edgesAroundVertex[ed[1]].push_back((EdgeID)e);
                }
            }
            else
            {
                // Full clear + fill (the contract; unchanged from OPT-17a).
                if (m_edgesAroundVertex.capacity() < nbPoints)
                    m_edgesAroundVertex.reserve(nbPoints + 8192);
                m_edgesAroundVertex.resize(nbPoints);
                for (std::size_t v = 0; v < nbPoints; ++v)
                    m_edgesAroundVertex[v].clear();
                ok = true;
                for (std::size_t e = 0; e < numEdges && ok; ++e)
                {
                    const Edge& ed = m_edgeR[e];
                    if ((std::size_t)ed[0] >= nbPoints || (std::size_t)ed[1] >= nbPoints) { ok = false; break; }
                    m_edgesAroundVertex[ed[0]].push_back((EdgeID)e);
                    m_edgesAroundVertex[ed[1]].push_back((EdgeID)e);
                }
            }
            s_countEAV += ok ? 1 : 0;
            const double tpEav = tpPhase ? tpMs() : 0.0;

            bool patchOk = ok;
            if (patchOk)
            {
                // Outer growth only - the existing shells hold the PREVIOUS
                // topology (patch.nbPointsBefore == their size).
                if (m_trianglesAroundVertex.capacity() < nbPoints)
                    m_trianglesAroundVertex.reserve(nbPoints + 8192);
                m_trianglesAroundVertex.resize(nbPoints);   // appends empty shells

                for (std::size_t p = 0; p < patch.eraseCount && patchOk; ++p)
                {
                    const int id = patch.eraseIds[p];
                    const int* oc = patch.eraseOldCorners + 3 * p;
                    for (int j = 0; j < 3; ++j)
                    {
                        auto& sh = m_trianglesAroundVertex[oc[j]];
                        auto it = std::find(sh.begin(), sh.end(), (TriangleID)id);
                        if (it == sh.end()) { patchOk = false; break; }   // stale pre-state
                        sh.erase(it);
                    }
                }
                if (patchOk)
                {
                    for (std::size_t p = 0; p < patch.insertCount; ++p)
                    {
                        const int id = patch.insertIds[p];
                        const int* nc = patch.insertNewCorners + 3 * p;
                        for (int j = 0; j < 3; ++j)
                        {
                            auto& sh = m_trianglesAroundVertex[nc[j]];
                            sh.insert(std::upper_bound(sh.begin(), sh.end(), (TriangleID)id), (TriangleID)id);
                        }
                    }
                }
            }

            if (!ok)
            {
                initTopology();   // input inconsistency: the reference path is the contract
                return;
            }
            if (!patchOk)
            {
                rebuildAdjacencyFast();   // precondition broke mid-patch: full rebuild
                return;
            }
            s_countTAV += 1;
            const double tpPatch = tpPhase ? tpMs() : 0.0;

            if (patchVerify)
            {
                // Reference tav from the CURRENT triangles (the exact full-build
                // loop order), compared against the patched array. Outer sized
                // by nbPoints (shells are indexed by VERTEX id, not triangle).
                std::vector<TrianglesAroundVertex> ref(nbPoints);
                for (std::size_t i = 0; i < numTriangles; ++i)
                {
                    const Triangle& t = m_triangle[i];
                    for (unsigned j = 0; j < 3; ++j)
                        ref[t[j]].push_back((TriangleID)i);
                }
                bool eq = m_trianglesAroundVertex.size() >= ref.size();
                for (std::size_t v = 0; v < m_trianglesAroundVertex.size() && eq; ++v)
                {
                    const auto& sh = m_trianglesAroundVertex[v];
                    if (v < ref.size())
                    {
                        if (sh.size() != ref[v].size()
                            || std::memcmp(sh.data(), ref[v].data(), sh.size() * sizeof(sh[0])) != 0)
                            eq = false;
                    }
                    else if (!sh.empty())
                        eq = false;
                }
                if (!eq)
                {
                    // first-difference diagnostics (the reference is authoritative)
                    for (std::size_t v = 0; v < m_trianglesAroundVertex.size(); ++v)
                    {
                        const auto& sh = m_trianglesAroundVertex[v];
                        const bool bad =
                            v < ref.size()
                            ? (sh.size() != ref[v].size()
                               || std::memcmp(sh.data(), ref[v].data(), sh.size() * sizeof(sh[0])) != 0)
                            : !sh.empty();
                        if (!bad) continue;
                        printf("[topo-patch-verify] first diff v=%zu patched=[", v);
                        for (std::size_t k = 0; k < sh.size() && k < 12; ++k) printf("%u ", (unsigned)sh[k]);
                        printf("] ref=[");
                        if (v < ref.size())
                            for (std::size_t k = 0; k < ref[v].size() && k < 12; ++k) printf("%u ", (unsigned)ref[v][k]);
                        printf("]\n");
                        break;
                    }
                }
                printf("[topo-patch-verify] tris=%zu er=%zu in=%zu -> %s\n",
                       numTriangles, patch.eraseCount, patch.insertCount, eq ? "OK" : "MISMATCH");

                // Reference eav from the CURRENT edges (the exact full-build
                // loop order), compared against the patched array. OPT-20:
                // covers the incremental truncation+append path byte for byte.
                {
                    std::vector<sofa::type::vector<EdgeID>> refE(nbPoints);
                    for (std::size_t e = 0; e < numEdges; ++e)
                    {
                        const Edge& ed = m_edgeR[e];
                        if ((std::size_t)ed[0] >= nbPoints || (std::size_t)ed[1] >= nbPoints)
                        {
                            eq = false;   // out-of-range edge: the patched run
                            break;        // fell back (or will) - report loud
                        }
                        refE[ed[0]].push_back((EdgeID)e);
                        refE[ed[1]].push_back((EdgeID)e);
                    }
                    bool eqE = eq;
                    for (std::size_t v = 0; v < m_edgesAroundVertex.size() && eqE; ++v)
                    {
                        const auto& sh = m_edgesAroundVertex[v];
                        if (v < refE.size())
                        {
                            if (sh.size() != refE[v].size()
                                || std::memcmp(sh.data(), refE[v].data(), sh.size() * sizeof(sh[0])) != 0)
                                eqE = false;
                        }
                        else if (!sh.empty())
                            eqE = false;
                    }
                    if (!eqE)
                    {
                        for (std::size_t v = 0; v < m_edgesAroundVertex.size(); ++v)
                        {
                            const auto& sh = m_edgesAroundVertex[v];
                            const bool bad =
                                v < refE.size()
                                ? (sh.size() != refE[v].size()
                                   || std::memcmp(sh.data(), refE[v].data(), sh.size() * sizeof(sh[0])) != 0)
                                : !sh.empty();
                            if (!bad) continue;
                            printf("[topo-patch-verify] first eav diff v=%zu patched=[", v);
                            for (std::size_t k = 0; k < sh.size() && k < 12; ++k) printf("%u ", (unsigned)sh[k]);
                            printf("] ref=[");
                            if (v < refE.size())
                                for (std::size_t k = 0; k < refE[v].size() && k < 12; ++k) printf("%u ", (unsigned)refE[v][k]);
                            printf("]\n");
                            break;
                        }
                    }
                    printf("[topo-patch-verify] eav cut=%d ne=%zu aff=%zu -> %s\n",
                           eavCut, numEdges, patch.eavAffected ? patch.eavAffectedCount : (std::size_t)~0,
                           eqE ? "OK" : "MISMATCH");
                }

                // OPT-21 verify: the on-demand shell builders vs the full
                // reference create loops, over EVERY edge/triangle (verify
                // mode only - O(E log E + EÂ·fan) here is free in production).
                {
                    // reference eit: the literal createEdgesInTriangleArray
                    // with-edges semantics (pair -> its unique edge id; with
                    // deduplicated pairs the lowest id wins, as in the
                    // ascending multimap scan)
                    std::map<std::pair<unsigned, unsigned>, EdgeID> em;
                    for (std::size_t e = 0; e < numEdges; ++e)
                    {
                        const Edge& ed = m_edgeR[e];
                        const unsigned lo = std::min((unsigned)ed[0], (unsigned)ed[1]);
                        const unsigned hi = std::max((unsigned)ed[0], (unsigned)ed[1]);
                        em.emplace(std::make_pair(lo, hi), (EdgeID)e);   // first (lowest) wins
                    }
                    bool vOk = true;
                    std::vector<EdgesInTriangle> refEit(numTriangles);
                    for (std::size_t i = 0; i < numTriangles && vOk; ++i)
                    {
                        const Triangle& t = m_triangle[i];
                        for (unsigned j = 0; j < 3; ++j)
                        {
                            const unsigned v1 = (unsigned)t[(j + 1) % 3];
                            const unsigned v2 = (unsigned)t[(j + 2) % 3];
                            const auto f = em.find(std::make_pair(std::min(v1, v2), std::max(v1, v2)));
                            if (f == em.end()) { vOk = false; break; }
                            refEit[i][j] = f->second;
                        }
                    }
                    // reference tae: the literal create loop (front-insert left, push-back right)
                    std::vector<TrianglesAroundEdge> refTae(numEdges);
                    for (std::size_t i = 0; i < numTriangles; ++i)
                    {
                        const Triangle& t = m_triangle[i];
                        for (unsigned j = 0; j < 3; ++j)
                        {
                            const EdgeID e = refEit[i][j];
                            if (m_edgeR[e][0] == t[(j + 1) % 3])
                                refTae[e].insert(refTae[e].begin(), (TriangleID)i);
                            else
                                refTae[e].push_back((TriangleID)i);
                        }
                    }
                    long badEit = -1, badTae = -1;
                    for (std::size_t i = 0; i < numTriangles && badEit < 0; ++i)
                    {
                        EdgesInTriangle sh;
                        if (!computeEdgesInTriangleShell((TriangleID)i, sh)
                            || std::memcmp(sh.data(), refEit[i].data(), 3 * sizeof(EdgeID)) != 0)
                            badEit = (long)i;
                    }
                    for (std::size_t e = 0; e < numEdges && badTae < 0; ++e)
                    {
                        TrianglesAroundEdge sh;
                        if (!computeTrianglesAroundEdgeShell((EdgeID)e, sh)
                            || sh.size() != refTae[e].size()
                            || std::memcmp(sh.data(), refTae[e].data(), sh.size() * sizeof(sh[0])) != 0)
                            badTae = (long)e;
                    }
                    printf("[topo-patch-verify] shells eitBad=%ld taeBad=%ld -> %s\n",
                           badEit, badTae, (badEit < 0 && badTae < 0 && vOk) ? "OK" : "MISMATCH");
                }
                fflush(stdout);
            }

            if (tpPhase)
            {
                printf("[topo-phases] PATCH nt=%zu ne=%zu nbp=%zu er=%zu in=%zu clears=%.3f eav=%.3f patch=%.3f verify=%.3f tot=%.3f ms readsTAV=%ld readsEAV=%ld\n",
                       numTriangles, numEdges, nbPoints, patch.eraseCount, patch.insertCount,
                       tpClears, tpEav - tpClears, tpPatch, tpMs() - tpPatch, tpMs(), s_readsTAV, g_readsEAV);
                s_readsTAV = 0; g_readsEAV = 0;
                fflush(stdout);
            }
            return;
        }
        // Preconditions failed: fall through to the full build (the contract).
    }

    bool ok = true;

    // ---- 1. edgesInTriangle: flat open-addressing map (min,max) -> lowest edge id
    // (OPT-12: built only in full mode - lazy mode leaves eit/tae empty.)
    std::size_t cap = 16;
    std::vector<unsigned long long> hkeys;
    std::vector<int> hvals;
    std::vector<EdgesInTriangle> eit;
    if (buildAll)
    {
        while (cap < numEdges * 2) cap <<= 1;                    // load factor <= 0.5
        hkeys.assign(cap, ~0ull);
        hvals.assign(cap, -1);
        const std::size_t hmask = cap - 1;
        for (std::size_t e = 0; e < numEdges && ok; ++e)
        {
            const Edge& ed = m_edgeR[e];
            if ((std::size_t)ed[0] >= nbPoints || (std::size_t)ed[1] >= nbPoints) { ok = false; break; }
            const unsigned a = std::min((unsigned)ed[0], (unsigned)ed[1]);
            const unsigned b = std::max((unsigned)ed[0], (unsigned)ed[1]);
            const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
            std::size_t h = (std::size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & hmask;
            while (true)
            {
                if (hkeys[h] == ~0ull) { hkeys[h] = key; hvals[h] = (int)e; break; }
                if (hkeys[h] == key) { hvals[h] = std::min(hvals[h], (int)e); break; }
                h = (h + 1) & hmask;
            }
        }

        if (ok)
        {
            eit.resize(numTriangles);
            for (std::size_t i = 0; i < numTriangles && ok; ++i)
            {
                const Triangle& t = m_triangle[i];
                for (unsigned j = 0; j < 3; ++j)
                {
                    const unsigned a = std::min((unsigned)t[(j+1)%3], (unsigned)t[(j+2)%3]);
                    const unsigned b = std::max((unsigned)t[(j+1)%3], (unsigned)t[(j+2)%3]);
                    const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
                    std::size_t h = (std::size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & hmask;
                    int found = -1;
                    while (true)
                    {
                        if (hkeys[h] == ~0ull) break;                 // absent -> miss
                        if (hkeys[h] == key) { found = hvals[h]; break; }
                        h = (h + 1) & hmask;
                    }
                    if (found < 0) { ok = false; break; }             // inconsistent input
                    eit[i][j] = (EdgeID)found;
                }
            }
        }
    }

    // ---- OPT-7 counting pass: the exact size of every dynamic shell first, so
    // the fills below reserve each inner vector exactly once and build straight
    // into the member arrays (the previous version grew every shell through
    // 2-3 reallocations and then deep-copied all four arrays through assign() -
    // at 80K triangles that is ~800k heap allocations per tear, the dominant
    // part of the measured 40-150 ms initTopo segment). Same elements, same
    // orders: the counts are order-insensitive and the fills below replicate
    // the create*Array order element for element.
    // OPT-16c: in LAZY mode the per-shell counts exist only to pre-size the
    // tav/eav shells - but shells KEEP their capacity across tears (clear()
    // never frees), so a push_back into a cleared shell almost never
    // reallocates (only crack-adjacent shells whose degree grew do, and those
    // are a handful per tear). The counting pass (160K scattered counter
    // updates) + the per-shell reserve() (40Kx2 extra header touches on top of
    // the fills' touch) were ~2-7 ms/tear of redundant memory traffic; the
    // fills alone produce the identical shells (same elements, same orders -
    // the triangle/edge loops are unchanged). The bounds validation the count
    // pass provided is already inline in both fill loops. FULL mode (buildAll)
    // keeps the count pass for cntTAE (the tae build needs per-edge counts).
    std::vector<int> cntTAV, cntEAV, cntTAE;
    if (ok && buildAll)   // OPT-16c: lazy mode skips the counting pass entirely
    {
        cntTAE.assign(numEdges, 0);
        for (std::size_t i = 0; i < numTriangles && ok; ++i)
        {
            const Triangle& t = m_triangle[i];
            for (unsigned j = 0; j < 3; ++j)
            {
                if ((std::size_t)t[j] >= nbPoints) { ok = false; break; }
                ++cntTAE[eit[i][j]];
            }
        }
    }

    const double tpTCount = tpPhase ? tpMs() : 0.0;

    // AB mode: the reference runs FIRST (initTopology on the SAME inputs), the
    // four member arrays are snapshotted, then the fast build below overwrites
    // them in place and is compared against the snapshot. On ANY mismatch the
    // snapshot (the initTopology result) is restored - the reference stays
    // authoritative in AB mode, and the mismatch is loud.
    std::vector<EdgesInTriangle> refEit;
    std::vector<TrianglesAroundVertex> refTav;
    std::vector<TrianglesAroundEdge> refTae;
    std::vector<sofa::type::vector<EdgeID>> refEav;
    if (abMode && ok)
    {
        initTopology();
        refEit.assign(m_edgesInTriangle.begin(), m_edgesInTriangle.end());
        refTav.assign(m_trianglesAroundVertex.begin(), m_trianglesAroundVertex.end());
        refTae.assign(m_trianglesAroundEdge.begin(), m_trianglesAroundEdge.end());
        refEav.assign(m_edgesAroundVertex.begin(), m_edgesAroundVertex.end());
    }

    if (ok)
    {
        // Build in place: the shells hold the PREVIOUS topology's content, so
        // they are cleared first (clear() also reuses their capacity) and then
        // filled directly (OPT-16c: no per-shell reserve - see the counting-
        // pass note above; only shells whose degree grew reallocate).
        // The outer arrays get headroom once so the per-tear resize(nbPoints)
        // does not reallocate the outer vector and move all ~40K inner shells.
        if (m_trianglesAroundVertex.capacity() < nbPoints)
            m_trianglesAroundVertex.reserve(nbPoints + 8192);
        if (m_edgesAroundVertex.capacity() < nbPoints)
            m_edgesAroundVertex.reserve(nbPoints + 8192);
        m_trianglesAroundVertex.resize(nbPoints);
        m_edgesAroundVertex.resize(nbPoints);
        if (buildAll)
        {
            m_trianglesAroundEdge.resize(numEdges);
            for (std::size_t e = 0; e < numEdges; ++e)
            {
                m_trianglesAroundEdge[e].clear();
                m_trianglesAroundEdge[e].reserve(cntTAE[e]);
            }
        }
        else
        {
            // OPT-12 lazy: stale content from the PREVIOUS topology must never
            // be served - the arrays are emptied here and only the const
            // getters (create-on-empty) can rebuild them, from the CURRENT
            // triangles/edges.
            m_trianglesAroundEdge.clear();
            m_edgesInTriangle.clear();
        }
        for (std::size_t v = 0; v < nbPoints; ++v)
        {
            m_trianglesAroundVertex[v].clear();
            m_edgesAroundVertex[v].clear();
        }
    }

    const double tpTShells = tpPhase ? tpMs() - tpTCount : 0.0;

    // ---- 2. trianglesAroundVertex: triangles ascending into the corner shells
    if (ok)
    {
        for (std::size_t i = 0; i < numTriangles && ok; ++i)
        {
            const Triangle& t = m_triangle[i];
            for (unsigned j = 0; j < 3; ++j)
            {
                if ((std::size_t)t[j] >= nbPoints) { ok = false; break; }
                m_trianglesAroundVertex[t[j]].push_back((TriangleID)i);
            }
        }
    }

    // ---- 3. edgesAroundVertex: edges ascending into both endpoint shells
    if (ok)
    {
        for (std::size_t e = 0; e < numEdges && ok; ++e)
        {
            const Edge& ed = m_edgeR[e];
            if ((std::size_t)ed[0] >= nbPoints || (std::size_t)ed[1] >= nbPoints) { ok = false; break; }
            m_edgesAroundVertex[ed[0]].push_back((EdgeID)e);
            m_edgesAroundVertex[ed[1]].push_back((EdgeID)e);
        }
    }
    s_countEAV += ok ? 1 : 0;
    const double tpTFills = tpPhase ? tpMs() - tpTCount - tpTShells : 0.0;
    if (tpPhase)
    {
        printf("[topo-phases] nt=%zu ne=%zu nbp=%zu count=%.3f shells=%.3f fills=%.3f tot=%.3f ms readsTAV=%ld readsEAV=%ld\n",
               numTriangles, numEdges, nbPoints, tpTCount, tpTShells, tpTFills, tpMs(), s_readsTAV, g_readsEAV);
        s_readsTAV = 0; g_readsEAV = 0;
        fflush(stdout);
    }

    // ---- 4. trianglesAroundEdge: the literal createTrianglesAroundEdgeArray loop
    // (insert-at-front for left-of-edge triangles, push_back for right - shells
    // are tiny in a triangulation, so the front inserts are O(shell) cheap).
    // (OPT-12: full mode only - lazy mode leaves tae empty, see above.)
    if (ok && buildAll)
    {
        for (std::size_t i = 0; i < numTriangles && ok; ++i)
        {
            const Triangle& t = m_triangle[i];
            for (unsigned j = 0; j < 3; ++j)
            {
                const EdgeID e = eit[i][j];
                if (m_edgeR[e][0] == t[(j + 1) % 3])
                    m_trianglesAroundEdge[e].insert(m_trianglesAroundEdge[e].begin(), (TriangleID)i);
                else
                    m_trianglesAroundEdge[e].push_back((TriangleID)i);
            }
        }
    }

    if (!ok)
    {
        // Inconsistent input: the reference path's behavior (its warnings /
        // error state) is the contract - reproduce it exactly.
        initTopology();
        return;
    }

    if (buildAll)
        m_edgesInTriangle.assign(eit.begin(), eit.end());

    s_countTAV += 1;   // this call built tav in place
    if (getenv("SOFA_TEARING_TOPO_STATS"))
    {
        printf("[topo-stats] after rebuild: tav=%ld tae=%ld eit=%ld eav=%ld (in-place + lazy create*Array builds)\n",
               s_countTAV, s_countTAE, s_countEIT, s_countEAV);
        fflush(stdout);
    }

    if (abMode)
    {
        auto same = [](const auto& a, const auto& b)
        {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (a[i].size() != b[i].size()
                    || std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(a[i][0])) != 0)
                    return false;
            return true;
        };
        const bool eitEq = same(m_edgesInTriangle, refEit), tavEq = same(m_trianglesAroundVertex, refTav);
        const bool taeEq = same(m_trianglesAroundEdge, refTae), eavEq = same(m_edgesAroundVertex, refEav);
        printf("[topo-ab] tris=%zu edges=%zu eit=%s tav=%s tae=%s eav=%s -> %s\n",
               numTriangles, numEdges,
               eitEq ? "OK" : "MISMATCH", tavEq ? "OK" : "MISMATCH",
               taeEq ? "OK" : "MISMATCH", eavEq ? "OK" : "MISMATCH",
               (eitEq && tavEq && taeEq && eavEq) ? "FAST==REF" : "RESTORED-REF");
        fflush(stdout);
        if (!(eitEq && tavEq && taeEq && eavEq))
        {
            m_edgesInTriangle.assign(refEit.begin(), refEit.end());
            m_trianglesAroundVertex.assign(refTav.begin(), refTav.end());
            m_trianglesAroundEdge.assign(refTae.begin(), refTae.end());
            m_edgesAroundVertex.assign(refEav.begin(), refEav.end());
        }
        return;
    }
}

const sofa::type::vector< CudaTriangleSetTopologyContainer::TrianglesAroundEdge > &CudaTriangleSetTopologyContainer::getTrianglesAroundEdgeArray()
{
    // OPT-12 lazy mode: create-on-empty, same contract as the per-element getter.
    if (m_trianglesAroundEdge.empty() && hasTriangles())
        createTrianglesAroundEdgeArray();
    return m_trianglesAroundEdge;
}

const sofa::type::vector<CudaTriangleSetTopologyContainer::EdgesInTriangle> &CudaTriangleSetTopologyContainer::getEdgesInTriangleArray()
{
    // OPT-12 lazy mode: create-on-empty, same contract as the per-element getter.
    if (m_edgesInTriangle.empty() && hasTriangles())
        createEdgesInTriangleArray();
    return m_edgesInTriangle;
}

const CudaTriangleSetTopologyContainer::TrianglesAroundVertex& CudaTriangleSetTopologyContainer::getTrianglesAroundVertex(PointID id)
{
    if (getenv("SOFA_TEARING_TOPO_PHASES")) s_readsTAV++;   // OPT-16c diagnostic
    if (id < m_trianglesAroundVertex.size())
        return m_trianglesAroundVertex[id];

    return InvalidSet;
}

const CudaTriangleSetTopologyContainer::TrianglesAroundEdge& CudaTriangleSetTopologyContainer::getTrianglesAroundEdge(EdgeID id)
{
    // OPT-12 lazy mode: rebuildAdjacencyFast leaves this array EMPTY until a
    // consumer needs it; the served content is the reference contract.
    // OPT-21: the full create-on-empty is REPLACED by the per-element shell
    // cache - the create's O(mesh) build (once per tear, ~4-5 ms at 80K,
    // paid inside the pick/path stages) and the next commit's O(mesh) clear
    // (measured 2.9-8.5 ms) are both gone; the consumers read a few dozen
    // shells per tear, each computed on demand byte-identically (see
    // computeTrianglesAroundEdgeShell) and memoized until the next topology
    // change (m_shellEpoch). A full array built by initTopology/AB/the array
    // getter is still served directly; a builder inconsistency falls back to
    // the full reference create - its behavior remains the contract.
    // OPT-21: shell cache active ONLY when the tearing engine opted in
    // (enableShellCache) - it is the sole mutator then. Otherwise the OLD
    // OPT-12 create-on-empty semantics apply (the official modifier updates
    // the materialized arrays incrementally and expects them to exist).
    if (m_trianglesAroundEdge.empty() && hasTriangles() && !m_shellCacheEnabled)
    {
        const_cast<CudaTriangleSetTopologyContainer*>(this)->createTrianglesAroundEdgeArray();
    }
    if (!m_trianglesAroundEdge.empty())
    {
        if (id < m_trianglesAroundEdge.size())
            return m_trianglesAroundEdge[id];
        return InvalidSet;
    }
    if (!m_shellCacheEnabled || !hasTriangles())
        return InvalidSet;
    if (m_shellCacheEpoch != m_shellEpoch)
    {
        m_taeShellCache.clear();
        m_eitShellCache.clear();
        m_shellCacheEpoch = m_shellEpoch;
    }
    const auto it = m_taeShellCache.find(id);
    if (it != m_taeShellCache.end())
        return it->second;
    TrianglesAroundEdge sh;
    if (!computeTrianglesAroundEdgeShell(id, sh))
    {
        const_cast<CudaTriangleSetTopologyContainer*>(this)->createTrianglesAroundEdgeArray();
        if (id < m_trianglesAroundEdge.size())
            return m_trianglesAroundEdge[id];
        return InvalidSet;
    }
    return m_taeShellCache.emplace(id, std::move(sh)).first->second;
}

const CudaTriangleSetTopologyContainer::EdgesInTriangle &CudaTriangleSetTopologyContainer::getEdgesInTriangle(const TriangleID id)
{
    // OPT-12 lazy mode: see getTrianglesAroundEdge - the served content is
    // the reference contract.
    // OPT-21: lazy shell cache (see getTrianglesAroundEdge) - the eit shell
    // is the triangle's 3 pair->edge-id lookups over the OPT-20-maintained
    // eav, computed on demand and memoized until the next topology change.
    // OPT-21: shell cache gated on enableShellCache - see getTrianglesAroundEdge.
    if (m_edgesInTriangle.empty() && hasTriangles() && !m_shellCacheEnabled)
    {
        const_cast<CudaTriangleSetTopologyContainer*>(this)->createEdgesInTriangleArray();
    }
    if (!m_edgesInTriangle.empty())
    {
        if (id < m_edgesInTriangle.size())
            return m_edgesInTriangle[id];
        return sofa::core::topology::BaseMeshTopology::InvalidEdgesInTriangles;
    }
    if (!m_shellCacheEnabled || !hasTriangles())
        return sofa::core::topology::BaseMeshTopology::InvalidEdgesInTriangles;
    if (m_shellCacheEpoch != m_shellEpoch)
    {
        m_taeShellCache.clear();
        m_eitShellCache.clear();
        m_shellCacheEpoch = m_shellEpoch;
    }
    const auto it = m_eitShellCache.find(id);
    if (it != m_eitShellCache.end())
        return it->second;
    EdgesInTriangle sh;
    if (!computeEdgesInTriangleShell(id, sh))
    {
        const_cast<CudaTriangleSetTopologyContainer*>(this)->createEdgesInTriangleArray();
        if (id < m_edgesInTriangle.size())
            return m_edgesInTriangle[id];
        return sofa::core::topology::BaseMeshTopology::InvalidEdgesInTriangles;
    }
    return m_eitShellCache.emplace(id, std::move(sh)).first->second;
}

bool CudaTriangleSetTopologyContainer::computeEdgesInTriangleShell(const TriangleID id, EdgesInTriangle& out) const
{
    // OPT-21. Byte-identical to createEdgesInTriangleArray's with-edges
    // branch: for each corner slot j, the edge id whose unordered pair is
    // (t[(j+1)%3], t[(j+2)%3]). The reference multimap scan walks edge ids
    // ascending and returns the first (lowest) match; unordered pairs are
    // unique in the engine's deduplicated edge list, so that single match is
    // the same edge this inline shell scan returns (it walks the eav shell of
    // t[(j+1)%3] in ascending order - the shell OPT-20 keeps byte-identical
    // to the full build - and matches exactly the pair's two endpoints).
    const helper::ReadAccessor< Data< sofa::type::vector<Triangle> > > m_triangle = d_triangle;
    if ((std::size_t)id >= m_triangle.size())
        return false;
    const helper::ReadAccessor< Data< sofa::type::vector<Edge> > > m_edge = d_edge;
    const Triangle& t = m_triangle[id];
    for (unsigned int j = 0; j < 3; ++j)
    {
        const PointID v1 = t[(j + 1) % 3];
        const PointID v2 = t[(j + 2) % 3];
        if (v1 == v2)
            return false;   // degenerate corner: only an explicit (v,v) edge satisfies the reference map lookup
        if ((std::size_t)v1 >= m_edgesAroundVertex.size())
            return false;
        EdgeID found = InvalidID;
        for (const EdgeID eid : m_edgesAroundVertex[v1])
        {
            if ((std::size_t)eid >= m_edge.size())
                return false;
            const Edge& ed = m_edge[eid];
            if (ed[0] == v2 || ed[1] == v2)
            {
                found = eid;
                break;
            }
        }
        if (found == InvalidID)
            return false;   // missing pair: the reference create hits its inconsistency branch
        out[j] = found;
    }
    return true;
}

bool CudaTriangleSetTopologyContainer::computeTrianglesAroundEdgeShell(const EdgeID id, TrianglesAroundEdge& out) const
{
    // OPT-21. Byte-identical to createTrianglesAroundEdgeArray's per-shell
    // result: the create iterates triangles ASCENDING and, for each edge slot
    // of each triangle, front-inserts left-of-edge triangles (edge[0] ==
    // t[(j+1)%3]) while pushing right-of-edge triangles back - so a shell is
    // always [left ids descending] ++ [right ids ascending]. This function
    // rebuilds exactly that from the incrementally maintained tav shells
    // (OPT-17a) + d_edge: the triangles containing the pair are the
    // intersection of the two endpoint shells (both ascending), and a
    // triangle contributes ONE entry per matching corner slot (the create's
    // j loop) - degenerate triangles behave identically.
    const helper::ReadAccessor< Data< sofa::type::vector<Edge> > > m_edgeR = d_edge;
    if ((std::size_t)id >= m_edgeR.size())
        return false;
    if (m_trianglesAroundVertex.size() < (std::size_t)getNbPoints())
        return false;   // tav prerequisite missing: fall back to the full create
    const Edge& ed = m_edgeR[id];
    const PointID a = ed[0], b = ed[1];
    if ((std::size_t)a >= m_trianglesAroundVertex.size()
        || (std::size_t)b >= m_trianglesAroundVertex.size())
        return false;
    const helper::ReadAccessor< Data< sofa::type::vector<Triangle> > > m_triangle = d_triangle;
    const auto& sa = m_trianglesAroundVertex[a];
    const auto& sb = m_trianglesAroundVertex[b];
    TrianglesAroundEdge lefts, rights;
    std::size_t ia = 0, ib = 0;
    while (ia < sa.size() && ib < sb.size())
    {
        if (sa[ia] < sb[ib]) { ++ia; continue; }
        if (sb[ib] < sa[ia]) { ++ib; continue; }
        const TriangleID t = sa[ia];
        // consume ALL equal copies in both shells (duplicates only arise for
        // degenerate triangles; the common SET is what matters - the create
        // adds one entry per matching corner slot, not per shell copy)
        while (ia < sa.size() && sa[ia] == t) ++ia;
        while (ib < sb.size() && sb[ib] == t) ++ib;
        if ((std::size_t)t >= m_triangle.size())
            return false;
        const Triangle& tr = m_triangle[t];
        for (unsigned int j = 0; j < 3; ++j)
        {
            const PointID p1 = tr[(j + 1) % 3];
            const PointID p2 = tr[(j + 2) % 3];
            if (p1 == a && p2 == b)          // left of the edge (the create's rule)
                lefts.push_back(t);
            else if (p1 == b && p2 == a)     // right of the edge
                rights.push_back(t);
        }
    }
    out.clear();
    out.reserve(lefts.size() + rights.size());
    for (std::size_t k = lefts.size(); k-- > 0; )   // ascending -> descending (front-insert order)
        out.push_back(lefts[k]);
    for (const TriangleID t : rights)
        out.push_back(t);
    return true;
}

// ---------------------------------------------------------------------------
// Registration: the scenes instantiate <CudaTriangleSetTopologyContainer>.
// ---------------------------------------------------------------------------
int CudaTriangleSetTopologyContainerClass = core::RegisterObject(
    "Triangle topology container with the SofaCUDA GPU tearing pipeline's adjacency additions (fast/incremental rebuild + lazy shell caches); otherwise stock TriangleSetTopologyContainer behavior")
    .add< CudaTriangleSetTopologyContainer >();

void CudaTriangleSetTopologyContainer::initTopology()
{
    ++m_shellEpoch;   // OPT-21: any topology change invalidates the shell caches
    // Force creation of Edge Neighborhood buffers.
    TriangleSetTopologyContainer::computeCrossElementBuffers();
}

// ---------------------------------------------------------------------------
// OPT-16c/OPT-12 diagnostic counters: the stock create*Array bodies stay in
// SOFA (pristine); the plugin counts their invocations through these virtual
// overrides (SOFA's own code calls the create*Array through `this`, so the
// virtual dispatch reaches the subclass).
// ---------------------------------------------------------------------------
void CudaTriangleSetTopologyContainer::createTrianglesAroundVertexArray()
{
    // OPT-12 diagnostic: how often each shell is (re)built - printed by
    // rebuildAdjacencyFast when SOFA_TEARING_TOPO_STATS=1.
    ++s_countTAV;
    TriangleSetTopologyContainer::createTrianglesAroundVertexArray();
}

void CudaTriangleSetTopologyContainer::createTrianglesAroundEdgeArray()
{
    ++s_countTAE;   // OPT-12 diagnostic
    TriangleSetTopologyContainer::createTrianglesAroundEdgeArray();
}

void CudaTriangleSetTopologyContainer::createEdgesInTriangleArray()
{
    ++s_countEIT;   // OPT-12 diagnostic
    TriangleSetTopologyContainer::createEdgesInTriangleArray();
}

// OPT-16c diagnostic (moved here from the modified SOFA
// EdgeSetTopologyContainer.cpp): count getEdgesAroundVertex reads between
// commits; printed + reset by the [topo-phases] lines in rebuildAdjacencyFast.
const CudaTriangleSetTopologyContainer::EdgesAroundVertex& CudaTriangleSetTopologyContainer::getEdgesAroundVertex(PointID id)
{
    if (getenv("SOFA_TEARING_TOPO_PHASES")) g_readsEAV++;
    return TriangleSetTopologyContainer::getEdgesAroundVertex(id);
}

} // namespace sofa::component::topology::container::dynamic
