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
// InciseAlongEdgeList below is Sofa's upstream v24.12 body carried verbatim
// (renamed to the plugin subclass) plus the three HANG-PROOFING iteration
// caps that used to patch SOFA's TriangleSetGeometryAlgorithms.inl directly.
// Sofa's own file stays pristine upstream; see CudaTriangleSetGeometryAlgorithms.h.

#include <sofa/gpu/cuda/CudaTypes.h>
#include <SofaCUDA/component/topology/container/dynamic/CudaTriangleSetGeometryAlgorithms.h>
#include <SofaCUDA/component/config.h>
#include <SofaCUDA/component/topology/container/dynamic/CudaTriangleSetTopologyModifier.h>

#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyModifier.h>
#include <map>
#include <set>

#include <sofa/core/ObjectFactory.h>

// [Linux port] EdgeID/PointID/etc. are typedef MEMBERS of Topology/BaseMeshTopology
// (not namespace-scope names); MSVC relied on transitive visibility that gcc does
// not have. Same types, purely name resolution.
using EdgeID = sofa::core::topology::BaseMeshTopology::EdgeID;
using PointID = sofa::core::topology::BaseMeshTopology::PointID;
using TriangleID = sofa::core::topology::BaseMeshTopology::TriangleID;
using Edge = sofa::core::topology::BaseMeshTopology::Edge;
using Triangle = sofa::core::topology::BaseMeshTopology::Triangle;

namespace sofa::component::topology::container::dynamic
{

template <class DataTypes>
void CudaTriangleSetGeometryAlgorithms<DataTypes>::init()
{
    TriangleSetGeometryAlgorithms<DataTypes>::init();
    this->getContext()->get(m_containerP);
    this->getContext()->get(m_modifierP);
}

template <class DataTypes>
bool CudaTriangleSetGeometryAlgorithms<DataTypes>::InciseAlongEdgeList(const sofa::type::vector<EdgeID>& edges,
    sofa::type::vector<PointID>& new_points,
    sofa::type::vector<PointID>& end_points,
    bool& reachBorder)
{
    sofa::type::vector< sofa::type::vector< PointID > > p_ancestors;
    sofa::type::vector< sofa::type::vector< SReal > > p_baryCoefs;
    if (!m_containerP || !m_modifierP)
    {
        msg_error() << "InciseAlongEdgeList: topology container or modifier is unavailable; refusing incision.";
        return false;
    }

    PointID next_point = m_containerP->getNbPoints();
    TriangleID next_triangle = (TriangleID)m_containerP->getNbTriangles();
    sofa::type::vector< Triangle > new_triangles;
    sofa::type::vector< TriangleID > new_triangles_id;
    sofa::type::vector< TriangleID > removed_triangles;
    sofa::type::vector< sofa::type::vector< TriangleID > >  triangles_ancestors;
    sofa::type::vector< sofa::type::vector< SReal > >  triangles_barycoefs;


    const size_t nbEdges = edges.size();
    if (nbEdges == 0)
    {
        msg_error() << "InciseAlongEdgeList: refusing an empty edge chain.";
        return false;
    }
    for (size_t i = 0; i < nbEdges; ++i)
    {
        if (static_cast<size_t>(edges[i]) >= m_containerP->getNbEdges())
        {
            msg_error() << "InciseAlongEdgeList: edge id " << edges[i]
                        << " at chain index " << i << " is outside the live topology ("
                        << m_containerP->getNbEdges() << " edges).";
            return false;
        }
    }
    sofa::type::vector<PointID> init_points;
    Edge edge;
    edge = m_containerP->getEdge(edges[0]);
    init_points.push_back(edge[0]);
    init_points.push_back(edge[1]);
    if (nbEdges > 1)
    {
        edge = m_containerP->getEdge(edges[1]);
        if (init_points[0] == edge[0] || init_points[0] == edge[1])
        {
            // swap the first points
            PointID t = init_points[0];
            init_points[0] = init_points[1];
            init_points[1] = t;
        }
        // add the rest of the points
        for (size_t i = 1; i < nbEdges; ++i)
        {
            edge = m_containerP->getEdge(edges[i]);
            if (edge[0] == init_points.back())
                init_points.push_back(edge[1]);
            else if (edge[1] == init_points.back())
                init_points.push_back(edge[0]);
            else
            {
                msg_error() << "Edges are not connected after number " << i - 1 << " : " << edges;
                return false;
            }
        }
    }

    sofa::type::vector< std::pair<TriangleID, TriangleID> > init_triangles;
    for (size_t i = 0; i < nbEdges; ++i)
    {
        const sofa::type::vector<TriangleID>& shell = m_containerP->getTrianglesAroundEdge(edges[i]);
        if (shell.size() != 2)
        {
            msg_error() << "Cannot split an edge with " << shell.size() << "!=2 attached triangles. Around edge: " << edges[i];
            msg_error() << "Which is composed of vertex: " << m_containerP->getEdge(edges[i]);
            return false;
        }
        init_triangles.push_back(std::make_pair(shell[0], shell[1]));
    }

    bool beginOnBorder = (m_containerP->getTrianglesAroundVertex(init_points.front()).size() < m_containerP->getEdgesAroundVertex(init_points.front()).size());
    bool endOnBorder = (m_containerP->getTrianglesAroundVertex(init_points.back()).size() < m_containerP->getEdgesAroundVertex(init_points.back()).size());

    if (!beginOnBorder) end_points.push_back(init_points.front());
    if (!endOnBorder) end_points.push_back(init_points.back());
    else
        reachBorder = true;

    /// STEP 1: Create the new points corresponding the one of the side of the now separated edges
    const size_t first_new_point = beginOnBorder ? 0 : 1;
    const size_t last_new_point = endOnBorder ? init_points.size() - 1 : init_points.size() - 2;
    std::map<PointID, PointID> splitMap;
    for (size_t i = first_new_point; i <= last_new_point; ++i)
    {
        PointID p = init_points[i];
        p_ancestors.resize(p_ancestors.size() + 1);
        sofa::type::vector< PointID >& ancestors = p_ancestors.back();
        p_baryCoefs.resize(p_baryCoefs.size() + 1);
        auto& baryCoefs = p_baryCoefs.back();
        ancestors.push_back(p);
        baryCoefs.push_back(1.0);
        new_points.push_back(next_point);
        splitMap[p] = next_point;
        ++next_point;
    }

    // STEP 2: Find all triangles that need to be attached to the new points
    std::set<TriangleID> updatedTriangles;

    // Every edge was range-checked above and its two-triangle shell was
    // validated before this first shell access.
    TriangleID t0 = m_containerP->getTrianglesAroundEdge(edges[0])[0];
    if (beginOnBorder)
    {
        // STEP 2a: Find the triangles linking the first edge to the border
        // HANG-PROOFING: this rotation is unbounded in stock SOFA - when the edge
        // chain touches a previously incised (already duplicated, non-manifold)
        // region, the rotation can cycle forever (observed hanging the tearing
        // demo after ~17 incisions along one crack). A generous iteration cap
        // turns the pathological case into a clean failure return instead.
        TriangleID tid = t0;
        PointID p0 = init_points[0];
        PointID p1 = init_points[1];
        int guard = 0;
        for (;;)
        {
            if (++guard > 100000)
            {
                msg_error() << "InciseAlongEdgeList: rotation around point " << p0
                            << " did not reach the border within " << guard << " steps "
                            << "(non-manifold/incised topology) - aborting the incision.";
                return false;
            }
            updatedTriangles.insert(tid);
            Triangle t = m_containerP->getTriangle(tid);
            PointID p2 = m_containerP->getOtherPointInTriangle(t, p0, p1);
            EdgeID e = m_containerP->getEdgeIndex(p0, p2);
            const sofa::core::topology::BaseMeshTopology::TrianglesAroundEdge& etri = m_containerP->getTrianglesAroundEdge(e);
            if (etri.size() != 2) break; // border or non-manifold edge
            if (etri[0] == tid)
                tid = etri[1];
            else
                tid = etri[0];
            p1 = p2;
        }
    }

    // STEP 2b: Find the triangles linking each edge to the next, by starting from the last triangle, rotate around each point until the next point is reached
    for (size_t i = 0; i < nbEdges - 1; ++i)
    {
        PointID p1 = init_points[i];
        PointID p0 = init_points[i + 1];
        PointID pnext = init_points[i + 2];
        TriangleID tid = t0;
        int guard = 0;
        for (;;)
        {
            // HANG-PROOFING (see STEP 2a): an unbounded rotation around an already
            // incised point cycles forever - cap it and fail the incision cleanly.
            if (++guard > 100000)
            {
                msg_error() << "InciseAlongEdgeList: rotation around point " << p0
                            << " did not reach the next chain point within " << guard
                            << " steps (non-manifold/incised topology) - aborting the incision.";
                return false;
            }
            updatedTriangles.insert(tid);
            Triangle t = m_containerP->getTriangle(tid);
            PointID p2 = m_containerP->getOtherPointInTriangle(t, p0, p1);
            if (p2 == pnext) break;
            EdgeID e = m_containerP->getEdgeIndex(p0, p2);

            const sofa::core::topology::BaseMeshTopology::TrianglesAroundEdge& etri = m_containerP->getTrianglesAroundEdge(e);
            if (etri.size() < 2) break; // border or non-manifold edge
            if (etri[0] == tid)
                tid = etri[1];
            else
                tid = etri[0];
            p1 = p2;
        }
        t0 = tid;
    }
    if (endOnBorder)
    {
        // STEP 2c: Find the triangles linking the last edge to the border
        TriangleID tid = t0;
        PointID p0 = init_points[nbEdges];
        PointID p1 = init_points[nbEdges - 1];
        int guard = 0;
        for (;;)
        {
            // HANG-PROOFING (see STEP 2a)
            if (++guard > 100000)
            {
                msg_error() << "InciseAlongEdgeList: end rotation around point " << p0
                            << " did not reach the border within " << guard << " steps "
                            << "(non-manifold/incised topology) - aborting the incision.";
                return false;
            }
            updatedTriangles.insert(tid);
            Triangle t = m_containerP->getTriangle(tid);
            PointID p2 = m_containerP->getOtherPointInTriangle(t, p0, p1);
            EdgeID e = m_containerP->getEdgeIndex(p0, p2);
            const sofa::core::topology::BaseMeshTopology::TrianglesAroundEdge& etri = m_containerP->getTrianglesAroundEdge(e);
            if (etri.size() != 2) break; // border or non-manifold edge
            if (etri[0] == tid)
                tid = etri[1];
            else
                tid = etri[0];
            p1 = p2;
        }
    }

    // STEP 3: Create new triangles by replacing indices of split points in the list of triangles to update
    for (std::set<TriangleID>::const_iterator it = updatedTriangles.begin(), itend = updatedTriangles.end(); it != itend; ++it)
    {
        TriangleID tid = *it;
        Triangle t = m_containerP->getTriangle(tid);
        bool changed = false;
        for (int c = 0; c < 3; ++c)
        {
            std::map<PointID, PointID>::iterator itsplit = splitMap.find(t[c]);
            if (itsplit != splitMap.end())
            {
                t[c] = itsplit->second;
                changed = true;
            }
        }
        if (!changed)
        {
            msg_error() << "Triangle " << tid << " ( " << t << " ) was flagged as updated but no change was found.";
        }
        else
        {
            new_triangles.push_back(t);
            new_triangles_id.push_back(next_triangle++);
            removed_triangles.push_back(tid);

            // Taking into account ancestors for adding triangles
            triangles_ancestors.resize(triangles_ancestors.size() + 1);
            triangles_barycoefs.resize(triangles_barycoefs.size() + 1);

            triangles_ancestors[triangles_ancestors.size() - 1].push_back(tid);
            triangles_barycoefs[triangles_barycoefs.size() - 1].push_back(1.0); //that is the question... ??
        }
    }

    // FINAL STEP : Apply changes
    // Create all the points registered to be created
    // (The stock GWA reaches the protected addPointsProcess/addPointsWarning
    // through its friendship with TriangleSetTopologyModifier; friendship is
    // not inherited, so this subclass relays them through the plugin
    // modifier's public forwarders - identical calls, identical arguments.)
    auto* modRelay = dynamic_cast<CudaTriangleSetTopologyModifier*>(m_modifierP);
    if (modRelay == nullptr)
    {
        msg_error() << "InciseAlongEdgeList: the scene's topology modifier is not "
                    << "CudaTriangleSetTopologyModifier (the plugin relays the protected "
                    << "point-creation calls through it); aborting the incision.";
        return false;
    }
    modRelay->inciseAddPointsProcess(sofa::Size(p_ancestors.size()));

    // Warn for the creation of all the points registered to be created
    modRelay->inciseAddPointsWarning(sofa::Size(p_ancestors.size()), p_ancestors, p_baryCoefs);

    //Add and remove triangles lists
    m_modifierP->addRemoveTriangles(sofa::Size(new_triangles.size()), new_triangles, new_triangles_id, triangles_ancestors, triangles_barycoefs, removed_triangles);

    return true;
}

template class CudaTriangleSetGeometryAlgorithms<sofa::gpu::cuda::CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template class CudaTriangleSetGeometryAlgorithms<sofa::gpu::cuda::CudaVec3dTypes>;
#endif

// NOTE: named ...CudaClass because the plugin's legacy sofa/gpu/cuda/CudaSetTopology.cpp
// TU already defines int CudaTriangleSetGeometryAlgorithmsClass for the STOCK GWA
// registration (LNK2005 otherwise). The registration *name* (component type in XML)
// comes from the .add<> argument, not from this variable.
int CudaTriangleSetGeometryAlgorithmsCudaClass = core::RegisterObject(
    "Triangle geometry algorithms with the SofaCUDA GPU tearing pipeline's hang-proofed InciseAlongEdgeList (bounded STEP 2a/2b/2c rotations); otherwise stock TriangleSetGeometryAlgorithms behavior")
    .add< CudaTriangleSetGeometryAlgorithms<sofa::gpu::cuda::CudaVec3fTypes> >()
#ifdef SOFA_GPU_CUDA_DOUBLE
    .add< CudaTriangleSetGeometryAlgorithms<sofa::gpu::cuda::CudaVec3dTypes> >()
#endif
    ;

} // namespace sofa::component::topology::container::dynamic
