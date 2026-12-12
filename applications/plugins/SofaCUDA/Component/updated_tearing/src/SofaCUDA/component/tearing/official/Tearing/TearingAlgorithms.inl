/*****************************************************************************
 *                 - Copyright (C) - 2020 - InfinyTech3D -                   *
 *                                                                           *
 * This file is part of the Tearing plugin for the SOFA framework.           *
 *                                                                           *
 * Commercial License Usage:                                                 *
 * Licensees holding valid commercial license from InfinyTech3D may use this *
 * file in accordance with the commercial license agreement provided with    *
 * the Software or, alternatively, in accordance with the terms contained in *
 * a written agreement between you and InfinyTech3D. For further information *
 * on the licensing terms and conditions, contact: contact@infinytech3d.com  *
 *                                                                           *
 * GNU General Public License Usage:                                         *
 * Alternatively, this file may be used under the terms of the GNU General   *
 * Public License version 3. The licenses are as published by the Free       *
 * Software Foundation and appearing in the file LICENSE.GPL3 included in    *
 * the packaging of this file. Please review the following information to    *
 * ensure the GNU General Public License requirements will be met:           *
 * https://www.gnu.org/licenses/gpl-3.0.html.                                *
 *                                                                           *
 * Authors: see Authors.txt                                                  *
 * Further information: https://infinytech3d.com                             *
 ****************************************************************************/
#pragma once
#include <Tearing/TearingAlgorithms.h>
#include <Tearing/StageProfiler.h>   // [STAGE-PROFILER] timing only - no behavior change


namespace sofa::component
{

using type::vector;
using namespace sofa::core::topology;

template <class DataTypes>
TearingAlgorithms<DataTypes>::TearingAlgorithms(sofa::core::topology::BaseMeshTopology* _topology,
    TriangleSetTopologyModifier* _modifier,
    TriangleSetGeometryAlgorithms<DataTypes>* _triangleGeo)
    : m_topology(_topology)
    , m_modifier(_modifier)
    , m_triangleGeo(_triangleGeo)
    , m_fractureNumber(0)
{

}


template <class DataTypes>
TearingAlgorithms<DataTypes>::~TearingAlgorithms()
{

}


template<class DataTypes>
inline TriangleID TearingAlgorithms<DataTypes>::computeIntersectionNeighborTriangle(const Index ptAId, const Coord& ptA, const Coord& normalizedFractureDirection, Coord& ptB)
{
    // Get triangle in the fracture direction
    TriangleID theTriId = m_triangleGeo->getTriangleInDirection(ptAId, normalizedFractureDirection);
    
    // If not, could be on the border. Return invalidID
    if (theTriId > this->m_topology->getNbTriangles() - 1)
        return sofa::InvalidID;

    // If it exists, get triangle and search for ptAId local index in the triangle
    const Triangle& theTri = this->m_topology->getTriangle(theTriId);
    PointID localAId = sofa::InvalidID;
    for (PointID vertex_id = 0; vertex_id < 3; vertex_id++)
    {
        if (theTri[vertex_id] == ptAId)
        {
            localAId = vertex_id;
            break;
        }
    }

    // Get the opposite edge
    EdgeID oppositeEdgeId = this->m_topology->getEdgesInTriangle(theTriId)[localAId];
    Edge oppositeEdge = this->m_topology->getEdge(oppositeEdgeId);


    //Building point B such that to be sure that AB intersects CD, based on "Losange"
    const Coord pE0 = this->m_triangleGeo->getPointPosition(oppositeEdge[0]);
    const Coord pE1 = this->m_triangleGeo->getPointPosition(oppositeEdge[1]);

    const Real AC_length = (pE0 - ptA).norm();
    const Real AD_length = (pE1 - ptA).norm();
    const Real Length = AC_length + AD_length;

    ptB = ptA + Length * normalizedFractureDirection;

    // Compute intersection on the opposite edge
    // [24.12 shim] v25.12's TriangleSetGeometryAlgorithms::computeSegmentTriangleIntersectionInPlane
    // does not exist in v24.12 - redirected to the Tearing24Compat.h substitute with identical
    // semantics (segment vs the triangle's 3 edges, coplanar; barycoef 1.0 at the edge's first vertex).
    sofa::type::vector<EdgeID> intersectedEdges;
    sofa::type::vector<Real> baryCoefs;
    sofa::component::topology::container::dynamic::computeSegmentTriangleIntersectionInPlane(m_triangleGeo, this->m_topology, ptA, ptB, theTriId, intersectedEdges, baryCoefs);

    bool found = false;
    for (unsigned int i=0; i< intersectedEdges.size(); ++i)
    {
        if (intersectedEdges[i] == oppositeEdgeId)
        {
            found = true;
            ptB = pE0 * baryCoefs[i] + pE1 * (1 - baryCoefs[i]);
            break;
        }
    }

    if (!found)
        return sofa::InvalidID;
    else
        return theTriId;
}



template <class DataTypes>
void TearingAlgorithms<DataTypes>::computeFracturePath(const Coord& pA, Index triId, const Coord pB, const Coord pC)
{

}



template <class DataTypes>
void TearingAlgorithms<DataTypes>::computeFracturePath(FracturePath& my_fracturePath)
{

}



template <class DataTypes>
void TearingAlgorithms<DataTypes>::algoFracturePath(Coord Pa, Index indexA, Coord Pb, Coord Pc, 
    const Index indexTriangleMaxStress, const Coord principalStressDirection, const VecCoord& input_position)
{
    m_fracturePath.clear();
    m_fracturePath.push_back(Pa);
    double EPS = 1e-8;
    const type::Vec3 backward = Pb - Pa;
    const type::Vec3 forward = Pc - Pa;

    // [STAGE-PROFILER] their stage 5: the two march legs
    const std::chrono::steady_clock::time_point _sp5 = std::chrono::steady_clock::now();

    //computeSegmentMeshIntersection [Pa;Pc]
    
    bool sideC_resumed = true;
    Index current_triangle = m_triangleGeo->getTriangleInDirection(indexA, forward);

    bool triangleInDirectionC = true;
    //no triangle around Pa in the direction Pc
    if (current_triangle > m_topology->getNbTriangles() - 1)
    {
        sideC_resumed = false;
        triangleInDirectionC = false;
    }

    bool pointC_inTriangle = false;
    Index triangleC = -1;
    VecIds edges_listC;
    vector< double > coordsEdge_listC;
    bool PATH_C_IS_OK = false;
    if (sideC_resumed)
    {
        PATH_C_IS_OK = computeSegmentMeshIntersection(Pa, indexA, Pc, pointC_inTriangle, triangleC, edges_listC, coordsEdge_listC, input_position);

    }
    m_fracturePath.push_back(Pc);

    //computeSegmentMeshIntersection [Pa;Pb]
    bool sideB_resumed = true;
    current_triangle = m_triangleGeo->getTriangleInDirection(indexA, backward);
   
    bool triangleInDirectionB = true;
    //no triangle around Pa in the direction Pb
    if (current_triangle > m_topology->getNbTriangles() - 1)
    {
        sideB_resumed = false;
        triangleInDirectionB = false;
    }

    bool pointB_inTriangle = false;
    Index triangleB = -1;
    VecIds edges_listB;
    vector< double > coordsEdge_listB;
    bool PATH_B_IS_OK = false;
    if (sideB_resumed)
        PATH_B_IS_OK = computeSegmentMeshIntersection(Pa, indexA, Pb, pointB_inTriangle, triangleB, edges_listB, coordsEdge_listB, input_position);
    m_fracturePath.push_back(Pb);
    // [STAGE-PROFILER] stage 5 stop
    tearing_cpu_stageprofiler::stage(4).add(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _sp5).count());

    //intersections with the mesh exists 
    if (PATH_C_IS_OK || PATH_B_IS_OK)
    {
        vector< sofa::geometry::ElementType> topoPath_list;
        VecIds indices_list;
        vector< typename TriangleSetGeometryAlgorithms<DataTypes>::Vec3 > coords_list;  // [24.12 shim] template-dependent Vec3
        int sizeB, sizeC;

        //convert path through different element
        // [STAGE-PROFILER] their stage 6: path adaptation + edge fixups
        const std::chrono::steady_clock::time_point _sp6 = std::chrono::steady_clock::now();
        pathAdaptationObject(
            EPS,
            pointB_inTriangle, triangleB, Pb, edges_listB, coordsEdge_listB, sizeB,
            Pa, indexA,
            pointC_inTriangle, triangleC, Pc, edges_listC, coordsEdge_listC, sizeC,
            topoPath_list, indices_list, coords_list);

        if (topoPath_list.size() > 1)
        {
            // TODO: Temporary Fix. To be removed and changed when new TriangleSubvidier are integrated in SOFA.
            bool rmFirstEdge = false;
            if (topoPath_list[0] == sofa::geometry::ElementType::EDGE)
            {
                // first point is on an edge. Need to split triangle
                auto triAEdge = m_topology->getTrianglesAroundEdge(indices_list[0]);
                const Edge& ed = m_topology->getEdge(indices_list[0]);

                for (auto triId : triAEdge)
                {
                    auto bary = m_triangleGeo->computeTriangleCenter(triId);
                    type::Vec3 dir = bary - Pb;
                    auto sign = type::dot(dir, backward);
                    if (sign > 0.0)
                    {
                        const Triangle& tri = m_topology->getTriangle(triId);

                        Index idE = 0;
                        for (int j = 0; j < 3; ++j)
                        {
                            if (tri[j] != ed[0] && tri[j] != ed[1]) {
                                idE = j;
                                break;
                            }
                        }

                        topoPath_list.insert(topoPath_list.begin(), sofa::geometry::ElementType::POINT);
                        indices_list.insert(indices_list.begin(), tri[idE]);
                        coords_list.insert(coords_list.begin(), type::Vec3(1.0, 0.0, 0.0));
                        rmFirstEdge = true;
                    }
                }
            }

            // TODO: Temporary Fix. To be removed and changed when new TriangleSubvidier are integrated in SOFA.
            bool rmLastEdge = false;
            if (topoPath_list.back() == sofa::geometry::ElementType::EDGE)
            {
                // first point is on an edge. Need to split triangle
                auto triAEdge = m_topology->getTrianglesAroundEdge(indices_list.back());
                const Edge& ed = m_topology->getEdge(indices_list.back());

                for (auto triId : triAEdge)
                {
                    auto bary = m_triangleGeo->computeTriangleCenter(triId);
                    type::Vec3 dir = bary - Pc;
                    auto sign = type::dot(dir, forward);
                    if (sign > 0.0)
                    {
                        const Triangle& tri = m_topology->getTriangle(triId);

                        Index idE = 0;
                        for (int j = 0; j < 3; ++j)
                        {
                            if (tri[j] != ed[0] && tri[j] != ed[1]) {
                                idE = j;
                                break;
                            }
                        }

                        topoPath_list.push_back(sofa::geometry::ElementType::POINT);
                        indices_list.push_back(tri[idE]);
                        coords_list.push_back(type::Vec3(1.0, 0.0, 0.0));
                        rmLastEdge = true;
                    }
                }
            }

            // [STAGE-PROFILER] stage 6 stop
            tearing_cpu_stageprofiler::stage(5).add(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _sp6).count());



            //split along path
            int snapingValue = 0;
            int snapingBorderValue = 0;
            vector< Index > new_edges;
            int result;
            // [STAGE-PROFILER] their stage 7: splitting (SplitAlongPath)
            const std::chrono::steady_clock::time_point _sp7 = std::chrono::steady_clock::now();
            result = splitting(snapingValue, snapingBorderValue, Pa, Pb, Pc, sizeB, sizeC, topoPath_list, indices_list, coords_list, new_edges);
            if (std::getenv("SOFA_TEARING_DEEP_SPLIT") != nullptr)
            {
                std::printf("[dsplit-post] result=%d nbPoints=%d nbTriangles=%d pathLen=%d sizeB=%d sizeC=%d\n",
                            result, (int)m_topology->getNbPoints(), (int)m_topology->getNbTriangles(),
                            (int)topoPath_list.size(), sizeB, sizeC);
                std::fflush(stdout);
            }
            // [STAGE-PROFILER] stage 7 stop
            tearing_cpu_stageprofiler::stage(6).add(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _sp7).count());

            if (result > 0)
            {
                // TODO: hack to be removed
                if (rmFirstEdge)
                    new_edges.erase(new_edges.begin());
                if (rmLastEdge)
                    new_edges.pop_back();

                //incise along new_edges
                VecIds new_points;
                VecIds end_points;
                bool reachBorder = false;
                // [STAGE-PROFILER] their stage 8: incise
                const std::chrono::steady_clock::time_point _sp8 = std::chrono::steady_clock::now();
                bool incision_ok = m_triangleGeo->InciseAlongEdgeList(new_edges, new_points, end_points, reachBorder);
                if (std::getenv("SOFA_TEARING_DEEP_SPLIT") != nullptr)
                {
                    std::printf("[dincise-post] ok=%d nbPoints=%d nbTriangles=%d nEdges=%d\n",
                                (int)incision_ok, (int)m_topology->getNbPoints(),
                                (int)m_topology->getNbTriangles(), (int)new_edges.size());
                    std::fflush(stdout);
                }
                // [STAGE-PROFILER] stage 8 stop
                tearing_cpu_stageprofiler::stage(7).add(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _sp8).count());

              
                if (!incision_ok)
                {
                    dmsg_error("TopologicalChangeManager") << " in InciseAlongEdgeList";
                    return;
                }
                m_fractureNumber += 1;
            }
        }


        topoPath_list.clear();
        indices_list.clear();
        coords_list.clear();
    }
    //there is no intersection with the mesh,either in direction of Pb or Pc, we have to see if it is a T-junction or a X-junction in point Pa
    else if (!triangleInDirectionB && !triangleInDirectionC && m_topology->getTrianglesAroundVertex(indexA).size() > 1)
    {
        // [JUNCTION-TRACE] diagnostic-only (SOFA_TEARING_JUNCTION_TRACE): the
        // official no-intersection T/X-junction classification inputs and the
        // resulting topological operation, so the GPU kernel's replication can
        // be compared against the reference byte for byte. Read-only.
        const bool jTrace = (std::getenv("SOFA_TEARING_JUNCTION_TRACE") != nullptr);
        VecIds indexTriangleList = m_topology->getTrianglesAroundVertex(indexA);
        VecIds indexTriangleListSide1;
        VecIds indexTriangleListSide2;
        BaseMeshTopology::SeqTriangles triangleList2;

        indexTriangleListSide1.push_back(indexTriangleMaxStress);
        Triangle t = m_topology->getTriangle(indexTriangleMaxStress);
        int k0 = (t[0] == indexA) ? 0 : 1;
        k0 = (t[k0] == indexA) ? k0 : 2;

        Coord normal = principalStressDirection;
        Coord p0a = input_position[t[k0]];
        Coord p1a = input_position[t[(3 + (k0 + 1)) % 3]];
        Coord vec_a = p1a - p0a;
        if (jTrace)
        {
            std::printf("[junction-official] indexA=%d seedTri=%d fanN=%zu k0=%d"
                        " normal=(%.17g,%.17g,%.17g) vec_a=(%.17g,%.17g,%.17g) da=%.17g\n",
                        (int)indexA, (int)indexTriangleMaxStress, indexTriangleList.size(),
                        k0, normal[0], normal[1], normal[2],
                        vec_a[0], vec_a[1], vec_a[2], (double)(vec_a * normal));
            std::printf("[junction-official] fan:");
            for (unsigned int i = 0; i < indexTriangleList.size(); ++i)
                std::printf(" %d", (int)indexTriangleList[i]);
            std::printf("\n");
            std::fflush(stdout);
        }

        for (unsigned int i = 0; i < indexTriangleList.size(); i++)
        {
            if (indexTriangleList[i] != indexTriangleMaxStress)
            {
                Triangle t_i = m_topology->getTriangle(indexTriangleList[i]);
                int k_i = (t_i[0] == indexA) ? 0 : 1;
                k_i = (t_i[k_i] == indexA) ? k_i : 2;

                Coord p0b = input_position[t_i[k_i]];
                Coord p1b = input_position[t_i[(3 + (k_i + 1)) % 3]];
                Coord vec_b = p1b - p0b;

                if (jTrace)
                {
                    std::printf("[junction-official]   tri=%d k_i=%d row=(%d,%d,%d)"
                                " vec_b=(%.17g,%.17g,%.17g) db=%.17g side=%s\n",
                                (int)indexTriangleList[i], k_i,
                                (int)t_i[0], (int)t_i[1], (int)t_i[2],
                                vec_b[0], vec_b[1], vec_b[2],
                                (double)(vec_b * normal),
                                ((vec_a * normal) * (vec_b * normal) > 0) ? "1" : "2");
                    std::fflush(stdout);
                }

                //TriangleList[i] is on same side of line [Pb;Pc] than TriangleA
                if ((vec_a * normal) * (vec_b * normal) > 0)
                {
                    indexTriangleListSide1.push_back(indexTriangleList[i]);
                }
                //TriangleList[i] is on the other side of line [Pb;Pc] than TriangleA
                else
                {
                    indexTriangleListSide2.push_back(indexTriangleList[i]);
                    triangleList2.push_back(m_topology->getTriangle(indexTriangleList[i]));
                }
            }
        }
        //there is some triangles on the other side of line [Pb;Pc] so it's a X-junction, we have to incise at Pa
        if (indexTriangleListSide2.size() > 0)
        {
            Index indexNewPoint = m_topology->getNbPoints();
            Index indexNewTriangle = m_topology->getNbTriangles();

            VecIds indexs_ancestor;
            indexs_ancestor.push_back(indexA);
            vector< VecIds > ancestors;
            ancestors.push_back(indexs_ancestor);
            vector<double> barycoefs;
            barycoefs.push_back(1.0);
            vector< vector<double> > coefs;
            coefs.push_back(barycoefs);
            m_modifier->addPoints(1, ancestors, coefs);


            vector< Triangle > triangles2Add;
            vector< Index > trianglesIndex2Add;
            vector< vector< Index > > triangles_ancestors;
            vector< vector< SReal > > triangles_baryCoefs;
            barycoefs.clear();
            barycoefs.push_back(1.0);
            barycoefs.push_back(1.0);
            barycoefs.push_back(1.0);
            for (unsigned int i = 0; i < triangleList2.size(); i++)
            {
                Triangle t = triangleList2[i];
                Triangle new_triangle;
                for (unsigned int j = 0; j < 3; j++)
                {
                    if (t[j] == indexA)
                    {
                        new_triangle[j] = indexNewPoint;
                    }
                    else
                    {
                        new_triangle[j] = t[j];
                    }
                }
                triangles2Add.push_back(new_triangle);
                trianglesIndex2Add.push_back(indexNewTriangle++);
                triangles_ancestors.resize(triangles_ancestors.size() + 1);
                triangles_baryCoefs.resize(triangles_baryCoefs.size() + 1);
                triangles_ancestors[triangles_ancestors.size() - 1].push_back(indexTriangleListSide2[i]);
                triangles_baryCoefs[triangles_baryCoefs.size() - 1].push_back(1.0);

            }
            m_modifier->addRemoveTriangles(indexTriangleListSide2.size(), triangles2Add, trianglesIndex2Add, triangles_ancestors, triangles_baryCoefs, indexTriangleListSide2);
            m_fractureNumber += 1;
            if (jTrace)
            {
                std::printf("[junction-official] X-JUNCTION newPoint=%d nSide2=%zu nbPts=%d nbTri=%d\n",
                            (int)indexNewPoint, indexTriangleListSide2.size(),
                            (int)m_topology->getNbPoints(), (int)m_topology->getNbTriangles());
                // the final rows at the removed slots: exposes the container's
                // add-then-remove(swap) slot mapping for the GPU replication.
                for (unsigned int i = 0; i < indexTriangleListSide2.size(); ++i)
                {
                    const Triangle& row = m_topology->getTriangle(indexTriangleListSide2[i]);
                    std::printf("[junction-official]   slot=%d <- row=(%d,%d,%d)\n",
                                (int)indexTriangleListSide2[i],
                                (int)row[0], (int)row[1], (int)row[2]);
                }
                std::fflush(stdout);
            }
        }
        //no triangle on the other side of line [Pb;Pc] so it's a T-junction, we have to skip Pa on the next detection
        else
        {
            int a = m_fractureNumber;
            int b = indexTriangleMaxStress;
            m_TjunctionTriangle.push_back({ {a},{b} });
            if (jTrace)
            {
                std::printf("[junction-official] T-JUNCTION fracture=%d seedTri=%d nbPts=%d nbTri=%d side1=%zu\n",
                            a, b, (int)m_topology->getNbPoints(),
                            (int)m_topology->getNbTriangles(), indexTriangleListSide1.size());
                std::fflush(stdout);
            }

        }
    }
}

template <class DataTypes>
bool TearingAlgorithms<DataTypes>::computeSegmentMeshIntersection(
    Coord Pa,
    Index indexA,
    Coord endPoint,
    bool& endPoint_inTriangle,
    Index& endPointTriangle,
    VecIds& edges_list,
    vector<double>& coordsEdge_list,
    const VecCoord& input_position)
{
    bool PATH_IS_OK = false;
    double EPS = 1e-8;
    VecIds triangle_list;

    bool resume = true;
    Coord current_point = Pa;
    Index current_triangle = m_triangleGeo->getTriangleInDirection(indexA, endPoint - current_point);
    triangle_list.push_back(current_triangle);
    if (current_triangle > m_topology->getNbTriangles() - 1)
        resume = false;
    Index ind_edge;
    const bool walkTrace = (std::getenv("SOFA_TEARING_MARCH_WALK") != nullptr);
    if (walkTrace)
    {
        std::printf("[mwcpu] start tri=%d nbTri=%d Pa=(%.17g,%.17g,%.17g) idxA=%d end=(%.17g,%.17g,%.17g)\n",
                    (int)current_triangle, (int)m_topology->getNbTriangles(),
                    (double)Pa[0], (double)Pa[1], (double)Pa[2], (int)indexA,
                    (double)endPoint[0], (double)endPoint[1], (double)endPoint[2]);
        // [FAN-ORDER] the container's vertex shell order (getTriangleInDirection
        // iterates THIS list and returns the first accepted triangle) - the
        // device march must iterate the identical order.
        {
            const auto& _fan = m_topology->getTrianglesAroundVertex(indexA);
            std::printf("[mwcpu] fan v=%d n=%d:", (int)indexA, (int)_fan.size());
            for (size_t _i = 0; _i < _fan.size(); ++_i) std::printf(" %d", (int)_fan[_i]);
            std::printf("\n");
        }
        std::fflush(stdout);
    }

    //loop start
    while (resume)
    {
        // [STAGE-PROFILER] per-iteration counter (the march loop body cost =
        // stage 4's total / this counter, reported at teardown)
        ++tearing_cpu_stageprofiler::marchIters();
        VecIds candidateIndice;
        // [24.12 shim] v25.12's computeIntersectionsLineTriangle takes vector<double>; v24.12's
        // takes vector<Real> - the locals use Real so both instantiations bind correctly.
        vector<Real> candidateBarycoef;
        vector<Real> candidateCoordKmin;
        // [STAGE-PROFILER] march sub 0: the geometric solve (the scratch
        // vector ctors above stay OUTSIDE the bracket - they land in the
        // per-iteration residual)
        const std::chrono::steady_clock::time_point tp_msub0 = std::chrono::steady_clock::now();
        bool intersection_exist = m_triangleGeo->computeIntersectionsLineTriangle(false, current_point, endPoint, current_triangle, candidateIndice, candidateBarycoef, candidateCoordKmin);
        tearing_cpu_stageprofiler::marchSub(0) += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_msub0).count();
        if (walkTrace)
        {
            std::printf("[mwcpu] it=%d tri=%d ncand=%d ok=%d\n",
                        (int)triangle_list.size() - 1, (int)current_triangle,
                        (int)candidateBarycoef.size(), (int)intersection_exist);
            for (unsigned int wc = 0; wc < candidateBarycoef.size(); ++wc)
            {
                const Index we = m_topology->getEdgeIndex(candidateIndice[2 * wc], candidateIndice[2 * wc + 1]);
                std::printf("[mwcpu]  cand%d edge=(%d,%d) id=%d bary=%.17g kmin=%.17g\n", (int)wc,
                            (int)candidateIndice[2 * wc], (int)candidateIndice[2 * wc + 1], (int)we,
                            (double)candidateBarycoef[wc], (double)candidateCoordKmin[wc]);
            }
            std::fflush(stdout);
        }
        if (intersection_exist == false)
        {
            resume = false;
            return PATH_IS_OK;
        }


        //choose in candidats
        int j = -1;
        if (candidateBarycoef.size() > 1)
        {
            for (unsigned int i = 0; i < candidateBarycoef.size(); i++)
            {
                Coord next_point_candidat = input_position[candidateIndice[2 * i]] + candidateBarycoef[i] * (input_position[candidateIndice[2 * i + 1]] - input_position[candidateIndice[2 * i]]);
                if ((current_point - next_point_candidat) * (current_point - next_point_candidat) > EPS)
                {
                    j = i;
                    break;
                }
            }
        }
        else
        {
            j = 0;
        }

        if (j == -1)
        {
            if (walkTrace) { std::printf("[mwcpu]  pick=NONE -> return\n"); std::fflush(stdout); }
            return PATH_IS_OK;
        }

        //check if endPoint is passed
        if (candidateCoordKmin[j] > 1.0001)
        {
            if (walkTrace) { std::printf("[mwcpu]  stop=ENDPOINT j=%d\n", j); std::fflush(stdout); }
            endPoint_inTriangle = true;
            endPointTriangle = current_triangle;
            resume = false;
            PATH_IS_OK = true;
            return PATH_IS_OK;
        }
        Coord next_point = input_position[candidateIndice[2 * j]] + candidateBarycoef[j] * (input_position[candidateIndice[2 * j + 1]] - input_position[candidateIndice[2 * j]]);
        m_fracturePath.push_back(next_point);

        // [STAGE-PROFILER] march sub 1: the container hop (vertex case:
        // getTriangleInDirection; edge case: getEdgeIndex +
        // getTrianglesAroundEdge)
        const std::chrono::steady_clock::time_point tp_msub1 = std::chrono::steady_clock::now();
        Index next_triangle = -1;
        Index dbgEdgeId = -1; int dbgShellN = -1, dbgShell0 = -1, dbgShell1 = -1, dbgShell2 = -1;
        if (candidateBarycoef[j] < EPS || abs(candidateBarycoef[j] - 1) < EPS)
        {
            //next_point is on an vertex
            if (candidateBarycoef[j] < EPS)
            {
                next_triangle = m_triangleGeo->getTriangleInDirection(candidateIndice[2 * j], endPoint - input_position[candidateIndice[2 * j]]);
            }
            else
            {
                next_triangle = m_triangleGeo->getTriangleInDirection(candidateIndice[2 * j + 1], endPoint - input_position[candidateIndice[2 * j + 1]]);
            }
        }
        else
        {
            //next_point is on an edge
            Index next_point_edgeId = m_topology->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
            VecIds next_triangle_candidate = m_topology->getTrianglesAroundEdge(next_point_edgeId);
            dbgEdgeId = next_point_edgeId;
            dbgShellN = (int)next_triangle_candidate.size();
            if (dbgShellN > 0) dbgShell0 = (int)next_triangle_candidate[0];
            if (dbgShellN > 1) dbgShell1 = (int)next_triangle_candidate[1];
            if (dbgShellN > 2) dbgShell2 = (int)next_triangle_candidate[2];

            if (next_triangle_candidate.size() > 1)
                next_triangle = (current_triangle == next_triangle_candidate[0]) ? next_triangle_candidate[1] : next_triangle_candidate[0];

        }
        if (walkTrace)
        {
            std::printf("[mwcpu]  hop j=%d bary=%.17g edgeId=%d shellN=%d shell=(%d,%d,%d) cur=%d next=%d nbTri=%d\n",
                        j, (double)candidateBarycoef[j], (int)dbgEdgeId, dbgShellN,
                        dbgShell0, dbgShell1, dbgShell2, (int)current_triangle, (int)next_triangle,
                        (int)m_topology->getNbTriangles());
            std::fflush(stdout);
        }
        tearing_cpu_stageprofiler::marchSub(1) += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_msub1).count();

        //if on an border, there is no next_triangle
        if (next_triangle > m_topology->getNbTriangles() - 1)
        {
            if (walkTrace) { std::printf("[mwcpu]  stop=BORDER (next=%d > nbTri-1=%d)\n", (int)next_triangle, (int)m_topology->getNbTriangles() - 1); std::fflush(stdout); }
            // [STAGE-PROFILER] march sub 3: border exit = the chain's last edge
            const std::chrono::steady_clock::time_point tp_msub3b = std::chrono::steady_clock::now();
            ind_edge = m_topology->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
            edges_list.push_back(ind_edge);
            Edge e = m_topology->getEdge(ind_edge);
            if (e[0] == candidateIndice[2 * j])
            {
                coordsEdge_list.push_back(candidateBarycoef[j]);
            }
            else
            {
                coordsEdge_list.push_back(1 - candidateBarycoef[j]);
            }
            resume = false;
            PATH_IS_OK = true;
            tearing_cpu_stageprofiler::marchSub(3) += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_msub3b).count();
            return PATH_IS_OK;
        }

        //check if we are not already pass in this triangle
        // [STAGE-PROFILER] march sub 2: the visited-triangle linear scan
        const std::chrono::steady_clock::time_point tp_msub2 = std::chrono::steady_clock::now();
        for (unsigned int i = 0; i < triangle_list.size(); i++)
        {
            if (next_triangle == triangle_list[i])
            {
                if (walkTrace) { std::printf("[mwcpu]  stop=VISITED next=%d\n", (int)next_triangle); std::fflush(stdout); }
                tearing_cpu_stageprofiler::marchSub(2) += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_msub2).count();
                return PATH_IS_OK;
            }
        }
        tearing_cpu_stageprofiler::marchSub(2) += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_msub2).count();

        //MAJ
        current_triangle = next_triangle;
        current_point = next_point;
        triangle_list.push_back(current_triangle);

        // [STAGE-PROFILER] march sub 3: chain assembly (the SECOND
        // getEdgeIndex for the same vertex pair + getEdge + push_backs)
        const std::chrono::steady_clock::time_point tp_msub3 = std::chrono::steady_clock::now();
        ind_edge = m_topology->getEdgeIndex(candidateIndice[2 * j], candidateIndice[2 * j + 1]);
        edges_list.push_back(ind_edge);
        Edge e = m_topology->getEdge(ind_edge);
        if (e[0] == candidateIndice[2 * j])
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
        tearing_cpu_stageprofiler::marchSub(3) += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_msub3).count();
    }

    return PATH_IS_OK;
}


template <class DataTypes>
void TearingAlgorithms<DataTypes>::pathAdaptationObject(
    double EPS,
    bool pointB_inTriangle, Index triangleB, Coord Pb, VecIds edges_listB, vector<double> coordsEdge_listB, int& sizeB,
    Coord Pa, Index indexA,
    bool pointC_inTriangle, Index triangleC, Coord Pc, VecIds edges_listC, vector<double> coordsEdge_listC, int& sizeC,
    vector< sofa::geometry::ElementType>& topoPath_list,
    VecIds& indices_list,
    vector< typename TriangleSetGeometryAlgorithms<DataTypes>::Vec3 >& coords_list)  // [24.12 shim] template-dependent Vec3
{
    type::Vec3 baryCoords;
    // [SHELL-AUDIT] diagnostic only: the container's edge shells ARE the
    // official's getTrianglesAroundEdge order, which the march's hop rule
    // ((cur == sh[0]) ? sh[1] : sh[0]) depends on. Checks whether every
    // non-manifold shell is ascending (so "smallest other triangle" is an
    // exact device model) and dumps the full list on the last tear.
    if (std::getenv("SOFA_TEARING_SHELL_AUDIT") != nullptr)
    {
        static int s_tear = 0;
        ++s_tear;
        const bool dumpAll = (s_tear >= 5);
        int nNonMan = 0, nDesc = 0, nDup = 0;
        for (Index e = 0; e < (Index)m_topology->getNbEdges(); ++e)
        {
            const auto& sh = m_topology->getTrianglesAroundEdge(e);
            if (sh.size() < 3) continue;
            ++nNonMan;
            bool desc = false, dup = false;
            for (std::size_t k = 1; k < sh.size(); ++k)
            {
                if (sh[k] < sh[k - 1]) desc = true;
                if (sh[k] == sh[k - 1]) dup = true;
            }
            if (desc) ++nDesc;
            if (dup) ++nDup;
            if (dumpAll)
            {
                std::printf("[shell-audit] e=%d n=%d sh=", (int)e, (int)sh.size());
                for (std::size_t k = 0; k < sh.size(); ++k) std::printf("%d ", (int)sh[k]);
                std::printf("%s%s\n", desc ? " DESC" : "", dup ? " DUP" : "");
            }
        }
        std::printf("[shell-audit] tear=%d nbEdges=%d nonManifold=%d descending=%d dup=%d\n",
                    s_tear, (int)m_topology->getNbEdges(), nNonMan, nDesc, nDup);
        std::fflush(stdout);
    }
    //equivalent STEP 4
    sizeB = edges_listB.size();
    sizeC = edges_listC.size();

    //adaptation start
    //add point B ?
    if (pointB_inTriangle)
    {
        //compute barycoef of Pb in triangleB
        vector< double > coefs_b = m_triangleGeo->computeTriangleBarycoefs(triangleB, Pb);
        // [DEEP-TRI] diagnostic-only (env-gated): the OFFICIAL call site itself -
        // the endpoint it actually passes in, the triangle vertex order it reads,
        // and the coefs computeTriangleBarycoefs returns there. Read-only.
        if (std::getenv("SOFA_TEARING_DEEP_TRI") != nullptr)
        {
            const auto tb = m_topology->getTriangle(triangleB);
            std::printf("[deeptri] leg=B t=%d verts=(%d,%d,%d) P=(%.17g,%.17g,%.17g) coefs=(%.17g,%.17g,%.17g)\n",
                        (int)triangleB, (int)tb[0], (int)tb[1], (int)tb[2],
                        (double)Pb[0], (double)Pb[1], (double)Pb[2],
                        (double)coefs_b[0], (double)coefs_b[1], (double)coefs_b[2]);
            std::fflush(stdout);
        }

        //Pb is on an vertex ? 
        bool B_isOnVertex = false;
        Index indexPointB = -1;
        for (unsigned int i = 0; i < coefs_b.size(); i++)
        {
            if (abs(coefs_b[i] - 1.0) < EPS)
            {
                indexPointB = m_topology->getTriangle(triangleB)[i];
                B_isOnVertex = true;
                break;
            }
        }

        if (B_isOnVertex) //Pb is on an vertex
        {
            topoPath_list.push_back(sofa::geometry::ElementType::POINT);
            indices_list.push_back(indexPointB);
            coords_list.push_back(Pb);
        }
        else//Pb is in an triangle
        {
            topoPath_list.push_back(sofa::geometry::ElementType::TRIANGLE);
            indices_list.push_back(triangleB);
            for (unsigned int i = 0; i < 3; i++)
                baryCoords[i] = coefs_b[i];
            coords_list.push_back(baryCoords);
        }
    } //pointB_inTriangle

    //intersection between B and A
    if (sizeB > 0)
    {
        for (auto i = 0; i < sizeB; i++)
        {
            topoPath_list.push_back(sofa::geometry::ElementType::EDGE);
            indices_list.push_back(edges_listB[sizeB - 1 - i]);
            baryCoords[0] = coordsEdge_listB[sizeB - 1 - i];
            baryCoords[1] = 0.0;
            baryCoords[2] = 0.0;
            coords_list.push_back(baryCoords);
        }
    }

    //add Pa
    topoPath_list.push_back(sofa::geometry::ElementType::POINT);
    indices_list.push_back(indexA);
    coords_list.push_back(Pa);

    //intersection between A and C
    if (sizeC > 0)
    {
        for (auto i = 0; i < sizeC; i++)
        {
            topoPath_list.push_back(sofa::geometry::ElementType::EDGE);
            indices_list.push_back(edges_listC[i]);
            baryCoords[0] = coordsEdge_listC[i];
            baryCoords[1] = 0.0;
            baryCoords[2] = 0.0;
            coords_list.push_back(baryCoords);
        }
    }

    //add point C ?
    if (pointC_inTriangle)
    {
        //compute barycoef of Pc in triangleC
        vector< double > coefs_c = m_triangleGeo->computeTriangleBarycoefs(triangleC, Pc);
        if (std::getenv("SOFA_TEARING_DEEP_TRI") != nullptr)
        {
            const auto tc = m_topology->getTriangle(triangleC);
            std::printf("[deeptri] leg=C t=%d verts=(%d,%d,%d) P=(%.17g,%.17g,%.17g) coefs=(%.17g,%.17g,%.17g)\n",
                        (int)triangleC, (int)tc[0], (int)tc[1], (int)tc[2],
                        (double)Pc[0], (double)Pc[1], (double)Pc[2],
                        (double)coefs_c[0], (double)coefs_c[1], (double)coefs_c[2]);
            std::fflush(stdout);
        }

        //Pc is on an vertex ? 
        bool C_isOnVertex = false;
        Index indexPointC = -1;
        for (unsigned int i = 0; i < coefs_c.size(); i++)
        {
            if (abs(coefs_c[i] - 1.0) < EPS)
            {
                indexPointC = m_topology->getTriangle(triangleC)[i];
                C_isOnVertex = true;
                break;
            }
        }

        if (C_isOnVertex) //Pc is on an vertex
        {
            topoPath_list.push_back(sofa::geometry::ElementType::POINT);
            indices_list.push_back(indexPointC);
            coords_list.push_back(Pc);
        }
        else//Pc is in an triangle
        {
            topoPath_list.push_back(sofa::geometry::ElementType::TRIANGLE);
            indices_list.push_back(triangleC);
            for (unsigned int i = 0; i < 3; i++)
                baryCoords[i] = coefs_c[i];
            coords_list.push_back(baryCoords);
        }
    } //pointC_inTriangle

    edges_listB.clear();
    coordsEdge_listB.clear();
    edges_listC.clear();
    coordsEdge_listC.clear();
}


template <class DataTypes>
int TearingAlgorithms<DataTypes>::splitting(
    int snapingValue, int snapingBorderValue,
    Coord Pa, Coord Pb, Coord Pc,
    int sizeB, int sizeC,
    vector< sofa::geometry::ElementType> topoPath_list,
    VecIds indices_list,
    vector< typename TriangleSetGeometryAlgorithms<DataTypes>::Vec3 > coords_list,  // [24.12 shim] template-dependent Vec3
    vector< Index >& new_edges)
{

    // Snaping value: input are percentages, we need to transform it as real epsilon value;
    double epsilonSnap = (double)snapingValue / 200;
    double epsilonBorderSnap = (double)snapingBorderValue / 210; // magic number (0.5 is max value and must not be reached, as threshold is compared to barycoord value)

    int result = -1;
    if (sizeB == 0)
    {
        result = m_triangleGeo->SplitAlongPath(core::topology::BaseMeshTopology::InvalidID, Pa, core::topology::BaseMeshTopology::InvalidID, Pc, topoPath_list, indices_list, coords_list, new_edges, epsilonSnap, epsilonBorderSnap);
    }
    else if (sizeC == 0)
    {
        result = m_triangleGeo->SplitAlongPath(core::topology::BaseMeshTopology::InvalidID, Pb, core::topology::BaseMeshTopology::InvalidID, Pa, topoPath_list, indices_list, coords_list, new_edges, epsilonSnap, epsilonBorderSnap);
    }
    else
    {
        result = m_triangleGeo->SplitAlongPath(core::topology::BaseMeshTopology::InvalidID, Pb, core::topology::BaseMeshTopology::InvalidID, Pc, topoPath_list, indices_list, coords_list, new_edges, epsilonSnap, epsilonBorderSnap);
    }

    return result;
}


} //namespace sofa::component
