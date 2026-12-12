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

// PLUGIN-LOCAL SUBCLASS (SofaCUDA GPU tearing port).
//
// Carries the ONE load-bearing change that used to live in SOFA's
// TriangleSetGeometryAlgorithms.inl: HANG-PROOFING of InciseAlongEdgeList.
// Stock SOFA's STEP 2a/2b/2c triangle rotations are unbounded for(;;) loops -
// when the edge chain touches a previously incised (already duplicated,
// non-manifold) region the rotation cycles forever (observed hanging the
// tearing demo after ~17 incisions along one crack). This override replicates
// the upstream function body verbatim plus a generous iteration cap per
// rotation (100000 steps) that turns the pathological case into a clean
// failure return instead of a hang. On healthy topologies the cap never
// triggers and the behavior is bit-identical to upstream.
//
// InciseAlongEdgeList is virtual and the engine (+ the official Tearing
// algorithms) call it through TriangleSetGeometryAlgorithms pointers, so the
// override is reached polymorphically wherever the scene instantiates this
// component. Everything else in the geometry algorithms stays stock upstream
// (the old env-gated [E12T] split traces were diagnostics-only and were
// dropped in the port).

#include <sofa/component/topology/container/dynamic/TriangleSetGeometryAlgorithms.h>

namespace sofa::component::topology::container::dynamic
{

template <class DataTypes>
class CudaTriangleSetGeometryAlgorithms
    : public TriangleSetGeometryAlgorithms<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(CudaTriangleSetGeometryAlgorithms, DataTypes),
               SOFA_TEMPLATE(TriangleSetGeometryAlgorithms, DataTypes));

    /// The upstream body of InciseAlongEdgeList uses the base class's PRIVATE
    /// m_container / m_modifier members; a subclass cannot reach them, so this
    /// subclass keeps its own pointers, filled exactly the way the upstream
    /// init() fills the base's (getContext()->get<...>()).
    void init() override;

    // [Linux port] EdgeID/PointID/TriangleID/Triangle are typedef MEMBERS of the
    // dependent base TriangleSetGeometryAlgorithms<DataTypes> (not namespace-scope
    // names); gcc's two-phase lookup does not find them unqualified in this
    // template. Re-declare the same types here (identical to the base's typedefs,
    // so the override signature matches exactly).
    typedef sofa::core::topology::BaseMeshTopology::PointID PointID;
    typedef sofa::core::topology::BaseMeshTopology::EdgeID EdgeID;
    typedef sofa::core::topology::BaseMeshTopology::TriangleID TriangleID;
    typedef sofa::core::topology::BaseMeshTopology::Edge Edge;
    typedef sofa::core::topology::BaseMeshTopology::Triangle Triangle;

    bool InciseAlongEdgeList(const sofa::type::vector<EdgeID>& edges,
        sofa::type::vector<PointID>& new_points,
        sofa::type::vector<PointID>& end_points,
        bool& reachBorder) override;

protected:
    TriangleSetTopologyContainer* m_containerP = nullptr;
    TriangleSetTopologyModifier* m_modifierP = nullptr;
};

extern template class CudaTriangleSetGeometryAlgorithms<sofa::gpu::cuda::CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
extern template class CudaTriangleSetGeometryAlgorithms<sofa::gpu::cuda::CudaVec3dTypes>;
#endif

} // namespace sofa::component::topology::container::dynamic
