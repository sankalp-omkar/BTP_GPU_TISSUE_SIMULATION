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
// The ONLY addition: two public forwarders for the protected point-creation
// entry points (addPointsProcess / addPointsWarning). Upstream
// TriangleSetGeometryAlgorithms calls those directly because it is declared
// `friend` in TriangleSetTopologyModifier.h - and friendship is NOT inherited,
// so the plugin's hang-proofed CudaTriangleSetGeometryAlgorithms override
// cannot reach them. Scenes driven by the CudaTearingEngine instantiate THIS
// modifier; the forwarders relay the identical calls (same arguments, same
// protected methods) so the incision behaves exactly like upstream. All other
// modifier behavior is untouched stock.

#include <sofa/component/topology/container/dynamic/TriangleSetTopologyModifier.h>

namespace sofa::component::topology::container::dynamic
{

class CudaTriangleSetTopologyModifier : public TriangleSetTopologyModifier
{
public:
    SOFA_CLASS(CudaTriangleSetTopologyModifier, TriangleSetTopologyModifier);

    using PointIdLists = sofa::type::vector< sofa::type::vector< PointID > >;
    using CoefLists    = sofa::type::vector< sofa::type::vector< SReal > >;

    /// Relay of the protected PointSetTopologyModifier::addPointsProcess.
    void inciseAddPointsProcess(const sofa::Size nPoints)
    {
        addPointsProcess(nPoints);
    }

    /// Relay of the protected PointSetTopologyModifier::addPointsWarning
    /// (ancestors/barycoefs overload, default addDOF = true - as called by
    /// upstream TriangleSetGeometryAlgorithms::InciseAlongEdgeList).
    void inciseAddPointsWarning(const sofa::Size nPoints,
        const PointIdLists& ancestors, const CoefLists& coefs)
    {
        addPointsWarning(nPoints, ancestors, coefs);
    }
};

} // namespace sofa::component::topology::container::dynamic
