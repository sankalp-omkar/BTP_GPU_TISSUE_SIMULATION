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
******************************************************************************/

// Registration for the plugin-local topology modifier subclass (see the .h).

#include <SofaCUDA/component/topology/container/dynamic/CudaTriangleSetTopologyModifier.h>
#include <SofaCUDA/component/config.h>
#include <sofa/core/ObjectFactory.h>

namespace sofa::component::topology::container::dynamic
{

int CudaTriangleSetTopologyModifierClass = core::RegisterObject(
    "Triangle topology modifier with two public relays of the protected point-creation calls (used by the plugin's hang-proofed CudaTriangleSetGeometryAlgorithms, which cannot inherit the stock GWA's friendship); otherwise stock TriangleSetTopologyModifier behavior")
    .add< CudaTriangleSetTopologyModifier >();

} // namespace sofa::component::topology::container::dynamic
