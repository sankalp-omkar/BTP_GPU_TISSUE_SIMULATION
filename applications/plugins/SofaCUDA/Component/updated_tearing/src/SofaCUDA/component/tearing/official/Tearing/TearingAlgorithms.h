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

#include <Tearing/config.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetTopologyModifier.h>
#include <sofa/component/topology/container/dynamic/TriangleSetGeometryAlgorithms.h>
#include "Tearing24Compat.h"  // [24.12 shim] the computeSegmentTriangleIntersectionInPlane substitute
// [24.12 shim] TriangleSubdividers.h does not exist in v24.12 - the include was stripped (verified unused: zero references in the plugin sources).



namespace sofa::component
{
using sofa::component::topology::container::dynamic::TriangleSetTopologyModifier;
using sofa::component::topology::container::dynamic::TriangleSetGeometryAlgorithms;
using namespace sofa::component::topology::container::dynamic;

// [24.12 shim] v25.12 pulls TriangleID, InvalidID and PointToAdd into this scope
// transitively; v24.12 does not. TriangleID/InvalidID are re-aliased to the
// identical 24.12 definitions. PointToAdd is a v25.12 container element type
// that this source only DECLARES (member vectors that are exclusively .clear()ed
// and iterated - never populated anywhere in the plugin); an equivalent empty
// struct keeps the declarations compiling without changing any behavior.
using TriangleID = sofa::core::topology::BaseMeshTopology::TriangleID;
using PointID = sofa::core::topology::BaseMeshTopology::PointID;    // [24.12 shim] unqualified in the v25.12 source
using EdgeID = sofa::core::topology::BaseMeshTopology::EdgeID;      // [24.12 shim] unqualified in the v25.12 source (Edge stays the class-scope typedef)
constexpr sofa::core::topology::BaseMeshTopology::TriangleID InvalidID = sofa::core::topology::BaseMeshTopology::InvalidID;
// [24.12 shim] v25.12's PointToAdd (topology container element carrying the
// ancestors/barycoefs of a to-be-created point). This source only DECLARES
// vectors of it (exclusively .clear()ed + iterated in draw() - never populated
// anywhere in the plugin), so the equivalent layout below keeps it compiling
// without changing any behavior.
struct UpdatedTearingPointToAdd
{
    sofa::type::vector<sofa::core::topology::BaseMeshTopology::PointID> m_ancestors;
    sofa::type::vector<SReal> m_coefs;  // [24.12 shim] SReal is a root-namespace typedef from sofa/config.h in 24.12
};

struct FracturePath
{
	TriangleID triIdA = InvalidID;
	TriangleID triIdB = InvalidID;
	TriangleID triIdC = InvalidID;
	sofa::type::Vec3 ptA, ptB, ptC;

	// full point to add vector
	type::vector< std::shared_ptr<UpdatedTearingPointToAdd> > pointsToAdd;

	bool pathOk = false;
};


template <class DataTypes>
class TearingAlgorithms
{
public:
	typedef typename DataTypes::Real Real;
	typedef typename DataTypes::Coord Coord;
	typedef typename DataTypes::VecCoord VecCoord;

	using Index = sofa::core::topology::BaseMeshTopology::Index;
	using Edge = sofa::core::topology::BaseMeshTopology::Edge;
	using Triangle = sofa::core::topology::BaseMeshTopology::Triangle;
	using VecIds = sofa::type::vector<Index>;
	

	TearingAlgorithms(sofa::core::topology::BaseMeshTopology* _topology,
		TriangleSetTopologyModifier* _modifier,
		TriangleSetGeometryAlgorithms<DataTypes>* _triangleGeo);

	virtual ~TearingAlgorithms();
	
	void computeFracturePath(FracturePath& my_fracturePath);


	/// <summary>
	/// computes the extremities of the (normalized) fracture PbPa on the edge of the triangle
	/// </summary>
	/// @param Pa - the point where the fracture starts
	/// @param normalizedFractureDirection - normalized fracture direction
	/// @return Pb - one of the extremities of fracture
	/// @return t - a parameter needed to calculate Pb
	TriangleID computeIntersectionNeighborTriangle(const Index ptAId, const Coord& ptA, const Coord& normalizedFractureDirection, Coord& Pb);

	void computeFracturePath(const Coord& pA, Index triId, const Coord pB, const Coord pC);

	/// <summary>
	/// compute fracture path intersection point and cut through them
	/// </summary>
	/// @param Pa - point with maxStress 
	/// @param indexA - index of vertex of point Pa
	/// @param Pb - coord of Pb
	/// @param Pc - coord of Pc
	/// @param indexTriangleMaxStress - index of triangle where the principal stress is maximum
	void algoFracturePath(Coord Pa, Index indexA, Coord Pb, Coord Pc, 
		const Index indexTriangleMaxStress, const Coord principalStressDirection, const VecCoord& input_position);

	int getFractureNumber() const { return m_fractureNumber; }

	// [WRAPPER REPLICATION] The clean replication of their stages 4-9
	// (OfficialTearingRegistration's algoFracturePath override) bypasses the
	// raw opening code where "m_fractureNumber += 1" lives
	// (TearingAlgorithms.inl L328). Without an increment here, nbFractureMax
	// ("number of fracture max done by the algorithm" - their engine stop,
	// checked in BaseTearingEngine::handleEvent) is silently inert in
	// replication mode and the engine tears unbounded (measured: 39 tears in
	// 120 frames on the 80K AB scene). Additive: touches nothing else.
	void incrementFractureNumber() { m_fractureNumber += 1; }

	const sofa::type::vector< sofa::type::vector<int> >& getTjunctionTriangles() const { return m_TjunctionTriangle; }
	const sofa::type::vector< sofa::type::vector<int> >& getTjunctionVertices() const { return m_TjunctionVertex; }

	const sofa::type::vector<Coord>& getFracturePath() const { return m_fracturePath; }

	// [STAGE-11 TEST HOOK] - public passthrough to the protected
	// pathAdaptationObject, so the GPU engine's stage-11 differential self-test
	// (CudaTearingEngine::stage11SelfTest) can drive the REAL official code on
	// a dummy input. Pure delegation: identical arguments, no behaviour change
	// anywhere else in the class.
	void testPathAdaptationObject(
		double EPS,
		bool pointB_inTriangle, Index triangleB, Coord Pb, VecIds edges_listB, sofa::type::vector<double> coordsEdge_listB, int& sizeB,
		Coord Pa, Index indexA,
		bool pointC_inTriangle, Index triangleC, Coord Pc, VecIds edges_listC, sofa::type::vector<double> coordsEdge_listC, int& sizeC,
		sofa::type::vector< sofa::geometry::ElementType>& topoPath_list,
		VecIds& indices_list,
		sofa::type::vector< typename TriangleSetGeometryAlgorithms<DataTypes>::Vec3 >& coords_list)
	{
		pathAdaptationObject(EPS,
			pointB_inTriangle, triangleB, Pb, edges_listB, coordsEdge_listB, sizeB,
			Pa, indexA,
			pointC_inTriangle, triangleC, Pc, edges_listC, coordsEdge_listC, sizeC,
			topoPath_list, indices_list, coords_list);
	}

protected:
	/// <summary>
	/// get intersection point between Pa and one of the endPoint Pb or Pc
	/// </summary>
	/// @param Pa - point with maxStress 
	/// @param indexA - index of vertex of point Pa
	/// @param endPoint - point Pb or Pc
	/// @param endPoint_inTriangle - boolean tell if endPoint is in an triangle
	/// @param endPointTriangle - index of endPoint triangle
	/// @param edges_list - list of edges intersect by the segment
	/// @param coordsEdge_list - list of baryCoef for intersected edges
	bool computeSegmentMeshIntersection(Coord Pa, Index indexA, Coord endPoint, bool& endPoint_inTriangle, 
		Index& endPointTriangle, VecIds& edges_list, 
		sofa::type::vector<double>& coordsEdge_list, const VecCoord& input_position);

	/// <summary>
	/// creating path through different element POINT or EDGE or TRIANGLE
	/// </summary>
	/// @param EPS - value for zero
	/// @param pointB_inTriangle - boolean tell if Pb is in an triangle
	/// @param triangleB - index of triangle where Pb is
	/// @param Pb - coord of Pb
	/// @param edges_listB - list of edges intersect by the segment Pa to Pb
	/// @param coordsEdge_listB - list of baryCoef for intersected edges on sideB
	/// @param sizeB - number of edges intersect on sideB
	/// @param Pa - coord of Pa, point with maxStress
	/// @param indexA - index of vertex Pa
	/// @param pointC_inTriangle - boolean tell if Pc is in an triangle
	/// @param triangleC - index of triangle where Pc is
	/// @param Pc - coord of Pc
	/// @param edges_listC - list of edges intersect by the segment Pa to Pc
	/// @param coordsEdge_listC - list of baryCoef for intersected edges on sideC
	/// @param sizeC - number of edges intersect on sideC
	/// @return topoPath_list - List of object intersect
	/// @return indices_list - List of indices of these objetcs
	/// @return coords_list - List of barycentric coordinate defining the position of the intersection in each object
	void pathAdaptationObject(
		double EPS,
		bool pointB_inTriangle, Index triangleB, Coord Pb, VecIds edges_listB, sofa::type::vector<double> coordsEdge_listB, int& sizeB,
		Coord Pa, Index indexA,
		bool pointC_inTriangle, Index triangleC, Coord Pc, VecIds edges_listC, sofa::type::vector<double> coordsEdge_listC, int& sizeC,
        sofa::type::vector< sofa::geometry::ElementType>& topoPath_list,
		VecIds& indices_list,
		sofa::type::vector< typename TriangleSetGeometryAlgorithms<DataTypes>::Vec3 >& coords_list);  // [24.12 shim] Vec<3,double> -> the template-dependent Vec3 (Vec<3,Real>)

	/// <summary>
	/// Split triangles to create edges along a path given as a the list of existing edges and triangles crossed by it
	/// </summary>
	/// @param snapingValue - snaping value
	/// @param snapingBorderValue - snaping border value
	/// @param Pa - maxStress
	/// @param Pb - extremity of fracture
	/// @param Pc - extremity of fracture
	/// @param sizeB - number of edges intersect on sideB
	/// @param sizeC - number of edges intersect on sideC
	/// @param topoPath_list - List of object intersect
	/// @param indices_list - List of indices of these objetcs
	/// @param coords_list - List of barycentric coordinate defining the position of the intersection in each object
	/// @returns new_edges - the indice of the end point, or -1 if the incision failed
	int splitting(
		int snapingValue, int snapingBorderValue,
		Coord Pa, Coord Pb, Coord Pc,
		int sizeB, int sizeC,
        sofa::type::vector< sofa::geometry::ElementType> topoPath_list,
		VecIds indices_list,
		sofa::type::vector< typename TriangleSetGeometryAlgorithms<DataTypes>::Vec3 > coords_list,  // [24.12 shim] template-dependent Vec3
		sofa::type::vector< Index >& new_edges);

private:
    /// Pointers to the topology components
    sofa::core::topology::BaseMeshTopology* m_topology;
    TriangleSetTopologyModifier* m_modifier;
    TriangleSetGeometryAlgorithms<DataTypes>* m_triangleGeo;

	/// number of fracture done by the algorithm
	int m_fractureNumber;
	
	/// list of triangle where a T junction is blocking the algorithm
	sofa::type::vector< sofa::type::vector<int> > m_TjunctionTriangle;
	/// <summary>
	/// List of vertices at which a T-junction has heppened
	/// </summary>
	sofa::type::vector< sofa::type::vector<int> > m_TjunctionVertex;

	/// path created by algoFracturePath
	sofa::type::vector<Coord> m_fracturePath;

	/// Vector of pointToAdd due to new fracture
	type::vector< std::shared_ptr<UpdatedTearingPointToAdd> > m_pointsToAdd;

};

	
// [24.12 shim] the v25.12 header declares `extern template class TearingAlgorithms<Vec3Types>`
// (suppressing implicit instantiation - the official plugin's .cpp provides it). In this build
// the official algorithms are compiled inline in SofaCUDA via OfficialTearingRegistration.cpp,
// so the extern-template declaration is removed to let the template instantiate there.
		
}//namespace sofa::component
