/******************************************************************************
 *                 SOFA, Simulation Open-Framework Architecture                *
 *                                                                              *
 * Compatibility shim for building the OFFICIAL InfinyTech3D Tearing plugin    *
 * source (verbatim copy from plugins/Tearing, built against SOFA v25.12)       *
 * inside this fork's SOFA v24.12 plugin.                                       *
 *                                                                              *
 * The v25.12 -> v24.12 API surface is nearly identical (all namespaces and    *
 * every m_topology/m_triangleGeo/m_modifier call the plugin makes exists in   *
 * 24.12 - verified by grep). The ONLY two differences:                         *
 *                                                                              *
 *  1. sofa/component/topology/container/dynamic/TriangleSubdividers.h does     *
 *     not exist in 24.12. The official TearingAlgorithms.h includes it but     *
 *     never references anything from it (grep: zero uses) - the include is     *
 *     stripped in our copy.                                                    *
 *                                                                              *
 *  2. TriangleSetGeometryAlgorithms::computeSegmentTriangleIntersectionInPlane *
 *     is a v25.12 API. It is used ONCE, by                                    *
 *     TearingAlgorithms::computeIntersectionNeighborTriangle, to find where    *
 *     the fracture segment crosses a triangle's edges IN THE TRIANGLE'S PLANE. *
 *     The substitute below implements the same semantics (segment-vs-the-3-     *
 *     edges, coplanar) using the classic segment/segment parametric test.      *
 ******************************************************************************/
#pragma once

#include <sofa/component/topology/container/dynamic/TriangleSetTopologyContainer.h>
#include <sofa/component/topology/container/dynamic/TriangleSetGeometryAlgorithms.h>
#include <sofa/component/topology/container/dynamic/PointSetGeometryAlgorithms.h>

namespace sofa::component::topology::container::dynamic
{

/// v25.12 TriangleSetGeometryAlgorithms::computeSegmentTriangleIntersectionInPlane
/// substitute (24.12 back-port). Intersects the segment [p1, p2] with the EDGES of
/// triangle ind_t IN THE TRIANGLE'S PLANE, returning the intersected edge IDs and
/// the barycentric coordinate of the intersection point on each edge (1.0 at the
/// edge's first vertex, matching SOFA's computeSegmentTriangleIntersection
/// convention used by the official caller: ptB = pE0 * baryCoefs[i] + pE1 * (1 - baryCoefs[i])).
template <class DataTypes>
bool computeSegmentTriangleIntersectionInPlane(
    TriangleSetGeometryAlgorithms<DataTypes>* geo,
    sofa::core::topology::BaseMeshTopology* topo,
    const typename DataTypes::Coord& p1,
    const typename DataTypes::Coord& p2,
    const core::topology::BaseMeshTopology::TriangleID& ind_t,
    sofa::type::vector<core::topology::BaseMeshTopology::EdgeID>& intersectedEdges,
    sofa::type::vector<typename DataTypes::Real>& baryCoefs)
{
    using Coord = typename DataTypes::Coord;
    using Real = typename DataTypes::Real;
    using sofa::core::topology::BaseMeshTopology;

    const auto& tri = topo->getTriangle(ind_t);
    const auto& edgesInTri = topo->getEdgesInTriangle(ind_t);
    const PointSetGeometryAlgorithms<DataTypes>* pga =
        static_cast<const PointSetGeometryAlgorithms<DataTypes>*>(geo);

    bool any = false;
    for (int e = 0; e < 3; ++e)
    {
        const auto& edge = topo->getEdge(edgesInTri[e]);
        const Coord& a = pga->getPointPosition(edge[0]);
        const Coord& b = pga->getPointPosition(edge[1]);
        const Coord& c = pga->getPointPosition(tri[(e + 2) % 3]); // the triangle's third point

        // Segment [p1,p2] vs segment [a,b], both in the triangle's plane: solve
        // p1 + t*(p2-p1) = a + s*(b-a). Using the plane normal to build 2D
        // coordinates would be the general "InPlane" method; for robustness we
        // solve the 3x2 least-squares via Cramer on two dominant components -
        // equivalent for the coplanar inputs this is called with (the fracture
        // segment lies in the sheet plane with the triangle).
        const Coord u = p2 - p1;
        const Coord v = b - a;
        const Coord w = p1 - a;
        // pick the two axes with the largest |normal| components
        const Coord n = sofa::type::cross(u, v);
        const Real na = std::abs(n[0]), nb = std::abs(n[1]), nc = std::abs(n[2]);
        int i1 = 0, i2 = 1;
        if (na >= nb && na >= nc) { i1 = 1; i2 = 2; }
        else if (nb >= na && nb >= nc) { i1 = 0; i2 = 2; }
        else { i1 = 0; i2 = 1; }

        // Solve p1 + t*u = a + s*v, i.e. [u  -v] (t,s)^T = -w, by Cramer on the
        // two dominant axes (coplanar inputs, so the third axis is redundant):
        //   t = det(-w, -v) / det(u, -v)
        //   s = det( u, -w) / det(u, -v)
        // which expands to the formulas below ([FIX 2026-11] the previous
        // back-port had the sign of s flipped, so every genuine interior
        // crossing computed a negative s and was rejected - the function then
        // only ever reported the degenerate t=0 self-hit when p1 lies exactly
        // ON an edge endpoint, which is what starved the L=0 fracture branch).
        const Real den = static_cast<Real>(u[i1]) * static_cast<Real>(v[i2]) - static_cast<Real>(u[i2]) * static_cast<Real>(v[i1]);
        if (std::abs(den) < 1e-30) continue;   // ray parallel to this edge
        const Real t = (static_cast<Real>(-w[i1]) * static_cast<Real>(v[i2]) + static_cast<Real>(w[i2]) * static_cast<Real>(v[i1])) / den;
        const Real s = (static_cast<Real>(u[i1]) * static_cast<Real>(w[i2]) - static_cast<Real>(u[i2]) * static_cast<Real>(w[i1])) / den;
        (void)c;

        // accept the crossing when it lies on both segments (with epsilon).
        // t==0 hits (p1 lying ON this edge, e.g. the seed vertex on its two
        // incident edges) are reported as well; the official caller scans the
        // results for the OPPOSITE edge specifically, so they are harmless.
        const Real eps = static_cast<Real>(-1e-6);
        if (t >= eps && t <= (Real)1.000001 && s >= eps && s <= (Real)1.000001)
        {
            intersectedEdges.push_back(edgesInTri[e]);
            baryCoefs.push_back((Real)1.0 - s);   // barycentric on the edge (1.0 at edge[0], matching the official caller)
            any = true;
        }
    }
    return any;
}

} // namespace sofa::component::topology::container::dynamic
