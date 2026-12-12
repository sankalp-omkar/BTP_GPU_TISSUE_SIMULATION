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
* CPU TEST-DOUBLE of the tearing march (NOT a port of the official InfinyTech3D
* algorithm — same purpose and output contract, simplified math). Official source
* for comparison: https://github.com/InfinyTech3D/Tearing
*
* This file implements a simplified, self-contained CPU ray-vs-edge march for
* tearing, together with per-stage profiling. It is the CPU baseline used to
* justify the GPU Phase-1 (K1-K5) implementation.
******************************************************************************/

#pragma once

#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <limits>
#include <map>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <sofa/type/Vec.h>

namespace sofa {
namespace component {
namespace solidmechanics {
namespace fem {
namespace elastic {
namespace tearing_cpu {

using sofa::type::Vec3f;

// Local math helpers (Vec<3,Real> indexing is [0],[1],[2]; avoid relying on
// cross/dot free functions that may not be visible from this header).
inline Vec3f cpuCross(const Vec3f& a, const Vec3f& b)
{
    return Vec3f(a[1]*b[2] - a[2]*b[1],
                 a[2]*b[0] - a[0]*b[2],
                 a[0]*b[1] - a[1]*b[0]);
}

inline float cpuDot(const Vec3f& a, const Vec3f& b)
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

// ============================================================================
// Host-facing profiling struct
// ============================================================================
struct CpuTearingProfile
{
    double buildAdjacency_ms = 0.0;   // time to build edge->triangle adjacency
    double march_ms         = 0.0;    // time to march the fracture ray through the mesh
    double cut_ms           = 0.0;    // time to remove the crossed triangles
    double total_ms         = 0.0;    // total of the above
    int    trianglesCrossed = 0;      // triangles the ray marched through
    int    trianglesRemoved = 0;      // triangles actually removed by the cut
};

struct Intersection {
    int triangleIndex;
    int edgeIndex;           // 0, 1, 2 (local edge index in triangle)
    float barycentricU, barycentricV;  // Barycentric coordinates on edge
    Vec3f point;             // 3D intersection point
};

// ============================================================================
// Ray-triangle intersection (MA  ller-Trumbore algorithm)
// ============================================================================
inline bool rayTriangleIntersect(const Vec3f& rayOrig, const Vec3f& rayDir,
                                 const Vec3f& v0, const Vec3f& v1, const Vec3f& v2,
                                 float& tOut, float& uOut, float& vOut)
{
    const float EPSILON = 1e-6f;
    Vec3f edge1 = v1 - v0;
    Vec3f edge2 = v2 - v0;
    Vec3f h = cpuCross(rayDir, edge2);
    float a = cpuDot(edge1, h);

    if (std::abs(a) < EPSILON) return false;  // Parallel

    float f = 1.0f / a;
    Vec3f s = rayOrig - v0;
    float u = f * cpuDot(s, h);
    if (u < 0.0f || u > 1.0f) return false;

    Vec3f q = cpuCross(s, edge1);
    float v = f * cpuDot(rayDir, q);
    if (v < 0.0f || u + v > 1.0f) return false;

    float t = f * cpuDot(edge2, q);
    if (t < EPSILON) return false;  // Behind ray origin

    tOut = t;
    uOut = u;
    vOut = v;
    return true;
}

// ============================================================================
// Find triangle containing a point (for ray-march start)
// ============================================================================
// Exact barycentric containment predicate from findContainingTriangle (identical
// float ops, identical -1e-4 tolerance). Factored out so a grid-accelerated query
// can reuse the SAME test and yield a byte-identical first-match result.
inline bool pointInTriangleTol(const Vec3f& point,
                               const std::array<int, 3>& tri,
                               const std::vector<Vec3f>& vertices)
{
    const Vec3f& v0 = vertices[tri[0]];
    const Vec3f& v1 = vertices[tri[1]];
    const Vec3f& v2 = vertices[tri[2]];

    Vec3f v01 = v1 - v0;
    Vec3f v02 = v2 - v0;
    Vec3f v0p = point - v0;

    float d00 = cpuDot(v01, v01);
    float d01 = cpuDot(v01, v02);
    float d11 = cpuDot(v02, v02);
    float d20 = cpuDot(v0p, v01);
    float d21 = cpuDot(v0p, v02);
    float denom = d00 * d11 - d01 * d01;

    if (std::abs(denom) < 1e-10f) return false;

    float v = (d11 * d20 - d01 * d21) / denom;
    float w = (d00 * d21 - d01 * d20) / denom;
    float u = 1.0f - v - w;

    return (u >= -1e-4f && v >= -1e-4f && w >= -1e-4f);
}

inline int findContainingTriangle(const Vec3f& point,
                                  const std::vector<std::array<int,3>>& triangles,
                                  const std::vector<Vec3f>& vertices)
{
    for (size_t i = 0; i < triangles.size(); ++i) {
        if (pointInTriangleTol(point, triangles[i], vertices)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// ============================================================================
// Build edge -> incident triangles adjacency map
// Each unordered edge {min,max} maps to the list of triangles sharing it.
// ============================================================================
inline void buildTriangleAdjacency(
    const std::vector<std::array<int,3>>& triangles,
    std::map<std::pair<int,int>, std::vector<int>>& edgeToTri)
{
    edgeToTri.clear();
    for (size_t i = 0; i < triangles.size(); ++i) {
        for (int e = 0; e < 3; ++e) {
            int a = triangles[i][e];
            int b = triangles[i][(e + 1) % 3];
            if (a > b) std::swap(a, b);
            edgeToTri[{a, b}].push_back(static_cast<int>(i));
        }
    }
}

// ============================================================================
// Get the neighbor triangle across a given edge of `currentTriangle`
// Returns -1 if the edge is a boundary (only one incident triangle).
// ============================================================================
inline int getTriangleInDirection(int currentTriangle, int edgeIndex,
                                  const std::vector<std::array<int,3>>& triangles,
                                  const std::map<std::pair<int,int>, std::vector<int>>& edgeToTri)
{
    const auto& tri = triangles[currentTriangle];
    int vA = tri[edgeIndex];
    int vB = tri[(edgeIndex + 1) % 3];
    if (vA > vB) std::swap(vA, vB);

    auto it = edgeToTri.find({vA, vB});
    if (it == edgeToTri.end()) return -1;
    for (int n : it->second)
        if (n != currentTriangle) return n;
    return -1;
}

// Ray vs segment intersection (coplanar ray & segment, closest-point formula).
// s is the parameter on the segment (0..1), t on the ray (>0).
inline bool raySegmentIntersect(const Vec3f& R0, const Vec3f& Rd,
                                const Vec3f& P0, const Vec3f& P1,
                                float& tOut, float& sOut)
{
    Vec3f u = P1 - P0;
    Vec3f w = R0 - P0;
    float a = dot(u, u);
    float b = dot(u, Rd);
    float c = dot(Rd, Rd);
    float d = dot(u, w);
    float e = dot(Rd, w);
    float D = a * c - b * b;
    if (std::abs(D) < 1e-10f) return false;   // parallel
    float s = (c * d - b * e) / D;            // segment parameter
    float t = (b * d - a * e) / D;            // ray parameter
    if (s < 0.0f || s > 1.0f) return false;   // intersection outside segment
    if (t <= 1e-8f) return false;             // intersection behind ray origin
    tOut = t;
    sOut = s;
    return true;
}

// ============================================================================
// Segment-mesh intersection (ray-march through the mesh)
// Marches a fracture ray from `startPoint` along `dir`, recording each triangle
// it crosses until it reaches the mesh boundary. The ray lies in the surface
// plane, so it advances by crossing edges (ray-vs-edge-segment intersection),
// NOT by plane-triangle intersection (which sees an in-plane ray as parallel).
// ============================================================================
inline void computeSegmentMeshIntersection(
    const Vec3f& startPoint, const Vec3f& dir,
    const std::vector<std::array<int,3>>& triangles,
    const std::vector<Vec3f>& vertices,
    const std::map<std::pair<int,int>, std::vector<int>>& edgeToTri,
    std::vector<int>& crossedTriangles,
    int knownStartTriangle = -1,
    const Vec3f* legEnd = nullptr)
{
    crossedTriangles.clear();

    float dirLen = std::sqrt(cpuDot(dir, dir));
    if (dirLen < 1e-8f) return;
    Vec3f rd = dir / dirLen;

    // A caller that already resolved the start triangle (the engine's grid query,
    // which reuses the identical predicate + min index) passes it here to skip the
    // O(mesh) scan. Default -1 keeps the exact original scan (the verbatim CPU
    // reference), so the CPU-side output and timing are byte-for-byte unchanged.
    int currentTriangle = (knownStartTriangle >= 0) ? knownStartTriangle
                                                    : findContainingTriangle(startPoint, triangles, vertices);
    if (currentTriangle == -1) return;

    Vec3f currentPoint = startPoint;
    const int MAX_STEPS = 10000;
    std::vector<bool> visited(triangles.size(), false);
    // Persist the edge crossed on the previous iteration so the next
    // triangle cannot immediately re-enter through that same shared edge.
    int prevE0 = -1, prevE1 = -1;

    for (int step = 0; step < MAX_STEPS; ++step) {
        if (currentTriangle < 0 || visited[currentTriangle]) break;
        visited[currentTriangle] = true;
        crossedTriangles.push_back(currentTriangle);

        const auto& tri = triangles[currentTriangle];

        // Find the edge the ray exits through (smallest positive ray param).
        // [ENTRY-EDGE SKIP] a straight segment cannot exit a triangle through
        // the edge it entered; the previous step's crossed edge is excluded
        // from the pick (mirrors marchLeg's device-side skip - the float
        // rounding of the re-cross candidate otherwise wins the smallest-t
        // pick, records the edge twice and kills the leg at the visited
        // guard). The official engine is immune only because its double
        // march's re-cross t (~1e-16) sits far below its own 1e-8 gate.
        int bestEdge = -1;
        float bestT = std::numeric_limits<float>::max();
        // PER-STEP TRACE (SOFA_CUDA_MARCHTRACE=<tri>): print the host's per-edge
        // acceptance so it can be diffed against the device leg's.
        {
            static const int traceTri = [](){ const char* e = getenv("SOFA_CUDA_MARCHTRACE");
                                              return (e && e[0]) ? atoi(e) : -1; }();
            if (traceTri == currentTriangle) {
                fprintf(stderr, "[mtr-host] tri=%d pt=(%.7g,%.7g) rd=(%.7g,%.7g)\n", currentTriangle,
                        (double)currentPoint[0], (double)currentPoint[1], (double)rd[0], (double)rd[1]);
                for (int e = 0; e < 3; ++e) {
                    float t, s;
                    const bool hit = raySegmentIntersect(currentPoint, rd,
                        vertices[tri[e]], vertices[tri[(e + 1) % 3]], t, s);
                    fprintf(stderr, "[mtr-host]   e%d (%d,%d) hit=%d t=%.7g s=%.7g\n",
                            e, (int)tri[e], (int)tri[(e+1)%3], (int)hit, (double)t, (double)s);
                }
            }
        }
        for (int e = 0; e < 3; ++e) {
            if (prevE0 >= 0)   // [ENTRY-EDGE SKIP] the entry edge is not an exit
            {
                const int ea = (int)tri[e], eb = (int)tri[(e + 1) % 3];
                if ((ea == prevE0 && eb == prevE1) || (ea == prevE1 && eb == prevE0))
                    continue;
            }
            float t, s;
            if (raySegmentIntersect(currentPoint, rd,
                                    vertices[tri[e]], vertices[tri[(e + 1) % 3]],
                                    t, s)) {
                if (t < bestT) { bestT = t; bestEdge = e; }
            }
        }
        if (bestEdge < 0) break;
        prevE0 = (int)tri[bestEdge];          // [ENTRY-EDGE SKIP] for the next step
        prevE1 = (int)tri[(bestEdge + 1) % 3];

        int nextTriangle = getTriangleInDirection(currentTriangle, bestEdge,
                                                  triangles, edgeToTri);
        // ---- THE SEGMENT END (the march is [Pa;Pc] / [Pa;Pb], NOT an
        // unbounded ray) ----
        // TearingAlgorithms.inl L476 hands the leg's `endPoint` to
        // computeIntersectionsLineTriangle, so the official march is bounded
        // by the stage-4 endpoints, and it STOPS with the official's own end
        // test: `if (candidateCoordKmin[j] > 1.0001) { endPoint_inTriangle =
        // true; resume = false; return; }` (L507-514) - the chosen exit edge
        // lies BEYOND the segment end, so the leg is finished.
        // An unbounded host walk therefore over-marches past the official cut
        // - measured on this scene: 9 host steps against the device's 7, the
        // extra two (43417, 43416) lying past the endpoint.
        // Our own formulation of that same test: the host's bestT is the ray
        // parameter of the exit crossing and segRemaining is the leg's
        // remaining length along rd, so bestT > segRemaining is exactly
        // "the exit edge is past the end". rd itself is untouched, so every
        // step's exit-edge arithmetic - and hence everything recorded before
        // the end - stays byte-for-byte what it was.
        // THE DEVICE KERNEL APPLIES THE IDENTICAL RULE (candK[j] > 1.0001f,
        // marchLeg's restored official end test), so the two legs stop at the
        // same triangle.
        if (legEnd)
        {
            const float segRemaining = cpuDot(*legEnd - currentPoint, rd);
            if (bestT > segRemaining) break;
        }
        currentPoint = currentPoint + rd * bestT;
        currentTriangle = nextTriangle;
    }
}

// ============================================================================
// Main CPU ray-march tearing entry point (with profiling)
// Marches a fracture ray from `start` along `dir` and removes every triangle
// the ray crosses, carving a thin slit. Stage timings are written to `profile`.
// ============================================================================
inline int runCpuRayMarchTearing(
    std::vector<std::array<int,3>>& triangles,
    std::vector<Vec3f>& vertices,
    const Vec3f& start, const Vec3f& dir,
    CpuTearingProfile& profile)
{
    profile = CpuTearingProfile();
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Build edge -> triangle adjacency.
    std::map<std::pair<int,int>, std::vector<int>> edgeToTri;
    buildTriangleAdjacency(triangles, edgeToTri);
    const auto t1 = std::chrono::steady_clock::now();

    // 2. March the fracture ray through the mesh.
    std::vector<int> crossed;
    computeSegmentMeshIntersection(start, dir, triangles, vertices, edgeToTri, crossed);
    const auto t2 = std::chrono::steady_clock::now();

    // 3. Remove the crossed triangles (the slit).
    std::vector<bool> remove(triangles.size(), false);
    for (int c : crossed)
        if (c >= 0 && c < (int)remove.size()) remove[c] = true;

    std::vector<std::array<int,3>> kept;
    kept.reserve(triangles.size());
    for (size_t i = 0; i < triangles.size(); ++i)
        if (!remove[i]) kept.push_back(triangles[i]);
    const auto t3 = std::chrono::steady_clock::now();

    profile.trianglesCrossed = static_cast<int>(crossed.size());
    profile.trianglesRemoved = static_cast<int>(triangles.size() - kept.size());
    triangles.swap(kept);

    profile.buildAdjacency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    profile.march_ms         = std::chrono::duration<double, std::milli>(t2 - t1).count();
    profile.cut_ms           = std::chrono::duration<double, std::milli>(t3 - t2).count();
    profile.total_ms         = std::chrono::duration<double, std::milli>(t3 - t0).count();

    return profile.trianglesRemoved;
}

// ============================================================================
// Convenience: print a profiling report to stdout
// ============================================================================
inline void printCpuTearingProfile(const CpuTearingProfile& p)
{
    std::cout << "  CPU ray-march tearing: crossed=" << p.trianglesCrossed
              << " removed=" << p.trianglesRemoved << "\n";
    std::cout << std::fixed << std::setprecision(3)
              << "    buildAdjacency: " << p.buildAdjacency_ms << " ms\n"
              << "    march:          " << p.march_ms << " ms\n"
              << "    cut:            " << p.cut_ms << " ms\n"
              << "    total:          " << p.total_ms << " ms\n";
}

} // namespace tearing_cpu
} // namespace elastic
} // namespace fem
} // namespace solidmechanics
} // namespace component
} // namespace sofa

