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

#include <vector>
#include <map>
#include <array>

// [Linux port] DBL_MAX / printf were reached transitively on Windows+CUDA 13.3;
// CUDA 12.8 + glibc does not pull them in - include explicitly. Both are valid
// in nvcc device compilation (double.h macros are preprocessor-only; stdio.h
// maps printf to the device printf under nvcc).
#include <float.h>
#include <stdio.h>

#include <sofa/gpu/cuda/CudaCommon.h>
#include <sofa/gpu/cuda/CudaMath.h>
#include <SofaCUDA/component/config.h>

namespace sofa
{
namespace gpu
{
namespace cuda
{

// ============================================================================
// Host-facing structs (plain C++, visible to both MSVC and nvcc)
// ============================================================================

// TriangleState from FEM.
struct TriangleState
{
    CudaVec3d frame_x;
    CudaVec3d frame_y;
    CudaVec3d stress;
};

struct GPUTriangleInfo
{
    int ia, ib, ic;
};

// ============================================================================
// Device kernels (only compiled by nvcc)
// ============================================================================

// GPU crack-walk output: one step per crossed edge, with the barycentric
// position of the crossing - the data SplitAlongPath needs to slice the mesh.
struct CrackStepGPU
{
    int edgeV0, edgeV1;    // the exit edge's two vertex indices
    double barycoef;         // barycentric position along the edge [0,1] (0 = at v0)
    int crossedTri;         // the triangle being exited (-1 = none / boundary)
};

#define CRACK_MARCH_MAX_STEPS 1020
constexpr int CRACK_MARCH_MAX_STEPS_H = 1020;

// The split path element (their topoPath_list entry).
struct SplitPathElemGPU
{
    int   type;    // 0 = POINT, 1 = EDGE, 2 = TRIANGLE
    int   v0;      // POINT: vertex | EDGE: first vertex | TRIANGLE: triangle id
    int   v1;      // EDGE: second vertex (else unused)
    double b0;      // EDGE: barycoef from v0 | TRIANGLE: coef of corner 0
    double b1;      // TRIANGLE: coef of corner 1
    double b2;      // TRIANGLE: coef of corner 2
};

// Device-side mirror of TearingBuffers::EndPointsResult (same field order, so
// the launcher reinterpret_casts the buffer). Exists because the device-section
// kernels are compiled before TearingBuffers is defined.
struct EndPointsDev
{
    int   ok;
    double endCx, endCy, endCz;    // forward leg endpoint (Pc)
    double endBx, endBy, endBz;    // backward leg endpoint (Pb)
    int   fanC, fanB;
};

// ---- THE PINNED ARITHMETIC SHIMS ----
#ifdef __CUDA_ARCH__
__device__ __inline__ double pinAdd(double a, double b) { return __dadd_rn(a, b); }
__device__ __inline__ double pinSub(double a, double b) { return __dsub_rn(a, b); }
__device__ __inline__ double pinMul(double a, double b) { return __dmul_rn(a, b); }
__device__ __inline__ double pinDiv(double a, double b) { return __ddiv_rn(a, b); }
#else
__host__ __inline__ double pinAdd(double a, double b) { return a + b; }
__host__ __inline__ double pinSub(double a, double b) { return a - b; }
__host__ __inline__ double pinMul(double a, double b) { return a * b; }
__host__ __inline__ double pinDiv(double a, double b) { return a / b; }
#endif

// THE PINNED PRINCIPAL-STRESS SOLVE - ONE definition, bit-exact on BOTH sides.
__host__ __device__ __inline__ void computePrincipalStressPinned(
    const TriangleState& ts, double& maxStress, CudaVec3d& dir,
    double& eig1, double& eig2)
{
    const double a = ts.stress.x;   // sigma_x
    const double b = ts.stress.z;   // tau_xy
    const double c = ts.stress.y;   // sigma_y

    const double trace = pinAdd(a, c);
    const double amc   = pinSub(a, c);
    const double disc  = sqrt(fmax(0.0,
        pinAdd(pinMul(pinMul(amc, amc), 0.25), pinMul(b, b))));

    double lambda1 = pinAdd(pinMul(0.5, trace), disc);
    double lambda2 = pinSub(pinMul(0.5, trace), disc);

    // Stabilize the direction near isotropy without changing eigenvalues.
    const double scale = fmax(fabs(a), fmax(fabs(c), fabs(b)));
    double vx, vy;
    if (disc < pinMul(1e-3, scale))
    {
        vx = 1.0; vy = 0.0;
    }
    else
    {
        const double abs1 = fabs(lambda1);
        const double abs2 = fabs(lambda2);
        if (abs1 > abs2)
        {
            if (fabs(b) > fabs(pinSub(lambda1, a))) { vx = pinSub(lambda1, c); vy = b; }
            else                                        { vx = b; vy = pinSub(lambda1, a); }
        }
        else
        {
            if (fabs(b) > fabs(pinSub(lambda2, a))) { vx = pinSub(lambda2, c); vy = b; }
            else                                        { vx = b; vy = pinSub(lambda2, a); }
        }
        const double vlen = sqrt(pinAdd(pinMul(vx, vx), pinMul(vy, vy)));
        if (vlen > 1e-8) { vx = pinDiv(vx, vlen); vy = pinDiv(vy, vlen); }
        else { vx = 1.0; vy = 0.0; }
    }

    const double a1 = fabs(lambda1);
    const double a2 = fabs(lambda2);
    maxStress = (a1 > a2) ? lambda1 : lambda2;
    eig1 = lambda1;
    eig2 = lambda2;

    dir = CudaVec3d::make(
        pinAdd(pinMul(vx, ts.frame_x.x), pinMul(vy, ts.frame_y.x)),
        pinAdd(pinMul(vx, ts.frame_x.y), pinMul(vy, ts.frame_y.y)),
        pinAdd(pinMul(vx, ts.frame_x.z), pinMul(vy, ts.frame_y.z)));
}
// [SUGGESTION-2: BLAST-RADIUS MARCH PRECOMPUTE] per-triangle march INVARIANTS.
struct MarchTriPrecomp
{
    CudaVec3d v_normal;   // normalized cross(p2-p0, p1-p0)
    double     nvn;        // |cross(p2-p0, p1-p0)| (the degenerate check reads it)
    CudaVec3d v_01, v_12, v_20;   // edge vectors  p1-p0, p2-p1, p0-p2
};
// [2M-VRAM] The three edge normals n_ij = cross(v_ij, v_normal) used to be stored here too (88 -> 52
// bytes/entry, 179 -> 106 MB at the 2M cap).

// [PHASE-6h v2: MARCH LINE-PROJECTION - CONSERVATIVE REJECTION PREFILTER]
struct MarchLineProj
{
    double U2;        // dot(u_T, u_T)   (u_T = the ray projected into the triangle plane)
    double B;         // dot(u_R, N_T)   (N_T = cross(u_T, v_normal))
    double A[3];      // dot(p_a - Pa, N_T)   per edge, a = p0/p1/p2
    double G[3];      // dot(p_a - p_b, N_T)  per edge (the inline parallel test s_t == 0 <=> G_e == 0)
};

#ifdef __CUDACC__

// Stage 1 (K1): eigen-decomposition of a symmetric 2x2 matrix [[a,b],[b,c]]
__device__ __inline__ void eigensolve2x2_sym(double a, double b, double c,
                                             double& lambda1, double& lambda2,
                                             double& vx, double& vy)
{
    double trace = a + c;
    double disc  = sqrt(fmax(0.0, (a - c)*(a - c)*0.25 + b*b));
    lambda1 = 0.5 * trace + disc;
    lambda2 = 0.5 * trace - disc;

    // NEAR-ISOTROPIC GUARD: when the anisotropy (2*disc) is a negligible
    const double scale = fmax(fabs(a), fmax(fabs(c), fabs(b)));
    if (disc < 1e-3 * scale)
    {
        lambda1 = 0.5 * trace;
        lambda2 = 0.5 * trace;
        vx = 1.0; vy = 0.0;
        return;
    }

    double abs1 = fabs(lambda1);
    double abs2 = fabs(lambda2);
    if (abs1 >= abs2)
    {
        /// take the larger one of b and lambda1 - a to get rid of noise, both lambda1 and lambda2 are valid solutions though
        if (fabs(b) > fabs(lambda1 - a)) { vx = lambda1 - c; vy = b; }
        else { vx = b; vy = lambda1 - a; }
    }
    else
    {
        if (fabs(b) > fabs(lambda2 - a)) { vx = lambda2 - c; vy = b; }
        else { vx = b; vy = lambda2 - a; }
    }
    double vlen = sqrt(vx*vx + vy*vy);
    if (vlen > 1e-8) { vx /= vlen; vy /= vlen; } else { vx = 1; vy = 0; }
}

// DETERMINISTIC-ARGMAX TOLERANCE: the FEM's CUDA force assembly accumulates
#define TEARING_ARGMAX_TOL 1.0e-4   // RELATIVE (incumbent-scaled): every compare below scales the tolerance by the incumbent's magnitude and, on a near-tie, explicitly compares the INDICES - the lower index wins, independent of the reduction's tree shape, and identical to the host verifier's serial scan.

// K1: compute principal stress per triangle - FUSED WITH STAGE-2 PASS 1.
__global__ void computePrincipalStressKernel(const TriangleState* triangleState,
                                             int numTriangles,
                                             double* maxStress,
                                             CudaVec3d* principalDirGlobal,
                                             double2* eigenvalues,
                                             double threshold,
                                             double* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                             const int* __restrict__ skipFlag,
                                             int useSkipFlag,
                                             const int* __restrict__ skipList,
                                             int numSkip)
{
    extern __shared__ char smem[];
    double* s_val = (double*)smem;
    int* s_idx = (int*)(smem + blockDim.x * sizeof(double));

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    double myVal = -DBL_MAX;
    int myIdx = -1;
    if (tid < numTriangles)
    {
        const TriangleState& ts = triangleState[tid];

        // THE PINNED SOLVE - the same function the audit's host twin calls, so the
        // device and host sides are bit-identical by construction (see the header
        // comment above computePrincipalStressPinned).
        double k1Max = 0.0, k1L1 = 0.0, k1L2 = 0.0;
        CudaVec3d k1Dir = CudaVec3d::make(0., 0., 0.);
        computePrincipalStressPinned(ts, k1Max, k1Dir, k1L1, k1L2);
        maxStress[tid] = k1Max;
        principalDirGlobal[tid] = k1Dir;

        if (eigenvalues)
            eigenvalues[tid] = CudaVec2d::make(k1L1, k1L2);

        // Threshold filter - the IDENTICAL condition thresholdFilterLocalMaxKernel
        bool skip = false;
        if (useSkipFlag)
        {
            if (skipFlag && tid >= 0 && tid < numTriangles && skipFlag[tid])
                skip = true;
            else if (skipList)
                for (int q = 0; q < numSkip; ++q)
                    if (skipList[q] == tid) { skip = true; break; }
        }
        if (k1Max >= threshold && !skip)
        {
            myVal = k1Max;
            myIdx = tid;
        }
    }
    s_val[threadIdx.x] = myVal;
    s_idx[threadIdx.x] = myIdx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            // Tolerance compare: a strictly-greater-by-tol value wins; a near-tie
            // (within the FEM's double noise) keeps the LOWER index - deterministic.
            const double inc = s_val[threadIdx.x];
            const double chl = s_val[threadIdx.x + stride];
            const bool leftEmpty = (inc < -1e30f);
            const bool wins = leftEmpty ? (chl > -1e30f)
                                        : (chl > inc + fabs(inc) * TEARING_ARGMAX_TOL);
            const bool nearTieLowerIdx = !leftEmpty
                && (chl > inc - fabs(inc) * TEARING_ARGMAX_TOL)
                && (s_idx[threadIdx.x + stride] >= 0) && (s_idx[threadIdx.x + stride] < s_idx[threadIdx.x]);
            if (wins || nearTieLowerIdx) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        blockMaxVal[blockIdx.x] = s_val[0];
        blockMaxIdx[blockIdx.x] = s_idx[0];
        blockValid[blockIdx.x] = (s_val[0] > -DBL_MAX) ? 1 : 0;
    }
}

// K2 pass 1: block-wise filter + local max. LEGACY STRUCTURE - the production
// path fuses this reduction into K1 (computePrincipalStressKernel); this
// standalone kernel is kept for K-BENCH's legacy-structure measurement and as
// the semantic reference for the fused code.
__global__ void thresholdFilterLocalMaxKernel(const double* maxStress, int N, double threshold,
                                              double* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                              const int* __restrict__ skipFlag,
                                              int useSkipFlag,
                                              const int* __restrict__ skipList,
                                              int numSkip)
{
    extern __shared__ char smem[];
    double* s_val = (double*)smem;
    int* s_idx = (int*)(smem + blockDim.x * sizeof(double));

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    double myVal = -DBL_MAX;
    int myIdx = -1;
    // THEIR d_trianglesToIgnore gate (BaseTearingEngine.inl L246, inside their
    // scan): a skipped triangle is never a candidate - see the fused K1 copy
    // above for the measured consequence (SquareTissue_05: their seed tri 443
    // vs the table argmax tri 75, the clamp-adjacent max).
    bool skip = false;
    if (useSkipFlag)
    {
        if (skipFlag && gid >= 0 && gid < N && skipFlag[gid])
            skip = true;
        else if (skipList)
            for (int q = 0; q < numSkip; ++q)
                if (skipList[q] == gid) { skip = true; break; }
    }
    if (gid < N && maxStress[gid] >= threshold && !skip) {
        myVal = maxStress[gid];
        myIdx = gid;
    }
    s_val[tid] = myVal;
    s_idx[tid] = myIdx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // Tolerance compare: a strictly-greater-by-tol value wins; a near-tie
            // (within the FEM's double noise) keeps the LOWER index - deterministic.
            const double inc = s_val[tid];
            const double chl = s_val[tid + stride];
            const bool leftEmpty = (inc < -1e30f);
            const bool wins = leftEmpty ? (chl > -1e30f)
                                        : (chl > inc + fabs(inc) * TEARING_ARGMAX_TOL);
            const bool nearTieLowerIdx = !leftEmpty
                && (chl > inc - fabs(inc) * TEARING_ARGMAX_TOL)
                && (s_idx[tid + stride] >= 0) && (s_idx[tid + stride] < s_idx[tid]);
            if (wins || nearTieLowerIdx) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        blockMaxVal[blockIdx.x] = s_val[0];
        blockMaxIdx[blockIdx.x] = s_idx[0];
        blockValid[blockIdx.x] = (s_val[0] > -DBL_MAX) ? 1 : 0;
    }
}

// K2 pass 2: single-block global reduction.
__global__ void globalArgmaxKernel(const double* blockMaxVal, const int* blockMaxIdx, const int* blockValid,
                                   int numBlocks, int* globalMaxIdx,
                                   unsigned long long* vertexScore, int numVertices)
{
    extern __shared__ char smem[];
    double* s_val = (double*)smem;
    int* s_idx = (int*)(smem + blockDim.x * sizeof(double));

    int tid = threadIdx.x;

    double myVal = -DBL_MAX;
    int myIdx = -1;
    for (int b = tid; b < numBlocks; b += blockDim.x)
    {
        // Relative tolerance (incumbent-scaled; see TEARING_ARGMAX_TOL). The\n        // share is visited in ascending block order, so the incumbent is always\n        // the lower index - a near-tie keeps it, identical to the serial twin.\n        if (blockValid[b] && blockMaxVal[b] > myVal + fabs(myVal) * TEARING_ARGMAX_TOL)
        {
            myVal = blockMaxVal[b];
            myIdx = blockMaxIdx[b];
        }
    }
    s_val[tid] = myVal;
    s_idx[tid] = myIdx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // Tolerance compare (same guard as pass 1): near-ties keep the LOWER index.
            const double inc = s_val[tid];
            const double chl = s_val[tid + stride];
            const bool leftEmpty = (inc < -1e30f);
            const bool wins = leftEmpty ? (chl > -1e30f)
                                        : (chl > inc + fabs(inc) * TEARING_ARGMAX_TOL);
            const bool nearTieLowerIdx = !leftEmpty
                && (chl > inc - fabs(inc) * TEARING_ARGMAX_TOL)
                && (s_idx[tid + stride] >= 0) && (s_idx[tid + stride] < s_idx[tid]);
            if (wins || nearTieLowerIdx) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *globalMaxIdx = s_idx[0];
    }

    // K3 prep: zero the per-vertex score buffer (strided cooperative loop;
    // trivial for one block even at 300K-triangle vertex counts)
    for (int v = tid; v < numVertices; v += blockDim.x)
        vertexScore[v] = 0ull;
}

// Fixed-point scale for the per-vertex score accumulation: contributions are stored as
// round(contribution * TEARING_SCORE_SCALE) in unsigned long long.
#define TEARING_SCORE_SCALE 1e6f

// K3 shared contribution math - the ONE source of truth for BOTH the parallel (atomicAdd) kernel and
// the sequential single-thread kernel below.
struct K3Contrib { int v0, v1, v2; unsigned long long c0, c1, c2; };

__device__ __inline__ bool k3TriangleContrib(int tid, const int* triangleVertices,
                                             const double* maxStress,
                                             const CudaVec3d* vertPos,
                                             int method, K3Contrib& k)
{
    double stress = maxStress[tid];
    if (stress <= 0) return false;

    k.v0 = triangleVertices[3*tid];
    k.v1 = triangleVertices[3*tid + 1];
    k.v2 = triangleVertices[3*tid + 2];

    if (method == 0) {
        CudaVec3d p0 = vertPos[k.v0];
        CudaVec3d p1 = vertPos[k.v1];
        CudaVec3d p2 = vertPos[k.v2];
        CudaVec3d e1 = p1 - p0;
        CudaVec3d e2 = p2 - p0;
        CudaVec3d cr = cross(e1, e2);
        double area = 0.5 * norm(cr);
        const unsigned long long c = (unsigned long long)(stress * area * TEARING_SCORE_SCALE);
        k.c0 = c; k.c1 = c; k.c2 = c;
    }
    else if (method == 1) {
        const unsigned long long c = (unsigned long long)(stress * TEARING_SCORE_SCALE);
        k.c0 = c; k.c1 = c; k.c2 = c;
    }
    else {
        CudaVec3d c = CudaVec3d::make(
            (vertPos[k.v0].x + vertPos[k.v1].x + vertPos[k.v2].x) / 3.0,
            (vertPos[k.v0].y + vertPos[k.v1].y + vertPos[k.v2].y) / 3.0,
            (vertPos[k.v0].z + vertPos[k.v1].z + vertPos[k.v2].z) / 3.0
        );
        k.c0 = (unsigned long long)(stress / (norm(vertPos[k.v0] - c) + 1e-6) * TEARING_SCORE_SCALE);
        k.c1 = (unsigned long long)(stress / (norm(vertPos[k.v1] - c) + 1e-6) * TEARING_SCORE_SCALE);
        k.c2 = (unsigned long long)(stress / (norm(vertPos[k.v2] - c) + 1e-6) * TEARING_SCORE_SCALE);
    }
    return true;
}

// K3: accumulate per-vertex scores from incident triangles (parallel path -
// one thread per triangle, integer atomicAdd; CERTIFIED behavior)
__global__ void accumulateVertexScoresKernel(const int* triangleVertices,
                                             const double* maxStress,
                                             const CudaVec3d* vertPos,
                                             int numTriangles, int numVertices,
                                             int method,
                                             unsigned long long* vertexScore)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numTriangles) return;

    K3Contrib k;
    if (!k3TriangleContrib(tid, triangleVertices, maxStress, vertPos, method, k)) return;

    atomicAdd(&vertexScore[k.v0], k.c0);
    atomicAdd(&vertexScore[k.v1], k.c1);
    atomicAdd(&vertexScore[k.v2], k.c2);
}

__global__ void accumulateVertexScoresSequentialKernel(const int* triangleVertices,
                                                       const double* maxStress,
                                                       const CudaVec3d* vertPos,
                                                       int numTriangles, int numVertices,
                                                       int method,
                                                       unsigned long long* vertexScore)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;  // deliberately single-thread

    K3Contrib k;
    for (int t = 0; t < numTriangles; ++t) {
        if (!k3TriangleContrib(t, triangleVertices, maxStress, vertPos, method, k)) continue;
        vertexScore[k.v0] += k.c0;
        vertexScore[k.v1] += k.c1;
        vertexScore[k.v2] += k.c2;
    }
}

// K4: pick the vertex (among the breaking triangle's 3) with max score.
// The comparison runs on the RAW fixed-point integers (exact, scale-invariant,
// deterministic tie-break: the lowest vertex index wins an exact tie).
__global__ void pickStartVertexKernel(const int* triangleVertices,
                                      const unsigned long long* vertexScore,
                                      int triangleIndexToBreak,
                                      int* vertexIndexToBreak)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int v0 = triangleVertices[3*triangleIndexToBreak];
        int v1 = triangleVertices[3*triangleIndexToBreak + 1];
        int v2 = triangleVertices[3*triangleIndexToBreak + 2];

        unsigned long long s0 = vertexScore[v0];
        unsigned long long s1 = vertexScore[v1];
        unsigned long long s2 = vertexScore[v2];

        unsigned long long mx = (s0 > s1) ? s0 : s1; if (s2 > mx) mx = s2;
        const unsigned long long tol = mx >> 10;
        int best = v0;
        unsigned long long bestS = s0;
        if (s1 > bestS + tol) { best = v1; bestS = s1; }
        if (s2 > bestS + tol) { best = v2; }
        *vertexIndexToBreak = best;
    }
}

// K5a: compute fracture direction + start point
__global__ void computeFractureDirectionKernel(const int* triangleVertices,
                                               const CudaVec3d* principalDirGlobal,
                                               const CudaVec3d* vertPos,
                                               int triangleIndexToBreak,
                                               int vertexIndexToBreak,
                                               CudaVec3d* startPoint,
                                               CudaVec3d* fractureDirection)
{
    CudaVec3d vPos = vertPos[vertexIndexToBreak];
    *startPoint = vPos;

    CudaVec3d pDir = principalDirGlobal[triangleIndexToBreak];

    int v0 = triangleVertices[3*triangleIndexToBreak];
    int v1 = triangleVertices[3*triangleIndexToBreak + 1];
    int v2 = triangleVertices[3*triangleIndexToBreak + 2];
    CudaVec3d n_raw = cross(vertPos[v1] - vertPos[v0], vertPos[v2] - vertPos[v0]);
    double n_len = sqrt(n_raw.x*n_raw.x + n_raw.y*n_raw.y + n_raw.z*n_raw.z);
    CudaVec3d n = (n_len > 1e-6) ? CudaVec3d::make(n_raw.x/n_len, n_raw.y/n_len, n_raw.z/n_len) : CudaVec3d::make(1,0,0);

    CudaVec3d fDir_raw = cross(n, pDir);
    double f_len = sqrt(fDir_raw.x*fDir_raw.x + fDir_raw.y*fDir_raw.y + fDir_raw.z*fDir_raw.z);
    CudaVec3d fDir = (f_len > 1e-6) ? CudaVec3d::make(fDir_raw.x/f_len, fDir_raw.y/f_len, fDir_raw.z/f_len) : CudaVec3d::make(1,0,0);
    *fractureDirection = fDir;
}

// K4+K5a fused: pick the start vertex, then compute the fracture direction +
// start point in a single kernel. Removes one launch + one host round-trip.
// The score comparison runs on the RAW fixed-point integers (see TEARING_SCORE_SCALE).
__global__ void pickVertexAndFractureDirectionKernel(const int* triangleVertices,
                                                     const unsigned long long* vertexScore,
                                                     const CudaVec3d* principalDirGlobal,
                                                     const CudaVec3d* vertPos,
                                                     int triangleIndexToBreak,
                                                     int* vertexIndexToBreak,
                                                     CudaVec3d* startPoint,
                                                     CudaVec3d* fractureDirection)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int v0 = triangleVertices[3*triangleIndexToBreak];
        int v1 = triangleVertices[3*triangleIndexToBreak + 1];
        int v2 = triangleVertices[3*triangleIndexToBreak + 2];

        unsigned long long s0 = vertexScore[v0];
        unsigned long long s1 = vertexScore[v1];
        unsigned long long s2 = vertexScore[v2];
        // NOISE-GUARDED pick (same as pickStartVertexKernel): near-ties keep the
        // LOWEST index, immune to the FEM's double-atomicAdd stress noise.
        unsigned long long mx = (s0 > s1) ? s0 : s1; if (s2 > mx) mx = s2;
        const unsigned long long tol = mx >> 10;
        int best = v0;
        unsigned long long bestS = s0;
        if (s1 > bestS + tol) { best = v1; bestS = s1; }
        if (s2 > bestS + tol) { best = v2; }
        *vertexIndexToBreak = best;

        CudaVec3d vPos = vertPos[best];
        *startPoint = vPos;

        CudaVec3d pDir = principalDirGlobal[triangleIndexToBreak];
        CudaVec3d n_raw = cross(vertPos[v1] - vertPos[v0], vertPos[v2] - vertPos[v0]);
        double n_len = sqrt(n_raw.x*n_raw.x + n_raw.y*n_raw.y + n_raw.z*n_raw.z);
        CudaVec3d n = (n_len > 1e-6) ? CudaVec3d::make(n_raw.x/n_len, n_raw.y/n_len, n_raw.z/n_len) : CudaVec3d::make(1,0,0);

        CudaVec3d fDir_raw = cross(n, pDir);
        double f_len = sqrt(fDir_raw.x*fDir_raw.x + fDir_raw.y*fDir_raw.y + fDir_raw.z*fDir_raw.z);
        CudaVec3d fDir = (f_len > 1e-6) ? CudaVec3d::make(fDir_raw.x/f_len, fDir_raw.y/f_len, fDir_raw.z/f_len) : CudaVec3d::make(1,0,0);
        *fractureDirection = fDir;
    }
}

// CAS-based double atomics (no native atomicMin/Max for double). The device
// value is read as a bit pattern, compared as a double and re-published only
// when it loses the min/max; the legacy name is kept for the call sites.
__device__ __inline__ void atomicMinFloat(double* address, double val)
{
    unsigned long long* address_as_u = (unsigned long long*)address;
    unsigned long long old = *address_as_u;
    unsigned long long assumed;
    do {
        assumed = old;
        const double cur = __longlong_as_double((long long)assumed);
        if (cur <= val) break;
        old = atomicCAS(address_as_u, assumed, (unsigned long long)__double_as_longlong(val));
    } while (assumed != old);
}

__device__ __inline__ void atomicMaxFloat(double* address, double val)
{
    unsigned long long* address_as_u = (unsigned long long*)address;
    unsigned long long old = *address_as_u;
    unsigned long long assumed;
    do {
        assumed = old;
        const double cur = __longlong_as_double((long long)assumed);
        if (cur >= val) break;
        old = atomicCAS(address_as_u, assumed, (unsigned long long)__double_as_longlong(val));
    } while (assumed != old);
}

// K5b: min/max projection of all vertices onto fracture direction
__global__ void minMaxProjectionKernel(const CudaVec3d* vertPos, int numVertices,
                                       const CudaVec3d* fractureDirection,
                                       double* minProjOut, double* maxProjOut)
{
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    double myMin = DBL_MAX;
    double myMax = -DBL_MAX;

    while (gid < numVertices) {
        double proj = dot(vertPos[gid], *fractureDirection);
        if (proj < myMin) myMin = proj;
        if (proj > myMax) myMax = proj;
        gid += gridDim.x * blockDim.x;
    }

    __shared__ double s_min[256];
    __shared__ double s_max[256];
    s_min[tid] = myMin;
    s_max[tid] = myMax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_min[tid + stride] < s_min[tid]) s_min[tid] = s_min[tid + stride];
            if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMinFloat(minProjOut, s_min[0]);
        atomicMaxFloat(maxProjOut, s_max[0]);
    }
}

// K5c: compute endpoints
__global__ void computeEndpointsKernel(const CudaVec3d* startPoint,
                                       const CudaVec3d* fractureDirection,
                                       double minProj, double maxProj,
                                       CudaVec3d* endPoint1, CudaVec3d* endPoint2)
{
    double startProj = dot(*startPoint, *fractureDirection);
    *endPoint1 = *startPoint + *fractureDirection * (maxProj - startProj);
    *endPoint2 = *startPoint + *fractureDirection * (minProj - startProj);
}
// THE CRACK MARCH a line-for-line replication of the official pipeline's

// getTriangleInDirection, replicated on the device (SOFA .inl L2285-2332): the first triangle of p's
// fan whose sector at p contains dir.
__device__ int g_fanPickDebug = 0;
// [MARCH-FIRST-FAIL] SOFA_TEARING_MARCH_TRACE=1: record the full first-iteration
// state of a leg that dies without finding an exit edge.
__device__ int g_marchTrace = 0;
// [MARCH-WALK] SOFA_TEARING_MARCH_WALK=1 -> per-step walk dump (triangle,
// candidates, pick, hop, stop reason) for BOTH legs. Diagnostic only.
__device__ int g_marchWalk = 0;
// [PHASE-6h v2: LP-ASSERT] SOFA_TEARING_MARCH_LP_ASSERT=1 -> the launcher sets
__device__ int g_marchLpAssert = 0;
__device__ int g_marchLpAssertHits = 0;
// [TRI-TRACE] SOFA_TEARING_TRI_TRACE=1 -> the stage-11 assembly and the split
// kernel print, at 17 significant digits, the exact inputs and outputs of the
// TRIANGLE-type path element (the terminal leg end): the barycoef inputs
// (pEnd + the three corner positions), the coefs, and the reconstructed
// position. Diagnostic only; read once per launch from the environment.
__device__ int g_triTrace = 0;
// [ROBUST-HOP]
__device__ double g_marchHopMinT = 0.0;
__device__ __inline__ int fanPickTriangle(const CudaVec3d* x, const int* tri,
                                          const int* vtxTriOff, const int* vtxTri,
                                          int p, CudaVec3d dir)
{
    if (g_fanPickDebug)
        printf("[ep-wedge] call p=%d dir=(%.9g,%.9g,%.9g)\n", p, dir.x, dir.y, dir.z);
    for (int i = vtxTriOff[p]; i < vtxTriOff[p + 1]; ++i)
    {
        const int ind_t = vtxTri[i];
        const int a0 = tri[3 * ind_t + 0], a1 = tri[3 * ind_t + 1], a2 = tri[3 * ind_t + 2];
        const CudaVec3d p0 = x[a0], p1 = x[a1], p2 = x[a2];
        CudaVec3d e1, e2;
        if (a0 == p)      { e1 = p1 - p0; e2 = p2 - p0; }
        else if (a1 == p) { e1 = p2 - p1; e2 = p0 - p1; }
        else              { e1 = p0 - p2; e2 = p1 - p2; }
        const CudaVec3d v_normal = cross(e2, e1);
        if (dot(v_normal, v_normal) > 1e-20)
        {
            const CudaVec3d n_01 = cross(e1, v_normal);
            const CudaVec3d n_02 = cross(e2, v_normal);
            const double v_01 = dot(dir, n_01);
            const double v_02 = dot(dir, n_02);
            if (g_fanPickDebug)
            {
                printf("[ep-wedge]   tri=%d v01=%.9g v02=%.9g acc=%d\n",
                       ind_t, v_01, v_02, (int)(v_01 >= 0.0 && v_02 < 0.0));
                printf("[ep-wedge]     tri conn=(%d,%d,%d) p0=(%.9g,%.9g,%.9g) p1=(%.9g,%.9g,%.9g) p2=(%.9g,%.9g,%.9g)\n",
                       a0, a1, a2, p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
            }
            if (v_01 >= 0.0 && v_02 < 0.0) return ind_t;   // their acceptance, verbatim
        }
    }
    return -1;
}
__device__ __inline__ double cpuMul(const double a, const double b)
{
    // __fmul_rn is a single-rounded multiply: no fma contraction, matching the
    // MSVC-compiled host expression a*b exactly.
    return __dmul_rn(a, b);
}

__device__ __inline__ double cpuAdd(const double a, const double b)
{
    return __dadd_rn(a, b);
}

__device__ __inline__ double cpuDiv(const double a, const double b)
{
    return __ddiv_rn(a, b);
}

__device__ __inline__ double cpuSub(const double a, const double b)
{
    return __dsub_rn(a, b);
}

// CpuTearingReference.h's cpuDot (L58-61): a[0]*b[0] + a[1]*b[1] + a[2]*b[2], three single-rounded
// products summed LEFT TO RIGHT, each intermediate a rounded double.
__device__ __inline__ double cpuDot3(const CudaVec3d& a, const CudaVec3d& b)
{
    const double x0 = __dmul_rn(a.x, b.x);
    const double y0 = __dmul_rn(a.y, b.y);
    const double z0 = __dmul_rn(a.z, b.z);
    const double xy = __dadd_rn(x0, y0);
    const double xyz = __dadd_rn(xy, z0);
    return xyz;
}


// devComputeEndPoints - the ENDPOINT MATH of endPointsKernel, factored so TWO
__device__ __inline__ void devComputeEndPoints(const CudaVec3d* x, const int* tri,
                                               const int* vtxTriOff, const int* vtxTri,
                                               int numTris, int seed,
                                               CudaVec3d Pa, double ux, double uy, double uz,
                                               double fml, EndPointsDev* out)
{
    out->ok = 1;
    out->fanC = -1;
    out->fanB = -1;
    out->endCx = Pa.x; out->endCy = Pa.y; out->endCz = Pa.z;
    out->endBx = Pa.x; out->endBy = Pa.y; out->endBz = Pa.z;

    if (fml > 0.0)
    {
        const double L = fml;
        out->endCx = __dadd_rn(Pa.x, __dmul_rn(ux, L));
        out->endCy = __dadd_rn(Pa.y, __dmul_rn(uy, L));
        out->endCz = __dadd_rn(Pa.z, __dmul_rn(uz, L));
        out->endBx = __dsub_rn(Pa.x, __dmul_rn(ux, L));
        out->endBy = __dsub_rn(Pa.y, __dmul_rn(uy, L));
        out->endBz = __dsub_rn(Pa.z, __dmul_rn(uz, L));
        return;
    }

    for (int leg = 0; leg < 2 && out->ok; ++leg)
    {
        const double sgn = (leg == 0) ? 1.0 : -1.0;
        const CudaVec3d dirLeg = CudaVec3d::make(__dmul_rn(ux, sgn), __dmul_rn(uy, sgn), __dmul_rn(uz, sgn));
        const int fanTri = fanPickTriangle(x, tri, vtxTriOff, vtxTri, seed, dirLeg);
        if (fanTri < 0 || fanTri >= numTris) { out->ok = 0; break; }
        if (leg == 0) out->fanC = fanTri; else out->fanB = fanTri;

        int localA = -1;
        for (int c = 0; c < 3; ++c)
            if (tri[3 * fanTri + c] == seed) { localA = c; break; }
        if (localA < 0) { out->ok = 0; break; }

        const int e0 = tri[3 * fanTri + (localA + 1) % 3];
        const int e1 = tri[3 * fanTri + (localA + 2) % 3];
        const CudaVec3d pE0 = x[e0], pE1 = x[e1];
        const double dx0 = __dsub_rn(pE0.x, Pa.x), dy0 = __dsub_rn(pE0.y, Pa.y), dz0 = __dsub_rn(pE0.z, Pa.z);
        const double dx1 = __dsub_rn(pE1.x, Pa.x), dy1 = __dsub_rn(pE1.y, Pa.y), dz1 = __dsub_rn(pE1.z, Pa.z);
        const double len = __dadd_rn(
            sqrt(__dadd_rn(__dadd_rn(__dmul_rn(dx0,dx0), __dmul_rn(dy0,dy0)), __dmul_rn(dz0,dz0))),
            sqrt(__dadd_rn(__dadd_rn(__dmul_rn(dx1,dx1), __dmul_rn(dy1,dy1)), __dmul_rn(dz1,dz1))));
        if (leg == 0) {
            out->endCx = __dadd_rn(Pa.x, __dmul_rn(ux, len));
            out->endCy = __dadd_rn(Pa.y, __dmul_rn(uy, len));
            out->endCz = __dadd_rn(Pa.z, __dmul_rn(uz, len));
        } else {
            out->endBx = __dsub_rn(Pa.x, __dmul_rn(ux, len));
            out->endBy = __dsub_rn(Pa.y, __dmul_rn(uy, len));
            out->endBz = __dsub_rn(Pa.z, __dmul_rn(uz, len));
        }
    }
}

// ONE march leg, replicating computeSegmentMeshIntersection's while-loop body; returns the number of
// recorded crossings (written to mySteps[0..n-1]).
__device__ __inline__ int nmPick(const int* rec, int v0, int v1, int current)
{
    if (rec == nullptr) return -2;
    const int count = rec[0];
    if (count <= 0) return -2;
    int lo = v0, hi = v1;
    if (lo > hi) { int t = lo; lo = hi; hi = t; }
    for (int r = 0; r < count; ++r)
    {
        const int* R = rec + 1 + r * 36;   // record stride (TearingBuffers::NM_REC_STRIDE)
        if (R[0] == lo && R[1] == hi)
        {
            const int n = (R[2] <= 32) ? R[2] : 32;   // NM_MAX_CANDS
            for (int k = 0; k < n; ++k)
                if (R[4 + k] != current) return R[4 + k];
            return -1;
        }
    }
    return -2;
}

// [MARCH-FIRST-FAIL] one trace, once per dying leg: everything the first loop
// iteration saw. n==1 + bary=-1 on that leg is the refusal signature
// (S4 ... stage11 code=5 nF=1 nB=1).
__device__ __inline__ void marchFirstFailTrace(const char* why,
    const CudaVec3d* x, const int* tri, int leg,
    int current_triangle, int indexA, CudaVec3d Pa, CudaVec3d rayDir, CudaVec3d endPoint,
    const double* dbgST, const double* dbgSK, const double* dbgCK, const double* dbgCT,
    const int* dbgAcc, int ncand,
    const int* candV0, const int* candV1, const double* candT, const double* candK)
{
    const int t0 = tri[3 * current_triangle + 0];
    const int t1 = tri[3 * current_triangle + 1];
    const int t2 = tri[3 * current_triangle + 2];
    const CudaVec3d p0 = x[t0], p1 = x[t1], p2 = x[t2];
    const CudaVec3d pa = x[indexA];
    const bool paIsCorner = (t0 == indexA) || (t1 == indexA) || (t2 == indexA);
    printf("[march-ff] leg=%d why=%s entryTri=%d indexA=%d paIsCorner=%d\n",
           leg, why, current_triangle, indexA, (int)paIsCorner);
    printf("[march-ff]   conn=(%d,%d,%d) Pa=(%.7g,%.7g,%.7g) x[indexA]=(%.7g,%.7g,%.7g)\n",
           t0, t1, t2, Pa.x, Pa.y, Pa.z, pa.x, pa.y, pa.z);
    printf("[march-ff]   p0=(%.7g,%.7g) p1=(%.7g,%.7g) p2=(%.7g,%.7g)\n",
           p0.x, p0.y, p1.x, p1.y, p2.x, p2.y);
    printf("[march-ff]   rayDir=(%.7g,%.7g,%.7g) endPoint=(%.7g,%.7g,%.7g)\n",
           rayDir.x, rayDir.y, rayDir.z, endPoint.x, endPoint.y, endPoint.z);
    printf("[march-ff]   edge01: s_t=%.7g s_k=%.7g ck=%.7g ct=%.7g acc=%d\n",
           dbgST[0], dbgSK[0], dbgCK[0], dbgCT[0], dbgAcc[0]);
    printf("[march-ff]   edge12: s_t=%.7g s_k=%.7g ck=%.7g ct=%.7g acc=%d\n",
           dbgST[1], dbgSK[1], dbgCK[1], dbgCT[1], dbgAcc[1]);
    printf("[march-ff]   edge20: s_t=%.7g s_k=%.7g ck=%.7g ct=%.7g acc=%d\n",
           dbgST[2], dbgSK[2], dbgCK[2], dbgCT[2], dbgAcc[2]);
    printf("[march-ff]   ncand=%d", ncand);
    for (int c = 0; c < ncand; ++c)
        printf(" [v=(%d,%d) t=%.7g k=%.7g]", candV0[c], candV1[c], candT[c], candK[c]);
    printf("\n");
}

// [SUGGESTION-2: BLAST-RADIUS MARCH PRECOMPUTE] per-triangle march INVARIANTS
__device__ __inline__ bool lpEdgeReject(const MarchLineProj& P, int e, double tau, double dt)
{
    const double Ge = P.G[e];
    const double num = P.A[e] - tau * P.B;
    if (Ge == 0.0)
        return (fabs(dt) > 0.25) && (fabs(num) > 1e-2);
    if (fabs(dt * Ge) < 1e-3) return false;   // ill-conditioned: inline decides
    const double ct = num / Ge;
    return (ct < -0.25) || (ct > 1.25);
}

__device__ __inline__ int marchLeg(const CudaVec3d* x, const int* tri, const int* nbr,
                                   const int* vtxTriOff, const int* vtxTri,
                                   int numTris, CudaVec3d Pa, int indexA,
                                   CudaVec3d endPoint,
                                   CudaVec3d rayDir,   // THIS leg's unit direction, computed by the host exactly as the CPU stage does (dir/|dir|)
                                   CrackStepGPU* mySteps, int capacity,
                                   const int* nmRec,
                                   const MarchTriPrecomp* pre = nullptr,
                                   const unsigned char* preOk = nullptr,
                                   const MarchLineProj* lproj = nullptr,
                                   const unsigned char* lprojOk = nullptr,
                                   int traceTri = -1, int startTriOverride = -1, int legId = 0,
                                   bool forceOfficialWalk = false)
    {
    // startTriOverride >= 0 skips the fan pick and starts from that triangle, the
    // CPU stage's own entry point; -1 keeps the official fan-pick entry.
    int current_triangle;
    if (startTriOverride == -2)
    {
        current_triangle = -1;   // forces resume = false below
    }
    else
    {
        current_triangle = (startTriOverride >= 0 && startTriOverride < numTris)
                             ? startTriOverride
                             : fanPickTriangle(x, tri, vtxTriOff, vtxTri, indexA, endPoint - Pa);
    }
    bool resume = (current_triangle >= 0 && current_triangle < numTris);
    CudaVec3d current_point = Pa;
    int n = 0;
    if (g_marchWalk)
        printf("[mwgpu] leg=%d start tri=%d Pa=(%.17g,%.17g,%.17g) idxA=%d end=(%.17g,%.17g,%.17g) dir=(%.17g,%.17g,%.17g)\n",
               legId, current_triangle, Pa.x, Pa.y, Pa.z, indexA,
               endPoint.x, endPoint.y, endPoint.z, rayDir.x, rayDir.y, rayDir.z);
    // [ENTRY-EDGE SKIP] the edge crossed by the PREVIOUS step (undirected pair, -1 = none on the first
    // step).
    int prevE0 = -1, prevE1 = -1;

    // [PHASE-6h: LINE-PROJECTION] the leg line's end parameter, in the SAME
    // parametrization the fill kernel used (L = dot(endPoint - Pa, u_R) with
    // u_R = this leg's unit direction). Only read when the LP table is active.
    const bool lpActive = (lproj && lprojOk);
    const double lpL = lpActive ? dot(endPoint - Pa, rayDir) : 0.0;

    while (resume && n < capacity)   // the capacity stop = the buffer constraint
    {
    // ---- RECORD FIRST, THEN TEST THE EDGE (CpuTearingReference.h L259-261): the host marks the triangle
    // visited and PUSHES it at the TOP of the loop, before any edge test.
    mySteps[n].barycoef = -1.0;
    mySteps[n].crossedTri = current_triangle; ++n;   // pushed before the edge test, as the host does
    if (g_marchWalk && current_triangle >= 0 && current_triangle < numTris)
        printf("[mwgpu] leg=%d step=%d tri=%d corners=(%d,%d,%d)\n", legId, n - 1,
               current_triangle, tri[3 * current_triangle], tri[3 * current_triangle + 1],
               tri[3 * current_triangle + 2]);
        int   candV0[3]; int candV1[3]; int candSlot[3];
        double candT[3];  double candK[3];
        int ncand = 0;
        // [MARCH-FIRST-FAIL] per-edge capture (only read when g_marchTrace && n==1)
        double dbgST[3] = {0.,0.,0.}, dbgSK[3] = {0.,0.,0.};
        double dbgCK[3] = {0.,0.,0.}, dbgCT[3] = {0.,0.,0.};
        int   dbgAcc[3] = {0,0,0};
        // ---- their candidate enumeration (computeIntersectionsLineTriangle,
        // SOFA .inl L1580-1790), replicated: the segment projected into the
        // triangle's plane, per-edge (coord_t on the edge, coord_k on the
        // segment), accepted iff coord_k > 0 && 0 <= coord_t <= 1.
        const int tv0 = tri[3 * current_triangle + 0];
        const int tv1 = tri[3 * current_triangle + 1];
        const int tv2 = tri[3 * current_triangle + 2];
        const CudaVec3d p0 = x[tv0], p1 = x[tv1], p2 = x[tv2];

        // [PHASE-6h v2: MARCH LINE-PROJECTION - CONSERVATIVE PREFILTER] Decide, from the per-(leg,triangle)
        // line-projection table, which of the three edge tests the exact inline path below can SKIP.
        const MarchLineProj* lpP = nullptr;
        double lpTau = 0.0, lpDt = 0.0;
        bool lpRej0 = false, lpRej1 = false, lpRej2 = false;
        if (lpActive && lprojOk[current_triangle])
        {
            lpP = &lproj[current_triangle];
            lpTau = dot(current_point - Pa, rayDir);   // the live line parameter
            lpDt = lpL - lpTau;                        // the (L - tau) of the algebra
            // [GATE 1 - near the leg end] the inline path owns the step: its
            // tiny-segment exit (norm2_v_ab_proj < 1e-10) is unreachable while
            // this gate holds (norm2 >= (sqrt(gate) - drift)^2 >> 1e-10), and
            // the tau model cannot decide that test - v_ab_proj carries the
            // drift the table deliberately discards.
            if (lpDt * lpDt * lpP->U2 >= 1e-6)
            {
                lpRej0 = lpEdgeReject(*lpP, 0, lpTau, lpDt);
                lpRej1 = lpEdgeReject(*lpP, 1, lpTau, lpDt);
                lpRej2 = lpEdgeReject(*lpP, 2, lpTau, lpDt);
            }
            else
            {
                lpP = nullptr;
            }
        }
        // [LP-ASSERT] under the assert env the inline test runs on rejected
        // edges too, so a margin violation surfaces as a printed disagreement
        // instead of a lost candidate.
        const bool lpSkip0 = (lpP && lpRej0), lpSkip1 = (lpP && lpRej1), lpSkip2 = (lpP && lpRej2);
        const bool runE0 = !lpSkip0 || g_marchLpAssert;
        const bool runE1 = !lpSkip1 || g_marchLpAssert;
        const bool runE2 = !lpSkip2 || g_marchLpAssert;
        // The whole inline block (including its prologue exits) can be skipped
        // ONLY when all three edges are rejected: the degenerate-plane exit is
        // then impossible (the fill kernel marks such triangles lprojOk = 0, so
        // lpP would be null) and the tiny-segment exit impossible (gate 1) -
        // with ncand == 0 either way, the pick below behaves identically.
        if (!(lpP && lpRej0 && lpRej1 && lpRej2 && !g_marchLpAssert))
        {
        // [SUGGESTION-2: BLAST-RADIUS] the per-triangle invariants come from the
        // precompute table when the triangle is inside the engine-passed radius.
        CudaVec3d v_normal; double nvn;
        CudaVec3d v_01, v_12, v_20, n_01, n_12, n_20;
        if (pre && preOk && preOk[current_triangle])
        {
            const MarchTriPrecomp& P = pre[current_triangle];
            v_normal = P.v_normal; nvn = P.nvn;
            v_01 = P.v_01; v_12 = P.v_12; v_20 = P.v_20;
            // [2M-VRAM] not stored - recomputed from the loaded invariants;
            // bit-identical to the fill kernel's own cross(v_ij, v_normal)
            // (same inputs, same expression tree - see MarchTriPrecomp).
            n_01 = cross(v_01, v_normal);
            n_12 = cross(v_12, v_normal);
            n_20 = cross(v_20, v_normal);
        }
        else
        {
            v_normal = cross(p2 - p0, p1 - p0);
            nvn = norm(v_normal);
            // their L1632: `v_normal /= norm_v_normal` - a COMPONENTWISE DIVISION (Vec::operator/= ->
            // eqdivscalar).
            if (nvn >= 1e-10)
                v_normal = CudaVec3d::make(__ddiv_rn(v_normal.x, nvn),
                                           __ddiv_rn(v_normal.y, nvn),
                                           __ddiv_rn(v_normal.z, nvn));
            v_01 = p1 - p0; v_12 = p2 - p1; v_20 = p0 - p2;
            n_01 = cross(v_01, v_normal);
            n_12 = cross(v_12, v_normal);
            n_20 = cross(v_20, v_normal);
        }
        if (nvn < 1e-10)                        // their degenerate-plane exit
        {
            if (g_marchTrace && n == 1)
                marchFirstFailTrace("degenerate-plane", x, tri, legId,
                                    current_triangle, indexA, Pa, rayDir, endPoint,
                                    dbgST, dbgSK, dbgCK, dbgCT, dbgAcc, 0,
                                    candV0, candV1, candT, candK);
            break;
        }

        const CudaVec3d v_ab = endPoint - current_point;
        const CudaVec3d v_ab_proj = v_ab - v_normal * dot(v_ab, v_normal);
        const CudaVec3d pb_proj = current_point + v_ab_proj;
        const CudaVec3d n_proj = cross(v_ab_proj, v_normal);
        const double norm2_v_ab_proj = dot(v_ab_proj, v_ab_proj);
        if (norm2_v_ab_proj < 1e-10)                   // their pb_proj == pa exit
        {
            if (g_marchTrace && n == 1)
                marchFirstFailTrace("tiny-segment", x, tri, legId,
                                    current_triangle, indexA, Pa, rayDir, endPoint,
                                    dbgST, dbgSK, dbgCK, dbgCT, dbgAcc, 0,
                                    candV0, candV1, candT, candK);
            break;
        }

        // edge (p0,p1)Ã¢â‚¬â€� their L1661-1720:
        if (runE0)
        {
            const double s_t = dot(p0 - p1, n_proj);
            const double s_k = dot(current_point - pb_proj, n_01);
            double coord_k = 0.0, coord_t = 0.0; bool is_intersected = false;
            if (s_t == 0.0)                            // their EXACT parallel test
            {
                if (dot(p0 - current_point, n_proj) == 0.0)   // their EXACT colinear test
                {
                    const double coord_test1 = dot(current_point - p0, current_point - pb_proj) / norm2_v_ab_proj;
                    const double coord_test2 = dot(current_point - p1, current_point - pb_proj) / norm2_v_ab_proj;
                    if (coord_test1 >= 0.0) { coord_k = coord_test1; coord_t = 0.0; }
                    else                     { coord_k = coord_test2; coord_t = 1.0; }
                    is_intersected = (coord_k > 0.0 && coord_t >= 0.0 && coord_t <= 1.0);
                }
            }
            else
            {
                coord_k = dot(current_point - p0, n_01) / s_k;
                coord_t = dot(p0 - current_point, n_proj) / s_t;
                is_intersected = (coord_k > 0.0 && coord_t >= 0.0 && coord_t <= 1.0);
            }
            if (is_intersected) { candV0[ncand] = tv0; candV1[ncand] = tv1; candSlot[ncand] = 0; candT[ncand] = coord_t; candK[ncand] = coord_k; ++ncand; }
            dbgST[0] = s_t; dbgSK[0] = s_k; dbgCK[0] = coord_k; dbgCT[0] = coord_t; dbgAcc[0] = (int)is_intersected;
            if (lpSkip0 && is_intersected && g_marchLpAssert)
            {
                const int hit = atomicAdd(&g_marchLpAssertHits, 1);
                if (hit < 16)
                    printf("[lp-assert] leg%d step%d tri%d edge0: LP REJECTED but inline ACCEPTED (margin violation)\n",
                           legId, n, current_triangle);
            }
        }
        else if (lpP)
        {
            dbgST[0] = lpDt * lpP->G[0]; dbgAcc[0] = 0;   // filtered by the line-projection prefilter
        }
        // edge (p1,p2) Ã¢â‚¬â€� their edge-12 block (the same template, rotated):
        if (runE1)
        {
            const double s_t = dot(p1 - p2, n_proj);
            const double s_k = dot(current_point - pb_proj, n_12);
            double coord_k = 0.0, coord_t = 0.0; bool is_intersected = false;
            if (s_t == 0.0)
            {
                if (dot(p1 - current_point, n_proj) == 0.0)
                {
                    const double coord_test1 = dot(current_point - p1, current_point - pb_proj) / norm2_v_ab_proj;
                    const double coord_test2 = dot(current_point - p2, current_point - pb_proj) / norm2_v_ab_proj;
                    if (coord_test1 >= 0.0) { coord_k = coord_test1; coord_t = 0.0; }
                    else                     { coord_k = coord_test2; coord_t = 1.0; }
                    is_intersected = (coord_k > 0.0 && coord_t >= 0.0 && coord_t <= 1.0);
                }
            }
            else
            {
                coord_k = dot(current_point - p1, n_12) / s_k;
                coord_t = dot(p1 - current_point, n_proj) / s_t;
                is_intersected = (coord_k > 0.0 && coord_t >= 0.0 && coord_t <= 1.0);
            }
            if (is_intersected) { candV0[ncand] = tv1; candV1[ncand] = tv2; candSlot[ncand] = 1; candT[ncand] = coord_t; candK[ncand] = coord_k; ++ncand; }
            dbgST[1] = s_t; dbgSK[1] = s_k; dbgCK[1] = coord_k; dbgCT[1] = coord_t; dbgAcc[1] = (int)is_intersected;
            if (lpSkip1 && is_intersected && g_marchLpAssert)
            {
                const int hit = atomicAdd(&g_marchLpAssertHits, 1);
                if (hit < 16)
                    printf("[lp-assert] leg%d step%d tri%d edge1: LP REJECTED but inline ACCEPTED (margin violation)\n",
                           legId, n, current_triangle);
            }
        }
        else if (lpP)
        {
            dbgST[1] = lpDt * lpP->G[1]; dbgAcc[1] = 0;
        }
        // edge (p2,p0) Ã¢â‚¬â€� their edge-20 block (the same template, rotated):
        if (runE2)
        {
            const double s_t = dot(p2 - p0, n_proj);
            const double s_k = dot(current_point - pb_proj, n_20);
            double coord_k = 0.0, coord_t = 0.0; bool is_intersected = false;
            if (s_t == 0.0)
            {
                if (dot(p2 - current_point, n_proj) == 0.0)
                {
                    const double coord_test1 = dot(current_point - p2, current_point - pb_proj) / norm2_v_ab_proj;
                    const double coord_test2 = dot(current_point - p0, current_point - pb_proj) / norm2_v_ab_proj;
                    if (coord_test1 >= 0.0) { coord_k = coord_test1; coord_t = 0.0; }
                    else                     { coord_k = coord_test2; coord_t = 1.0; }
                    is_intersected = (coord_k > 0.0 && coord_t >= 0.0 && coord_t <= 1.0);
                }
            }
            else
            {
                coord_k = dot(current_point - p2, n_20) / s_k;
                coord_t = dot(p2 - current_point, n_proj) / s_t;
                is_intersected = (coord_k > 0.0 && coord_t >= 0.0 && coord_t <= 1.0);
            }
            if (is_intersected) { candV0[ncand] = tv2; candV1[ncand] = tv0; candSlot[ncand] = 2; candT[ncand] = coord_t; candK[ncand] = coord_k; ++ncand; }
            dbgST[2] = s_t; dbgSK[2] = s_k; dbgCK[2] = coord_k; dbgCT[2] = coord_t; dbgAcc[2] = (int)is_intersected;
            if (lpSkip2 && is_intersected && g_marchLpAssert)
            {
                const int hit = atomicAdd(&g_marchLpAssertHits, 1);
                if (hit < 16)
                    printf("[lp-assert] leg%d step%d tri%d edge2: LP REJECTED but inline ACCEPTED (margin violation)\n",
                           legId, n, current_triangle);
            }
        }
        else if (lpP)
        {
            dbgST[2] = lpDt * lpP->G[2]; dbgAcc[2] = 0;
        }
        }   // end the exact inline (production) intersection path - skipped
            // per-edge only where the line-projection prefilter confidently
            // rejects (or wholly when all three are rejected, see above)

        // ---- candidate pick: OUR ENGINE's CPU rule, replicated verbatim.
        const CudaVec3d Rd = rayDir;
        int j = -1;
        double bestT = 0.0;
        // THE OFFICIAL WALK: their march advances current_point to the EDGE-INTERPOLATED crossing
        // (TearingAlgorithms.inl L623/L708), never along the ray.
        const bool officialWalk = (startTriOverride == -1) || forceOfficialWalk;
        // [ENTRY-EDGE SKIP] see the pick-loop note below. The previous step's
        // crossed edge, reset per step from the persistent prevE0/prevE1.
        int skipE0 = prevE0, skipE1 = prevE1;
        if (officialWalk)
        {
            // TearingAlgorithms::computeSegmentMeshIntersection selects the
            // first candidate whose intersection is sufficiently far from the
            // current point; with a single candidate it selects that candidate
            // directly. This is not the nearest-ray-intersection rule below.
            if (ncand == 1)
                j = 0;
            else
                for (int c = 0; c < ncand; ++c)
                {
                    const CudaVec3d p = x[candV0[c]] +
                        (x[candV1[c]] - x[candV0[c]]) * candT[c];
                    const CudaVec3d delta = current_point - p;
                    if (dot(delta, delta) > 1e-8) { j = c; break; }
                }
        }
        else for (int c = 0; c < ncand; ++c)
        {
            if (skipE0 >= 0
                && ((candV0[c] == skipE0 && candV1[c] == skipE1)
                    || (candV0[c] == skipE1 && candV1[c] == skipE0)))
                continue;   // the entry edge: a straight line cannot re-cross it
            const CudaVec3d P0 = x[candV0[c]];
            const CudaVec3d P1 = x[candV1[c]];
            // P1-P0 and R0-P0 with single-rounded subtractions, matching the
            // host's Vec3f subtraction component by component.
            const CudaVec3d u = CudaVec3d::make(__dsub_rn(P1.x, P0.x),
                                                __dsub_rn(P1.y, P0.y),
                                                __dsub_rn(P1.z, P0.z));
            const CudaVec3d w = CudaVec3d::make(__dsub_rn(current_point.x, P0.x),
                                                __dsub_rn(current_point.y, P0.y),
                                                __dsub_rn(current_point.z, P0.z));
            const double a  = cpuDot3(u, u);
            const double b  = cpuDot3(u, Rd);
            const double cc = cpuDot3(Rd, Rd);
            const double d  = cpuDot3(u, w);
            const double e  = cpuDot3(Rd, w);
            const double D   = __dsub_rn(__dmul_rn(a, cc), __dmul_rn(b, b));
            if (fabs(D) < 1e-10) continue;               // their L215: parallel
            const double s = __ddiv_rn(__dsub_rn(__dmul_rn(cc, d), __dmul_rn(b, e)), D);   // their L216
            const double t = __ddiv_rn(__dsub_rn(__dmul_rn(b, d), __dmul_rn(a, e)), D);    // their L217
            if (s < 0.0 || s > 1.0) continue;            // their L218
            // [ROBUST-HOP] their L219 gate is 1e-8; g_marchHopMinT > 0 (opt-in
            // flag) raises it to reject same-point numerics after a near-vertex
            // graze (see the symbol's comment). Default 0.0 -> the official
            // 1e-8, byte-identical production.
            if (t <= ((g_marchHopMinT > 0.0) ? g_marchHopMinT : 1e-8)) continue;   // their L219
            if (j < 0 || t < bestT) { j = c; bestT = t; }   // smallest positive t
        }
        if (j < 0)                                         // bestEdge < 0 -> break
        {
            if (g_marchWalk)
            {
                for (int c = 0; c < ncand; ++c)
                    printf("[mwgpu] leg=%d step=%d cand%d edge=(%d,%d) slot=%d t=%.17g k=%.17g\n",
                           legId, n - 1, c, candV0[c], candV1[c], candSlot[c], candT[c], candK[c]);
                printf("[mwgpu] leg=%d step=%d pick=NONE ncand=%d -> break\n", legId, n - 1, ncand);
            }
            if (g_marchTrace && n == 1)
                marchFirstFailTrace("no-exit-edge", x, tri, legId,
                                    current_triangle, indexA, Pa, rayDir, endPoint,
                                    dbgST, dbgSK, dbgCK, dbgCT, dbgAcc, ncand,
                                    candV0, candV1, candT, candK);
            break;
        }
        prevE0 = candV0[j];   // [ENTRY-EDGE SKIP] remembered for the next step
        prevE1 = candV1[j];
        // ---- THE OFFICIAL'S SEGMENT-END TEST (TearingAlgorithms.inl L507-514) ----
        if (candK[j] > 1.0001)
        {
            if (g_marchWalk)
                printf("[mwgpu] leg=%d step=%d stop=ENDPOINT j=%d edge=(%d,%d) t=%.17g k=%.17g tri=%d\n",
                       legId, n - 1, j, candV0[j], candV1[j], candT[j], candK[j], current_triangle);
            mySteps[n - 1].edgeV0 = 1;
            mySteps[n - 1].edgeV1 = current_triangle;
            break;
        }

        // ---- cross edge info (the consumer's tuple for the split stage):
        // crossedTri was already recorded at the TOP of the loop (the host's
        // L261 push happens before the edge test, so a triangle the ray enters
        // but cannot exit is still in the chain). Here only the edge and the
        // position on it are filled in.
        mySteps[n - 1].edgeV0 = candV0[j];
        mySteps[n - 1].edgeV1 = candV1[j];
        mySteps[n - 1].barycoef = candT[j];

        // ---- point advance: OUR CPU stage advances the ray point by currentPoint = currentPoint + rd * bestT
        // (CpuTearingReference.h L298).
        const CudaVec3d next_point = officialWalk
            ? x[candV0[j]] + (x[candV1[j]] - x[candV0[j]]) * candT[j]
            : current_point + Rd * bestT;

        // ---- their hop (L515-537):
        // NOTE: the hop keeps the official march's rule (vertex fan pick on a
        // graze, else the edge neighbour) - that is NOT where the chains diverged.
        // The two rules that diverged were the exit-edge pick (now the CPU's own
        // raySegmentIntersect, above) and the visited guard (below).
        if (candT[j] < 1e-8 || fabs(candT[j] - 1.0) < 1e-8)
        {
            // the crossing is ON a vertex Ã¢â‚¬â€� their getTriangleInDirection fan pick
            const int vertex = (candT[j] < 1e-8) ? candV0[j] : candV1[j];
            current_point = next_point;
            current_triangle = fanPickTriangle(x, tri, vtxTriOff, vtxTri, vertex, endPoint - x[vertex]);
            if (g_marchWalk)
                printf("[mwgpu] leg=%d step=%d hop=VERTEX v=%d -> tri=%d b=%.17g pt=(%.17g,%.17g,%.17g)\n", legId, n - 1, vertex, current_triangle, candT[j], next_point.x, next_point.y, next_point.z);
            if (current_triangle < 0 || current_triangle >= numTris) resume = false;   // their boundary
        }
        else
        {
            current_point = next_point;
            // OPT-33: the edge hop now consults the non-manifold override first
            // (the host march's getTriangleInDirection rule - first entry of the
            // adjacency list that is not the current triangle); -2 = no record
            // for this edge -> d_triangleNeighbors, behaviour identical to
            // pre-OPT-33 on manifold edges.
            const int nmNext = nmPick(nmRec, candV0[j], candV1[j], current_triangle);
            const int next_triangle = (nmNext != -2) ? nmNext
                                                     : nbr[3 * current_triangle + candSlot[j]];
            if (g_marchWalk)
                printf("[mwgpu] leg=%d step=%d hop=EDGE edge=(%d,%d) slot=%d nm=%d next=%d b=%.17g k=%.17g pt=(%.17g,%.17g,%.17g)\n",
                       legId, n - 1, candV0[j], candV1[j], candSlot[j], nmNext, next_triangle,
                       candT[j], candK[j], next_point.x, next_point.y, next_point.z);
            if (next_triangle < 0 || next_triangle >= numTris) resume = false;   // their border stop: the crossing IS part of the path
            else current_triangle = next_triangle;
        }
        // their border stop (TearingAlgorithms.inl L608-628): the crossing edge was
        // pushed to edges_list BEFORE the return, so the record keeps its edge/bary
        // and the leg ends here.
        if (!resume) break;
        bool already = false;
        for (int q = 0; q < n; ++q)
            if (mySteps[q].crossedTri == current_triangle) { already = true; break; }
        if (already)
        {
            if (g_marchWalk)
                printf("[mwgpu] leg=%d step=%d stop=VISITED tri=%d\n", legId, n - 1, current_triangle);
            mySteps[n - 1].edgeV0 = 0;
            mySteps[n - 1].edgeV1 = 0;
            mySteps[n - 1].barycoef = -1.0;
            break;
        }
    }
    return n;
    }

// the fused two-leg launch: thread 0 = the [Pa;Pc] leg, thread 1 = the [Pa;Pb] leg
__global__ void crackMarch2Kernel(const CudaVec3d* x, const int* tri, const int* nbr,
                                   const int* vtxTriOff, const int* vtxTri, int numTris,
                                   CudaVec3d Pa, int indexA,
                                   CudaVec3d endC, CudaVec3d endB,
                                   CudaVec3d rayDirC, CudaVec3d rayDirB,
                                   CrackStepGPU* steps, int* nOut, int capacity,
                                   const int* nmRec,
                                   const EndPointsDev* epBuf, const CudaVec3d* paBuf,
                                   const CudaVec3d* dirBuf, const int* idxBuf,
                                   const MarchTriPrecomp* pre, const unsigned char* preOk,
                                   const MarchLineProj* lprojF, const unsigned char* lprojOkF,
                                   const MarchLineProj* lprojB, const unsigned char* lprojOkB,
                                   int startTriFwd = -1, int startTriBwd = -1, int traceTri = -1,
                                   bool endpointDirections = false, bool forceOfficialWalk = false)
{
    const int tid = threadIdx.x;
    if (blockIdx.x != 0 || tid >= 2) return;
    // ---- DEVICE-RESIDENT INPUTS (stage-11-on-GPU redesign) ----
    {
        const EndPointsDev ep = *epBuf;
        if (ep.ok == 0) return;   // their stage-4 admission: no march this frame.
        // Returns WITHOUT touching nOut/steps: byte-for-byte the state of the skipped launch (the det
        // walkN/walkSteps hashes on those frames hash the same stale buffers as the baseline).
        if (tid == 0)
        {
            CrackStepGPU z; z.edgeV0 = 0; z.edgeV1 = 0; z.barycoef = 0.; z.crossedTri = 0;
            for (int i = 0; i < 2 * capacity; ++i) steps[i] = z;
        }
        __syncthreads();
        endC = CudaVec3d::make(ep.endCx, ep.endCy, ep.endCz);
        endB = CudaVec3d::make(ep.endBx, ep.endBy, ep.endBz);
        Pa   = *paBuf;
        indexA = *idxBuf;
        const CudaVec3d hd = *dirBuf;
        const double dn = sqrt(pinAdd(pinAdd(pinMul(hd.x, hd.x), pinMul(hd.y, hd.y)), pinMul(hd.z, hd.z)));
        const double ux = (dn > 1e-12) ? pinDiv(hd.x, dn) : 0.0;
        const double uy = (dn > 1e-12) ? pinDiv(hd.y, dn) : 0.0;
        const double uz = (dn > 1e-12) ? pinDiv(hd.z, dn) : 0.0;
        rayDirC = CudaVec3d::make(ux, uy, uz);
        rayDirB = CudaVec3d::make(-ux, -uy, -uz);
        if (endpointDirections)
        {
            const CudaVec3d dc = endC - Pa, db = endB - Pa;
            const double nc = sqrt(dot(dc, dc)), nb = sqrt(dot(db, db));
            rayDirC = nc > 0. ? dc * (1. / nc) : CudaVec3d::make(0., 0., 0.);
            rayDirB = nb > 0. ? db * (1. / nb) : CudaVec3d::make(0., 0., 0.);
        }
    }
    CrackStepGPU* mySteps = steps + tid * capacity;
    nOut[tid] = marchLeg(x, tri, nbr, vtxTriOff, vtxTri, numTris, Pa, indexA,
                         (tid == 0) ? endC : endB,
                         (tid == 0) ? rayDirC : rayDirB, mySteps, capacity, nmRec,
                         pre, preOk,
                         (tid == 0) ? lprojF : lprojB,          // [PHASE-6h] this leg's
                         (tid == 0) ? lprojOkF : lprojOkB,      // line-projection half
                         traceTri,
                         (tid == 0) ? startTriFwd : startTriBwd, tid, forceOfficialWalk);
}

// STAGE 11 ON DEVICE - assembleStage11PathKernel (single thread, <<<1,1>>>)
__device__ __inline__ void devTriCenter(const double a[3], const double b[3],
                                        const double c[3], double out[3])
{
    // hostTriCenter: (a + b + c) / 3.0, left-associated adds
    out[0] = pinDiv(pinAdd(pinAdd(a[0], b[0]), c[0]), 3.0);
    out[1] = pinDiv(pinAdd(pinAdd(a[1], b[1]), c[1]), 3.0);
    out[2] = pinDiv(pinAdd(pinAdd(a[2], b[2]), c[2]), 3.0);
}

__device__ __inline__ void devTriBarycoefs(const double a[3], const double b[3],
                                           const double c[3], const double p[3],
                                           double out[3])
{
    // hostTriBarycoefs, operation for operation (double, no FMA on either side)
    const double ZERO = 1e-12;
    const double ba0 = pinSub(b[0], a[0]), ba1 = pinSub(b[1], a[1]), ba2 = pinSub(b[2], a[2]);
    const double ca0 = pinSub(c[0], a[0]), ca1 = pinSub(c[1], a[1]), ca2 = pinSub(c[2], a[2]);
    const double M0 = pinSub(pinMul(ba1, ca2), pinMul(ba2, ca1));
    const double M1 = pinSub(pinMul(ba2, ca0), pinMul(ba0, ca2));
    const double M2 = pinSub(pinMul(ba0, ca1), pinMul(ba1, ca0));
    const double norm2 = pinAdd(pinAdd(pinMul(M0, M0), pinMul(M1, M1)), pinMul(M2, M2));
    if (norm2 < ZERO)
    {
        out[0] = (double)(1.0 / 3.0);
        out[1] = (double)(1.0 / 3.0);
        out[2] = (double)(1.0 - (out[0] + out[1]));
        return;
    }
    const double N0 = pinDiv(M0, norm2), N1 = pinDiv(M1, norm2), N2 = pinDiv(M2, norm2);
    const double bp0 = pinSub(b[0], p[0]), bp1 = pinSub(b[1], p[1]), bp2 = pinSub(b[2], p[2]);
    const double cp0 = pinSub(c[0], p[0]), cp1 = pinSub(c[1], p[1]), cp2 = pinSub(c[2], p[2]);
    const double xa = pinSub(pinMul(bp1, cp2), pinMul(bp2, cp1));   // (b-p) x (c-p)
    const double ya = pinSub(pinMul(bp2, cp0), pinMul(bp0, cp2));
    const double za = pinSub(pinMul(bp0, cp1), pinMul(bp1, cp0));
    const double coef_a = pinAdd(pinAdd(pinMul(N0, xa), pinMul(N1, ya)), pinMul(N2, za));
    const double ap0 = pinSub(a[0], p[0]), ap1 = pinSub(a[1], p[1]), ap2 = pinSub(a[2], p[2]);
    const double xb = pinSub(pinMul(cp1, ap2), pinMul(cp2, ap1));   // (c-p) x (a-p)
    const double yb = pinSub(pinMul(cp2, ap0), pinMul(cp0, ap2));
    const double zb = pinSub(pinMul(cp0, ap1), pinMul(cp1, ap0));
    const double coef_b = pinAdd(pinAdd(pinMul(N0, xb), pinMul(N1, yb)), pinMul(N2, zb));
    out[0] = coef_a;
    out[1] = coef_b;
    out[2] = (double)(1.0 - (coef_a + coef_b));
}

// The container orientation + shell of the edge shared by tri and its neighbour across it.
__device__ __inline__ bool devEdgeShell(const int* tri, const int* nbr, int crossedTri,
                                        int ev0, int ev1, int numTris,
                                        const int* edgeOri,
                                        const unsigned long long* hKey, const int* hVal,
                                        unsigned int hashMask,
                                        int& e0, int& e1, int& shellLo, int& shellHi)
{
    if (crossedTri < 0 || crossedTri >= numTris) return false;
    // ---- the container's orientation: pair -> edge id -> (e0, e1) ----
    {
        unsigned int a = (unsigned int)ev0, b = (unsigned int)ev1;
        if (a > b) { unsigned int t = a; a = b; b = t; }
        const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
        unsigned int slot = (unsigned int)((key * 0x9E3779B97F4A7C15ull) >> 32) & hashMask;
        int eid = -1;
        for (unsigned int probe = 0; probe <= hashMask; ++probe)
        {
            const unsigned long long k = hKey[slot];
            if (k == ~0ull) break;             // empty slot: the pair is absent
            if (k == key)
            {
                const int cand = hVal[slot];
                // [ORIENT-PARITY] the row may hold the pair in EITHER
                // orientation (the container stores the OFFICIAL unsorted
                // first-seen corner order). The resolved row orientation is
                // what the split must use, so it is returned unchanged below.
                if (cand >= 0
                    && ((edgeOri[2 * cand + 0] == (int)a
                         && edgeOri[2 * cand + 1] == (int)b)
                        || (edgeOri[2 * cand + 0] == (int)b
                            && edgeOri[2 * cand + 1] == (int)a)))
                {
                    eid = cand;                // row still holds this pair: valid
                    break;
                }
                // stale entry (row reassigned by a later splice): keep probing
            }
            slot = (slot + 1) & hashMask;      // linear probing (no deletions)
        }
        if (eid < 0) return false;
        e0 = edgeOri[2 * eid + 0];
        e1 = edgeOri[2 * eid + 1];
    }
    // which slot of crossedTri is the crossed edge (slot k = (t[k], t[k+1]))
    const int t0 = tri[3 * crossedTri + 0];
    const int t1 = tri[3 * crossedTri + 1];
    const int t2 = tri[3 * crossedTri + 2];
    int slot = -1;
    if (((t0 == ev0) && (t1 == ev1)) || ((t0 == ev1) && (t1 == ev0))) slot = 0;
    else if (((t1 == ev0) && (t2 == ev1)) || ((t1 == ev1) && (t2 == ev0))) slot = 1;
    else if (((t2 == ev0) && (t0 == ev1)) || ((t2 == ev1) && (t0 == ev0))) slot = 2;
    if (slot < 0) return false;
    const int nb = nbr[3 * crossedTri + slot];   // the march's own hop table
    // left-of-edge test: crossedTri's cyclic pair for this slot vs (e0, e1)
    const int cyc0 = (slot == 0) ? t0 : (slot == 1) ? t1 : t2;
    const int cyc1 = (slot == 0) ? t1 : (slot == 1) ? t2 : t0;
    const bool crossedLeft = (cyc0 == e0 && cyc1 == e1);
    if (nb < 0 || nb >= numTris)
    {
        shellLo = crossedTri; shellHi = crossedTri;   // boundary: single shell tri
        return true;
    }
    shellLo = crossedLeft ? crossedTri : nb;   // shell front = the left triangle
    shellHi = crossedLeft ? nb : crossedTri;
    return true;
}

__global__ void assembleStage11PathKernel(
    const CudaVec3d* x, const int* tri, const int* nbr,
    const CrackStepGPU* steps, const int* nCrossed,
    const EndPointsDev* epBuf, const CudaVec3d* paBuf, const int* idxBuf,
    const int* edgeOri, const unsigned long long* hKey, const int* hVal,
    unsigned int hashMask,
    int numTris, int numVerts,
    SplitPathElemGPU* pathOut, int* statusOut)
{
    if (!(threadIdx.x == 0 && blockIdx.x == 0)) return;
    // statusOut = {ok, L or failure code, rmFirstEdge, rmLastEdge}
    statusOut[0] = 0; statusOut[1] = 0; statusOut[2] = 0; statusOut[3] = 0;

    const EndPointsDev e = *epBuf;
    if (e.ok == 0) { statusOut[1] = 4; return; }   // their stage-4 skip: no march
    const double Pa[3] = { paBuf->x, paBuf->y, paBuf->z };
    const double Pb[3] = { e.endBx, e.endBy, e.endBz };
    const double Pc[3] = { e.endCx, e.endCy, e.endCz };
    const int indexA = *idxBuf;

    // the engine's own clamp of the walk counts (std::max(0, std::min(c, MAX)))
    const int nF = (nCrossed[0] < 0) ? 0 : ((nCrossed[0] > CRACK_MARCH_MAX_STEPS_H) ? CRACK_MARCH_MAX_STEPS_H : nCrossed[0]);
    const int nB = (nCrossed[1] < 0) ? 0 : ((nCrossed[1] > CRACK_MARCH_MAX_STEPS_H) ? CRACK_MARCH_MAX_STEPS_H : nCrossed[1]);
    const int nSteps = nF + nB;
    // the engine's own host pre-gate (S1): nSteps < 2 || nSteps > MAX (512) -
    // replicated exactly so the device path rejects the same frames.
    if (nSteps < 2 || nSteps > CRACK_MARCH_MAX_STEPS_H) { statusOut[1] = 1; return; }

    // their L142-143: double backward/forward - the hacks' sign test dots a
    // double (center - end) difference against these in double.
    const double bwd[3] = { (double)pinSub(Pb[0], Pa[0]), (double)pinSub(Pb[1], Pa[1]), (double)pinSub(Pb[2], Pa[2]) };
    const double fwd[3] = { (double)pinSub(Pc[0], Pa[0]), (double)pinSub(Pc[1], Pa[1]), (double)pinSub(Pc[2], Pa[2]) };

    // path capacity bound: 2 * CRACK_MARCH_MAX_STEPS_H + 16 (the split kernel's
    // own L bound, below).
    int n = 0;
    // parallel shell memory: the (lo,hi) of each EDGE element, for the hacks
    int shellLo[2 * CRACK_MARCH_MAX_STEPS_H + 16];
    int shellHi[2 * CRACK_MARCH_MAX_STEPS_H + 16];

    // ---- pushLegEnd: one leg's end element (their L609-641 / L677-710) ----
    #define S11_PUSH(el)  do { pathOut[n] = (el); ++n; } while (0)
    #define S11_PUSH_FRONT(el) do { \
        for (int m = n; m > 0; --m) { pathOut[m] = pathOut[m - 1]; shellLo[m] = shellLo[m - 1]; shellHi[m] = shellHi[m - 1]; } \
        pathOut[0] = (el); shellLo[0] = -1; shellHi[0] = -1; ++n; } while (0)

    auto pushLegEnd = [&](const CrackStepGPU& last, const double pEnd[3]) -> bool
    {
        if (last.barycoef < 0.0 && (int)last.edgeV0 == 1)
        {
            const int triId = (int)last.edgeV1;
            if (triId < 0 || triId >= numTris) return false;
            const double a[3] = { x[tri[3 * triId + 0]].x, x[tri[3 * triId + 0]].y, x[tri[3 * triId + 0]].z };
            const double b[3] = { x[tri[3 * triId + 1]].x, x[tri[3 * triId + 1]].y, x[tri[3 * triId + 1]].z };
            const double c[3] = { x[tri[3 * triId + 2]].x, x[tri[3 * triId + 2]].y, x[tri[3 * triId + 2]].z };
            double bc[3];
            devTriBarycoefs(a, b, c, pEnd, bc);
            if (g_triTrace)
                printf("[tri-bc] tri=%d pEnd=(%.17g,%.17g,%.17g)\n"
                       "          a=(%.17g,%.17g,%.17g)\n"
                       "          b=(%.17g,%.17g,%.17g)\n"
                       "          c=(%.17g,%.17g,%.17g)\n"
                       "          bc=(%.17g,%.17g,%.17g)\n",
                       triId, pEnd[0], pEnd[1], pEnd[2],
                       a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2],
                       bc[0], bc[1], bc[2]);
            int corner = -1;   // their L618-626: abs(coef - 1.0) < EPS (1e-8)
            for (int i = 0; i < 3; ++i)
                if (fabs((double)bc[i] - 1.0) < 1e-8) { corner = i; break; }
            SplitPathElemGPU el;
            el.type = 0; el.v0 = 0; el.v1 = 0; el.b0 = 0.; el.b1 = 0.; el.b2 = 0.;
            if (corner >= 0) el.v0 = tri[3 * triId + corner];
            else { el.type = 2; el.v0 = triId; el.b0 = bc[0]; el.b1 = bc[1]; el.b2 = bc[2]; }
            S11_PUSH(el);
        }
        return true;
    };

    // ---- pushCrossings: the leg's crossings, normalized to the CONTAINER's
    // edge orientation (their computeSegmentMeshIntersection L573-583) ----
    auto pushCrossings = [&](const CrackStepGPU* leg, int count, bool reversed) -> bool
    {
        for (int k = 0; k < count; ++k)
        {
            const int i = reversed ? (count - 1 - k) : k;
            const CrackStepGPU st = leg[i];
            if (st.barycoef < 0.0) continue;   // the terminal record: not a crossing
            // the engine's walk-output validation (edge verts + tri in range,
            // bary in [0,1]) - a garbage march never reaches the topology
            if ((int)st.edgeV0 < 0 || (int)st.edgeV0 >= numVerts
                || (int)st.edgeV1 < 0 || (int)st.edgeV1 >= numVerts
                || (int)st.crossedTri < 0 || (int)st.crossedTri >= numTris
                || !(st.barycoef >= 0.0 && st.barycoef <= 1.0)) { statusOut[1] = 2; return false; }
            int e0, e1, sLo, sHi;
            if (!devEdgeShell(tri, nbr, (int)st.crossedTri, (int)st.edgeV0, (int)st.edgeV1,
                              numTris, edgeOri, hKey, hVal, hashMask,
                              e0, e1, sLo, sHi)) { statusOut[1] = 3; return false; }
            SplitPathElemGPU el;
            el.type = 1; el.v0 = e0; el.v1 = e1;
            el.b0 = ((int)e0 == (int)st.edgeV0) ? st.barycoef : pinSub(1.0, st.barycoef);
            el.b1 = 0.; el.b2 = 0.;
            S11_PUSH(el);
            shellLo[n - 1] = sLo; shellHi[n - 1] = sHi;
        }
        return true;
    };

    const CrackStepGPU* legB = steps + CRACK_MARCH_MAX_STEPS_H;   // the backward half
    const CrackStepGPU* legC = steps;                             // the forward half

    // the B leg: [B-end][B crossings reversed]  (their L609-656)
    if (nB > 0)
    {
        if (!pushLegEnd(legB[nB - 1], Pb)) { statusOut[1] = 4; return; }
        if (!pushCrossings(legB, nB, true)) return;
    }
    // Pa  (their L658-661)
    {
        SplitPathElemGPU pa;
        pa.type = 0; pa.v0 = indexA; pa.v1 = 0; pa.b0 = 0.; pa.b1 = 0.; pa.b2 = 0.;
        S11_PUSH(pa);
    }
    // the C leg: [C crossings][C-end]  (their L663-710)
    if (nF > 0)
    {
        if (!pushCrossings(legC, nF, false)) return;
        if (!pushLegEnd(legC[nF - 1], Pc)) { statusOut[1] = 4; return; }
    }
    if (n <= 1) { statusOut[1] = 5; return; }    // their L215: topoPath_list.size() > 1

    // ---- the two "Temporary Fix" edge hacks (their L217-283) ----
    if (pathOut[0].type == 1)
    {
        const int sLo = shellLo[0], sHi = shellHi[0];
        if (sLo < 0) { statusOut[1] = 3; return; }
        const int e0 = pathOut[0].v0, e1 = pathOut[0].v1;   // captured BEFORE the
        // inserts shift the front (the host reads getEdge(eid) once, up front)
        for (int iter = 0; iter < 2; ++iter)   // ascending shell order
        {
            const int triId = (iter == 0) ? sLo : sHi;
            if (iter == 1 && sHi == sLo) break;   // a boundary edge: one shell tri
            const double a[3] = { x[tri[3 * triId + 0]].x, x[tri[3 * triId + 0]].y, x[tri[3 * triId + 0]].z };
            const double b[3] = { x[tri[3 * triId + 1]].x, x[tri[3 * triId + 1]].y, x[tri[3 * triId + 1]].z };
            const double c[3] = { x[tri[3 * triId + 2]].x, x[tri[3 * triId + 2]].y, x[tri[3 * triId + 2]].z };
            double cen[3];
            devTriCenter(a, b, c, cen);
            const double dx = (double)pinSub(cen[0], Pb[0]);
            const double dy = (double)pinSub(cen[1], Pb[1]);
            const double dz = (double)pinSub(cen[2], Pb[2]);
            if (__dadd_rn(__dadd_rn(__dmul_rn(dx, bwd[0]), __dmul_rn(dy, bwd[1])), __dmul_rn(dz, bwd[2])) > 0.0)
            {
                int idE = 0;
                for (int j = 0; j < 3; ++j)
                {
                    const int tv = tri[3 * triId + j];
                    if (tv != e0 && tv != e1) { idE = j; break; }
                }
                SplitPathElemGPU el;
                el.type = 0; el.v0 = tri[3 * triId + idE]; el.v1 = 0; el.b0 = 0.; el.b1 = 0.; el.b2 = 0.;
                S11_PUSH_FRONT(el);
                statusOut[2] = 1;
            }
        }
    }
    if (pathOut[n - 1].type == 1)
    {
        const int sLo = shellLo[n - 1], sHi = shellHi[n - 1];
        if (sLo < 0) { statusOut[1] = 3; return; }
        const int e0 = pathOut[n - 1].v0, e1 = pathOut[n - 1].v1;   // captured BEFORE
        const int lastIdx = n - 1;   // the pushes below shift the back
        for (int iter = 0; iter < 2; ++iter)
        {
            const int triId = (iter == 0) ? sLo : sHi;
            if (iter == 1 && sHi == sLo) break;
            const double a[3] = { x[tri[3 * triId + 0]].x, x[tri[3 * triId + 0]].y, x[tri[3 * triId + 0]].z };
            const double b[3] = { x[tri[3 * triId + 1]].x, x[tri[3 * triId + 1]].y, x[tri[3 * triId + 1]].z };
            const double c[3] = { x[tri[3 * triId + 2]].x, x[tri[3 * triId + 2]].y, x[tri[3 * triId + 2]].z };
            double cen[3];
            devTriCenter(a, b, c, cen);
            const double dx = (double)pinSub(cen[0], Pc[0]);
            const double dy = (double)pinSub(cen[1], Pc[1]);
            const double dz = (double)pinSub(cen[2], Pc[2]);
            if (__dadd_rn(__dadd_rn(__dmul_rn(dx, fwd[0]), __dmul_rn(dy, fwd[1])), __dmul_rn(dz, fwd[2])) > 0.0)
            {
                int idE = 0;
                for (int j = 0; j < 3; ++j)
                {
                    const int tv = tri[3 * triId + j];
                    if (tv != e0 && tv != e1) { idE = j; break; }
                }
                SplitPathElemGPU el;
                el.type = 0; el.v0 = tri[3 * triId + idE]; el.v1 = 0; el.b0 = 0.; el.b1 = 0.; el.b2 = 0.;
                S11_PUSH(el);
                statusOut[3] = 1;
            }
        }
        (void)lastIdx;
    }
    statusOut[0] = 1;
    statusOut[1] = n;
}

// STAGE 11 SUPPORT - the edge-orientation hash build.
__global__ void buildEdgeHashKernel(const int* edgeOri, int numEdges,
                                    unsigned long long* hKey, int* hVal,
                                    unsigned int hashMask)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;
    unsigned int a = (unsigned int)edgeOri[2 * e + 0];
    unsigned int b = (unsigned int)edgeOri[2 * e + 1];
    if (a > b) { unsigned int t = a; a = b; b = t; }
    const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
    unsigned int slot = (unsigned int)((key * 0x9E3779B97F4A7C15ull) >> 32) & hashMask;
    while (true)
    {
        const unsigned long long prev = atomicCAS(&hKey[slot], ~0ull, key);
        if (prev == ~0ull) { hVal[slot] = e; return; }
        if (prev == key) return;   // duplicate pair: the first id stays
        slot = (slot + 1) & hashMask;
    }
}

// [OPT-P2g] the commit's device triangle diff: one thread per triangle slot
__global__ void diffConnAppendKernel(const int* newConn, const int* oldConn,
                                     int oldCount, int newCount,
                                     int* outCount, int* outRecs, int recCap)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < newCount;
         i += gridDim.x * blockDim.x)
    {
        const int n0 = newConn[3 * i + 0];
        const int n1 = newConn[3 * i + 1];
        const int n2 = newConn[3 * i + 2];
        if (i < oldCount)
        {
            if (oldConn[3 * i + 0] == n0 && oldConn[3 * i + 1] == n1
                && oldConn[3 * i + 2] == n2)
                continue;   // unchanged slot
        }
        const int slot = atomicAdd(outCount, 1);
        if (slot < recCap)
        {
            int* r = outRecs + 4 * slot;
            r[0] = i; r[1] = n0; r[2] = n1; r[3] = n2;
        }
    }
}

// [OPT-P2b] the splice-path incremental hash insert: inserts only the re-derived
// suffix edges [startId, numEdges) into the existing table, repairing stale hits.
__global__ void insertEdgeHashKernel(const int* edgeOri, int startId, int numEdges,
                                     unsigned long long* hKey, int* hVal,
                                     unsigned int hashMask)
{
    const int e = startId + blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;
    unsigned int a = (unsigned int)edgeOri[2 * e + 0];
    unsigned int b = (unsigned int)edgeOri[2 * e + 1];
    if (a > b) { unsigned int t = a; a = b; b = t; }
    const unsigned long long key = ((unsigned long long)a << 32) | (unsigned long long)b;
    unsigned int slot = (unsigned int)((key * 0x9E3779B97F4A7C15ull) >> 32) & hashMask;
    while (true)
    {
        const unsigned long long prev = atomicCAS(&hKey[slot], ~0ull, key);
        if (prev == ~0ull) { hVal[slot] = e; return; }
        if (prev == key)
        {
            // stale-entry repair: the incumbent may point at a row this very
            // splice has reassigned - repoint it to THIS (current) row
            const int cur = hVal[slot];
            if (cur < 0
                || !((edgeOri[2 * cur + 0] == (int)a
                      && edgeOri[2 * cur + 1] == (int)b)
                     || (edgeOri[2 * cur + 0] == (int)b
                         && edgeOri[2 * cur + 1] == (int)a)))
                atomicExch(&hVal[slot], e);
            return;
        }
        slot = (slot + 1) & hashMask;
    }
}

#endif // __CUDACC__
// ============================================================================
// Host-side launcher declarations (extern "C" host functions, plain C++)
// ============================================================================

extern "C"
extern "C"
void launchComputeTriangleToSkipKernel(const int* vtxTriOffDevice, const int* vtxTriDevice,
                                       const int* fixedVertsDevice, int nFixed,
                                       int numTriangles, int* ignoreFlagDevice);

void launchComputePrincipalStressKernel(const TriangleState* triangleState,
                                        int numTriangles,
                                        double* maxStress,
                                        CudaVec3d* principalDirGlobal,
                                        double2* eigenvalues,
                                        double threshold,
                                        double* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                        const int* skipFlag = nullptr,
                                        int useSkipFlag = 0,
                                        const int* skipList = nullptr,
                                        int numSkip = 0);

extern "C"
struct TearingBuffers;
void launchThresholdFilterArgmaxKernel(const double* maxStress, int numTriangles, double threshold,
                                       int* triangleIndexToBreak,
                                       double* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                       int numBlocks,
                                       unsigned long long* vertexScore, int numVertices,
                                       TearingBuffers& buffers,
                                       const int* skipFlag = nullptr,
                                       int useSkipFlag = 0,
                                       const int* skipList = nullptr,
                                       int numSkip = 0);

extern "C"
void launchAccumulateVertexScoresKernel(const int* triangleVertices,
                                        const double* maxStress,
                                        const CudaVec3d* vertPos,
                                        int numTriangles, int numVertices,
                                        int method,
                                        unsigned long long* vertexScore);

extern "C"
void launchAccumulateVertexScoresSequentialKernel(const int* triangleVertices,
                                                  const double* maxStress,
                                                  const CudaVec3d* vertPos,
                                                  int numTriangles, int numVertices,
                                                  int method,
                                                  unsigned long long* vertexScore);

extern "C"
void launchPickStartVertexKernel(const int* triangleVertices,
                                 const unsigned long long* vertexScore,
                                 int triangleIndexToBreak,
                                 int* vertexIndexToBreak);

extern "C"
void launchComputeFractureDirectionKernel(const int* triangleVertices,
                                          const CudaVec3d* principalDirGlobal,
                                          const CudaVec3d* vertPos,
                                          int triangleIndexToBreak,
                                          int vertexIndexToBreak,
                                          CudaVec3d* startPoint,
                                          CudaVec3d* fractureDirection);

extern "C"
void launchPickVertexAndFractureDirectionKernel(const int* triangleVertices,
                                                const unsigned long long* vertexScore,
                                                const CudaVec3d* principalDirGlobal,
                                                const CudaVec3d* vertPos,
                                                int triangleIndexToBreak,
                                                int* vertexIndexToBreak,
                                                CudaVec3d* startPoint,
                                                CudaVec3d* fractureDirection);

extern "C"
void launchPickSeedKernel(TearingBuffers& buffers, int triangleIndexToBreak);

// PHASE 4: the official pick (their computeVertexBy*WeightedAverage, method
void launchOfficialPickKernel(TearingBuffers& buffers, int triangleIndexToBreak,
                              int selMethod, int useMask,
                              int numTriangles, int numVertices,
                              bool wantVerify, bool probeScores = false);

// STAGE 7: computeEndPoints on device (the Losange construction)
void launchEndPointsKernel(TearingBuffers& buffers, int numTris, int seed,
                           double paX, double paY, double paZ,
                           double ux, double uy, double uz, double fractureMaxLength);

// SAME-TIME GEOMETRY FIX: re-publish the pick outputs (Pa = x[indexA], and the
// endpoints recomputed from that Pa) at MARCH time, into the buffers the march,
// stage-11 and all downstream consumers read. Called right before each march
// launch. fml = fractureMaxLength.getValue().
void launchRefreshSeedGeometryKernel(TearingBuffers& buffers, int numTris, double fml, bool useLiteralOriginEndpoints);

// STAGE 11 ON DEVICE: the path assembly (their pathAdaptationObject + the two edge hacks), transcribed
// to a single-thread kernel.
void launchStage11PathKernel(const void* xDevice, const int* triDevice,
                             const int* nbrDevice, TearingBuffers& buffers,
                             int numTris, int numVerts);

// STAGE 11 SUPPORT: (re)builds the device edge-orientation hash from
// buffers.d_edgeOri (the container's d_edge uploaded by the engine). Call
// after every d_edgeOri upload - at the first use and after every commit.
void launchBuildEdgeHash(TearingBuffers& buffers, int numEdges);

// [OPT-P2b] the splice-path incremental insert: inserts edges [startId, numEdges)
// into the existing hash tables without a clear or a device sync.
void launchInsertEdgeHash(TearingBuffers& buffers, int startId, int numEdges);

// [OPT-P2g] the commit's device triangle diff (see diffConnAppendKernel).
// APPENDS records to the caller's counter/buffer - NO reset, NO sync (the
// engine resets the counter once per event and reads the accumulated count +
// records at commit time). Returns 0 on a successful launch, -1 on a CUDA
// fault (the caller must then fall back to the full download path).
int launchDiffConnAppend(const int* newConn, const int* oldConn,
                         int oldCount, int newCount,
                         int* dCount, int* dRecs, int recCap);

void launchMinMaxProjectionKernel(const CudaVec3d* vertPos, int numVertices,
                                  const CudaVec3d* fractureDirection,
                                  double* minProjOut, double* maxProjOut);

extern "C"
void launchComputeEndpointsKernel(const CudaVec3d* startPoint,
                                  const CudaVec3d* fractureDirection,
                                  double minProj, double maxProj,
                                  CudaVec3d* endPoint1, CudaVec3d* endPoint2);

// THE CRACK MARCH the replicated official segment-mesh walk (see the kernel above for the line-by-line
// provenance).
extern "C"
double launchCrackMarch2Kernel(const void* xDevice, const int* triDevice, const int* nbrDevice,
                               const int* vtxTriOffDevice, const int* vtxTriDevice,
                               int numTris,
                               double paX, double paY, double paZ, int indexA,
                               double endCx, double endCy, double endCz,
                                double endBx, double endBy, double endBz,
                                double rayDirCx, double rayDirCy, double rayDirCz,
                                double rayDirBx, double rayDirBy, double rayDirBz,
                                void* stepsDevice, int* nCrossedDevice, int capacity,
                                TearingBuffers& buffers, bool auditIt,
                               int startTriFwd = -1,
                               int startTriBwd = -1,
                               int traceTri = -1,
                               const void* marchPrecompDevice = nullptr,
                               const unsigned char* marchPrecompOkDevice = nullptr,
                                const void* marchLineProjDevice = nullptr,
                                const unsigned char* marchLineProjOkDevice = nullptr,
                                bool forceOfficialWalk = false);

// [SUGGESTION-2: BLAST-RADIUS] fill the march invariant table for every triangle
// whose centroid is within `radius` of the fracture start point.
void launchMarchPrecomputeKernel(TearingBuffers& buffers, int numTris, double radius);

// [PHASE-6h: MARCH LINE-PROJECTION] fill the per-(leg, triangle) line-projection
void launchMarchLinePrecomputeKernel(TearingBuffers& buffers, int numTris, double radius);

// (MarchTriPrecomp is defined HOST+DEVICE-visible near the top of this header,
// before the __CUDACC__ section - TearingBuffers below holds its table.)

// [SUGGESTION-3: PARALLEL SPLIT FINAL] the global staging buffer
// crackSplitKernel's thread 0 publishes its sequential STEP 1 + STEP 2 results
// into (see the .cu definition); the block's remaining threads then apply the
// FINAL topology writes in parallel. Defined and sized in CudaTearingKernels.cu.
struct SplitFinalScratchGPU;

// Capacities of crackSplitKernel's staged add/remove lists (mirror of the .cu's
// SPL_PATH_MAX_ELEMS / SPL_MAX_NEW_TRIS). readSplitFinalScratchForReplay copies
// the full arrays, so the caller's host buffers must be at least these sizes.
static constexpr int SPL_PATH_MAX_ELEMS_H = 2 * CRACK_MARCH_MAX_STEPS_H + 16;
static constexpr int SPL_MAX_NEW_TRIS_H   = 4 * SPL_PATH_MAX_ELEMS_H + 8;

// [OFF-SHELL REPLAY] Read the split's staged add/remove lists back to the host
// for the official shell-mirror replay. Host bookkeeping only - the result never
// feeds the device pipeline. The stage must have succeeded (d_counts[3] == 0);
// the arrays' valid prefixes are [0, *nNew), [0, *nRemoved) and
// [0, 3 * *nPtsRemoved) interleaved (newTris is 3 ints per triangle).
void readSplitFinalScratchForReplay(const SplitFinalScratchGPU* dev,
                                    int* nNew, int* nRemoved,
                                    int* newTris, int* removed,
                                    int* removedPts, int* nPtsRemoved);

struct TearingBuffers
{
    // Inputs (from FEM + topology)
    const TriangleState* d_triangleState;     // from FEM
    const int* d_triangleVertices;            // flat [v0,v1,v2...] from TriangleSetTopologyContainer
    const CudaVec3d* d_vertexPos;             // from MechanicalState
    int numTriangles;
    int numVertices;
    int numEdges;

    // Outputs (per frame)
    double* d_maxStress;                 // size numTriangles
    CudaVec3d* d_principalDirGlobal;    // size numTriangles
    double2* d_eigenvalues;              // size numTriangles
    unsigned long long* d_vertexScore;  // size numVertices (fixed-point: value * TEARING_SCORE_SCALE)
    // K3-SEQ verification scratch (scoreSingleThread="1" only): the single-thread
    // sequential accumulation, compared bit-for-bit against d_vertexScore. K4
    // keeps consuming d_vertexScore, so the certified decision path is untouched.
    unsigned long long* d_vertexScoreSeq = nullptr;
    double* d_vertexContactWeight;       // size numVertices: the tearing engine's per-vertex contact
                                        // weakness (the crack-line vertices carried by 1-2 small
                                        // triangles get scaled-down contact - they are otherwise
                                        // FLUNG by the stiff blade contact; see the engine's
                                        // runGPUPhase1 where this is computed and handed to the
                                        // CudaSphereContactForceField)
    int* d_triangleIndexToBreak;        // single int
    // PINNED-MEMORY D2H STAGING (async readback optimization): the pageable
    int* d2hPinnedSeedTri = nullptr;          // cudaMallocHost'd, 1 int
    // PINNED staging for the PICK result: a <<<1,1>>> kernel resolves the seed
    // vertex + fracture direction on device from the K3 scores / K1 direction /
    // positions, so the host no longer pays eight scattered D2H copies. One
    // async readback of this struct replaces them.
    struct PickSeedResult { int breakTri; int vertex; double px, py, pz; double dx, dy, dz; };
    PickSeedResult* d_pickResult = nullptr;
    PickSeedResult* d2hPinnedPick = nullptr;
    cudaEvent_t d2hPickEvent = nullptr;

    // PHASE 4: THE OFFICIAL PICK (their computeVertexBy*WeightedAverage, method 0/1/2) ON DEVICE.
    static const int OPV_FAN_CAP = 256;
    struct OfficialPickVerify {
        int ok;                 // 1 = the kernel ran to completion
        int vertex;             // the picked corner (device)
        int s0, s1, s2;         // bit patterns of the 3 corner scores
        int fanN[3];            // valid fan sizes (post skip filter)
        int maxFan;
        int nPrefix;
        int fanTrunc;           // 1 = a fan exceeded OPV_FAN_CAP (ids clipped)
        double px, py, pz;       // the seed position written
        double dx, dy, dz;       // the fracture direction written
        double sd0, sd1, sd2;    // [SEED-PROBE] full-precision corner scores
        int fan[3][OPV_FAN_CAP];
    };
    OfficialPickVerify* d_officialPickVerify = nullptr;
    OfficialPickVerify* d2hPinnedOfficialPick = nullptr;
    // PHASE 4 pick inputs (lazily allocated at first use, not in
    // allocateTearingBuffers: the allocator's lowest-fit sequence is order-sensitive).
    int* d_pickFanOff = nullptr;          // 4 ints (3 corner offsets + end)
    int* d_pickFan = nullptr;             // packed 3-corner container-order fans
    int d_pickFanOffCap = 0;
    int d_pickFanCap = 0;
    int* d_pickSkipList = nullptr;        // tjunction admissions + user list (tiny)
    int numPickSkip = 0;
    int d_pickSkipListCap = 0;
    const CudaVec3d* d_vertexRest = nullptr;  // mstate restPosition (device alias)

    // DOUBLE-PRECISION BRIDGE (CudaVec3dTypes scenes only; null for double) The certified detection /
    // march / split / incise kernels are float32.
    CudaVec3d*     d_vertexPosF = nullptr;        // double mirror of the double positions
    int            d_vertexPosFCap = 0;
    CudaVec3d*     d_vertexRestF = nullptr;       // double mirror of the double rest positions
    int            d_vertexRestFCap = 0;
    TriangleState* d_triangleStateF = nullptr;    // double mirror of the double FEM TriangleState
    int            d_triangleStateFCap = 0;
    CudaVec3d*     d_splitPosF = nullptr;         // split/incise staging: double -> double positions
    CudaVec3d*     d_splitVelF = nullptr;         // split/incise staging: double -> double velocities
    CudaVec3d*     d_splitRestF = nullptr;        // split/incise staging: double -> double rest positions
    int            d_splitStagingCap = 0;

    // STAGE 7 (computeEndPoints) result staging. The kernel resolves the march
    // endpoints Losange-style on device (same fanPickTriangle the walk kernel
    // uses, i.e. the device replication of getTriangleInDirection), so the host
    // no longer performs the fan search + two scattered D2H position reads.
    // ONE async readback replaces them.
    struct EndPointsResult {
        int   ok;                      // 0 = no fan triangle this leg -> no march
        double endCx, endCy, endCz;    // forward leg endpoint (Pc)
        double endBx, endBy, endBz;    // backward leg endpoint (Pb)
        int   fanC, fanB;             // the fan triangle each leg resolved (diagnostics)
    };
    EndPointsResult* d_endPoints = nullptr;
    EndPointsResult* d2hPinnedEndPoints = nullptr;
    cudaEvent_t d2hEndPointsEvent = nullptr;
    cudaEvent_t d2hSeedTriEvent = nullptr;    // completion event for the async copy
    // OPT-9: PINNED staging for the WALK results. The three blocking copies
    // (2 counts + forward half + backward half) each cost a WDDM round trip;
    // one async copy pair into this struct + ONE event sync replaces them.
    // The values are the same bytes the blocking copies read.
    struct WalkReadback {
        int counts[2];                              // [0] forward, [1] backward
        CrackStepGPU steps[2 * CRACK_MARCH_MAX_STEPS_H];  // half 0 forward, half 1 backward
    };
    WalkReadback* d2hPinnedWalk = nullptr;
    cudaEvent_t d2hWalkEvent = nullptr;
    // STAGE 11 ON DEVICE: the path assembly's 4-int status output
    // {ok, L or failure code, rmFirstEdge, rmLastEdge}.
    int* d_stage11Status = nullptr;
    int* d_edgeOri = nullptr;                    // 2 ints per edge: (e0, e1)
    unsigned long long* d_edgeHashKey = nullptr; // open addressing; ~0ull = empty
    int* d_edgeHashVal = nullptr;                // slot -> edge id
    int deviceNumEdges = 0;                      // host: entries currently on device
    int deviceEdgeHashCap = 0;                   // host: hash capacity (power of 2)
    int deviceEdgeHashReady = 0;                 // host: table matches the container's d_edge
    int* d_vertexIndexToBreak;          // single int
    CudaVec3d* d_fractureStartPoint;    // single
    CudaVec3d* d_fractureDirection;     // single
    CudaVec3d* d_endPoint1;             // single
    CudaVec3d* d_endPoint2;             // single

    // Temp buffers for K2 reduction
    double* d_blockMaxVal;
    int* d_blockMaxIdx;
    int* d_blockValid;
    int numBlocks;

    // [SUGGESTION-2: BLAST-RADIUS MARCH PRECOMPUTE] the per-triangle march invariant table (see
    // MarchTriPrecomp).
    MarchTriPrecomp* d_marchPrecomp = nullptr;    // triangleCapacity structs
    unsigned char*   d_marchPrecompOk = nullptr;  // triangleCapacity bytes (1 = table entry valid)
    int              d_marchPrecompCap = 0;

    // [PHASE-6h: MARCH LINE-PROJECTION] the per-(leg, triangle) line-projection table (see MarchLineProj).
    MarchLineProj*   d_marchLineProj = nullptr;    // 2 x triangleCapacity structs
    unsigned char*   d_marchLineProjOk = nullptr;  // 2 x triangleCapacity bytes (1 = entry valid)
    int              d_marchLineProjCap = 0;

    // [SUGGESTION-3: PARALLEL SPLIT FINAL] global staging for crackSplitKernel's
    // FINAL step (defined in the .cu): thread 0 runs the certified sequential
    // STEP 1 + STEP 2 into locals and publishes them here; 256 threads then
    // apply the in-place rewrites / appends / new_edges rows in parallel.
    // ~60 KB, allocated once in allocateTearingBuffers.
    SplitFinalScratchGPU* d_splitScratch = nullptr;

    // [OFFICIAL T/X-JUNCTION] result header written by launchJunctionStageKernel:
    // [0] = kind (0 = no junction / fan <= 1, 1 = X-junction, 2 = T-junction),
    // [1] = nSide2, [2..] = the side2 triangle ids in fan order (diagnostics).
    // The kernel also fills d_connStage and the d_splitScratch add/remove lists;
    // a small fixed buffer, allocated LAST (allocation order is load-bearing).
    static constexpr int JunctionMaxCands    = 256;              // = JUNC_MAX_CANDS
    static constexpr int JunctionStageHeader = 2 + JunctionMaxCands;
    int* d_junction = nullptr;
    // The explicit vertex fan the junction kernel iterates. The device CSR
    // (d_vtxTri) is an ascending rebuild, but the official's
    // getTrianglesAroundVertex is INCREMENTAL: the X-junction's side2 creation
    // order and its add-then-remove slot mapping depend on it. The engine
    // uploads the official-order fan here right before the launch.
    int* d_junctionFan = nullptr;
    int  numJunctionFanMax = 0;          // capacity in ints

    // Min/max projection buffers
    double* d_minProj;
    double* d_maxProj;

    // Owned device buffer for triangle connectivity (uploaded with an explicit
    // cudaMemcpy, avoiding SOFA CudaVector lazy host/device sync issues).
    int* d_triangleConnectivity;

    // GPU crack walk (the replicated official segment-mesh march, over precomputed data):
    int* d_triangleNeighbors;   // numTriangles * 3: the neighbour across each of a triangle's 3 edges, -1 if boundary
    CrackStepGPU* d_crackSteps;  // crackMarch2Kernel output: per-step edge crossings, TWO halves
                                 // (half 0 = forward walk, half 1 = backward walk; 2*CRACK_MARCH_MAX_STEPS total)
    int* d_crackNCrossed;       // TWO ints: [0] = forward crossings, [1] = backward crossings
    // The per-vertex fan (CSR) Ã¢â‚¬â€� the device equivalent of the container's
    // getTrianglesAroundVertex, used by the march's getTriangleInDirection
    // replication (the vertex-graze hop). Rebuilt with the connectivity.
    int* d_vtxTriOff = nullptr;          // numVertices + 1 (CSR row offsets)
    int* d_vtxTri = nullptr;             // 3 * numTriangles (incident triangle ids)

    // OPT-33: the NON-MANIFOLD EDGE OVERRIDE for the walk's edge hop.
    int* d_nmOverride = nullptr;         // 1 + NM_REC_STRIDE * NM_OVERRIDE_CAP ints
    static const int NM_OVERRIDE_CAP = 4096;
    // OPT-33: the official march's hop reads getTrianglesAroundEdge, whose
    // shells reach 9 entries on the knife scene's tear seams (audited). 32 is
    // the representable ceiling; a longer shell latches the host fallback.
    static const int NM_MAX_CANDS = 32;
    // one record: [0]=vLo [1]=vHi [2]=n [3]=pad [4..4+NM_MAX_CANDS)=candidates
    static const int NM_REC_STRIDE = 4 + 32;   // = 36

    // THEIR STAGES 4/5: the triangles-to-ignore set (computeTriangleToSkip + processTjunctionTriangle,
    // BaseTearingEngine.inl L390-444), which feeds the seed-vertex selection.
    int* d_fixedVerts = nullptr;         // the FixedProjectiveConstraint vertex indices
    int  numFixedVerts = 0;              // how many are valid this run
    int* d_ignoreFlag = nullptr;         // per-triangle 0/1
    // [FIX pick-skip] capacities of the two lazily (re)allocated buffers above.
    // The stage-4 A/B allocates them once (audit path); the production pick's
    // skip-set build now uses them too and grows them when the mesh grows past
    // the reserved rows (split commits append triangles).
    int  d_fixedVertsCap = 0;            // allocated vertex slots
    int  d_ignoreFlagCap = 0;            // allocated triangle rows

    // PERSISTENT CUDA events for per-stage timing (created once in
    // allocateTearingBuffers, destroyed once in freeTearingBuffers). Creating and
    // destroying 6 events per frame cost measurable WDDM overhead.
    // [6]/[7] bracket the K3-SEQ verification launch (scoreSingleThread="1").
    cudaEvent_t stageEvents[8];

    // OPT-P5g: CUDA Graph for the EVERY-FRAME detect prefix (K1 (fused with stage-2 pass 1) + stage-2
    // pass-2 + the seed D2H memcpy).
    cudaGraph_t steadyGraph = nullptr;
    cudaGraphExec_t steadyGraphExec = nullptr;
    cudaGraphNode_t steadyK1Node = nullptr;
    cudaGraphNode_t steadyK2p2Node = nullptr;
    bool steadyGraphOk = false;
    bool steadyGraphDead = false;              // structural failure: permanent legacy fallback
    cudaStream_t steadyStream = nullptr;       // dedicated non-blocking capture/exec stream
    cudaEvent_t steadyOrderEvent = nullptr;    // legacy-stream -> graph-stream ordering
    // last-applied graph params: the per-frame setParams calls are skipped
    // when nothing changed (the steady case)
    int   steadyLastNbT = -1;
    int   steadyLastNbV = -1;
    int   steadyLastBlocks = -1;
    double steadyLastThr = 0.0;
    const void* steadyLastPtrs[13] = {};
    // last-applied skip-gate params (the official d_trianglesToIgnore row +
    // the tiny list the K2 candidate filter now consults): a pointer OR a
    // CONTENT change (numSkip grows with the tjunction admissions) must force
    // a per-frame setParams, so these are compared, not just the pointers.
    const void* steadyLastSkipPtr = nullptr;
    const void* steadyLastSkipListPtr = nullptr;
    int         steadyLastNumSkip = -1;
    int         steadyLastUseSkip = -1;

    // ---- GPU TOPOLOGY CHANGE (useGPUTopology=true) buffers ----
    // A small scalar array: [0] = new triangle count, [1] = removed vertex
    // count (removal) or 0 (split), [2] = new vertex count.
    int* d_topoCounts     = nullptr;         // 4 ints
    int numVerticesMax  = 0;                 // allocated vertex capacity
    int numTrianglesMax = 0;                 // allocated triangle capacity (conn/nbr/vtxTri/fan)

    // ---- STAGE AUDIT (SOFA_TEARING_STAGE_AUDIT=1) accumulators ---- Per-frame CPU-vs-GPU stage
    // verification + timing.
    bool   auditActive    = false;
    long   auditFrames    = 0;     // audited frames
    long   auditCand      = 0;     // frames with a breaking-triangle candidate
    long   auditTears     = 0;
    double auditGpuK1 = 0, auditGpuK2 = 0, auditGpuK3 = 0;   // event-ms sums
    double auditCpuK1 = 0, auditCpuK2 = 0, auditCpuK3 = 0;   // chrono-ms sums
    long   auditK2Match = 0, auditK3BitMatch = 0;
    long long auditK3MaxDiff = 0;   // worst |gpu-cpu| score diff (FMA rounding)
double auditK3MaxRel = 0.0;       // worst relative score diff
    double auditK1MaxRel = 0.0;
    double auditK1MinDot = 1.0;   // the worst direction-alignment dot across frames
    long   auditWalkTears = 0;
    long   auditWalkSteps = 0;
    long   auditLastTris = -1, auditLastVerts = -1;
    long   auditDTris = 0, auditDVerts = 0;   // accumulated topology growth

    // ---- STAGE AUDIT: frame-budget phase accumulators (ms) ----
    double auditFrameTotal = 0;
    double auditPreAddForce = 0;
    double auditAddForceWall = 0;
    double auditDetectWall = 0;      // runGPUPhase1's wall inside addForce
    double auditSolveOthers = 0;
    double auditAnimEndWall = 0;
    double auditAnimEndSplit = 0;    // the deferred split+incise inside AnimateEnd
    double auditTPrevAnimEnd = 0;    // timestamp: the previous AnimateEnd exit (the period anchor)
    double auditTLastPoint = 0;      // timestamp: the last accounting boundary (addForce enter/exit,
                                     // AnimateEnd enter/exit) - the component sums TILE the period
                                     // between consecutive last-points, so multiple addForce calls
                                     // per period (measured to skew the identity by ~2 ms at 80K)
                                     // can no longer double-count or omit a span
    double auditTAddForceExit = 0;   // timestamp: our addForce EXIT (solve+others
                                     // must start there - from the ENTER timestamp
                                     // it would double-count our addForce wall)
    bool   auditHasPrev = false;

    long   auditBudgetFrames = 0;  // frames with a complete budget period

    // ---- STAGE AUDIT: sub-stage chronos (the walk + the split, per event) ----
    long   auditPickN = 0;      double auditPickMs = 0;      // the host pick + direction
    long   auditEndN = 0;       double auditEndMs = 0;       // the march endpoints
    double auditWalkLaunchMs = 0;                              // the walk launcher wall (launch+sync)
    double auditWalkD2HMs = 0;  double auditWalkValMs = 0;     // the counts+steps D2H | the validation+prints
    long   auditChainN = 0;     double auditChainMs = 0;     // the chain build (transplant|host march)
    long   auditChainSubN = 0;  double auditChainArrMs = 0;  // triArr/vertArr build
    double auditChainAdjMs = 0; double auditChainMarchMs = 0; // the O(mesh) map build | the 2 marches
    double auditWalkGpuExecMs = 0; double auditWalkOverheadMs = 0; // the kernel exec vs the launch+sync
    double auditK2P1Ms = 0;     double auditK2P2Ms = 0;      // K2 pass 1 | pass 2 (the two launches)
// ---- KERNEL-LAUNCH SEGREGATION: enqueue wall (host-side cudaLaunchKernel
// cost, chrono) vs exec (the CUDA-event ms above). The D2H sync line is the
// pipeline's blocking wait (the argmax readback).
double auditK1EnqMs = 0;    double auditK2EnqMs = 0;     double auditK3EnqMs = 0;
double auditD2HSyncMs = 0;                                // the argmax D2H blocking wait
double auditSelfMs = 0;                                   // the heavy audit's own per-frame cost
// ---- STAGE-OUTPUT EQUALITY (the audit's cross-implementation state checks,
// our pipeline vs the live official plugin's capture):
long   auditSeedN = 0;        // fresh-capture candidate frames compared
long   auditSeedVtxMatch = 0; long auditSeedVtxAdj = 0; long auditSeedTriMatch = 0;
long   auditSeedTriAdj = 0;   // our seed triangle edge-adjacent to theirs (the
                              // documented last-bits argmax tie between the FEMs)
double pendPreAddForce = 0, pendAddForce = 0, pendSolveOthers = 0;
double pendAnimEnd = 0, pendDetect = 0, pendSplit = 0;
long   auditTearVerifyN = 0;  // tears with an official chain to compare
long   auditChainMatchN = 0;  // our incised chain == a prefix of their chain
long   auditTopoMatchN = 0;   // our newPts count == their newPts count
long   auditOpenN = 0;        // crack-opening reports compared (the physical state)
double auditOpenMaxDiff = 0;  // max |mean opening ours - theirs| across the reports
    long   auditInciseN = 0;    double auditInciseMs = 0;    // the prefix-retry InciseAlongEdgeList
    double auditFemReinitMs = 0; double auditVisualMs = 0; double auditTrackerMs = 0;
    // Staging buffer for the NEW triangle connectivity produced by the topology
    // kernels (the compaction/subdivision CANNOT run in place: a kept triangle's
    // write slot overlaps another triangle's read slot). The engine downloads
    // this to the host to sync the CPU-side container; d_triangleConnectivity
    // itself is refreshed by the next frame's rebuild (buffers stale).
    int* d_connStage      = nullptr;         // capacity 3 * (numTriangles + 512)
    int* d_crackChain     = nullptr;         // STAGE 6 output: [0] = nPairs, then (v0, v1, flag) per pair
    // STAGE 12 (SplitAlongPath on device) buffers - see launchCrackSplitKernel:
    SplitPathElemGPU* d_splitPath = nullptr;  // the assembled compact path (stage 11 -> stage 12)
    int* d_splitChain     = nullptr;         // new_edges in the stage-13 chain format: [0] = nPairs, then (v0, v1, 0) per pair
    int* d_splitCounts    = nullptr;         // [0]=new tri count, [1]=new points, [2]=new edges pairs, [3]=error, [4]=isolated points removed
    int* d_adjScratch     = nullptr;         // the adjacency-rebuild scratch (appCnt|surv|cur|offB|triB)

    // Per-stage GPU timings (ms), measured with CUDA events. gpu_k4_ms covers the
    // whole "decision" tail (K4 pick vertex + K5 direction/endpoints) to match the
    // fused kernels. Populated by runTearingPhase1_K1_K5.
    double gpu_k1_ms = 0.0;
    double gpu_k2_ms = 0.0;
    double gpu_k3_ms = 0.0;
    double gpu_k4_ms = 0.0;   // K4+K5 (decision)
    double gpu_total_ms = 0.0;
    double gpu_cut_ms = 0.0;  // GPU fracture-march cut time

    // KERNEL-LAUNCH SEGREGATION (per frame): the HOST-side enqueue wall of each
    // launch call (chrono - the cudaLaunchKernel cost the CPU pays to submit),
    // vs the CUDA-event exec ms above. The blocking D2H sync for the argmax
    // readback is transport_d2h_ms (below).
    double gpu_k1_enq_ms = 0.0;
    double gpu_k2_enq_ms = 0.0;
    double gpu_k3_enq_ms = 0.0;
    // The heavy audit's own wall for THIS frame (assigned only on audited
    // frames, zeroed at the phase start) - subtracted from the phase wall when
    // the plugin-wide totals accumulate, so the GPU detect figure is pipeline
    // cost, not verification cost.
    double gpu_auditSelf_ms = 0.0;

    // K3-SEQ verification mode (scoreSingleThread="1") timings + running tallies.
    double gpu_k3seq_ms = 0.0;
    double k3verify_ms = 0.0;
    long   k3verifyFrames   = 0;
    long   k3verifyBitDiffs = 0;
    long   k3verifyRefDiffs = 0;

    // Host<->device transport timings (ms), accumulated per frame with std::chrono.
    // transport_d2h: seed check, knife-match count readback, CPU-path stress read.
    // transport_h2d: connectivity re-upload after a topology change. Kept SEPARATE
    // from the kernel times so profiling can report kernel vs data-transport time.
    double transport_d2h_ms = 0.0;
    double transport_h2d_ms = 0.0;

    // [COMMIT-AUDIT 2026-11-15] TRUE device->host transfer time inside commitGPUTopologyChange (the 512 KB
    // diff readback + the fallback full-connectivity download), chrono-timed around the cudaMemcpy calls
    double commit_d2h_ms = 0.0;
};

void allocateTearingBuffers(TearingBuffers& buffers, int numTriangles, int numVertices, int numEdges);
// OPT-26: in-place growth when (newTri, newVtx) fits the allocation capacity:
// zeroes the entering tails (the fresh-slot contract) and updates the counts.
// Returns false when the capacity is exceeded - the caller then falls back to
// the full free + allocateTearingBuffers + re-upload.
bool growTearingBuffers(TearingBuffers& buffers, int newTriangles, int newVertices);
void freeTearingBuffers(TearingBuffers& buffers);

// DOUBLE-PRECISION BRIDGE (CudaVec3dTypes scenes).
bool ensureDoubleBridgeBuffers(TearingBuffers& buffers, int numVertices, int numTriangles, int splitVertices);
void launchDoubleToFloatVec3(const void* srcDoubleVec3, CudaVec3d* dst, int count);
void launchDoubleToFloatTriangleState(const void* srcDoubleState, TriangleState* dst, int count);
void launchFloatRowsToDoubleVec3(const CudaVec3d* src, void* dstDoubleVec3, int first, int count);

// OPT-27: dummy-launch the tear kernels ONCE with degenerate arguments (L=0 /
void warmupTearingKernels();

// Global registry for the FEM's per-triangle stress device pointer. The FEM's CUDA
// addForce() calls SetFEMTriangleStateDevicePtr(); the CudaTearingEngine reads it via
// GetFEMTriangleStateDevicePtr(). Defined in a single translation unit (CudaTearingKernels.cu)
// so a single instance is guaranteed regardless of class-layout/ODR issues.
SOFACUDA_COMPONENT_API void SetFEMTriangleStateDevicePtr(const void* p);
SOFACUDA_COMPONENT_API const void* GetFEMTriangleStateDevicePtr();
// Double-precision counterpart: the CudaVec3d FEM's addForce publishes its
// TriangleState<double> device pointer here. Kept separate from the double
// registry so an engine reads a pointer whose record layout it knows.
SOFACUDA_COMPONENT_API void SetFEMTriangleStateDeviceDoublePtr(const void* p);
SOFACUDA_COMPONENT_API const void* GetFEMTriangleStateDeviceDoublePtr();

// ============================================================================
// GPU TOPOLOGY CHANGE (useGPUTopology=true)
// ============================================================================

// REMOVAL / DEGENERATE-CLEANUP COMPACTION: builds the NEW triangle connectivity +
double launchTopoSplitKernel(const CrackStepGPU* steps, int nSteps, int nBackward,
                             int stepsHalfStride,
                             const int* oldConn, int numTriangles, int numVertices,
                             int seedVertex, int dupFirst, int dupLast,
                             CudaVec3d* tgtPos, CudaVec3d* tgtRest, CudaVec3d* tgtVel,
                             int* newConn, int* d_counts,
                              int connTriCapacity, int vertexCapacity, int diag = 0);

// STAGE 6: the crossed-edge chain (see the kernel above for the line-by-line
// provenance). Output layout in d_crackChain: [0] = nPairs, then 3 ints per
// pair (v0, v1, flag) with flag = 0 valid pair, 1 graze, 2 skipped duplicate.
double launchCrackChainKernel(const CrackStepGPU* steps, int nSteps, int nBackward,
                              int stepsHalfStride,
                              const int* tri, int numTris,
                              int* d_out);

// STAGES 7+8: InciseAlongEdgeList on device (see the kernel for the
// line-by-line provenance against TriangleSetGeometryAlgorithms.inl).
// d_counts out: [0] = numTriangles (invariant), [1] = new vertices,
// [2] = 0 ok / -1 fail / -2 graze (the tear is skipped).
double launchCrackInciseKernel(const int* chainData, int nPairs,
                               const int* oldConn, int numTriangles, int numVertices,
                               const int* nbr, const int* vtxTriOff, const int* vtxTri,
                               int* newConn, int* d_counts,
                               CudaVec3d* tgtPos, CudaVec3d* tgtVel, CudaVec3d* tgtRest, int traceSplit = 0,
                               int connPrefilled = 0);

// STAGE 12: SplitAlongPath on device (the port of
// TriangleSetGeometryAlgorithms::SplitAlongPath, with the snap epsilons hard-0).
double launchCrackSplitKernel(const SplitPathElemGPU* path, int L,
                              const int* oldConn, int numTriangles, int numVertices,
                              const int* vtxTriOff, const int* vtxTri,
                              const CudaVec3d* pos, const CudaVec3d* vel, const CudaVec3d* rest,
                              int* outConn, int connTriCapacity,
                              int* newEdges, int maxNewEdges,
                              CudaVec3d* outPos, CudaVec3d* outVel, CudaVec3d* outRest,
                              int vertexCapacity, int* d_counts,
                              SplitFinalScratchGPU* splitScratch = nullptr,
                               int* isoCntScratch = nullptr);

// Full device adjacency rebuild after stage 12 rewrote the triangle list.
double launchRebuildAdjacencyKernel(const int* newConn, const int* oldConn,
                                    int numTrianglesOld, int numTrianglesNew,
                                    int numVerticesOld, int numVerticesNew,
                                    int* nbr, int* vtxTriOff, int* vtxTri,
                                    int* scratch, int fanTriCapacity,
                                    const SplitFinalScratchGPU* splitStaging = nullptr);

// [OFFICIAL T/X-JUNCTION] the no-intersection branch of the official algoFracturePath
// (TearingAlgorithms.inl L352-506).
int launchJunctionStageKernel(const int* oldConn, int numTrianglesOld,
                              int numVerticesOld,
                              const int* fanIds, int fanN,
                              const CudaVec3d* pos, const CudaVec3d* principalDir,
                              int indexA, int seedTri,
                              int* outConn, SplitFinalScratchGPU* scratch,
                              int* out);

// [NBR-CHECK] diagnostic only (SOFA_TEARING_NBR_CHECK): recompute every
// neighbour entry from conn + the fan table with the rebuild's exact rule and
// count the disagreements in out[0] (first outCap records at out[1..]). The
// caller zeroes out[0] first and reads it back.
int launchNbrCheckKernel(const int* conn, int numTris, int numVerts,
                         const int* off, const int* tri, const int* nbr,
                         int* out, int outCap);

// [OPT-P2e] the dampCoasters scan on device: flags vertices with |pos-rest| >
template <class Coord>
int launchCoasterScan(const Coord* pos, const Coord* rest, int n,
                      int* dCount, int* dList, int listCap);
extern template int launchCoasterScan<CudaVec3d>(const CudaVec3d*, const CudaVec3d*, int, int*, int*, int);

// Main entry point for Phase 1 (K1-K5).
void runTearingPhase1_K1_K5(TearingBuffers& buffers,
                            double ruptureStress,
                            int vertexSelectionMethod,
                            cudaStream_t stream = 0,
                            bool scoreSingleThread = false,
                            bool runVertexScores = true,
                            int* h_triangleIndexToBreakOut = nullptr,
                            bool stressFromHost = false,
                            const int* skipFlag = nullptr,
                            int useSkipFlag = 0,
                            const int* skipList = nullptr,
                            int numSkip = 0);

// PER-KERNEL A/B BENCH [SOFA_TEARING_KBENCH=<frame>]: every kernel vs a host
void runTearingBench_K1_K5(TearingBuffers& buffers,
                           double ruptureStress,
                           int vertexSelectionMethod,
                           int reps);

// STAGE AUDIT [SOFA_TEARING_STAGE_AUDIT=1]: the per-frame CPU-vs-GPU stage check.
void runTearingStageAuditSummary(TearingBuffers& buffers,
                                 long frameNo, long trisNow, long vertsNow, long edgesNow,
                                 bool force = false);

void runTearingStageAudit(TearingBuffers& buffers,
                          double ruptureStress,
                          int vertexSelectionMethod,
                          int hTriangleIndexToBreak,
                          long frameNo,
                          long trisNow, long vertsNow, long edgesNow);

} // namespace cuda
} // namespace gpu
} // namespace sofa







