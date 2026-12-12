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

// [Linux port] FLT_MAX / printf were reached transitively on Windows+CUDA 13.3;
// CUDA 12.8 + glibc does not pull them in - include explicitly. Both are valid
// in nvcc device compilation (float.h macros are preprocessor-only; stdio.h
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

// TriangleState from FEM. The GPU FEM kernel stores per-triangle local-frame
// stress: frame_x / frame_y are the triangle's local basis (in global coords),
// stress is the Voigt stress [sigma_x, sigma_y, tau_xy] in the LOCAL frame.
// NOTE: this layout is byte-identical to the base TriangularFEMForceFieldOptim
// TriangleState (Transformation frame + Deriv stress), so a device pointer to
// the FEM's d_triangleState can be reinterpreted as this struct.
struct TriangleState
{
    CudaVec3f frame_x;
    CudaVec3f frame_y;
    CudaVec3f stress;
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
    float barycoef;         // barycentric position along the edge [0,1] (0 = at v0)
    int crossedTri;         // the triangle being exited (-1 = none / boundary)
};

#define CRACK_MARCH_MAX_STEPS 512
constexpr int CRACK_MARCH_MAX_STEPS_H = 512;

// The split path element (their topoPath_list entry). Shared by the HOST path
// assembly (assembleStage11Path), the DEVICE stage-11 kernel and the split
// kernel - kept host-visible so the engine and the A/B twin see the same type.
// The path order is the official topoPath_list order: [B-end][B crossings
// reversed][POINT Pa][C crossings][C-end], hack POINTs inserted at the front /
// back when a leg ends on an EDGE.
struct SplitPathElemGPU
{
    int   type;    // 0 = POINT, 1 = EDGE, 2 = TRIANGLE
    int   v0;      // POINT: vertex | EDGE: first vertex | TRIANGLE: triangle id
    int   v1;      // EDGE: second vertex (else unused)
    float b0;      // EDGE: barycoef from v0 | TRIANGLE: coef of corner 0
    float b1;      // TRIANGLE: coef of corner 1
    float b2;      // TRIANGLE: coef of corner 2
};

// Device-side mirror of TearingBuffers::EndPointsResult (same field order, so
// the launcher reinterpret_casts the buffer). Exists because the device-section
// kernels are compiled before TearingBuffers is defined.
struct EndPointsDev
{
    int   ok;
    float endCx, endCy, endCz;    // forward leg endpoint (Pc)
    float endBx, endBy, endBz;    // backward leg endpoint (Pb)
    int   fanC, fanB;
};

// ---- THE PINNED ARITHMETIC SHIMS ----
// __CUDA_ARCH__ is defined ONLY in nvcc's device pass, which is what
// distinguishes it from the host pass inside a .cu - and it is the discriminator
// we need: __fmul_rn/__fdiv_rn are __device__-only, so a __host__ __device__
// function cannot call them in the host pass. MSVC's default /fp:precise
// neither contracts x*y+z nor rounds differently, so the plain operator is
// bit-identical to the intrinsic. Both passes therefore produce the same bits.
#ifdef __CUDA_ARCH__
__device__ __inline__ float pinAdd(float a, float b) { return __fadd_rn(a, b); }
__device__ __inline__ float pinSub(float a, float b) { return __fsub_rn(a, b); }
__device__ __inline__ float pinMul(float a, float b) { return __fmul_rn(a, b); }
__device__ __inline__ float pinDiv(float a, float b) { return __fdiv_rn(a, b); }
#else
__host__ __inline__ float pinAdd(float a, float b) { return a + b; }
__host__ __inline__ float pinSub(float a, float b) { return a - b; }
__host__ __inline__ float pinMul(float a, float b) { return a * b; }
__host__ __inline__ float pinDiv(float a, float b) { return a / b; }
#endif

// ============================================================================
// THE PINNED PRINCIPAL-STRESS SOLVE - ONE definition, bit-exact on BOTH sides.
//
// Why this exists: the device kernel and the audit's host twin were already
// character-identical in source (verified by programmatic diff - 31 lines each,
// differing only in the signature), yet the stage-1 bit-exact A/B row reported
// ~3% of max-stress values and ~40% of direction vectors differing. The cause
// is CODEGEN, not logic: nvcc (NVVM) contracts `x*y+z` into a fused
// multiply-add, MSVC at /fp:precise does not. Two backends, identical C++,
// different rounding - and every DERIVED decision (stage 2's argmax, stage 3's
// pick and direction) survived it, which is why the tear count never moved.
//
// The fix is pinning, not aligning: every fused term is written explicitly with
// __fma_rn / __fadd_rn / __fsub_rn / __fmul_rn / __fdiv_rn, so NEITHER backend
// can contract or reorder this arithmetic. sqrtf/fmaxf/fabsf are already
// IEEE-correctly-rounded or exact in both, so they need no pinning.
//
// ONE shared __host__ __device__ definition called by both the kernel and the
// host twin, so the two can never drift apart again. (A change here DOES change
// the device output - d_maxStress feeds K2/K3/K4 - so the 500-frame mesh state
// must be re-proven after any edit; see the verification note in the engine.)
// ============================================================================
__host__ __device__ __inline__ void computePrincipalStressPinned(
    const TriangleState& ts, float& maxStress, CudaVec3f& dir,
    float& eig1, float& eig2)
{
    const float a = ts.stress.x;   // sigma_x
    const float b = ts.stress.z;   // tau_xy
    const float c = ts.stress.y;   // sigma_y

    const float trace = pinAdd(a, c);
    const float amc   = pinSub(a, c);
    const float disc  = sqrtf(fmaxf(0.0f,
        pinAdd(pinMul(pinMul(amc, amc), 0.25f), pinMul(b, b))));

    float lambda1 = pinAdd(pinMul(0.5f, trace), disc);
    float lambda2 = pinSub(pinMul(0.5f, trace), disc);

    // NEAR-ISOTROPIC GUARD (unchanged semantics from eigensolve2x2_sym): below
    // this ratio the principal direction is dominated by float noise, so snap
    // to the canonical local-x. 1e-3 relative is ~1000x above the noise floor.
    const float scale = fmaxf(fabsf(a), fmaxf(fabsf(c), fabsf(b)));
    float vx, vy;
    if (disc < pinMul(1e-3f, scale))
    {
        lambda1 = pinMul(0.5f, trace);
        lambda2 = pinMul(0.5f, trace);
        vx = 1.0f; vy = 0.0f;
    }
    else
    {
        const float abs1 = fabsf(lambda1);
        const float abs2 = fabsf(lambda2);
        if (abs1 >= abs2)
        {
            if (fabsf(b) > fabsf(pinSub(lambda1, a))) { vx = pinSub(lambda1, c); vy = b; }
            else                                        { vx = b; vy = pinSub(lambda1, a); }
        }
        else
        {
            if (fabsf(b) > fabsf(pinSub(lambda2, a))) { vx = pinSub(lambda2, c); vy = b; }
            else                                        { vx = b; vy = pinSub(lambda2, a); }
        }
        const float vlen = sqrtf(pinAdd(pinMul(vx, vx), pinMul(vy, vy)));
        if (vlen > 1e-8f) { vx = pinDiv(vx, vlen); vy = pinDiv(vy, vlen); }
        else { vx = 1.0f; vy = 0.0f; }
    }

    const float a1 = fabsf(lambda1);
    const float a2 = fabsf(lambda2);
    maxStress = (a1 >= a2) ? a1 : a2;
    eig1 = lambda1;
    eig2 = lambda2;

    dir = CudaVec3f::make(
        pinAdd(pinMul(vx, ts.frame_x.x), pinMul(vy, ts.frame_y.x)),
        pinAdd(pinMul(vx, ts.frame_x.y), pinMul(vy, ts.frame_y.y)),
        pinAdd(pinMul(vx, ts.frame_x.z), pinMul(vy, ts.frame_y.z)));
}
#ifdef __CUDACC__

// Stage 1 (K1): eigen-decomposition of a symmetric 2x2 matrix [[a,b],[b,c]]
__device__ __inline__ void eigensolve2x2_sym(float a, float b, float c,
                                             float& lambda1, float& lambda2,
                                             float& vx, float& vy)
{
    float trace = a + c;
    float disc  = sqrtf(fmaxf(0.0f, (a - c)*(a - c)*0.25f + b*b));
    lambda1 = 0.5f * trace + disc;
    lambda2 = 0.5f * trace - disc;

    // NEAR-ISOTROPIC GUARD: when the anisotropy (2*disc) is a negligible
    // fraction of the stress magnitude, the principal direction is dominated
    // by float noise - the FEM's CUDA force assembly accumulates per-vertex
    // forces with float atomicAdd whose order depends on thread scheduling, so
    // the stress tensor differs in its last bits BETWEEN RUNS and an
    // ill-conditioned eigenvector flips with it. The flipped eigenvector
    // rotates the fracture direction (K4+K5a: cross(n, pDir)), the crack walk
    // takes a different path, the split differs and the incise can fail in one
    // run and not another - the whole cascade diverges (measured: tear#2 took
    // 2 steps in one run and 3 in another with the identical seed). Snapping a
    // near-isotropic state to the canonical local-x direction is deterministic
    // and physically neutral (for a near-isotropic state every direction is
    // equally valid). 1e-3 relative is ~1000x above the ~1e-6 noise floor.
    const float scale = fmaxf(fabsf(a), fmaxf(fabsf(c), fabsf(b)));
    if (disc < 1e-3f * scale)
    {
        lambda1 = 0.5f * trace;
        lambda2 = 0.5f * trace;
        vx = 1.0f; vy = 0.0f;
        return;
    }

    float abs1 = fabsf(lambda1);
    float abs2 = fabsf(lambda2);
    if (abs1 >= abs2)
    {
        /// take the larger one of b and lambda1 - a to get rid of noise, both lambda1 and lambda2 are valid solutions though
        if (fabsf(b) > fabsf(lambda1 - a)) { vx = lambda1 - c; vy = b; }
        else { vx = b; vy = lambda1 - a; }
    }
    else
    {
        if (fabsf(b) > fabsf(lambda2 - a)) { vx = lambda2 - c; vy = b; }
        else { vx = b; vy = lambda2 - a; }
    }
    float vlen = sqrtf(vx*vx + vy*vy);
    if (vlen > 1e-8f) { vx /= vlen; vy /= vlen; } else { vx = 1; vy = 0; }
}

// K1: compute principal stress per triangle
__global__ void computePrincipalStressKernel(const TriangleState* triangleState,
                                             int numTriangles,
                                             float* maxStress,
                                             CudaVec3f* principalDirGlobal,
                                             float2* eigenvalues)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numTriangles) return;

    const TriangleState& ts = triangleState[tid];

    // THE PINNED SOLVE - the same function the audit's host twin calls, so the
    // device and host sides are bit-identical by construction (see the header
    // comment above computePrincipalStressPinned).
    float k1Max = 0.0f, k1L1 = 0.0f, k1L2 = 0.0f;
    CudaVec3f k1Dir = CudaVec3f::make(0.f, 0.f, 0.f);
    computePrincipalStressPinned(ts, k1Max, k1Dir, k1L1, k1L2);
    maxStress[tid] = k1Max;
    principalDirGlobal[tid] = k1Dir;

    if (eigenvalues)
        eigenvalues[tid] = CudaVec2f::make(k1L1, k1L2);
}

// DETERMINISTIC-ARGMAX TOLERANCE: the FEM's CUDA force assembly accumulates
// per-vertex forces with float atomicAdd, whose order depends on thread
// scheduling - so the stress field differs in the last ~1e-7 relative bits
// BETWEEN RUNS for identical inputs. With a perfectly symmetric setup (the
// blade at the block's centre) two mirror-image triangles are tied up to that
// noise: the bare argmax flips between them run to run, the crack starts on
// the left vs the right of the blade, and the whole cascade diverges (the
// visible run-to-run inconsistency). Comparing with a tolerance and keeping
// the LOWER INDEX on near-ties makes the choice immune to the noise.
// RELATIVE, not absolute: the original absolute 1.0 Pa swallowed a 9% value
// difference at the OPTIM detector's ~0.03 scale (measured: the pass-1 tree emitted tri 758 (0.0344) over tri 721 (0.0377)).
#define TEARING_ARGMAX_TOL 1.0e-4f   // RELATIVE (incumbent-scaled): every compare below scales the tolerance by the incumbent's magnitude and, on a near-tie, explicitly compares the INDICES - the lower index wins, independent of the reduction's tree shape, and identical to the host verifier's serial scan.

// K2 pass 1: block-wise filter + local max
__global__ void thresholdFilterLocalMaxKernel(const float* maxStress, int N, float threshold,
                                              float* blockMaxVal, int* blockMaxIdx, int* blockValid)
{
    extern __shared__ char smem[];
    float* s_val = (float*)smem;
    int* s_idx = (int*)(smem + blockDim.x * sizeof(float));

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float myVal = -FLT_MAX;
    int myIdx = -1;
    if (gid < N && maxStress[gid] > threshold) {
        myVal = maxStress[gid];
        myIdx = gid;
    }
    s_val[tid] = myVal;
    s_idx[tid] = myIdx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // Tolerance compare: a strictly-greater-by-tol value wins; a near-tie
            // (within the FEM's float noise) keeps the LOWER index - deterministic.
            const float inc = s_val[tid];
            const float chl = s_val[tid + stride];
            const bool leftEmpty = (inc < -1e30f);
            const bool wins = leftEmpty ? (chl > -1e30f)
                                        : (chl > inc + fabsf(inc) * TEARING_ARGMAX_TOL);
            const bool nearTieLowerIdx = !leftEmpty
                && (chl > inc - fabsf(inc) * TEARING_ARGMAX_TOL)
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
        blockValid[blockIdx.x] = (s_val[0] > -FLT_MAX) ? 1 : 0;
    }
}

// K2 pass 2: single-block global reduction. ALSO zeroes vertexScore (folds K3's
// separate cudaMemset launch away): after the argmax, all blockDim.x threads
// cooperatively zero the numVertices-entry score buffer in a strided loop. K3's
// fixed-point accumulation then runs on a clean buffer, same stream ordering.
// vertexScore is UNSIGNED LONG LONG fixed-point (value * TEARING_SCORE_SCALE):
// integer atomics are exact and order-independent, so the accumulated scores are
// BIT-IDENTICAL regardless of thread scheduling - run-to-run determinism.
__global__ void globalArgmaxKernel(const float* blockMaxVal, const int* blockMaxIdx, const int* blockValid,
                                   int numBlocks, int* globalMaxIdx,
                                   unsigned long long* vertexScore, int numVertices)
{
    extern __shared__ char smem[];
    float* s_val = (float*)smem;
    int* s_idx = (int*)(smem + blockDim.x * sizeof(float));

    int tid = threadIdx.x;

    // CHUNKED pass-2: each thread first reduces its OWN strided share of the
    // per-block maxima (handles ANY numBlocks with one block - the previous
    // version read only blockMaxVal[tid] for tid < blockDim.x and silently
    // IGNORED every block beyond 256, i.e. meshes > ~65K triangles lost
    // candidate seeds), then the shared-memory tree picks the global argmax.
    // TOLERANCE GUARD (the same rule as pass 1's tree and the host twin): a
    // candidate wins only if it exceeds the incumbent by TEARING_ARGMAX_TOL;
    // a near-tie keeps the earlier (lower-index) block. Without the guard the
    // plain '>' pre-scan let a within-TOL value win depending on the block
    // partition - inconsistent with the documented tie-break and with the
    // host verifier (measured: K2 match 2/3 at 800 tris).
    float myVal = -FLT_MAX;
    int myIdx = -1;
    for (int b = tid; b < numBlocks; b += blockDim.x)
    {
        // Relative tolerance (incumbent-scaled; see TEARING_ARGMAX_TOL). The\n        // share is visited in ascending block order, so the incumbent is always\n        // the lower index - a near-tie keeps it, identical to the serial twin.\n        if (blockValid[b] && blockMaxVal[b] > myVal + fabsf(myVal) * TEARING_ARGMAX_TOL)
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
            const float inc = s_val[tid];
            const float chl = s_val[tid + stride];
            const bool leftEmpty = (inc < -1e30f);
            const bool wins = leftEmpty ? (chl > -1e30f)
                                        : (chl > inc + fabsf(inc) * TEARING_ARGMAX_TOL);
            const bool nearTieLowerIdx = !leftEmpty
                && (chl > inc - fabsf(inc) * TEARING_ARGMAX_TOL)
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

// Fixed-point scale for the per-vertex score accumulation: contributions are
// stored as round(contribution * TEARING_SCORE_SCALE) in unsigned long long.
// Float atomicAdd sums are ORDER-DEPENDENT (thread scheduling varies run to
// run), which made the K4 vertex pick flip between near-equal scores and the
// whole crack cascade diverge - the visible run-to-run inconsistency. Integer
// atomicAdd is exact and commutative, so the sums are bit-identical every run.
// Dynamic range: contributions up to ~1.8e13 scene units are exact (u64 max
// 1.8e19 / 1e6); realistic stress*area is <= ~1e5, so 6 decimal digits of
// headroom remain. All contributions are >= 0 (K3 skips stress <= 0), so
// unsigned suffices.
#define TEARING_SCORE_SCALE 1e6f

// K3 shared contribution math - the ONE source of truth for BOTH the parallel
// (atomicAdd) kernel and the sequential single-thread kernel below. Both must
// compute BIT-IDENTICAL per-triangle contributions; the only difference between
// the kernels is HOW the adds are applied (atomicAdd in arbitrary hardware
// arrival order vs plain sequential adds in triangle-index order). Integer adds
// are exact and associative, so the two results must agree bit-for-bit - which
// is exactly what the verification mode (scoreSingleThread="1") proves.
struct K3Contrib { int v0, v1, v2; unsigned long long c0, c1, c2; };

__device__ __inline__ bool k3TriangleContrib(int tid, const int* triangleVertices,
                                             const float* maxStress,
                                             const CudaVec3f* vertPos,
                                             int method, K3Contrib& k)
{
    float stress = maxStress[tid];
    if (stress <= 0) return false;

    k.v0 = triangleVertices[3*tid];
    k.v1 = triangleVertices[3*tid + 1];
    k.v2 = triangleVertices[3*tid + 2];

    if (method == 0) {
        CudaVec3f p0 = vertPos[k.v0];
        CudaVec3f p1 = vertPos[k.v1];
        CudaVec3f p2 = vertPos[k.v2];
        CudaVec3f e1 = p1 - p0;
        CudaVec3f e2 = p2 - p0;
        CudaVec3f cr = cross(e1, e2);
        float area = 0.5f * norm(cr);
        const unsigned long long c = (unsigned long long)(stress * area * TEARING_SCORE_SCALE);
        k.c0 = c; k.c1 = c; k.c2 = c;
    }
    else if (method == 1) {
        const unsigned long long c = (unsigned long long)(stress * TEARING_SCORE_SCALE);
        k.c0 = c; k.c1 = c; k.c2 = c;
    }
    else {
        CudaVec3f c = CudaVec3f::make(
            (vertPos[k.v0].x + vertPos[k.v1].x + vertPos[k.v2].x) / 3.0f,
            (vertPos[k.v0].y + vertPos[k.v1].y + vertPos[k.v2].y) / 3.0f,
            (vertPos[k.v0].z + vertPos[k.v1].z + vertPos[k.v2].z) / 3.0f
        );
        k.c0 = (unsigned long long)(stress / (norm(vertPos[k.v0] - c) + 1e-6f) * TEARING_SCORE_SCALE);
        k.c1 = (unsigned long long)(stress / (norm(vertPos[k.v1] - c) + 1e-6f) * TEARING_SCORE_SCALE);
        k.c2 = (unsigned long long)(stress / (norm(vertPos[k.v2] - c) + 1e-6f) * TEARING_SCORE_SCALE);
    }
    return true;
}

// K3: accumulate per-vertex scores from incident triangles (parallel path -
// one thread per triangle, integer atomicAdd; CERTIFIED behavior)
__global__ void accumulateVertexScoresKernel(const int* triangleVertices,
                                             const float* maxStress,
                                             const CudaVec3f* vertPos,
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

// K3-SEQ: the SAME accumulation executed by a SINGLE thread that walks the
// triangles in index order with plain (non-atomic) adds - the canonical
// sequential ("CPU-style") execution, on the GPU. VERIFICATION MODE ONLY
// (scoreSingleThread="1"): launched <<<1,1>>> into the SEPARATE scratch buffer
// d_vertexScoreSeq (K4 keeps consuming the parallel d_vertexScore, so the
// certified decision path is untouched). The per-frame [K3verify] check
// compares this array bit-for-bit against the parallel kernel's - any
// difference would be an ordering dependence, which integer adds cannot have.
__global__ void accumulateVertexScoresSequentialKernel(const int* triangleVertices,
                                                       const float* maxStress,
                                                       const CudaVec3f* vertPos,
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

        // NOISE-GUARDED pick: the FEM's float-atomicAdd stress noise makes the
        // three scores differ in their last bits BETWEEN RUNS; a bare max pick
        // flips on near-ties and the crack direction (built from the picked
        // vertex) diverges. A strictly-better-by-more-than-0.1%-of-max-score
        // vertex wins; near-ties keep the LOWEST index - deterministic, and
        // 0.1% is far above the noise while semantically negligible.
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
                                               const CudaVec3f* principalDirGlobal,
                                               const CudaVec3f* vertPos,
                                               int triangleIndexToBreak,
                                               int vertexIndexToBreak,
                                               CudaVec3f* startPoint,
                                               CudaVec3f* fractureDirection)
{
    CudaVec3f vPos = vertPos[vertexIndexToBreak];
    *startPoint = vPos;

    CudaVec3f pDir = principalDirGlobal[triangleIndexToBreak];

    int v0 = triangleVertices[3*triangleIndexToBreak];
    int v1 = triangleVertices[3*triangleIndexToBreak + 1];
    int v2 = triangleVertices[3*triangleIndexToBreak + 2];
    CudaVec3f n_raw = cross(vertPos[v1] - vertPos[v0], vertPos[v2] - vertPos[v0]);
    float n_len = sqrtf(n_raw.x*n_raw.x + n_raw.y*n_raw.y + n_raw.z*n_raw.z);
    CudaVec3f n = (n_len > 1e-6f) ? CudaVec3f::make(n_raw.x/n_len, n_raw.y/n_len, n_raw.z/n_len) : CudaVec3f::make(1,0,0);

    CudaVec3f fDir_raw = cross(n, pDir);
    float f_len = sqrtf(fDir_raw.x*fDir_raw.x + fDir_raw.y*fDir_raw.y + fDir_raw.z*fDir_raw.z);
    CudaVec3f fDir = (f_len > 1e-6f) ? CudaVec3f::make(fDir_raw.x/f_len, fDir_raw.y/f_len, fDir_raw.z/f_len) : CudaVec3f::make(1,0,0);
    *fractureDirection = fDir;
}

// K4+K5a fused: pick the start vertex, then compute the fracture direction +
// start point in a single kernel. Removes one launch + one host round-trip.
// The score comparison runs on the RAW fixed-point integers (see TEARING_SCORE_SCALE).
__global__ void pickVertexAndFractureDirectionKernel(const int* triangleVertices,
                                                     const unsigned long long* vertexScore,
                                                     const CudaVec3f* principalDirGlobal,
                                                     const CudaVec3f* vertPos,
                                                     int triangleIndexToBreak,
                                                     int* vertexIndexToBreak,
                                                     CudaVec3f* startPoint,
                                                     CudaVec3f* fractureDirection)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int v0 = triangleVertices[3*triangleIndexToBreak];
        int v1 = triangleVertices[3*triangleIndexToBreak + 1];
        int v2 = triangleVertices[3*triangleIndexToBreak + 2];

        unsigned long long s0 = vertexScore[v0];
        unsigned long long s1 = vertexScore[v1];
        unsigned long long s2 = vertexScore[v2];
        // NOISE-GUARDED pick (same as pickStartVertexKernel): near-ties keep the
        // LOWEST index, immune to the FEM's float-atomicAdd stress noise.
        unsigned long long mx = (s0 > s1) ? s0 : s1; if (s2 > mx) mx = s2;
        const unsigned long long tol = mx >> 10;
        int best = v0;
        unsigned long long bestS = s0;
        if (s1 > bestS + tol) { best = v1; bestS = s1; }
        if (s2 > bestS + tol) { best = v2; }
        *vertexIndexToBreak = best;

        CudaVec3f vPos = vertPos[best];
        *startPoint = vPos;

        CudaVec3f pDir = principalDirGlobal[triangleIndexToBreak];
        CudaVec3f n_raw = cross(vertPos[v1] - vertPos[v0], vertPos[v2] - vertPos[v0]);
        float n_len = sqrtf(n_raw.x*n_raw.x + n_raw.y*n_raw.y + n_raw.z*n_raw.z);
        CudaVec3f n = (n_len > 1e-6f) ? CudaVec3f::make(n_raw.x/n_len, n_raw.y/n_len, n_raw.z/n_len) : CudaVec3f::make(1,0,0);

        CudaVec3f fDir_raw = cross(n, pDir);
        float f_len = sqrtf(fDir_raw.x*fDir_raw.x + fDir_raw.y*fDir_raw.y + fDir_raw.z*fDir_raw.z);
        CudaVec3f fDir = (f_len > 1e-6f) ? CudaVec3f::make(fDir_raw.x/f_len, fDir_raw.y/f_len, fDir_raw.z/f_len) : CudaVec3f::make(1,0,0);
        *fractureDirection = fDir;
    }
}

__device__ __inline__ void atomicMinFloat(float* address, float val)
{
    int* address_as_i = (int*)address;
    int old = *address_as_i;
    int assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_i, assumed,
            __float_as_int(fminf(val, __int_as_float(assumed))));
    } while (assumed != old);
}

__device__ __inline__ void atomicMaxFloat(float* address, float val)
{
    int* address_as_i = (int*)address;
    int old = *address_as_i;
    int assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_i, assumed,
            __float_as_int(fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
}

// K5b: min/max projection of all vertices onto fracture direction
__global__ void minMaxProjectionKernel(const CudaVec3f* vertPos, int numVertices,
                                       const CudaVec3f* fractureDirection,
                                       float* minProjOut, float* maxProjOut)
{
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float myMin = FLT_MAX;
    float myMax = -FLT_MAX;

    while (gid < numVertices) {
        float proj = dot(vertPos[gid], *fractureDirection);
        if (proj < myMin) myMin = proj;
        if (proj > myMax) myMax = proj;
        gid += gridDim.x * blockDim.x;
    }

    __shared__ float s_min[256];
    __shared__ float s_max[256];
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
__global__ void computeEndpointsKernel(const CudaVec3f* startPoint,
                                       const CudaVec3f* fractureDirection,
                                       float minProj, float maxProj,
                                       CudaVec3f* endPoint1, CudaVec3f* endPoint2)
{
    float startProj = dot(*startPoint, *fractureDirection);
    *endPoint1 = *startPoint + *fractureDirection * (maxProj - startProj);
    *endPoint2 = *startPoint + *fractureDirection * (minProj - startProj);
}
// ============================================================================
// THE CRACK MARCH — a line-for-line replication of the official pipeline's
// segment-mesh walk on the device:
//   TearingAlgorithms::computeSegmentMeshIntersection  (the loop, the candidate
//     pick, the endpoint test, the hop)                [TearingAlgorithms.inl L442-560]
//   SOFA ...::computeIntersectionsLineTriangle         (the candidate enumeration:
//     the segment projected into the triangle's plane, the per-edge (coord_t,
//     coord_k) solve, accepted iff coord_k > 0 && 0 <= coord_t <= 1)
//                                                      [SOFA .inl L1580-1790]
//   SOFA ...::getTriangleInDirection                   (the vertex-graze fan pick)
//                                                      [SOFA .inl L2285-2332]
// Their control flow, verbatim (line refs = their files):
//   current_triangle = getTriangleInDirection(indexA, endPoint - Pa)
//   while (resume):
//     candidates for the 3 edges (projected-plane solve, max-K per edge,
//       accepted iff coord_k > 0 && 0 <= coord_t <= 1)
//     no intersection → done (PATH_IS_OK = false)                      [L474-477]
//     first candidate NOT at current_point (squared dist > 1e-8)       [L483-498]
//     no valid candidate → done                                        [L500-501]
//     its coord_k > 1.0001 → the endpoint is passed inside this triangle →
//       done, that crossing is NOT recorded                            [L504-511]
//     record the crossing point                                        [L512-513]
//     hop: |barycoef| within 1e-8 of 0/1 → the vertex fan pick         [L516-527]
//          else the edge-neighbour query                               [L531-535]
//     boundary (no next triangle) → done                               [L539+]
// The single difference from their host code: the steps output is a fixed
// device buffer (capacity entries per leg), so the walk also stops at the
// buffer capacity — their host vector is unbounded. [buffer constraint]
// ============================================================================

// getTriangleInDirection, replicated on the device (SOFA .inl L2285-2332):
// the first triangle of p's fan whose sector at p contains dir.
// SOFA_CUDA_EP_WEDGE=1 (read once in launchEndPointsKernel) prints every
// candidate's v01/v02 AS THE DEVICE COMPUTES THEM - the frame-21 fanB
// divergence forensics (the host's [adj-dump] wedge lines are the host's
// own recomputation, not what this code saw).
__device__ int g_fanPickDebug = 0;
__device__ __inline__ int fanPickTriangle(const CudaVec3f* x, const int* tri,
                                          const int* vtxTriOff, const int* vtxTri,
                                          int p, CudaVec3f dir)
{
    if (g_fanPickDebug)
        printf("[ep-wedge] call p=%d dir=(%.9g,%.9g,%.9g)\n", p, dir.x, dir.y, dir.z);
    for (int i = vtxTriOff[p]; i < vtxTriOff[p + 1]; ++i)
    {
        const int ind_t = vtxTri[i];
        const int a0 = tri[3 * ind_t + 0], a1 = tri[3 * ind_t + 1], a2 = tri[3 * ind_t + 2];
        const CudaVec3f p0 = x[a0], p1 = x[a1], p2 = x[a2];
        CudaVec3f e1, e2;
        if (a0 == p)      { e1 = p1 - p0; e2 = p2 - p0; }
        else if (a1 == p) { e1 = p2 - p1; e2 = p0 - p1; }
        else              { e1 = p0 - p2; e2 = p1 - p2; }
        const CudaVec3f v_normal = cross(e2, e1);
        if (dot(v_normal, v_normal) > 1e-20f)
        {
            const CudaVec3f n_01 = cross(e1, v_normal);
            const CudaVec3f n_02 = cross(e2, v_normal);
            const float v_01 = dot(dir, n_01);
            const float v_02 = dot(dir, n_02);
            if (g_fanPickDebug)
            {
                printf("[ep-wedge]   tri=%d v01=%.9g v02=%.9g acc=%d\n",
                       ind_t, v_01, v_02, (int)(v_01 >= 0.0f && v_02 < 0.0f));
                printf("[ep-wedge]     tri conn=(%d,%d,%d) p0=(%.9g,%.9g,%.9g) p1=(%.9g,%.9g,%.9g) p2=(%.9g,%.9g,%.9g)\n",
                       a0, a1, a2, p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
            }
            if (v_01 >= 0.0f && v_02 < 0.0f) return ind_t;   // their acceptance, verbatim
        }
    }
    return -1;
}
__device__ __inline__ float cpuMul(const float a, const float b)
{
    // __fmul_rn is a single-rounded multiply: no fma contraction, matching the
    // MSVC-compiled host expression a*b exactly.
    return __fmul_rn(a, b);
}

__device__ __inline__ float cpuAdd(const float a, const float b)
{
    return __fadd_rn(a, b);
}

__device__ __inline__ float cpuDiv(const float a, const float b)
{
    return __fdiv_rn(a, b);
}

__device__ __inline__ float cpuSub(const float a, const float b)
{
    return __fsub_rn(a, b);
}

// CpuTearingReference.h's cpuDot (L58-61): a[0]*b[0] + a[1]*b[1] + a[2]*b[2],
// three single-rounded products summed LEFT TO RIGHT, each intermediate a
// rounded float. Written with the explicit intrinsics so no fma contraction
// can change the last ULP - a 1-ULP difference in the ray parameter t was
// measured to flip an acceptance test at tri 45814 and terminate the chain
// one step early (dev=6 host=8).
__device__ __inline__ float cpuDot3(const CudaVec3f& a, const CudaVec3f& b)
{
    const float x0 = __fmul_rn(a.x, b.x);
    const float y0 = __fmul_rn(a.y, b.y);
    const float z0 = __fmul_rn(a.z, b.z);
    const float xy = __fadd_rn(x0, y0);
    const float xyz = __fadd_rn(xy, z0);
    return xyz;
}


// ONE march leg, replicating computeSegmentMeshIntersection's while-loop body;
// returns the number of recorded crossings (written to mySteps[0..n-1]).
// ============================================================================
// OPT-33: the walk's edge-hop neighbour pick. The host march's rule
// (CpuTearingReference.h getTriangleInDirection L185-199): across the exit
// edge, the FIRST entry of the adjacency-list order that is not the current
// triangle. On a MANIFOLD edge d_triangleNeighbors already holds exactly that;
// on a NON-MANIFOLD edge (a tear seam - incident to > 2 triangles) the
// neighbour table cannot, so the engine uploads one packed record per
// non-manifold edge (see TearingBuffers::d_nmOverride for the layout) and the
// hop consults it first. Return conventions:
//   >= 0  the next triangle (the host rule's answer)
//   -1    the host rule's boundary answer (list exhausted)
//   -2    NO record for this edge -> the caller falls back to
//         d_triangleNeighbors (behaviour identical to pre-OPT-33)
// ============================================================================
__device__ __inline__ int nmPick(const int* rec, int v0, int v1, int current)
{
    if (rec == nullptr) return -2;
    const int count = rec[0];
    if (count <= 0) return -2;
    int lo = v0, hi = v1;
    if (lo > hi) { int t = lo; lo = hi; hi = t; }
    for (int r = 0; r < count; ++r)
    {
        const int* R = rec + 1 + r * 12;
        if (R[0] == lo && R[1] == hi)
        {
            const int n = (R[2] <= 8) ? R[2] : 8;
            for (int k = 0; k < n; ++k)
                if (R[4 + k] != current) return R[4 + k];
            return -1;
        }
    }
    return -2;
}

__device__ __inline__ int marchLeg(const CudaVec3f* x, const int* tri, const int* nbr,
                                   const int* vtxTriOff, const int* vtxTri,
                                   int numTris, CudaVec3f Pa, int indexA,
                                   CudaVec3f endPoint,
                                   CudaVec3f rayDir,   // THIS leg's unit direction, computed by the host exactly as the CPU stage does (dir/|dir|)
                                   CrackStepGPU* mySteps, int capacity,
                                   const int* nmRec,
                                   int traceTri = -1, int startTriOverride = -1)
    {
    // startTriOverride >= 0 skips the fan pick and starts from that triangle - it
    // is how the engine's own CPU stage enters (it starts from the triangle
    // CONTAINING the start point, resolved by the grid / scan, not by a
    // directional fan pick), so passing it makes the device legs replicate the
    // CPU stage exactly. -1 keeps the official fan-pick entry (the K-BENCH path).
    // startTriOverride values:
    //   >= 0 : use this triangle (the CPU stage's own start, passed by the A/B)
    //   -1   : the official fan-pick entry (the production K-BENCH march)
    //   -2   : THE HOST FOUND NO STARTING TRIANGLE. The CPU stage returns
    //          immediately (CpuTearingReference.h L250-252: currentTriangle == -1
    //          -> return, leaving crossedTriangles EMPTY). The fan-pick entry
    //          would otherwise succeed and record a triangle, so the leg must
    //          be empty too. Skip both legs entirely.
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
    CudaVec3f current_point = Pa;
    int n = 0;

    while (resume && n < capacity)   // the capacity stop = the buffer constraint
    {
    // ---- RECORD FIRST, THEN TEST THE EDGE (CpuTearingReference.h L259-261):
    // the host marks the triangle visited and PUSHES it at the TOP of the
    // loop, before any edge test. So a triangle the ray enters but cannot
    // exit (bestEdge < 0) is still part of the chain - that is the last
    // element. Recording after the edge pick instead drops it, which was
    // the remaining backward-leg divergence (dev dF/dB stopped one step
    // short of the host).
    // barycoef = -1 marks "recorded, but the ray had no exit edge here".
    // The chain must contain the triangle (the host pushes it at the top of
    // the loop), but the split stage must not consume it as a crossing: a real
    // crossing has 0 <= barycoef <= 1.
    mySteps[n].barycoef = -1.0f;
    mySteps[n].crossedTri = current_triangle; ++n;   // pushed before the edge test, as the host does
        // ---- their candidate enumeration (computeIntersectionsLineTriangle,
        // SOFA .inl L1580-1790), replicated: the segment projected into the
        // triangle's plane, per-edge (coord_t on the edge, coord_k on the
        // segment), accepted iff coord_k > 0 && 0 <= coord_t <= 1.
        const int tv0 = tri[3 * current_triangle + 0];
        const int tv1 = tri[3 * current_triangle + 1];
        const int tv2 = tri[3 * current_triangle + 2];
        const CudaVec3f p0 = x[tv0], p1 = x[tv1], p2 = x[tv2];

        CudaVec3f v_normal = cross(p2 - p0, p1 - p0);
        const float nvn = norm(v_normal);
        if (nvn < 1e-10f) break;                        // their degenerate-plane exit
        v_normal = v_normal * (1.0f / nvn);

        const CudaVec3f v_ab = endPoint - current_point;
        const CudaVec3f v_ab_proj = v_ab - v_normal * dot(v_ab, v_normal);
        const CudaVec3f pb_proj = current_point + v_ab_proj;
        const CudaVec3f n_proj = cross(v_ab_proj, v_normal);
        const CudaVec3f v_01 = p1 - p0, v_12 = p2 - p1, v_20 = p0 - p2;
        const CudaVec3f n_01 = cross(v_01, v_normal);
        const CudaVec3f n_12 = cross(v_12, v_normal);
        const CudaVec3f n_20 = cross(v_20, v_normal);
        const float norm2_v_ab_proj = dot(v_ab_proj, v_ab_proj);
        if (norm2_v_ab_proj < 1e-10f) break;            // their pb_proj == pa exit

        int   candV0[3]; int candV1[3]; int candSlot[3];
        float candT[3];  float candK[3];
        int ncand = 0;
        // edge (p0,p1) — their L1661-1720:
        {
            const float s_t = dot(p0 - p1, n_proj);
            const float s_k = dot(current_point - pb_proj, n_01);
            float coord_k = 0.0f, coord_t = 0.0f; bool is_intersected = false;
            if (s_t == 0.0f)                            // their EXACT parallel test
            {
                if (dot(p0 - current_point, n_proj) == 0.0f)   // their EXACT colinear test
                {
                    const float coord_test1 = dot(current_point - p0, current_point - pb_proj) / norm2_v_ab_proj;
                    const float coord_test2 = dot(current_point - p1, current_point - pb_proj) / norm2_v_ab_proj;
                    if (coord_test1 >= 0.0f) { coord_k = coord_test1; coord_t = 0.0f; }
                    else                     { coord_k = coord_test2; coord_t = 1.0f; }
                    is_intersected = (coord_k > 0.0f && coord_t >= 0.0f && coord_t <= 1.0f);
                }
            }
            else
            {
                coord_k = dot(current_point - p0, n_01) / s_k;
                coord_t = dot(p0 - current_point, n_proj) / s_t;
                is_intersected = (coord_k > 0.0f && coord_t >= 0.0f && coord_t <= 1.0f);
            }
            if (is_intersected) { candV0[ncand] = tv0; candV1[ncand] = tv1; candSlot[ncand] = 0; candT[ncand] = coord_t; candK[ncand] = coord_k; ++ncand; }
        }
        // edge (p1,p2) — their edge-12 block (the same template, rotated):
        {
            const float s_t = dot(p1 - p2, n_proj);
            const float s_k = dot(current_point - pb_proj, n_12);
            float coord_k = 0.0f, coord_t = 0.0f; bool is_intersected = false;
            if (s_t == 0.0f)
            {
                if (dot(p1 - current_point, n_proj) == 0.0f)
                {
                    const float coord_test1 = dot(current_point - p1, current_point - pb_proj) / norm2_v_ab_proj;
                    const float coord_test2 = dot(current_point - p2, current_point - pb_proj) / norm2_v_ab_proj;
                    if (coord_test1 >= 0.0f) { coord_k = coord_test1; coord_t = 0.0f; }
                    else                     { coord_k = coord_test2; coord_t = 1.0f; }
                    is_intersected = (coord_k > 0.0f && coord_t >= 0.0f && coord_t <= 1.0f);
                }
            }
            else
            {
                coord_k = dot(current_point - p1, n_12) / s_k;
                coord_t = dot(p1 - current_point, n_proj) / s_t;
                is_intersected = (coord_k > 0.0f && coord_t >= 0.0f && coord_t <= 1.0f);
            }
            if (is_intersected) { candV0[ncand] = tv1; candV1[ncand] = tv2; candSlot[ncand] = 1; candT[ncand] = coord_t; candK[ncand] = coord_k; ++ncand; }
        }
        // edge (p2,p0) — their edge-20 block (the same template, rotated):
        {
            const float s_t = dot(p2 - p0, n_proj);
            const float s_k = dot(current_point - pb_proj, n_20);
            float coord_k = 0.0f, coord_t = 0.0f; bool is_intersected = false;
            if (s_t == 0.0f)
            {
                if (dot(p2 - current_point, n_proj) == 0.0f)
                {
                    const float coord_test1 = dot(current_point - p2, current_point - pb_proj) / norm2_v_ab_proj;
                    const float coord_test2 = dot(current_point - p0, current_point - pb_proj) / norm2_v_ab_proj;
                    if (coord_test1 >= 0.0f) { coord_k = coord_test1; coord_t = 0.0f; }
                    else                     { coord_k = coord_test2; coord_t = 1.0f; }
                    is_intersected = (coord_k > 0.0f && coord_t >= 0.0f && coord_t <= 1.0f);
                }
            }
            else
            {
                coord_k = dot(current_point - p2, n_20) / s_k;
                coord_t = dot(p2 - current_point, n_proj) / s_t;
                is_intersected = (coord_k > 0.0f && coord_t >= 0.0f && coord_t <= 1.0f);
            }
            if (is_intersected) { candV0[ncand] = tv2; candV1[ncand] = tv0; candSlot[ncand] = 2; candT[ncand] = coord_t; candK[ncand] = coord_k; ++ncand; }
        }

        // ---- candidate pick: OUR ENGINE's CPU rule, replicated verbatim.
        // CpuTearingReference.h::raySegmentIntersect (lines 203-223) solves the
        // closest-point system between the ray and the exit edge:
        //     u = P1-P0 ; w = R0-P0
        //     a = dot(u,u) ; b = dot(u,Rd) ; c = dot(Rd,Rd)
        //     d = dot(u,w) ; e = dot(Rd,w) ; D = a*c - b*b
        //     s = (c*d - b*e)/D          (segment parameter)
        //     t = (b*d - a*e)/D          (ray parameter)
        //     accept 0 <= s <= 1 && t > 1e-8, and choose the SMALLEST t.
        // The device previously used the official march's coord_k as a proxy for
        // t, which is a DIFFERENT quantity (scaled by the segment/ray lengths) -
        // the per-step trace showed the two disagreeing at tri 45815.
        // The CPU stage's ray direction is dir/|dir| computed FROM THE LEG'S
        // DIRECTION VECTOR (m_pendingDir / backP), NOT from endPoint-Pa. The two
        // differ by an ULP (endC-Pa = unit_dir * L, a rounded product), and at
        // t ~ 1e-7 that ULP flips an acceptance test and the chain diverges
        // (measured at tri 45815: the device picked a 9.5e-08 candidate the
        // host rejects). Use the host's own unit vector.
        const CudaVec3f Rd = rayDir;
        int j = -1;
        float bestT = 0.0f;
        for (int c = 0; c < ncand; ++c)
        {
            const CudaVec3f P0 = x[candV0[c]];
            const CudaVec3f P1 = x[candV1[c]];
            // P1-P0 and R0-P0 with single-rounded subtractions, matching the
            // host's Vec3f subtraction component by component.
            const CudaVec3f u = CudaVec3f::make(__fsub_rn(P1.x, P0.x),
                                                __fsub_rn(P1.y, P0.y),
                                                __fsub_rn(P1.z, P0.z));
            const CudaVec3f w = CudaVec3f::make(__fsub_rn(current_point.x, P0.x),
                                                __fsub_rn(current_point.y, P0.y),
                                                __fsub_rn(current_point.z, P0.z));
            const float a  = cpuDot3(u, u);
            const float b  = cpuDot3(u, Rd);
            const float cc = cpuDot3(Rd, Rd);
            const float d  = cpuDot3(u, w);
            const float e  = cpuDot3(Rd, w);
            const float D   = __fsub_rn(__fmul_rn(a, cc), __fmul_rn(b, b));
            if (fabsf(D) < 1e-10f) continue;               // their L215: parallel
            const float s = __fdiv_rn(__fsub_rn(__fmul_rn(cc, d), __fmul_rn(b, e)), D);   // their L216
            const float t = __fdiv_rn(__fsub_rn(__fmul_rn(b, d), __fmul_rn(a, e)), D);    // their L217
            if (s < 0.0f || s > 1.0f) continue;            // their L218
            if (t <= 1e-8f) continue;                      // their L219
            if (j < 0 || t < bestT) { j = c; bestT = t; }   // smallest positive t
        }
        if (j < 0) break;                                  // bestEdge < 0 -> break
        // ---- THE OFFICIAL'S SEGMENT-END TEST (TearingAlgorithms.inl L507-514) ----
        // Their march stops when the chosen exit edge lies BEYOND the leg's end
        // point: `if (candidateCoordKmin[j] > 1.0001) { endPoint_inTriangle =
        // true; resume = false; PATH_IS_OK = true; return; }`. candK[j] IS their
        // candidateCoordKmin (the parameter of the crossing along the leg's
        // segment [current_point, endPoint], computed at the edge blocks above),
        // so the same test restores the official's termination.
        // It was previously removed here to match our CPU reference, which walks
        // an UNBOUNDED ray - that made the device over-march too, and the A/B
        // caught it on this scene (dev 7 steps, host 9, both past the endpoint).
        // The host reference now applies the same rule, so both legs stop where
        // the official plugin's do.
        if (candK[j] > 1.0001f) break;
        // ---- THEIR STAGE-11 INPUT, PUBLISHED IN THE TERMINAL RECORD ----
        // TearingAlgorithms.inl L507-514: when the chosen exit edge lies beyond
        // the leg's end point, their march sets
        //     endPoint_inTriangle = true;  endPointTriangle = current_triangle;
        // and STOPS. pathAdaptationObject (their stage 11) then needs exactly
        // those two values to build the trailing POINT/TRIANGLE element of
        // topoPath_list. The march has computed that branch for a whole session
        // before anyone read it, and there is no argument slot to carry it
        // without touching every march call site.
        // The terminal record's edgeV0/edgeV1 are the zero-initialised,
        // never-written fields of the step the loop pushes at its TOP (the host
        // pushes it before the edge test too), and this branch breaks BEFORE the
        // writes below - so on the segment-end path they are free by
        // construction. CONVENTION: on a segment-end stop,
        //     edgeV0 = endPoint_inTriangle (0/1), edgeV1 = endPointTriangle
        // Every consumer of d_crackSteps reads these two fields only on records
        // with barycoef >= 0 (a real exit-edge crossing), and the terminal record
        // of a segment-end stop carries barycoef == -1, so the convention cannot
        // collide with a real edge. The engine reads it back from the dF/dB
        // copies it already makes for the A/B.
        mySteps[n - 1].edgeV0 = 1;
        mySteps[n - 1].edgeV1 = current_triangle;
        // The official march's endpoint test (coord_k > 1.0001f = the segment end
        // is passed inside this triangle so that crossing is not recorded) has been
        // REMOVED: OUR CPU stage (CpuTearingReference.h) has no such test and walks
        // until bestEdge < 0 or the visited guard fires. Keeping the official test
        // stopped the device one step early (dev=7 host=8), which is the remaining
        // chain divergence. (To match the OFFICIAL march again, restore it here.)

        // ---- cross edge info (the consumer's tuple for the split stage):
        // crossedTri was already recorded at the TOP of the loop (the host's
        // L261 push happens before the edge test, so a triangle the ray enters
        // but cannot exit is still in the chain). Here only the edge and the
        // position on it are filled in.
        mySteps[n - 1].edgeV0 = candV0[j];
        mySteps[n - 1].edgeV1 = candV1[j];
        mySteps[n - 1].barycoef = candT[j];

        // ---- point advance: OUR CPU stage advances the ray point by
        // currentPoint = currentPoint + rd * bestT (CpuTearingReference.h L298).
        // The device previously jumped to the point on the edge
        // (x[V0] + (x[V1]-x[V0]) * candT). Those two coincide only when the
        // origin is exactly on the edge line; they differ by a float rounding
        // otherwise, and that difference was enough to flip an acceptance test
        // one step later in the chain (dev=7 host=8). Use the host's formula.
        const CudaVec3f next_point = current_point + Rd * bestT;

        // ---- their hop (L515-537):
        // NOTE: the hop keeps the official march's rule (vertex fan pick on a
        // graze, else the edge neighbour) - that is NOT where the chains diverged.
        // The two rules that diverged were the exit-edge pick (now the CPU's own
        // raySegmentIntersect, above) and the visited guard (below).
        if (candT[j] < 1e-8f || fabsf(candT[j] - 1.0f) < 1e-8f)
        {
            // the crossing is ON a vertex — their getTriangleInDirection fan pick
            const int vertex = (candT[j] < 1e-8f) ? candV0[j] : candV1[j];
            current_point = next_point;
            current_triangle = fanPickTriangle(x, tri, vtxTriOff, vtxTri, vertex, endPoint - x[vertex]);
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
            if (next_triangle < 0 || next_triangle >= numTris) resume = false;   // their boundary
            else current_triangle = next_triangle;
            // visited guard: OUR CPU stage (CpuTearingReference.h L259) stops the
            // leg when the next triangle was already crossed. The host pushes
            // currentTriangle at L261 after marking visited at L260, so the guard
            // fires on the NEXT iteration's entry. The device reproduces that by
            // scanning every crossing recorded so far in mySteps[0..n-1].
            bool already = false;
            for (int q = 0; q < n; ++q)
                if (mySteps[q].crossedTri == current_triangle) { already = true; break; }
            if (already) break;   // their L259: break, do NOT push, do NOT hop again
        }
    }
    return n;
    }

// the fused two-leg launch: thread 0 = the [Pa;Pc] leg, thread 1 = the [Pa;Pb] leg
// (their algoFracturePath runs the same two legs - TearingAlgorithms.inl L144-188)
// THE ENTRY (their computeSegmentMeshIntersection L459): EACH leg starts from
// getTriangleInDirection(indexA, endPoint - current_point) - the SEED VERTEX's
// directional fan pick, resolved PER LEG by the engine with the topology's own
// method (same fan order, same positions as the official). startTriFwd/Bwd
// follow marchLeg's startTriOverride convention: >= 0 = start there, -2 = the
// pick failed -> their resume=false -> that leg stays EMPTY. -1 (the bench
// paths) keeps this kernel's own fanPickTriangle entry.
__global__ void crackMarch2Kernel(const CudaVec3f* x, const int* tri, const int* nbr,
                                   const int* vtxTriOff, const int* vtxTri, int numTris,
                                   CudaVec3f Pa, int indexA,
                                   CudaVec3f endC, CudaVec3f endB,
                                   CudaVec3f rayDirC, CudaVec3f rayDirB,
                                   CrackStepGPU* steps, int* nOut, int capacity,
                                   const int* nmRec,
                                   const EndPointsDev* epBuf, const CudaVec3f* paBuf,
                                   const CudaVec3f* dirBuf, const int* idxBuf,
                                   int startTriFwd = -1, int startTriBwd = -1, int traceTri = -1)
{
    const int tid = threadIdx.x;
    if (blockIdx.x != 0 || tid >= 2) return;
    // ---- DEVICE-RESIDENT INPUTS (stage-11-on-GPU redesign) ----
    // The seed, endpoints and leg directions are read from the device buffers
    // the pick + endpoints kernels wrote; the host float args are ignored
    // legacy (they carried the same bytes while the fused readbacks ran).
    // The leg unit vector recomputes the host lines (Engine L3557-3560)
    // bit-exactly: MSVC evaluates the three-term sum left-associated with no
    // FMA, so the pinned intrinsics produce identical bits; the divide is a
    // plain IEEE divide in both. On ep.ok == 0 the kernel returns WITHOUT
    // touching nOut/steps - byte-for-byte the state of today's skipped launch
    // (the det walkN/walkSteps hashes on those frames hash the same stale
    // buffers as the baseline).
    {
        const EndPointsDev ep = *epBuf;
        if (ep.ok == 0) return;   // their stage-4 admission: no march this frame.
        // Returns WITHOUT touching nOut/steps: byte-for-byte the state of the
        // skipped launch (the det walkN/walkSteps hashes on those frames hash
        // the same stale buffers as the baseline).
        // THE PRE-LAUNCH MEMSET, moved here from the launcher (it must not run
        // on the ok==0 path - it would erase the stale bytes the det stream
        // expects): thread 0 zeroes both halves, then a barrier, then both
        // legs march - the final buffer bytes equal the launcher-memset +
        // march state of the old code.
        if (tid == 0)
        {
            CrackStepGPU z; z.edgeV0 = 0; z.edgeV1 = 0; z.barycoef = 0.f; z.crossedTri = 0;
            for (int i = 0; i < 2 * capacity; ++i) steps[i] = z;
        }
        __syncthreads();
        endC = CudaVec3f::make(ep.endCx, ep.endCy, ep.endCz);
        endB = CudaVec3f::make(ep.endBx, ep.endBy, ep.endBz);
        Pa   = *paBuf;
        indexA = *idxBuf;
        const CudaVec3f hd = *dirBuf;
        const float dn = sqrtf(pinAdd(pinAdd(pinMul(hd.x, hd.x), pinMul(hd.y, hd.y)), pinMul(hd.z, hd.z)));
        const float ux = (dn > 1e-12f) ? pinDiv(hd.x, dn) : 0.0f;
        const float uy = (dn > 1e-12f) ? pinDiv(hd.y, dn) : 0.0f;
        const float uz = (dn > 1e-12f) ? pinDiv(hd.z, dn) : 0.0f;
        rayDirC = CudaVec3f::make(ux, uy, uz);
        rayDirB = CudaVec3f::make(-ux, -uy, -uz);
    }
    CrackStepGPU* mySteps = steps + tid * capacity;
    nOut[tid] = marchLeg(x, tri, nbr, vtxTriOff, vtxTri, numTris, Pa, indexA,
                         (tid == 0) ? endC : endB,
                         (tid == 0) ? rayDirC : rayDirB, mySteps, capacity, nmRec, traceTri,
                         (tid == 0) ? startTriFwd : startTriBwd);
}

// ============================================================================
// STAGE 11 ON DEVICE - assembleStage11PathKernel (single thread, <<<1,1>>>)
// ----------------------------------------------------------------------------
// A line-by-line transcription of CudaTearingEngine::assembleStage11Path (their
// pathAdaptationObject + the two "Temporary Fix" edge hacks) so the tear chain
// runs device-resident from the pick through the incise: the march legs, the
// endpoints and the seed are consumed straight from the device buffers - no
// walk readback, no host path assembly, no path upload.
//
// The two host container lookups are replaced by equivalent device math:
//  - getEdgeIndex(v0,v1) + getEdge(eid): a step's crossed edge is the shared
//    edge of step.crossedTri and its neighbour across it (the march's own hop
//    rule: nbr[3*tri + slot], slot 0/1/2 = edges (t0,t1)/(t1,t2)/(t2,t0)). The
//    container's edge orientation is the corner order of the LOWEST-index
//    triangle containing the edge (createEdgesArray walks triangles in
//    ascending index order; the first occurrence fixes (e0,e1)), so the
//    orientation is re-derived from min(crossedTri, nbr).
//  - getTrianglesAroundEdge(eid): the shell of a manifold edge is exactly
//    {crossedTri, nbr}, iterated in ascending triangle order (the container
//    builds shells in that same order); a boundary edge (nbr < 0) has one.
// Both replacements are certified by the engine's stage-11 A/B: the GPU path
// vs the host assembleStage11Path on identical inputs (first 8 tears + env
// gate), with a permanent host fallback on any mismatch.
//
// Bit-exactness: every float expression mirrors the host's MSVC /fp:precise
// evaluation order through the pin* shims; the two hack dot products run in
// DOUBLE with explicit __dmul_rn/__dadd_rn so nvcc cannot fuse what MSVC does
// not. statusOut = {ok, code/L, rmFirstEdge, rmLastEdge}.
// ============================================================================
__device__ __inline__ void devTriCenter(const float a[3], const float b[3],
                                        const float c[3], float out[3])
{
    // hostTriCenter: (a + b + c) / 3.0f, left-associated adds
    out[0] = pinDiv(pinAdd(pinAdd(a[0], b[0]), c[0]), 3.0f);
    out[1] = pinDiv(pinAdd(pinAdd(a[1], b[1]), c[1]), 3.0f);
    out[2] = pinDiv(pinAdd(pinAdd(a[2], b[2]), c[2]), 3.0f);
}

__device__ __inline__ void devTriBarycoefs(const float a[3], const float b[3],
                                           const float c[3], const float p[3],
                                           float out[3])
{
    // hostTriBarycoefs, operation for operation (float, no FMA on either side)
    const float ZERO = 1e-12f;
    const float ba0 = pinSub(b[0], a[0]), ba1 = pinSub(b[1], a[1]), ba2 = pinSub(b[2], a[2]);
    const float ca0 = pinSub(c[0], a[0]), ca1 = pinSub(c[1], a[1]), ca2 = pinSub(c[2], a[2]);
    const float M0 = pinSub(pinMul(ba1, ca2), pinMul(ba2, ca1));
    const float M1 = pinSub(pinMul(ba2, ca0), pinMul(ba0, ca2));
    const float M2 = pinSub(pinMul(ba0, ca1), pinMul(ba1, ca0));
    const float norm2 = pinAdd(pinAdd(pinMul(M0, M0), pinMul(M1, M1)), pinMul(M2, M2));
    if (norm2 < ZERO)
    {
        out[0] = (float)(1.0 / 3.0);
        out[1] = (float)(1.0 / 3.0);
        out[2] = (float)(1.0 - (out[0] + out[1]));
        return;
    }
    const float N0 = pinDiv(M0, norm2), N1 = pinDiv(M1, norm2), N2 = pinDiv(M2, norm2);
    const float bp0 = pinSub(b[0], p[0]), bp1 = pinSub(b[1], p[1]), bp2 = pinSub(b[2], p[2]);
    const float cp0 = pinSub(c[0], p[0]), cp1 = pinSub(c[1], p[1]), cp2 = pinSub(c[2], p[2]);
    const float xa = pinSub(pinMul(bp1, cp2), pinMul(bp2, cp1));   // (b-p) x (c-p)
    const float ya = pinSub(pinMul(bp2, cp0), pinMul(bp0, cp2));
    const float za = pinSub(pinMul(bp0, cp1), pinMul(bp1, cp0));
    const float coef_a = pinAdd(pinAdd(pinMul(N0, xa), pinMul(N1, ya)), pinMul(N2, za));
    const float ap0 = pinSub(a[0], p[0]), ap1 = pinSub(a[1], p[1]), ap2 = pinSub(a[2], p[2]);
    const float xb = pinSub(pinMul(cp1, ap2), pinMul(cp2, ap1));   // (c-p) x (a-p)
    const float yb = pinSub(pinMul(cp2, ap0), pinMul(cp0, ap2));
    const float zb = pinSub(pinMul(cp0, ap1), pinMul(cp1, ap0));
    const float coef_b = pinAdd(pinAdd(pinMul(N0, xb), pinMul(N1, yb)), pinMul(N2, zb));
    out[0] = coef_a;
    out[1] = coef_b;
    out[2] = (float)(1.0 - (coef_a + coef_b));
}

// The container orientation + shell of the edge shared by tri and its neighbour
// across it. Returns false when the edge is not an edge of tri (a march bug:
// the host's getEdgeIndex would have returned -1 and the assembly failed).
// ORIENTATION: looked up in the device edge table (pair -> edge id -> (e0,e1))
// - an edge's orientation is the FIRST-SEEN triangle's corner order at its
// creation, which the commit's edge splice preserves across topology changes;
// it is therefore NOT re-derivable from the current triangle list (measured:
// the lowest-index rule flips 3 of 4 crossings on the second tear of the det
// scene). SHELL: rebuildAdjacencyFast's literal rule - left-of-edge triangles
// (cyclic order == (e0,e1)) inserted at the FRONT, right pushed BACK - so for
// a manifold edge the shell is [left, right]; a boundary edge's shell is its
// single triangle.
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
        while (true)
        {
            const unsigned long long k = hKey[slot];
            if (k == ~0ull) break;             // empty slot: the pair is absent
            if (k == key) { eid = hVal[slot]; break; }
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
    const CudaVec3f* x, const int* tri, const int* nbr,
    const CrackStepGPU* steps, const int* nCrossed,
    const EndPointsDev* epBuf, const CudaVec3f* paBuf, const int* idxBuf,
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
    const float Pa[3] = { paBuf->x, paBuf->y, paBuf->z };
    const float Pb[3] = { e.endBx, e.endBy, e.endBz };
    const float Pc[3] = { e.endCx, e.endCy, e.endCz };
    const int indexA = *idxBuf;

    // the engine's own clamp of the walk counts (std::max(0, std::min(c, MAX)))
    const int nF = (nCrossed[0] < 0) ? 0 : ((nCrossed[0] > CRACK_MARCH_MAX_STEPS_H) ? CRACK_MARCH_MAX_STEPS_H : nCrossed[0]);
    const int nB = (nCrossed[1] < 0) ? 0 : ((nCrossed[1] > CRACK_MARCH_MAX_STEPS_H) ? CRACK_MARCH_MAX_STEPS_H : nCrossed[1]);
    const int nSteps = nF + nB;
    // the engine's own host pre-gate (S1): nSteps < 2 || nSteps > MAX (512) -
    // replicated exactly so the device path rejects the same frames.
    if (nSteps < 2 || nSteps > CRACK_MARCH_MAX_STEPS_H) { statusOut[1] = 1; return; }

    // their L142-143: double backward/forward - the hacks' sign test dots a
    // float (center - end) difference against these in double.
    const double bwd[3] = { (double)pinSub(Pb[0], Pa[0]), (double)pinSub(Pb[1], Pa[1]), (double)pinSub(Pb[2], Pa[2]) };
    const double fwd[3] = { (double)pinSub(Pc[0], Pa[0]), (double)pinSub(Pc[1], Pa[1]), (double)pinSub(Pc[2], Pa[2]) };

    // path capacity bound: 2 * CRACK_MARCH_MAX_STEPS_H + 16 (the split kernel's
    // own L bound, below).
    int n = 0;
    // parallel shell memory: the (lo,hi) of each EDGE element, for the hacks
    int shellLo[2 * CRACK_MARCH_MAX_STEPS_H + 16];
    int shellHi[2 * CRACK_MARCH_MAX_STEPS_H + 16];

    // ---- pushLegEnd: one leg's end element (their L609-641 / L677-710) ----
    // terminal edgeV0==1 -> the segment end lies INSIDE triangle edgeV1:
    // barycoefs of the end point in it; |coef-1| < 1e-8 snaps to that corner's
    // VERTEX, else a TRIANGLE element carries the triangle id + the 3 coefs.
    // terminal edgeV0==0 or a real last crossing -> EDGE-ended leg: no element.
    // Capacity is guaranteed by construction: all crossings (nF + nB <= 1024)
    // + at most two leg-end elements + Pa + at most 2+2 hack points = 1031
    // < PATH_CAP, so the push helpers below need no bounds check (a `return`
    // inside them would return from the enclosing lambdas, not the kernel).
    #define S11_PUSH(el)  do { pathOut[n] = (el); ++n; } while (0)
    #define S11_PUSH_FRONT(el) do { \
        for (int m = n; m > 0; --m) { pathOut[m] = pathOut[m - 1]; shellLo[m] = shellLo[m - 1]; shellHi[m] = shellHi[m - 1]; } \
        pathOut[0] = (el); shellLo[0] = -1; shellHi[0] = -1; ++n; } while (0)

    auto pushLegEnd = [&](const CrackStepGPU& last, const float pEnd[3]) -> bool
    {
        if (last.barycoef < 0.0f && (int)last.edgeV0 == 1)
        {
            const int triId = (int)last.edgeV1;
            if (triId < 0 || triId >= numTris) return false;
            const float a[3] = { x[tri[3 * triId + 0]].x, x[tri[3 * triId + 0]].y, x[tri[3 * triId + 0]].z };
            const float b[3] = { x[tri[3 * triId + 1]].x, x[tri[3 * triId + 1]].y, x[tri[3 * triId + 1]].z };
            const float c[3] = { x[tri[3 * triId + 2]].x, x[tri[3 * triId + 2]].y, x[tri[3 * triId + 2]].z };
            float bc[3];
            devTriBarycoefs(a, b, c, pEnd, bc);
            int corner = -1;   // their L618-626: abs(coef - 1.0) < EPS (1e-8)
            for (int i = 0; i < 3; ++i)
                if (fabs((double)bc[i] - 1.0) < 1e-8) { corner = i; break; }
            SplitPathElemGPU el;
            el.type = 0; el.v0 = 0; el.v1 = 0; el.b0 = 0.f; el.b1 = 0.f; el.b2 = 0.f;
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
            if (st.barycoef < 0.0f) continue;   // the terminal record: not a crossing
            // the engine's walk-output validation (edge verts + tri in range,
            // bary in [0,1]) - a garbage march never reaches the topology
            if ((int)st.edgeV0 < 0 || (int)st.edgeV0 >= numVerts
                || (int)st.edgeV1 < 0 || (int)st.edgeV1 >= numVerts
                || (int)st.crossedTri < 0 || (int)st.crossedTri >= numTris
                || !(st.barycoef >= 0.0f && st.barycoef <= 1.0f)) { statusOut[1] = 2; return false; }
            int e0, e1, sLo, sHi;
            if (!devEdgeShell(tri, nbr, (int)st.crossedTri, (int)st.edgeV0, (int)st.edgeV1,
                              numTris, edgeOri, hKey, hVal, hashMask,
                              e0, e1, sLo, sHi)) { statusOut[1] = 3; return false; }
            SplitPathElemGPU el;
            el.type = 1; el.v0 = e0; el.v1 = e1;
            el.b0 = ((int)e0 == (int)st.edgeV0) ? st.barycoef : pinSub(1.0f, st.barycoef);
            el.b1 = 0.f; el.b2 = 0.f;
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
        pa.type = 0; pa.v0 = indexA; pa.v1 = 0; pa.b0 = 0.f; pa.b1 = 0.f; pa.b2 = 0.f;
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
    // A leg that ended ON an edge has no end element; for every triangle of
    // that edge whose center lies BEHIND the end point (dot(center - Pb,
    // backward) > 0 in doubles), the opposite-corner POINT is inserted at the
    // FRONT (rmFirstEdge; the begin() inserts reverse the shell order -
    // replicated exactly) or pushed at the BACK (rmLastEdge, forward leg).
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
            const float a[3] = { x[tri[3 * triId + 0]].x, x[tri[3 * triId + 0]].y, x[tri[3 * triId + 0]].z };
            const float b[3] = { x[tri[3 * triId + 1]].x, x[tri[3 * triId + 1]].y, x[tri[3 * triId + 1]].z };
            const float c[3] = { x[tri[3 * triId + 2]].x, x[tri[3 * triId + 2]].y, x[tri[3 * triId + 2]].z };
            float cen[3];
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
                el.type = 0; el.v0 = tri[3 * triId + idE]; el.v1 = 0; el.b0 = 0.f; el.b1 = 0.f; el.b2 = 0.f;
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
            const float a[3] = { x[tri[3 * triId + 0]].x, x[tri[3 * triId + 0]].y, x[tri[3 * triId + 0]].z };
            const float b[3] = { x[tri[3 * triId + 1]].x, x[tri[3 * triId + 1]].y, x[tri[3 * triId + 1]].z };
            const float c[3] = { x[tri[3 * triId + 2]].x, x[tri[3 * triId + 2]].y, x[tri[3 * triId + 2]].z };
            float cen[3];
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
                el.type = 0; el.v0 = tri[3 * triId + idE]; el.v1 = 0; el.b0 = 0.f; el.b1 = 0.f; el.b2 = 0.f;
                S11_PUSH(el);
                statusOut[3] = 1;
            }
        }
        (void)lastIdx;
    }
    statusOut[0] = 1;
    statusOut[1] = n;
}

// ============================================================================
// STAGE 11 SUPPORT - the edge-orientation hash build. One thread per edge:
// inserts the sorted vertex pair into the open-addressing table (linear
// probing, atomicCAS - no deletions, so any insertion order leaves every key
// findable along its probe chain and the LOOKUP result is deterministic).
// The table is rebuilt wholesale after every commit (the commit rewrites the
// edge array, so ids shift) and once before the first tear.
// ============================================================================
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
// i < newCount; records the slot's NEW corners {id, new0, new1, new2} (4 ints,
// appended under an atomic counter) iff the row CHANGED vs oldConn (or i >=
// oldCount - an appended row has no old counterpart). No old corners are
// stored: the applying host reads the pre-overwrite container row as the
// erase source (the container IS the pre-commit state; see the engine's
// applySite). The caller resets *outCount to 0 before the FIRST diff of an
// event and launches one diff per device copy-back (split, incise) - the
// records accumulate in launch order, so a later record supersedes an earlier
// one for the same id (the host takes the LAST per id). Dropped records
// (slot >= recCap) leave the count higher than recCap - the host falls back
// to the full download when count > recCap.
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

// [OPT-P2b] the splice-path incremental hash insert: inserts ONLY the
// re-derived suffix edges [startId, numEdges) into the EXISTING table - no
// cudaMemset clear, no cudaDeviceSynchronize (the table has no deletions and
// no host consumers; every consumer launches in the same stream after this).
// Correct because the splice keeps d_edge[0, startId) byte-identical (the
// prefix's ids and entries stay valid) and the re-derived suffix pairs are
// first-seen-NEW: none of their keys exists among the kept edges, so every
// insert lands on an empty slot exactly as the wholesale build would (and a
// pathological duplicate keeps the OLDER id - the same first-wins rule as the
// build kernel). Stale entries of previously-dropped suffix edges are never
// looked up: the stage-11 assembly resolves only CURRENT edges, which are
// either kept (valid prefix entry) or new (inserted here).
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
        if (prev == key) return;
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
                                        float* maxStress,
                                        CudaVec3f* principalDirGlobal,
                                        float2* eigenvalues);

extern "C"
struct TearingBuffers;
void launchThresholdFilterArgmaxKernel(const float* maxStress, int numTriangles, float threshold,
                                       int* triangleIndexToBreak,
                                       float* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                       int numBlocks,
                                       unsigned long long* vertexScore, int numVertices,
                                       TearingBuffers& buffers);

extern "C"
void launchAccumulateVertexScoresKernel(const int* triangleVertices,
                                        const float* maxStress,
                                        const CudaVec3f* vertPos,
                                        int numTriangles, int numVertices,
                                        int method,
                                        unsigned long long* vertexScore);

extern "C"
void launchAccumulateVertexScoresSequentialKernel(const int* triangleVertices,
                                                  const float* maxStress,
                                                  const CudaVec3f* vertPos,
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
                                          const CudaVec3f* principalDirGlobal,
                                          const CudaVec3f* vertPos,
                                          int triangleIndexToBreak,
                                          int vertexIndexToBreak,
                                          CudaVec3f* startPoint,
                                          CudaVec3f* fractureDirection);

extern "C"
void launchPickVertexAndFractureDirectionKernel(const int* triangleVertices,
                                                const unsigned long long* vertexScore,
                                                const CudaVec3f* principalDirGlobal,
                                                const CudaVec3f* vertPos,
                                                int triangleIndexToBreak,
                                                int* vertexIndexToBreak,
                                                CudaVec3f* startPoint,
                                                CudaVec3f* fractureDirection);

extern "C"
void launchPickSeedKernel(TearingBuffers& buffers, int triangleIndexToBreak);

// STAGE 7: computeEndPoints on device (the Losange construction)
void launchEndPointsKernel(TearingBuffers& buffers, int numTris, int seed,
                           float paX, float paY, float paZ,
                           float ux, float uy, float uz, float fractureMaxLength);

// STAGE 11 ON DEVICE: the path assembly (their pathAdaptationObject + the two
// edge hacks), transcribed to a single-thread kernel. Reads the march legs,
// endpoints, seed position and seed index straight from the device buffers the
// earlier stages wrote; writes the split path (d_splitPath) and a 4-int status
// {ok, L or failure code, rmFirstEdge, rmLastEdge} (d_stage11Status). The
// engine's stage-11 A/B compares this against the host assembleStage11Path on
// identical inputs during the verification window.
void launchStage11PathKernel(const void* xDevice, const int* triDevice,
                             const int* nbrDevice, TearingBuffers& buffers,
                             int numTris, int numVerts);

// STAGE 11 SUPPORT: (re)builds the device edge-orientation hash from
// buffers.d_edgeOri (the container's d_edge uploaded by the engine). Call
// after every d_edgeOri upload - at the first use and after every commit.
void launchBuildEdgeHash(TearingBuffers& buffers, int numEdges);

// [OPT-P2b] the splice-path incremental insert: inserts edges [startId,
// numEdges) of buffers.d_edgeOri into the EXISTING d_edgeHash tables - no
// clear (the kept prefix's entries stay valid), no device sync (consumers
// launch later in the same stream). See insertEdgeHashKernel's comment for
// the correctness contract.
void launchInsertEdgeHash(TearingBuffers& buffers, int startId, int numEdges);

// [OPT-P2g] the commit's device triangle diff (see diffConnAppendKernel).
// APPENDS records to the caller's counter/buffer - NO reset, NO sync (the
// engine resets the counter once per event and reads the accumulated count +
// records at commit time). Returns 0 on a successful launch, -1 on a CUDA
// fault (the caller must then fall back to the full download path).
int launchDiffConnAppend(const int* newConn, const int* oldConn,
                         int oldCount, int newCount,
                         int* dCount, int* dRecs, int recCap);

void launchMinMaxProjectionKernel(const CudaVec3f* vertPos, int numVertices,
                                  const CudaVec3f* fractureDirection,
                                  float* minProjOut, float* maxProjOut);

extern "C"
void launchComputeEndpointsKernel(const CudaVec3f* startPoint,
                                  const CudaVec3f* fractureDirection,
                                  float minProj, float maxProj,
                                  CudaVec3f* endPoint1, CudaVec3f* endPoint2);

// THE CRACK MARCH — the replicated official segment-mesh walk (see the kernel
// above for the line-by-line provenance). ONE kernel launch `<<<1,2>>>` runs BOTH
// the [Pa;Pc] leg (thread 0) and the [Pa;Pb] leg (thread 1) concurrently, exactly
// like their algoFracturePath's two computeSegmentMeshIntersection calls.
// stepsDevice holds TWO halves (capacity = CRACK_MARCH_MAX_STEPS entries each);
// nCrossedDevice holds TWO ints ([0] = the [Pa;Pc] leg, [1] = the [Pa;Pb] leg).
// Returns the wall time of launch + completion (one sync).
extern "C"
double launchCrackMarch2Kernel(const void* xDevice, const int* triDevice, const int* nbrDevice,
                               const int* vtxTriOffDevice, const int* vtxTriDevice,
                               int numTris,
                               float paX, float paY, float paZ, int indexA,
                               float endCx, float endCy, float endCz,
                                float endBx, float endBy, float endBz,
                                float rayDirCx, float rayDirCy, float rayDirCz,
                                float rayDirBx, float rayDirBy, float rayDirBz,
                                void* stepsDevice, int* nCrossedDevice, int capacity,
                                TearingBuffers& buffers, bool auditIt,
                               int startTriFwd = -1,
                               int startTriBwd = -1,
                               int traceTri = -1);

struct TearingBuffers
{
    // Inputs (from FEM + topology)
    const TriangleState* d_triangleState;     // from FEM
    const int* d_triangleVertices;            // flat [v0,v1,v2...] from TriangleSetTopologyContainer
    const CudaVec3f* d_vertexPos;             // from MechanicalState
    int numTriangles;
    int numVertices;
    int numEdges;

    // Outputs (per frame)
    float* d_maxStress;                 // size numTriangles
    CudaVec3f* d_principalDirGlobal;    // size numTriangles
    float2* d_eigenvalues;              // size numTriangles
    unsigned long long* d_vertexScore;  // size numVertices (fixed-point: value * TEARING_SCORE_SCALE)
    // K3-SEQ verification scratch (scoreSingleThread="1" only): the single-thread
    // sequential accumulation, compared bit-for-bit against d_vertexScore. K4
    // keeps consuming d_vertexScore, so the certified decision path is untouched.
    unsigned long long* d_vertexScoreSeq = nullptr;
    float* d_vertexContactWeight;       // size numVertices: the tearing engine's per-vertex contact
                                        // weakness (the crack-line vertices carried by 1-2 small
                                        // triangles get scaled-down contact - they are otherwise
                                        // FLUNG by the stiff blade contact; see the engine's
                                        // runGPUPhase1 where this is computed and handed to the
                                        // CudaSphereContactForceField)
    int* d_triangleIndexToBreak;        // single int
    // PINNED-MEMORY D2H STAGING (async readback optimization): the pageable
    // host readback of d_triangleIndexToBreak blocked the CPU until K1+K2
    // finished (measured 0.05ms at 3.2K to 2.17ms at 80K per frame). cudaMemcpyAsync
    // into pinned memory lets the DMA engine execute the copy while the CPU
    // proceeds; the result is consumed only after cudaEventSynchronize, which is
    // the ONLY point the host actually waits (and by then the copy has long
    // completed on the DMA engine).
    int* d2hPinnedSeedTri = nullptr;          // cudaMallocHost'd, 1 int
    // PINNED staging for the PICK result: a <<<1,1>>> kernel resolves the seed
    // vertex + fracture direction on device from the K3 scores / K1 direction /
    // positions, so the host no longer pays eight scattered D2H copies. One
    // async readback of this struct replaces them.
    struct PickSeedResult { int breakTri; int vertex; float px, py, pz; float dx, dy, dz; };
    PickSeedResult* d_pickResult = nullptr;
    PickSeedResult* d2hPinnedPick = nullptr;
    cudaEvent_t d2hPickEvent = nullptr;

    // STAGE 7 (computeEndPoints) result staging. The kernel resolves the march
    // endpoints Losange-style on device (same fanPickTriangle the walk kernel
    // uses, i.e. the device replication of getTriangleInDirection), so the host
    // no longer performs the fan search + two scattered D2H position reads.
    // ONE async readback replaces them.
    struct EndPointsResult {
        int   ok;                      // 0 = no fan triangle this leg -> no march
        float endCx, endCy, endCz;    // forward leg endpoint (Pc)
        float endBx, endBy, endBz;    // backward leg endpoint (Pb)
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
    // STAGE 11 ON DEVICE: the container's edge-orientation table, uploaded at
    // the first use + refreshed at every commit (an edge's (e0,e1) is splice-
    // preserved history - NOT re-derivable from the current triangle list),
    // plus the open-addressing hash (sorted vertex pair -> edge id) the
    // stage-11 kernel resolves orientations with. Rebuilt wholesale per
    // commit: the commit rewrites the edge array (ids shift), so an incremental
    // patch would be bookkeeping without a consumer.
    int* d_edgeOri = nullptr;                    // 2 ints per edge: (e0, e1)
    unsigned long long* d_edgeHashKey = nullptr; // open addressing; ~0ull = empty
    int* d_edgeHashVal = nullptr;                // slot -> edge id
    int deviceNumEdges = 0;                      // host: entries currently on device
    int deviceEdgeHashCap = 0;                   // host: hash capacity (power of 2)
    int deviceEdgeHashReady = 0;                 // host: table matches the container's d_edge
    int* d_vertexIndexToBreak;          // single int
    CudaVec3f* d_fractureStartPoint;    // single
    CudaVec3f* d_fractureDirection;     // single
    CudaVec3f* d_endPoint1;             // single
    CudaVec3f* d_endPoint2;             // single

    // Temp buffers for K2 reduction
    float* d_blockMaxVal;
    int* d_blockMaxIdx;
    int* d_blockValid;
    int numBlocks;

    // Min/max projection buffers
    float* d_minProj;
    float* d_maxProj;

    // Owned device buffer for triangle connectivity (uploaded with an explicit
    // cudaMemcpy, avoiding SOFA CudaVector lazy host/device sync issues).
    int* d_triangleConnectivity;

    // GPU crack walk (the replicated official segment-mesh march, over precomputed data):
    int* d_triangleNeighbors;   // numTriangles * 3: the neighbour across each of a triangle's 3 edges, -1 if boundary
    CrackStepGPU* d_crackSteps;  // crackMarch2Kernel output: per-step edge crossings, TWO halves
                                 // (half 0 = forward walk, half 1 = backward walk; 2*CRACK_MARCH_MAX_STEPS total)
    int* d_crackNCrossed;       // TWO ints: [0] = forward crossings, [1] = backward crossings
    // The per-vertex fan (CSR) — the device equivalent of the container's
    // getTrianglesAroundVertex, used by the march's getTriangleInDirection
    // replication (the vertex-graze hop). Rebuilt with the connectivity.
    int* d_vtxTriOff = nullptr;          // numVertices + 1 (CSR row offsets)
    int* d_vtxTri = nullptr;             // 3 * numTriangles (incident triangle ids)

    // OPT-33: the NON-MANIFOLD EDGE OVERRIDE for the walk's edge hop. A tear
    // seam creates edges incident to > 2 triangles; d_triangleNeighbors stores
    // ONE neighbour per (triangle, edge slot) and cannot represent them, so
    // the device walk took a different continuation than the host march's
    // getTriangleInDirection (first entry of the m_chainAdj list that is not
    // the current triangle - the certified A/B reference). The engine derives
    // one packed record per non-manifold edge from m_chainAdj and uploads it:
    //   [0] = record count
    //   per record (stride 12 ints): [0]=vLo [1]=vHi (the sorted vertex pair),
    //   [2]=n (candidate count), [3]=pad, [4..11]=the candidate triangle ids in
    //   m_chainAdj's exact list order (n <= 8; a longer list forces the
    //   permanent host fallback instead). The walk probes the record for the
    //   exit edge's vertex pair: found -> first candidate != current (the host
    //   rule); no record -> d_triangleNeighbors as before (manifold edges are
    //   unaffected). Zero-allocated (count = 0): until the first upload the
    //   walk behaves exactly as before.
    int* d_nmOverride = nullptr;         // 1 + 12 * NM_OVERRIDE_CAP ints
    static const int NM_OVERRIDE_CAP = 4096;
    static const int NM_MAX_CANDS = 8;

    // THEIR STAGES 4/5: the triangles-to-ignore set
    // (computeTriangleToSkip + processTjunctionTriangle, BaseTearingEngine.inl
    // L390-444), which feeds the seed-vertex selection. The device twin reads
    // the fixed-constraint vertex indices from d_fixedVerts and walks the SAME
    // per-vertex fan CSR above, so both sides see identical adjacency;
    // d_ignoreFlag is the bit-exact A/B target.
    int* d_fixedVerts = nullptr;         // the FixedProjectiveConstraint vertex indices
    int  numFixedVerts = 0;              // how many are valid this run
    int* d_ignoreFlag = nullptr;         // per-triangle 0/1

    // PERSISTENT CUDA events for per-stage timing (created once in
    // allocateTearingBuffers, destroyed once in freeTearingBuffers). Creating and
    // destroying 6 events per frame cost measurable WDDM overhead.
    // [6]/[7] bracket the K3-SEQ verification launch (scoreSingleThread="1").
    cudaEvent_t stageEvents[8];

    // OPT-P5g: CUDA Graph for the EVERY-FRAME detect prefix (K1 + K2 pass-1 +
    // pass-2 + the seed D2H memcpy). Captured once on the first phase-1 call
    // (capture does NOT execute: the graph is launched right after), kernel
    // node params updated EVERY frame (counts + grid dims + all pointers, so a
    // pointer change can never go stale), then replayed as ONE submission.
    // Any capture/update/launch failure falls back to the legacy per-frame
    // launch sequence (identical semantics, the previous behavior).
    cudaGraph_t steadyGraph = nullptr;
    cudaGraphExec_t steadyGraphExec = nullptr;
    cudaGraphNode_t steadyK1Node = nullptr;
    cudaGraphNode_t steadyK2p1Node = nullptr;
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
    float steadyLastThr = 0.0f;
    const void* steadyLastPtrs[9] = {};

    // ---- GPU TOPOLOGY CHANGE (useGPUTopology=true) buffers ----
    // A small scalar array: [0] = new triangle count, [1] = removed vertex
    // count (removal) or 0 (split), [2] = new vertex count.
    int* d_topoCounts     = nullptr;         // 4 ints
    int numVerticesMax  = 0;                 // allocated vertex capacity
    int numTrianglesMax = 0;                 // allocated triangle capacity (conn/nbr/vtxTri/fan)

    // ---- STAGE AUDIT (SOFA_TEARING_STAGE_AUDIT=1) accumulators ----
    // Per-frame CPU-vs-GPU stage verification + timing. The GPU column = the
    // event-measured kernel times; the CPU column = single-thread host
    // equivalents of the SAME semantics on the SAME inputs (run every audited
    // frame). Filled by runTearingStageAudit() (the .cu); the walk A/B rows are
    // accumulated by the engine's tear path.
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
    // The whole-frame decomposition, measured from OUR component's vantage only
    // (no other component is touched): the frame period between successive
    // AnimateEnd exits, split into pre-addForce (the other components + setup,
    // dominated by the FEM), our addForce (the detection + its syncs), the
    // solve + the components after us, and our AnimateEnd (the deferred split).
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
// ---- FRAME BUDGET, COMPLETED-PERIOD ACCOUNTING: the components + the two
// sub-shares accumulate into the PENDING (in-flight) variables during the
// current period and merge into the completed sums ONLY when the period closes
// at our AnimateEnd exit. Every printed table then shows whole completed
// periods only, and the identity
//   pre-addForce + addForce + solve+others + AnimateEnd == frame total
// holds at EVERY print (a mid-period snapshot no longer mixes partials).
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
    int* d_splitCounts    = nullptr;         // [0]=new tri count, [1]=new points, [2]=new_edges pairs, [3]=error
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
    // gpu_k3seq_ms: the single-thread sequential kernel (memset + <<<1,1>>> pass).
    // k3verify_ms: the whole verification (D2H copies + host sequential reference
    // + bit compares) for the CURRENT frame. k3verifyBitDiffs / k3verifyRefDiffs
    // accumulate across frames and MUST stay 0 (bit diffs = parallel-vs-sequential
    // mismatch = an ordering dependence; ref diffs = entries outside the host
    // reference's documented float-vs-double tolerance = a logic divergence).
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
};

void allocateTearingBuffers(TearingBuffers& buffers, int numTriangles, int numVertices, int numEdges);
// OPT-26: in-place growth when (newTri, newVtx) fits the allocation capacity:
// zeroes the entering tails (the fresh-slot contract) and updates the counts.
// Returns false when the capacity is exceeded - the caller then falls back to
// the full free + allocateTearingBuffers + re-upload.
bool growTearingBuffers(TearingBuffers& buffers, int newTriangles, int newVertices);
void freeTearingBuffers(TearingBuffers& buffers);

// OPT-27: dummy-launch the tear kernels ONCE with degenerate arguments (L=0 /
// nPairs=0 / 1-triangle arena) so the per-kernel first-launch init cost
// (measured: 26-34 ms for crackSplitKernel's first launch, ~0.5-0.9 ms each for
// the adjacency set and crackInciseKernel) is paid during bwdInit, before the
// frame loop, instead of on the first tear frame. No production buffer is
// touched; a 256-int scratch arena is allocated and freed internally.
void warmupTearingKernels();

// Global registry for the FEM's per-triangle stress device pointer. The FEM's CUDA
// addForce() calls SetFEMTriangleStateDevicePtr(); the CudaTearingEngine reads it via
// GetFEMTriangleStateDevicePtr(). Defined in a single translation unit (CudaTearingKernels.cu)
// so a single instance is guaranteed regardless of class-layout/ODR issues.
SOFACUDA_COMPONENT_API void SetFEMTriangleStateDevicePtr(const void* p);
SOFACUDA_COMPONENT_API const void* GetFEMTriangleStateDevicePtr();
// Double-precision companion used by the CudaVec3d optimized FEM and the
// separately built updated tearing plugin. Both plugins must share this
// registry so the tear detector sees the exact stress buffer produced by FEM.
SOFACUDA_COMPONENT_API void SetFEMTriangleStateDeviceDoublePtr(const void* p);
SOFACUDA_COMPONENT_API const void* GetFEMTriangleStateDeviceDoublePtr();

// ============================================================================
// GPU TOPOLOGY CHANGE (useGPUTopology=true)
// ============================================================================

// REMOVAL / DEGENERATE-CLEANUP COMPACTION: builds the NEW triangle connectivity +
// SPLIT (SplitAlongPath on device): single block (nSteps <= the shared staging
// size; the in-path subdivision decisions are a tiny serial computation - the
// block threads cooperate on the final scatter). For every consecutive pair of
// crossed edges it replicates the CPU's exact EDGE::EDGE subdivision (corner
// triangle + Delaunay-criteria quad); the path's first segment replicates the
// POINT::EDGE formula (seed vertex -> first crossed edge). Steps:
//  - new crossing points appended at ids [oldNb, oldNb+nSteps) with the CPU's
//    barycoef clamp [0.2,0.8] applied to positions AND rest positions (vel = 0);
//  - the crossed triangles (steps[*].crossedTri, deduplicated) replaced by the
//    subdivided triangles;
//  - the interior crack vertices (new points with two crack-edge neighbours)
//    duplicated once (exact position copy) at ids [oldNb+nSteps, oldNb+nSteps+numDup);
//  - every kept triangle whose centroid lies on the "-" side of the crack polyline
//    (the parallelisation of the CPU incise's serial rotation, which reassigns one
//    geometric side) gets its interior-crack-vertex references repointed to the dup;
//  - subdivided sliver triangles are dropped (same degenerate filter as the CPU:
//    squared cross-product < 1e-3f);
// Writes into tgtPos/tgtRest/tgtVel (the mstate's GROWN device buffers) and
// newConn/newNb (the FULL new mesh: kept triangles with dup repointing + appended
// subdivisions, degenerate ones dropped). d_counts: [0] = new triangle count,
// [1] = unused, [2] = new vertex count. Returns kernel time in ms, or -1 if the
// staging capacity was insufficient (caller falls back to the CPU path).
double launchTopoSplitKernel(const CrackStepGPU* steps, int nSteps, int nBackward,
                             int stepsHalfStride,
                             const int* oldConn, int numTriangles, int numVertices,
                             int seedVertex, int dupFirst, int dupLast,
                             CudaVec3f* tgtPos, CudaVec3f* tgtRest, CudaVec3f* tgtVel,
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
                               CudaVec3f* tgtPos, CudaVec3f* tgtVel, CudaVec3f* tgtRest, int traceSplit = 0);

// STAGE 12: SplitAlongPath on device (the port of
// TriangleSetGeometryAlgorithms::SplitAlongPath, TriangleSetGeometryAlgorithms.inl
// L3195-4042, with the snap epsilons hard-0 this plugin always passes).
//
// One compact path element, host-assembled from the march readback exactly as
// the official's pathAdaptationObject + the rmFirst/rmLastEdge "Temporary Fix"
// build topoPath_list (TearingAlgorithms.inl L594-716 / L217-283):
//   type 0 POINT    : v0 = the vertex id (the path passes through an existing vertex)
//   type 1 EDGE     : v0/v1 = the edge's two vertices in the CONTAINER's edge
//                     orientation, b0 = the barycoef from v0 (the new point goes
//                     at c0 + (c1-c0)*b - the EDGE initPointAdded formula)
//   type 2 TRIANGLE : v0 = the triangle id, b0/b1/b2 = the barycoefs of the end
//                     point in it (the new point at p0 + (p1-p0)*b1 + (p2-p0)*b2
//                     - the TRIANGLE initPointAdded formula; its n*localCoords[2]
//                     term is provably zero, see the kernel comment)
// Runs the split. Reads the PRE-split connectivity (oldConn) + adjacency
// (nbr/vtxTriOff/vtxTri, the device tables the march used) and the state
// vectors (pos/vel/rest - the new points' ancestors' rows), writes:
//   outConn      - the POST-split triangle list (removed slots replaced in
//                  place by the new triangles in creation order, remainder
//                  appended; the multiset the CPU container is rebuilt from),
//   newEdges     - new_edges, published directly in the stage-13 chain input
//                  format: [0] = the pair count, then (v0, v1, flag=0) per
//                  consecutive new_edge_points pair (new_edge_points order),
//   outPos/outVel/outRest - the created points' rows appended at
//                  [numVertices + j] (position: initPointAdded formulas;
//                  velocity: computeWeightedValue/DataTypes::interpolate
//                  weighted sums; rest: the initPointAdded formulas on rest),
//   d_counts out : [0] = new triangle count, [1] = new point count,
//                  [2] = number of new_edges pairs, [3] = 0 ok / -1 error
//                  (the same failure conditions as the official's `error` flag).
// All topology lookups read the PRE-split mesh (SOFA's STEP 2 runs before the
// container mutation, so every shell lookup sees the unsplit state).
double launchCrackSplitKernel(const SplitPathElemGPU* path, int L,
                              const int* oldConn, int numTriangles, int numVertices,
                              const int* vtxTriOff, const int* vtxTri,
                              const CudaVec3f* pos, const CudaVec3f* vel, const CudaVec3f* rest,
                              int* outConn, int connTriCapacity,
                              int* newEdges, int maxNewEdges,
                              CudaVec3f* outPos, CudaVec3f* outVel, CudaVec3f* outRest,
                              int vertexCapacity, int* d_counts);

// Full device adjacency rebuild after stage 12 rewrote the triangle list. The
// per-vertex fan CSR is re-derived differentially from the OLD fans + the NEW
// connectivity (a replaced slot keeps its id, so an old fan entry survives iff
// the NEW triangle at that slot still has the corner; appended slots join in
// ascending order - reproducing exactly the counting-sort order
// uploadDeviceAdjacency derives), and the neighbour table is rebuilt with the
// same "first OTHER triangle in ascending order across the (sorted) edge" rule,
// non-manifold edges included. vtxTriOff/vtxTri serve as both input (old fans)
// and output (new fans); the phases are ordered so every read precedes the
// write-back inside the kernel. scratch must hold
// (4*numVerticesNew + 1 + 3*numTrianglesNew) ints; fanTriCapacity must cover
// 3*numTrianglesNew.
double launchRebuildAdjacencyKernel(const int* newConn, int numTrianglesOld, int numTrianglesNew,
                                    int numVerticesOld, int numVerticesNew,
                                    int* nbr, int* vtxTriOff, int* vtxTri,
                                    int* scratch, int fanTriCapacity);

// [OPT-P2e] the dampCoasters scan on device: flags vertices with |pos-rest| >
// 10 units (or NaN distance - the host loop's exact !(d2 <= 100.0f) float
// rule) and appends their indices to dList under an atomic counter. Returns
// the offender count (synchronous 4-byte readback), possibly > listCap (the
// caller falls back to its full host scan then); -1 on a CUDA fault.
// Instantiated for CudaVec3f only: the engine's device path is compiled for
// that Coord (the production instantiation); the Vec3d instantiation keeps
// the host scan (its Coord is a CPU sofa type, not visible here and not worth
// a second kernel - the host fallback is byte-identical).
template <class Coord>
int launchCoasterScan(const Coord* pos, const Coord* rest, int n,
                      int* dCount, int* dList, int listCap);
extern template int launchCoasterScan<CudaVec3f>(const CudaVec3f*, const CudaVec3f*, int, int*, int*, int);

// Main entry point for Phase 1 (K1-K5).
// scoreSingleThread (VERIFICATION, default false): additionally run K3 as a
// single GPU thread (sequential triangle order, no atomics) into the
// d_vertexScoreSeq scratch and verify it bit-for-bit against the parallel
// atomicAdd result + a host sequential reference ([K3verify] log lines).
void runTearingPhase1_K1_K5(TearingBuffers& buffers,
                            float ruptureStress,
                            int vertexSelectionMethod,
                            cudaStream_t stream = 0,
                            bool scoreSingleThread = false,
                            int* h_triangleIndexToBreakOut = nullptr);

// PER-KERNEL A/B BENCH [SOFA_TEARING_KBENCH=<frame>]: every kernel vs a host
// implementation of the SAME semantics on the SAME inputs (R reps each; the
// GPU column event-timed, the CPU column chrono-timed single-thread loops on
// the D2H'd identical data; outputs compared and reported as [K-BENCH] lines).
// Must be called BEFORE runTearingPhase1_K1_K5 on the gated frame - the normal
// chain afterwards restores the live device state (K2 pass-2 re-zeroes
// vertexScore, K3 re-accumulates).
void runTearingBench_K1_K5(TearingBuffers& buffers,
                           float ruptureStress,
                           int vertexSelectionMethod,
                           int reps);

// STAGE AUDIT [SOFA_TEARING_STAGE_AUDIT=1]: the per-frame CPU-vs-GPU stage
// check. Runs the single-thread host equivalents of K1/K2(/K3 on candidate
// frames) on the SAME inputs the kernels just consumed, verifies the outputs
// (K1 relative diff + direction dot, K2 exact triangle, K3 bit-identical
// fixed-point scores), and accumulates both columns' times into the
// TearingBuffers audit fields. A summary prints every `interval` frames; a
// full-precision value dump prints every `dumpInterval` frames (both 0 =
// disabled). Zero pipeline effect when the env is unset.
void runTearingStageAuditSummary(TearingBuffers& buffers,
                                 long frameNo, long trisNow, long vertsNow, long edgesNow,
                                 bool force = false);

void runTearingStageAudit(TearingBuffers& buffers,
                          float ruptureStress,
                          int vertexSelectionMethod,
                          int hTriangleIndexToBreak,
                          long frameNo,
                          long trisNow, long vertsNow, long edgesNow);

} // namespace cuda
} // namespace gpu
} // namespace sofa







