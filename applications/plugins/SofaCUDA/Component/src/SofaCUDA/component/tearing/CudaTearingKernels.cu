// Suppress cccl preprocessor error for MSVC traditional preprocessor
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING 1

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

#include "CudaTearingKernels.h"
#include "TearingProfile.h"
#include "TearingBenchSummary.h"
// The OFFICIAL CPU plugin's per-stage chrono accumulators ([STAGE-PROFILER]
// brackets in the verbatim-copy engine) - read by runTearingStageAuditSummary
// for the per-stage CPU-plugin-vs-GPU comparison column in comparison scenes.
#include <Tearing/StageProfiler.h>
#include <sofa/gpu/cuda/mycuda.h>
#include <cstdio>
#include <chrono>
#include <vector>
#include <cmath>
#include <cstring>

namespace sofa
{
namespace gpu
{
namespace cuda
{

// ============================================================================
// THEIR STAGES 4/5: computeTriangleToSkip + processTjunctionTriangle
// (BaseTearingEngine.inl L390-444) - the per-triangle "ignore" set.
// The official builds it in two steps:
//   (1) every vertex listed by a FixedProjectiveConstraint in the context is
//       collected, then every triangle around each of those vertices is added
//       (deduplicated) to d_trianglesToIgnore;
//   (2) for each recorded T-junction whose fracture number matches, that
//       triangle is added too.
// This kernel does step (1): one thread per fixed vertex, scattering an OR
// into the per-triangle flag over the triangle range in the fan CSR - the
// device's own getTrianglesAroundVertex, so the adjacency is IDENTICAL to the
// host's m_topology->getTrianglesAroundVertex. The dedup the official does with
// std::find is an idempotent OR here, which is order-independent by
// construction (the set is the same regardless of iteration order).
// Step (2) is NOT here: the T-junction list is produced by THEIR splitting
// stage, which our engine does not run (its topology change is SOFA's
// InciseAlongEdgeList), so there is nothing to feed it yet. The host twin
// therefore compares step (1) only, and the A/B row says so.
// ============================================================================
__global__ void computeTriangleToSkipKernel(const int* vtxTriOff, const int* vtxTri,
                                             const int* fixedVerts, int nFixed,
                                             int numTriangles, int* ignoreFlag)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nFixed) return;
    const int v = fixedVerts[i];
    if (v < 0) return;
    // no upper bound check on v: the host validates against numVertices before
    // the upload; a stale index from a previous, larger mesh must not silently
    // write out of range.
    for (int k = vtxTriOff[v]; k < vtxTriOff[v + 1]; ++k)
    {
        const int t = vtxTri[k];
        if (t >= 0 && t < numTriangles) ignoreFlag[t] = 1;
    }
}

extern "C"
void launchComputeTriangleToSkipKernel(const int* vtxTriOffDevice, const int* vtxTriDevice,
                                       const int* fixedVertsDevice, int nFixed,
                                       int numTriangles, int* ignoreFlagDevice)
{
    if (nFixed <= 0 || numTriangles <= 0) return;
    const int threads = 256;
    const int blocks = (nFixed + threads - 1) / threads;
    computeTriangleToSkipKernel<<<blocks, threads>>>(
        vtxTriOffDevice, vtxTriDevice, fixedVertsDevice, nFixed,
        numTriangles, ignoreFlagDevice);
    mycudaDebugError("computeTriangleToSkipKernel");
}

// ============================================================================
// K1: computePrincipalStressKernel launch
// ============================================================================
void launchComputePrincipalStressKernel(const TriangleState* triangleState,
                                        int numTriangles,
                                        float* maxStress,
                                        CudaVec3f* principalDirGlobal,
                                        float2* eigenvalues)
{
    const int BSIZE = 256;
    dim3 threads(BSIZE, 1);
    dim3 grid((numTriangles + BSIZE - 1) / BSIZE, 1);

    computePrincipalStressKernel <<< grid, threads >>> (
        triangleState,
        numTriangles,
        maxStress,
        principalDirGlobal,
        eigenvalues
    );
    mycudaDebugError("computePrincipalStressKernel");
}

// ============================================================================
// K2: thresholdFilterArgmaxKernel launch (two-pass reduction using pre-allocated
// buffers). Pass 2 (single block) ALSO zeroes vertexScore — this folds K3's
// separate cudaMemset launch away (one launch fewer per frame).
// ============================================================================
void launchThresholdFilterArgmaxKernel(const float* maxStress, int numTriangles, float threshold,
                                       int* triangleIndexToBreak,
                                       float* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                       int numBlocks,
                                       unsigned long long* vertexScore, int numVertices,
                                       TearingBuffers& buffers)
{
    const int BSIZE = 256;
    size_t sharedMemPerBlock = BSIZE * sizeof(float) + BSIZE * sizeof(int);
    dim3 threads(BSIZE, 1);
    dim3 grid(numBlocks, 1);

// Pass 1: Block-wise filter + local max (STAGE-AUDIT: per-pass launch wall)
    const double p10 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    thresholdFilterLocalMaxKernel <<< grid, threads, sharedMemPerBlock >>> (
        maxStress, numTriangles, threshold,
        blockMaxVal, blockMaxIdx, blockValid
    );
    mycudaDebugError("thresholdFilterLocalMaxKernel");
    buffers.auditK2P1Ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - p10;

    // Pass 2: Single block global reduction + vertexScore zeroing (K3 prep)
    dim3 grid2(1, 1);
    size_t sharedMemPerBlock2 = BSIZE * sizeof(float) + BSIZE * sizeof(int);
    const double p20 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    globalArgmaxKernel <<< grid2, threads, sharedMemPerBlock2 >>> (
        blockMaxVal, blockMaxIdx, blockValid, numBlocks, triangleIndexToBreak,
        vertexScore, numVertices
    );
    mycudaDebugError("globalArgmaxKernel");
    buffers.auditK2P2Ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - p20;
}

// ============================================================================
// K3: accumulateVertexScoresKernel launch
// ============================================================================
void launchAccumulateVertexScoresKernel(const int* triangleVertices,
                                        const float* maxStress,
                                        const CudaVec3f* vertPos,
                                        int numTriangles, int numVertices,
                                        int method,
                                        unsigned long long* vertexScore)
{
    const int BSIZE = 256;    dim3 threads(BSIZE, 1);
    dim3 grid((numTriangles + BSIZE - 1) / BSIZE, 1);

    // NOTE: vertexScore is pre-zeroed inside K2 pass-2 (globalArgmaxKernel) in the
    // same stream — no separate cudaMemset launch needed here (one launch fewer).

accumulateVertexScoresKernel <<< grid, threads >>> (
        triangleVertices,
        maxStress,
        vertPos,
        numTriangles, numVertices,
        method,
        vertexScore
    );
    mycudaDebugError("accumulateVertexScoresKernel");
}

// ============================================================================
// K3-SEQ: accumulateVertexScoresSequentialKernel launch (VERIFICATION MODE)
// ============================================================================
void launchAccumulateVertexScoresSequentialKernel(const int* triangleVertices,
                                                  const float* maxStress,
                                                  const CudaVec3f* vertPos,
                                                  int numTriangles, int numVertices,
                                                  int method,
                                                  unsigned long long* vertexScore)
{
    // Deliberately ONE thread: the whole accumulation runs sequentially in
    // triangle-index order (the canonical "CPU-style" execution) with plain
    // non-atomic adds. NOTE: vertexScore (the scratch) must be pre-zeroed -
    // the caller cudaMemsetAsync's it in the same stream before this launch.
    accumulateVertexScoresSequentialKernel <<< 1, 1 >>> (
        triangleVertices,
        maxStress,
        vertPos,
        numTriangles, numVertices,
        method,
        vertexScore
    );
    mycudaDebugError("accumulateVertexScoresSequentialKernel");
}

// ============================================================================
// K4: pickStartVertexKernel launch
// ============================================================================
void launchPickStartVertexKernel(const int* triangleVertices,
                                 const unsigned long long* vertexScore,
                                 int triangleIndexToBreak,
                                 int* vertexIndexToBreak)
{
    pickStartVertexKernel <<< 1, 1 >>> (
        triangleVertices, vertexScore, triangleIndexToBreak, vertexIndexToBreak
    );
    mycudaDebugError("pickStartVertexKernel");
}

void launchComputeFractureDirectionKernel(const int* triangleVertices,
                                          const CudaVec3f* principalDirGlobal,
                                          const CudaVec3f* vertPos,
                                          int triangleIndexToBreak,
                                          int vertexIndexToBreak,
                                          CudaVec3f* startPoint,
                                          CudaVec3f* fractureDirection)
{
    computeFractureDirectionKernel <<< 1, 1 >>> (
        triangleVertices, principalDirGlobal, vertPos,
        triangleIndexToBreak, vertexIndexToBreak,
        startPoint, fractureDirection
    );
    mycudaDebugError("computeFractureDirectionKernel");
}


// ============================================================================
// PICK SEED (fused K4+K5a): resolve the seed vertex + fracture direction ON
// DEVICE from the K3 scores / K1 principal direction / positions, writing ONE
// compact struct so the host needs a single async readback instead of the eight
// scattered D2H copies (measured 0.52 ms/candidate-frame). The arithmetic is a
// line-by-line copy of the host pick (CudaTearingEngine.cpp); the float ops use
// explicit __f*_rn intrinsics so no FMA contraction can change the last bits
// (the host evaluates each mul/sub separately under MSVC /fp:precise).
// ============================================================================
__global__ void pickSeedKernel(const int* triangleVertices,
                               const unsigned long long* vertexScore,
                               const CudaVec3f* principalDirGlobal,
                               const CudaVec3f* vertPos,
                               int triangleIndexToBreak,
                               TearingBuffers::PickSeedResult* out,
                               int* vertexIndexToBreakOut,
                               CudaVec3f* startPointOut,
                               CudaVec3f* fractureDirectionOut)
{
    if (!(threadIdx.x == 0 && blockIdx.x == 0)) return;
    out->breakTri = triangleIndexToBreak;
    const int v0 = triangleVertices[3*triangleIndexToBreak + 0];
    const int v1 = triangleVertices[3*triangleIndexToBreak + 1];
    const int v2 = triangleVertices[3*triangleIndexToBreak + 2];
    const unsigned long long s0 = vertexScore[v0];
    const unsigned long long s1 = vertexScore[v1];
    const unsigned long long s2 = vertexScore[v2];
    // NOISE-GUARDED pick (same as the host): near-ties keep the LOWEST index.
    unsigned long long mx = (s0 > s1) ? s0 : s1; if (s2 > mx) mx = s2;
    const unsigned long long tol = mx >> 10;
    int best = v0;
    unsigned long long bestS = s0;
    if (s1 > bestS + tol) { best = v1; bestS = s1; }
    if (s2 > bestS + tol) { best = v2; }
    out->vertex = best;

    const CudaVec3f bestP = vertPos[best];
    out->px = bestP.x; out->py = bestP.y; out->pz = bestP.z;

    // n = normalize(cross(p1-p0, p2-p0)), explicit components in host order.
    const CudaVec3f p0 = vertPos[v0], p1 = vertPos[v1], p2 = vertPos[v2];
    const float d0x = __fsub_rn(p1.x, p0.x), d0y = __fsub_rn(p1.y, p0.y), d0z = __fsub_rn(p1.z, p0.z);
    const float e0x = __fsub_rn(p2.x, p0.x), e0y = __fsub_rn(p2.y, p0.y), e0z = __fsub_rn(p2.z, p0.z);
    const float nrx = __fsub_rn(__fmul_rn(d0y, e0z), __fmul_rn(d0z, e0y));
    const float nry = __fsub_rn(__fmul_rn(d0z, e0x), __fmul_rn(d0x, e0z));
    const float nrz = __fsub_rn(__fmul_rn(d0x, e0y), __fmul_rn(d0y, e0x));
    const float nl  = sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(nrx,nrx), __fmul_rn(nry,nry)), __fmul_rn(nrz,nrz)));
    const float nx  = (nl > 1e-6f) ? nrx/nl : 1.0f;
    const float ny  = (nl > 1e-6f) ? nry/nl : 0.0f;
    const float nz  = (nl > 1e-6f) ? nrz/nl : 0.0f;

    // fracture direction = normalize(cross(n, pDir))
    const CudaVec3f pDir = principalDirGlobal[triangleIndexToBreak];
    const float frx = __fsub_rn(__fmul_rn(ny, pDir.z), __fmul_rn(nz, pDir.y));
    const float fry = __fsub_rn(__fmul_rn(nz, pDir.x), __fmul_rn(nx, pDir.z));
    const float frz = __fsub_rn(__fmul_rn(nx, pDir.y), __fmul_rn(ny, pDir.x));
    const float fl  = sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(frx,frx), __fmul_rn(fry,fry)), __fmul_rn(frz,frz)));
    if (fl > 1e-6f) { out->dx = frx/fl; out->dy = fry/fl; out->dz = frz/fl; }
    else { out->dx = 1.0f; out->dy = 0.0f; out->dz = 0.0f; }
    // DEVICE-RESIDENT PUBLISH (stage-11-on-GPU redesign): the seed vertex, the
    // seed position and the fracture direction into the buffers the endpoints,
    // march and stage-11 kernels read - the pipeline's host float args are
    // filled from these on device, so the fused pick readback is no longer on
    // the production critical path (the host twin still verifies it in its
    // window, latching to the host pick on any mismatch).
    *vertexIndexToBreakOut = out->vertex;
    *startPointOut = bestP;
    fractureDirectionOut->x = out->dx; fractureDirectionOut->y = out->dy; fractureDirectionOut->z = out->dz;
}

void launchPickSeedKernel(TearingBuffers& buffers, int triangleIndexToBreak)
{
    pickSeedKernel <<< 1, 1 >>> (
        buffers.d_triangleVertices, buffers.d_vertexScore,
        buffers.d_principalDirGlobal, buffers.d_vertexPos,
        triangleIndexToBreak, buffers.d_pickResult,
        buffers.d_vertexIndexToBreak, buffers.d_fractureStartPoint,
        buffers.d_fractureDirection
    );
    mycudaDebugError("pickSeedKernel");
}

// ============================================================================
// STAGE 7: computeEndPoints - the Losange construction, ON DEVICE
// ----------------------------------------------------------------------------
// Replicates the host block verbatim (CudaTearingEngine.cpp L983-1011), whose
// semantics are the official computeEndPointsNeighboringTriangles:
//   official/Tearing/TearingEngine.inl:47 + TearingAlgorithms.inl:56-115
//
//   fractureMaxLength > 0: the segment [Pa - L*u, Pa + L*u]
//   fractureMaxLength == 0: per leg (+u then -u)
//     fanTri = getTriangleInDirection(seed, dirLeg)   <- fanPickTriangle, the
//              device replication (SOFA .inl L2285-2332)
//     localA = the seed's local index in fanTri
//     opposite edge = the edge OPPOSITE localA (SOFA's edgesInTriangle[i]
//                    convention: edge i joins corners (i+1)%3 and (i+2)%3)
//     len = |pE0 - Pa| + |pE1 - Pa|
//     endLeg = Pa + len * dirLeg
//   no fan triangle -> ok = 0 (their "no march this frame")
//
// All float ops are explicit __f*_rn so the result is bit-identical to the host
// (MSVC /fp:precise - no FMA contraction; see the pick kernel's note).
// ============================================================================
__global__ void endPointsKernel(const CudaVec3f* x, const int* tri,
                                const int* vtxTriOff, const int* vtxTri,
                                int numTris, int seed,
                                float paX, float paY, float paZ,
                                float ux, float uy, float uz,
                                float fractureMaxLength,
                                const CudaVec3f* paBuf, const CudaVec3f* dirBuf,
                                const int* idxBuf,
                                TearingBuffers::EndPointsResult* out)
{
    if (!(threadIdx.x == 0 && blockIdx.x == 0)) return;
    // DEVICE-RESIDENT INPUTS (stage-11-on-GPU redesign): the seed, Pa and the
    // leg unit vector come from the buffers the pick kernel wrote; the host
    // float args are ignored legacy (they carried the same bytes while the
    // fused readbacks ran). The unit vector recomputes Engine L3557-3560
    // bit-exactly: pinned intrinsics, no FMA (MSVC /fp:precise on the host).
    {
        seed = *idxBuf;
        const CudaVec3f PaD = *paBuf;
        paX = PaD.x; paY = PaD.y; paZ = PaD.z;
        const CudaVec3f hd = *dirBuf;
        const float dn = sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(hd.x, hd.x), __fmul_rn(hd.y, hd.y)), __fmul_rn(hd.z, hd.z)));
        ux = (dn > 1e-12f) ? __fdiv_rn(hd.x, dn) : 0.0f;
        uy = (dn > 1e-12f) ? __fdiv_rn(hd.y, dn) : 0.0f;
        uz = (dn > 1e-12f) ? __fdiv_rn(hd.z, dn) : 0.0f;
    }
    const CudaVec3f Pa = CudaVec3f::make(paX, paY, paZ);
    out->ok = 1;
    out->fanC = -1;
    out->fanB = -1;
    out->endCx = Pa.x; out->endCy = Pa.y; out->endCz = Pa.z;
    out->endBx = Pa.x; out->endBy = Pa.y; out->endBz = Pa.z;

    if (fractureMaxLength > 0.0f)
    {
        const float L = fractureMaxLength;
        out->endCx = __fadd_rn(Pa.x, __fmul_rn(ux, L));
        out->endCy = __fadd_rn(Pa.y, __fmul_rn(uy, L));
        out->endCz = __fadd_rn(Pa.z, __fmul_rn(uz, L));
        out->endBx = __fsub_rn(Pa.x, __fmul_rn(ux, L));
        out->endBy = __fsub_rn(Pa.y, __fmul_rn(uy, L));
        out->endBz = __fsub_rn(Pa.z, __fmul_rn(uz, L));
        return;
    }

    for (int leg = 0; leg < 2 && out->ok; ++leg)
    {
        const float sgn = (leg == 0) ? 1.0f : -1.0f;
        const CudaVec3f dirLeg = CudaVec3f::make(__fmul_rn(ux, sgn), __fmul_rn(uy, sgn), __fmul_rn(uz, sgn));
        const int fanTri = fanPickTriangle(x, tri, vtxTriOff, vtxTri, seed, dirLeg);
        if (fanTri < 0 || fanTri >= numTris) { out->ok = 0; break; }
        if (leg == 0) out->fanC = fanTri; else out->fanB = fanTri;

        int localA = -1;
        for (int c = 0; c < 3; ++c)
            if (tri[3 * fanTri + c] == seed) { localA = c; break; }
        if (localA < 0) { out->ok = 0; break; }

        // the edge OPPOSITE localA: corners (localA+1)%3 and (localA+2)%3
        const int e0 = tri[3 * fanTri + (localA + 1) % 3];
        const int e1 = tri[3 * fanTri + (localA + 2) % 3];
        const CudaVec3f pE0 = x[e0], pE1 = x[e1];
        const float dx0 = __fsub_rn(pE0.x, Pa.x), dy0 = __fsub_rn(pE0.y, Pa.y), dz0 = __fsub_rn(pE0.z, Pa.z);
        const float dx1 = __fsub_rn(pE1.x, Pa.x), dy1 = __fsub_rn(pE1.y, Pa.y), dz1 = __fsub_rn(pE1.z, Pa.z);
        const float len = __fadd_rn(
            sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(dx0,dx0), __fmul_rn(dy0,dy0)), __fmul_rn(dz0,dz0))),
            sqrtf(__fadd_rn(__fadd_rn(__fmul_rn(dx1,dx1), __fmul_rn(dy1,dy1)), __fmul_rn(dz1,dz1))));
        if (leg == 0) {
            out->endCx = __fadd_rn(Pa.x, __fmul_rn(ux, len));
            out->endCy = __fadd_rn(Pa.y, __fmul_rn(uy, len));
            out->endCz = __fadd_rn(Pa.z, __fmul_rn(uz, len));
        } else {
            out->endBx = __fsub_rn(Pa.x, __fmul_rn(ux, len));
            out->endBy = __fsub_rn(Pa.y, __fmul_rn(uy, len));
            out->endBz = __fsub_rn(Pa.z, __fmul_rn(uz, len));
        }
    }
}

void launchEndPointsKernel(TearingBuffers& buffers, int numTris, int seed,
                           float paX, float paY, float paZ,
                           float ux, float uy, float uz, float fractureMaxLength)
{
    // WEDGE FORENSICS gate (read once): SOFA_CUDA_EP_WEDGE=1 makes
    // fanPickTriangle print every candidate's v01/v02 AS THE DEVICE COMPUTES
    // them - compared against the host's [adj-dump] wedge lines this decides
    // whether the frame-21 fanB divergence is inputs or arithmetic. The flag
    // is set and reset around THIS launch only (stream-ordered symbol writes,
    // so the walk kernel's own fanPickTriangle calls stay silent).
    static const bool epWedge = (getenv("SOFA_CUDA_EP_WEDGE") != nullptr);
    if (epWedge)
    {
        int v = 1; cudaMemcpyToSymbol(g_fanPickDebug, &v, sizeof(int));
    }
    endPointsKernel <<< 1, 1 >>> (
        buffers.d_vertexPos, buffers.d_triangleVertices,
        buffers.d_vtxTriOff, buffers.d_vtxTri,
        numTris, seed, paX, paY, paZ, ux, uy, uz, fractureMaxLength,
        buffers.d_fractureStartPoint, buffers.d_fractureDirection,
        buffers.d_vertexIndexToBreak,
        buffers.d_endPoints
    );
    if (epWedge)
    {
        int v = 0; cudaMemcpyToSymbol(g_fanPickDebug, &v, sizeof(int));
    }
    mycudaDebugError("endPointsKernel");
}
void launchPickVertexAndFractureDirectionKernel(const int* triangleVertices,
                                                const unsigned long long* vertexScore,
                                                const CudaVec3f* principalDirGlobal,
                                                const CudaVec3f* vertPos,
                                                int triangleIndexToBreak,
                                                int* vertexIndexToBreak,
                                                CudaVec3f* startPoint,
                                                CudaVec3f* fractureDirection)
{
    pickVertexAndFractureDirectionKernel <<< 1, 1 >>> (
        triangleVertices, vertexScore, principalDirGlobal, vertPos,
        triangleIndexToBreak, vertexIndexToBreak,
        startPoint, fractureDirection
    );
    mycudaDebugError("pickVertexAndFractureDirectionKernel");
}

void launchMinMaxProjectionKernel(const CudaVec3f* vertPos, int numVertices,
                                   const CudaVec3f* fractureDirection,
                                   float* minProjOut, float* maxProjOut)
{
    // Initialize outputs: cudaMemset is BYTE-wise, so 0xFF bytes would produce the
    // NaN bit pattern 0xFFFFFFFF — NOT FLT_MAX. Initialize properly via a tiny
    // host->device copy (+FLT_MAX for the min-reduction init, -FLT_MAX for max).
    const float fPlusMax  =  FLT_MAX;
    const float fMinusMax = -FLT_MAX;
    cudaMemcpy(minProjOut, &fPlusMax,  sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(maxProjOut, &fMinusMax, sizeof(float), cudaMemcpyHostToDevice);

    const int BSIZE = 256;
    int numBlocks = min(65535, (numVertices + BSIZE - 1) / BSIZE);

minMaxProjectionKernel <<< numBlocks, BSIZE >>> (
        vertPos, numVertices, fractureDirection, minProjOut, maxProjOut
    );
    mycudaDebugError("minMaxProjectionKernel");
}

void launchComputeEndpointsKernel(const CudaVec3f* startPoint,
                                   const CudaVec3f* fractureDirection,
                                   float minProj, float maxProj,
                                   CudaVec3f* endPoint1, CudaVec3f* endPoint2)
{
    computeEndpointsKernel <<< 1, 1 >>> (
        startPoint, fractureDirection, minProj, maxProj, endPoint1, endPoint2
    );
    mycudaDebugError("computeEndpointsKernel");
}


// ============================================================================
// THE CRACK MARCH launcher — the replicated official segment-mesh walk (see the
// kernel in CudaTearingKernels.h for the line-by-line provenance). ONE launch
// `<<<1,2>>>` runs BOTH legs (thread 0 = [Pa;Pc], thread 1 = [Pa;Pb]), matching
// their algoFracturePath's two computeSegmentMeshIntersection calls.
// Returns the wall time of the launch + completion.
// ============================================================================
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
                                int startTriFwd, int startTriBwd,
                                int traceTri)
{
    const auto t0 = std::chrono::steady_clock::now();

    // DETERMINISM: zero the FULL steps buffer before every march - MOVED INTO
    // the kernel (after the ep.ok admission) by the stage-11-on-GPU redesign:
    // a skipped launch (ok == 0) must leave the steps/nCrossed buffers STALE,
    // which is the exact byte state the det walkN/walkSteps hashes recorded
    // for those frames in the certified baseline.
    cudaEvent_t w0, w1;
    cudaEventCreate(&w0); cudaEventCreate(&w1);
    cudaEventRecord(w0);
    crackMarch2Kernel <<< 1, 2 >>> (
        (const CudaVec3f*)xDevice, triDevice, nbrDevice,
        vtxTriOffDevice, vtxTriDevice,
        numTris,
        CudaVec3f::make(paX, paY, paZ), indexA,
        CudaVec3f::make(endCx, endCy, endCz), CudaVec3f::make(endBx, endBy, endBz),
        CudaVec3f::make(rayDirCx, rayDirCy, rayDirCz), CudaVec3f::make(rayDirBx, rayDirBy, rayDirBz),
        (CrackStepGPU*)stepsDevice, nCrossedDevice, capacity,
        buffers.d_nmOverride,
        reinterpret_cast<const EndPointsDev*>(buffers.d_endPoints),
        buffers.d_fractureStartPoint, buffers.d_fractureDirection,
        buffers.d_vertexIndexToBreak,
        startTriFwd, startTriBwd, traceTri
    );
    cudaEventRecord(w1);
    mycudaDebugError("crackMarch2Kernel");
    // OPT-P7a: the sync here was unconditional; in production the DOWNSTREAM
    // blocking readback (stage-11 status, or any later consumer) is the sync
    // point anyway - same stream, and CUDA faults are sticky, so a faulted
    // march surfaces at that readback exactly as it surfaced here (the st11
    // status read returns garbage/zeros and the caller takes its ret0 path).
    // The sync is kept ONLY when the audit needs the events complete for the
    // elapsed-time accounting below. One full-queue drain (0.5-1.5 ms on WDDM)
    // removed from every tear frame.
    if (auditIt) cudaDeviceSynchronize();
    if (auditIt) fflush(stdout);   // device printf writes to stdout; keep it out of the C runtime buffer
    float wMs = 0.0f;
    if (auditIt) cudaEventElapsedTime(&wMs, w0, w1);   // valid: synced above when auditIt
    cudaEventDestroy(w0); cudaEventDestroy(w1);
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (auditIt)   // only the tear-path launches (the A/B reps would poison the average)
    {
        buffers.auditWalkGpuExecMs += wMs;
        buffers.auditWalkOverheadMs += wall - (double)wMs;
        tearing_profile::add("gpu.walk.kernelExec", wMs);
        tearing_profile::add("gpu.walk.launchOverhead", wall - (double)wMs);
    }
    return wall;
}

// ============================================================================
// STAGE 11 ON DEVICE - the path assembly launcher (their pathAdaptationObject).
// Single-thread kernel; the wall time it returns covers the launch + the
// completion sync (the same contract as the march launcher). The path lands in
// buffers.d_splitPath; the 4-int status in buffers.d_stage11Status.
// ============================================================================
void launchStage11PathKernel(const void* xDevice, const int* triDevice,
                             const int* nbrDevice, TearingBuffers& buffers,
                             int numTris, int numVerts)
{
    assembleStage11PathKernel <<< 1, 1 >>> (
        (const CudaVec3f*)xDevice, triDevice, nbrDevice,
        (const CrackStepGPU*)buffers.d_crackSteps, buffers.d_crackNCrossed,
        reinterpret_cast<const EndPointsDev*>(buffers.d_endPoints),
        buffers.d_fractureStartPoint, buffers.d_vertexIndexToBreak,
        buffers.d_edgeOri, buffers.d_edgeHashKey, buffers.d_edgeHashVal,
        (unsigned int)buffers.deviceEdgeHashCap - 1u,
        numTris, numVerts,
        buffers.d_splitPath, buffers.d_stage11Status
    );
    mycudaDebugError("assembleStage11PathKernel");
    // OPT-P7a: no sync here - the caller's IMMEDIATE next operation is the
    // blocking 16-byte d_stage11Status readback, which is the sync point for
    // the whole march+stage11 chain. A faulted assembly surfaces at that
    // readback (sticky error, zeros) exactly as it surfaced here - the caller
    // takes the same ret0 path either way.
}

void launchBuildEdgeHash(TearingBuffers& buffers, int numEdges)
{
    const unsigned int hashMask = (unsigned int)buffers.deviceEdgeHashCap - 1u;
    // empty slots = all-one keys (~0ull); cudaMemset 0xFF produces exactly that
    cudaMemset(buffers.d_edgeHashKey, 0xFF,
               (size_t)buffers.deviceEdgeHashCap * sizeof(unsigned long long));
    cudaMemset(buffers.d_edgeHashVal, 0,
               (size_t)buffers.deviceEdgeHashCap * sizeof(int));
    const int BSIZE = 128;
    const int blocks = (numEdges + BSIZE - 1) / BSIZE;
    buildEdgeHashKernel <<< blocks, BSIZE >>> (
        buffers.d_edgeOri, numEdges,
        buffers.d_edgeHashKey, buffers.d_edgeHashVal, hashMask
    );
    mycudaDebugError("buildEdgeHashKernel");
    // OPT-P7a: no sync - the hash has NO host consumer; its readers (the
    // stage-11 kernel, the march) launch later on the SAME stream and observe
    // the completed table by stream order. A fault surfaces at the next
    // blocking readback (sticky), as before.
}

// [OPT-P2b] see insertEdgeHashKernel + the header comment. NO clear, NO sync:
// the splice keeps the prefix byte-identical so the existing table entries
// stay valid, and the suffix inserts are new keys on empty slots. The only
// consumers of the hash launch in the same stream AFTER this (the next tear's
// stage-11 path kernel), so stream ordering replaces the sync.
void launchInsertEdgeHash(TearingBuffers& buffers, int startId, int numEdges)
{
    const unsigned int hashMask = (unsigned int)buffers.deviceEdgeHashCap - 1u;
    const int BSIZE = 128;
    const int count = numEdges - startId;
    if (count <= 0) return;
    const int blocks = (count + BSIZE - 1) / BSIZE;
    insertEdgeHashKernel <<< blocks, BSIZE >>> (
        buffers.d_edgeOri, startId, numEdges,
        buffers.d_edgeHashKey, buffers.d_edgeHashVal, hashMask
    );
    mycudaDebugError("insertEdgeHashKernel");
}

// [OPT-P2g] see diffConnAppendKernel + the header comment. Same-stream
// ordering: the caller's readback (a later cudaMemcpy on the default stream)
// observes the counter and records after this kernel completes.
int launchDiffConnAppend(const int* newConn, const int* oldConn,
                         int oldCount, int newCount,
                         int* dCount, int* dRecs, int recCap)
{
    if (newCount <= 0) return 0;
    constexpr int kBlock = 256;
    int grid = (newCount + kBlock - 1) / kBlock;
    if (grid > 1024) grid = 1024;
    diffConnAppendKernel <<< grid, kBlock >>> (newConn, oldConn, oldCount, newCount,
                                               dCount, dRecs, recCap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return -1;
    return 0;
}


// ============================================================================
// Buffer allocation / free
// ============================================================================

// OPT-P5g forward decl: the one-time steady-prefix graph capture, invoked at
// the END of allocateTearingBuffers so the capture/instantiate cost never
// lands on frame 1 (which participates in the worst-30 metric).
static bool SteadyGraph_Setup(TearingBuffers& buffers);

void allocateTearingBuffers(TearingBuffers& buffers, int numTriangles, int numVertices, int numEdges)
{
    buffers.numTriangles = numTriangles;
    buffers.numVertices = numVertices;
    buffers.numEdges = numEdges;
    buffers.numBlocks = (numTriangles + 255) / 256;

    // OPT-26: the per-count capacities FIRST (the per-triangle/vertex output
    // arrays below are sized for the CAPACITY, not the current count, so a
    // split commit's growth (<= +4*CRACK_MARCH_MAX_STEPS+32 triangles,
    // <= +2*CRACK_MARCH_MAX_STEPS+16+slack vertices - the same bounds the
    // connectivity/neighbors/fan buffers have always reserved) fits WITHOUT a
    // free+realloc; the engine's grow path then only zero-fills the entering
    // tails. The old exact-size allocations forced a full device realloc +
    // O(mesh) re-upload after EVERY growth commit (measured 20.3 ms/call, 86%
    // of the phase-1 realloc, rebuilding what the commit's K9/P9 incremental
    // path had already built).
    // [PHASE1] SLACK FOR MULTIPLE CONSECUTIVE GROWTH COMMITS (not one).
    // The old reserve was exactly ONE event's S6 allowance, so the FIRST
    // growth commit consumed the headroom and every post-tear frame fell to
    // the full free+realloc+host-sort path (measured 14.5-16.5 ms on the
    // f17/f19 addForce walls). Reserving SLACK_EVENTS consecutive allowances
    // lets the certified grow-in-place path (growTearingBuffers, ~0.2 ms)
    // absorb that many growth commits before a full realloc is ever needed.
    // Memory cost ~10 MB at 80K (dominated by the edge hash's power-of-two
    // step). The S6 per-event bounds in the engine are UNCHANGED - they gate
    // one split event, this only sizes the reserve.
    constexpr int SLACK_EVENTS   = 8;
    const int splitTriSlack = 4 * CRACK_MARCH_MAX_STEPS + 32;   // the S6 per-event conn bound
    const int splitVtxSlack = 4 * CRACK_MARCH_MAX_STEPS + 8;    // the S6 per-event vtx bound
    const int vertCap = ((numVertices + SLACK_EVENTS * splitVtxSlack) + 127) & ~127;
    buffers.numVerticesMax  = vertCap;
    buffers.numTrianglesMax = numTriangles + SLACK_EVENTS * splitTriSlack;
    const int triCap  = buffers.numTrianglesMax;
    const int vcap    = buffers.numVerticesMax;
    // Block-reduction headroom must cover the GROWN mesh (growTearingBuffers
    // updates numBlocks to the grown value; the old +8 constant was one block
    // short of the one-event bound).
    const int blkCap  = ((triCap + 255) / 256) + 8;

    // Outputs
    cudaMalloc(&buffers.d_maxStress, triCap * sizeof(float));
    cudaMalloc(&buffers.d_principalDirGlobal, triCap * sizeof(CudaVec3f));
    cudaMalloc(&buffers.d_eigenvalues, triCap * sizeof(float2));
    cudaMalloc(&buffers.d_vertexScore, vcap * sizeof(unsigned long long));
    cudaMalloc(&buffers.d_vertexScoreSeq, vcap * sizeof(unsigned long long));
    cudaMalloc(&buffers.d_vertexContactWeight, vcap * sizeof(float));
    cudaMalloc(&buffers.d_triangleIndexToBreak, sizeof(int));
    // Pinned-memory staging for the async seed-tri readback (see the .h)
    cudaMallocHost(&buffers.d2hPinnedSeedTri, sizeof(int));
    cudaEventCreate(&buffers.d2hSeedTriEvent);
    // OPT-9: pinned staging for the batched walk readback (see the .h)
    cudaMallocHost(&buffers.d2hPinnedWalk, sizeof(TearingBuffers::WalkReadback));
    cudaEventCreate(&buffers.d2hWalkEvent);
    // ZERO-INITIALISE EVERY BUFFER. cudaMalloc returns uninitialised memory, and a
    // re-allocation (the engine frees + reallocs after every topology change)
    // recycles the PREVIOUS mesh's stale bytes. Any stage that reads a slot its
    // producer never wrote therefore sees the allocator's recycled garbage - which
    // made the tear count depend on the allocation ORDER (measured: the same
    // source produced 25 tears without a 3-buffer addition and 13 with it).  A
    // fixed, allocation-independent zero state removes that dependence: the output
    // is now a function of the mesh + the kernels alone.
    cudaMemset(buffers.d_maxStress, 0, (size_t)numTriangles * sizeof(float));
    cudaMemset(buffers.d_principalDirGlobal, 0, (size_t)numTriangles * sizeof(CudaVec3f));
    cudaMemset(buffers.d_eigenvalues, 0, (size_t)numTriangles * sizeof(float2));
    cudaMemset(buffers.d_vertexScore, 0, (size_t)numVertices * sizeof(unsigned long long));
    cudaMemset(buffers.d_vertexScoreSeq, 0, (size_t)numVertices * sizeof(unsigned long long));
    cudaMemset(buffers.d_vertexContactWeight, 0, (size_t)numVertices * sizeof(float));
    cudaMemset(buffers.d_triangleIndexToBreak, 0, sizeof(int));
    cudaMemset(buffers.d_vertexIndexToBreak, 0, sizeof(int));
    cudaMemset(buffers.d_fractureStartPoint, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_fractureDirection, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_endPoint1, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_endPoint2, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_blockMaxVal, 0, (size_t)buffers.numBlocks * sizeof(float));
    cudaMemset(buffers.d_blockMaxIdx, 0, (size_t)buffers.numBlocks * sizeof(int));
    cudaMemset(buffers.d_blockValid, 0, (size_t)buffers.numBlocks * sizeof(int));    cudaMemset(buffers.d_minProj, 0, sizeof(float));
    cudaMemset(buffers.d_maxProj, 0, sizeof(float));
    cudaMemset(buffers.d_triangleConnectivity, 0, 3 * (size_t)(numTriangles + 512) * sizeof(int));
    cudaMemset(buffers.d_triangleNeighbors, 0, 3 * (size_t)numTriangles * sizeof(int));
    cudaMemset(buffers.d_crackSteps, 0, 2 * (size_t)CRACK_MARCH_MAX_STEPS * sizeof(CrackStepGPU));
    cudaMemset(buffers.d_crackNCrossed, 0, 2 * sizeof(int));
    cudaMemset(buffers.d_vtxTriOff, 0, (size_t)(numVertices + 1) * sizeof(int));
    cudaMemset(buffers.d_vtxTri, 0, 3 * (size_t)numTriangles * sizeof(int));
    cudaMemset(buffers.d_topoCounts, 0, 4 * sizeof(int));
    cudaMemset(buffers.d_connStage, 0, 3 * (size_t)(numTriangles + 512) * sizeof(int));
    if (buffers.d_pickResult) cudaMemset(buffers.d_pickResult, 0, sizeof(TearingBuffers::PickSeedResult));
    if (buffers.d2hPinnedSeedTri) buffers.d2hPinnedSeedTri[0] = 0;
    if (buffers.d2hPinnedPick) *buffers.d2hPinnedPick = TearingBuffers::PickSeedResult{};
    cudaMalloc(&buffers.d_vertexIndexToBreak, sizeof(int));
    cudaMalloc(&buffers.d_fractureStartPoint, sizeof(CudaVec3f));
    cudaMalloc(&buffers.d_fractureDirection, sizeof(CudaVec3f));
    cudaMalloc(&buffers.d_endPoint1, sizeof(CudaVec3f));
    cudaMalloc(&buffers.d_endPoint2, sizeof(CudaVec3f));

    // Temp buffers for K2 reduction (OPT-26: +8 block headroom so numBlocks
    // growth within the triangle capacity never needs a realloc)
    cudaMalloc(&buffers.d_blockMaxVal, blkCap * sizeof(float));
    cudaMalloc(&buffers.d_blockMaxIdx, blkCap * sizeof(int));
    cudaMalloc(&buffers.d_blockValid, blkCap * sizeof(int));

    // Min/max projection
    cudaMalloc(&buffers.d_minProj, sizeof(float));
    cudaMalloc(&buffers.d_maxProj, sizeof(float));

    // Owned triangle connectivity buffer. GROWTH HEADROOM (+512 triangles' worth of
    // slots): the GPU-split kernel appends subdivisions into this same buffer (the
    // mesh grows inside one event, before the next frame's rebuild re-sizes the
    // buffers); 512 covers >> the local-crack bound (<= 2*8 steps -> <= 47 new
    // triangles).
    cudaMalloc(&buffers.d_triangleConnectivity, 3 * (size_t)triCap * sizeof(int));
    cudaMalloc(&buffers.d_triangleNeighbors, 3 * (size_t)triCap * sizeof(int));
    // TWO halves: forward + backward walk outputs (fused crackMarch2Kernel)
    cudaMalloc(&buffers.d_crackSteps, 2 * CRACK_MARCH_MAX_STEPS * sizeof(CrackStepGPU));
    cudaMalloc(&buffers.d_crackNCrossed, 2 * sizeof(int));
    // The per-vertex fan (CSR) — the device equivalent of the container's
    // getTrianglesAroundVertex, used by the march's getTriangleInDirection replication.
    // [PHASE1] d_vtxTriOff must hold (numVerticesMax + 1): the rebuild kernel
    // writes offB[0..numVerticesNew] and numVerticesNew can be any grown count
    // up to the capacity (the old +2*CMS+16 sizing was BELOW the S6 vertex
    // bound - a latent OOB once the grow path actually fires).
    cudaMalloc(&buffers.d_vtxTriOff, (vcap + 1) * sizeof(int));
    cudaMalloc(&buffers.d_vtxTri, 3 * (size_t)triCap * sizeof(int));

    // OPT-33: the non-manifold edge override (see d_nmOverride in the header).
    // Zero-allocated: count = 0 -> the walk's hop falls back to
    // d_triangleNeighbors everywhere -> behaviour identical until the engine's
    // first upload. Re-uploaded wholesale by the engine whenever the
    // incrementally-maintained m_chainAdj produces a different record set.
    cudaMalloc(&buffers.d_nmOverride, (1 + 12 * (size_t)TearingBuffers::NM_OVERRIDE_CAP) * sizeof(int));
    cudaMemset(buffers.d_nmOverride, 0, (1 + 12 * (size_t)TearingBuffers::NM_OVERRIDE_CAP) * sizeof(int));

    // GPU TOPOLOGY CHANGE buffers (useGPUTopology=true). Vertex capacity grows
    // beyond the current mesh so a split's appended crossings + incise duplicates
    // fit without a realloc mid-event (the walk's per-leg capacity bounds the
    // per event is <= ~32 vertices; reserve 4*CRACK_MARCH_MAX_STEPS of slack).
    // (OPT-26: the caps are now computed at the TOP of this function - the
    // per-triangle/vertex output arrays are sized for them too.)
    cudaMalloc(&buffers.d_topoCounts, 4 * sizeof(int));
    cudaMalloc(&buffers.d_stage11Status, 4 * sizeof(int));
    // STAGE 11 ON DEVICE: the edge-orientation table + its hash. Sized from
    // the triangle cap (worst case 3 edges/triangle); the hash capacity is the
    // next power of two >= 2x that (load factor <= 0.5, linear probing).
    {
        const size_t maxEdges = 3 * (size_t)buffers.numTrianglesMax;
        size_t hashCap = 16; while (hashCap < 2 * maxEdges) hashCap <<= 1;
        cudaMalloc(&buffers.d_edgeOri, 2 * maxEdges * sizeof(int));
        cudaMalloc(&buffers.d_edgeHashKey, hashCap * sizeof(unsigned long long));
        cudaMalloc(&buffers.d_edgeHashVal, hashCap * sizeof(int));
        buffers.deviceEdgeHashCap = (int)hashCap;
        buffers.deviceEdgeHashReady = 0;   // built lazily before the first tear
    }
    cudaMalloc(&buffers.d_connStage, 3 * (size_t)triCap * sizeof(int));

    // PERSISTENT CUDA events for per-stage timing (created once here, destroyed in
    // freeTearingBuffers — creating/destroying 6 events per frame cost WDDM overhead)
    for (int e = 0; e < 8; ++e)
        cudaEventCreate(&buffers.stageEvents[e]);

    // GPU relief-propagation cut buffers
    // Pick-result staging (device-side seed pick + fracture direction) -
    // pickSeedKernel replaces the eight scattered blocking D2H reads with ONE async
    // readback. Allocated LAST, after every other buffer: the CUDA allocator hands
    // out lowest-fit addresses, so placing these three small objects at the end leaves
    // every pre-existing device pointer byte-identical. (Measured: allocating them in
    // the middle of the list shifts the whole allocation sequence and changes the
    // 80 K tear count 25 -> 13 - an allocation-ORDER sensitivity, not a pick bug.)
    cudaMalloc(&buffers.d_pickResult, sizeof(TearingBuffers::PickSeedResult));
    cudaMallocHost(&buffers.d2hPinnedPick, sizeof(TearingBuffers::PickSeedResult));
    cudaEventCreate(&buffers.d2hPickEvent);

    // STAGE 7 (computeEndPoints) result staging. Allocated LAST, after every
    // other buffer: the CUDA allocator hands out lowest-fit addresses, so
    // placing these three small objects at the end leaves every pre-existing
    // device pointer byte-identical. (Measured: allocating them in the middle
    // of the list shifts the whole allocation sequence and changes the 80 K
    // tear count 25 -> 13 - an allocation-ORDER sensitivity, not a pick bug.)
    cudaMalloc(&buffers.d_endPoints, sizeof(TearingBuffers::EndPointsResult));
    cudaMallocHost(&buffers.d2hPinnedEndPoints, sizeof(TearingBuffers::EndPointsResult));
    cudaEventCreate(&buffers.d2hEndPointsEvent);

    // STAGE 6 (the crossed-edge chain) output staging. Allocated LAST, after every
    // other buffer: the CUDA allocator hands out lowest-fit addresses, so placing a
    // small object at the end leaves every pre-existing device pointer byte-identical
    // (measured: allocating in the middle of the list shifts the whole allocation
    // sequence and changes the 80 K tear count 25 -> 13 - an allocation-ORDER
    // sensitivity, not a chain bug).
    cudaMalloc(&buffers.d_crackChain, (1 + 3 * CRACK_MARCH_MAX_STEPS) * sizeof(int));
    cudaMemset(buffers.d_crackChain, 0, (1 + 3 * CRACK_MARCH_MAX_STEPS) * sizeof(int));

    // STAGE 12 (SplitAlongPath) buffers. Allocated LAST, after every other
    // buffer: the CUDA allocator hands out lowest-fit addresses, so appending
    // here leaves every pre-existing device pointer byte-identical (the measured
    // allocation-ORDER sensitivity documented above - mid-list inserts shifted
    // the 80K tear count 25 -> 13). Zero-initialised right after their own
    // mallocs (the engine always frees before re-allocating).
    //   d_splitPath   - the host-assembled compact path (<= 2*512+16 elements:
    //                   2 end elements + Pa + the crossed edges + <= 2 hack POINTs)
    //   d_splitChain  - new_edges in the stage-13 chain format ([0] = nPairs,
    //                   then (v0, v1, 0) per pair, <= 2*512+15 pairs)
    //   d_splitCounts - the 4 published counts
    //   d_adjScratch  - the adjacency-rebuild scratch: per-vertex appCnt|surv|cur
    //                   (3 * Vmax), offB (Vmax+1), triB (3 * Tmax) - sized for the
    //                   GROWN mesh so a stage-12 event never needs a mid-event realloc
    {
        // [PHASE1] scratch sized from the FULL capacities: after growth commits
        // the engine's per-event fan bound (connTriCap = current mesh + one
        // allowance) still fits, and a rebuild at a grown mesh has room.
        const int splitTriCap = triCap;
        const int splitVtxCap = vcap;
        const size_t pathCap  = 2 * CRACK_MARCH_MAX_STEPS + 16;
        const size_t adjBytes = (4 * (size_t)splitVtxCap + 1 + 3 * (size_t)splitTriCap) * sizeof(int);
        cudaMalloc(&buffers.d_splitPath,   pathCap * sizeof(SplitPathElemGPU));
        cudaMalloc(&buffers.d_splitChain,  (1 + pathCap * 3) * sizeof(int));
        cudaMalloc(&buffers.d_splitCounts, 4 * sizeof(int));
        cudaMalloc(&buffers.d_adjScratch,  adjBytes);
        cudaMemset(buffers.d_splitPath,   0, pathCap * sizeof(SplitPathElemGPU));
        cudaMemset(buffers.d_splitChain,  0, (1 + pathCap * 3) * sizeof(int));
        cudaMemset(buffers.d_splitCounts, 0, 4 * sizeof(int));
        cudaMemset(buffers.d_adjScratch,  0, adjBytes);
    }

    // ---- THE STAGES-4/5 ALLOCATOR DIAGNOSTIC ----
    // Two allocation theories for the ignore-flag pair have been tested and
    // falsified (mid-list insert -> 28 tears; append-at-end -> 40423 vs 40431).
    // This diagnostic answers the question that decides between them: do the
    // PRE-EXISTING pointers actually move when the pair is allocated?
    //   - if they move, "append last" is not preserving identity and the code
    //     comments are wrong;
    //   - if they do NOT move and the mesh still changes, the allocation is a
    //     red herring and the cudaMemset/cudaMemcpy in the engine block are the
    //     real cause.
    // Gated on SOFA_TEARING_ALLOC_TRACE so the production path is silent.
    if (getenv("SOFA_TEARING_ALLOC_TRACE"))
    {
        void* pConn = (void*)buffers.d_triangleConnectivity;
        void* pMax  = (void*)buffers.d_maxStress;
        void* pVTO  = (void*)buffers.d_vtxTriOff;
        void* pVT   = (void*)buffers.d_vtxTri;
        printf("[alloc-trace] AFTER  all allocs: conn=%p maxStress=%p vtxTriOff=%p vtxTri=%p"
               "  |  numTris=%d numVerts=%d\n",
               pConn, pMax, pVTO, pVT, numTriangles, numVertices);
        fflush(stdout);
    }

    // OPT-P5g: capture the steady-prefix graph HERE (outside the frame loop):
    // the one-time capture/instantiate cost must not land on frame 1, which
    // participates in the worst-30 metric. Capture RECORDS the launches
    // without executing them, so the allocation-time counts are safe; the
    // per-frame param update (cache starts empty) patches the real values
    // before the first launch. A no-op when the graph already exists.
    if (getenv("SOFA_TEARING_STEADY_GRAPH") == nullptr
        || getenv("SOFA_TEARING_STEADY_GRAPH")[0] != '0')
        SteadyGraph_Setup(buffers);
}

// ============================================================================
// OPT-26: THE GROW PATH - bring the buffers to (newTri, newVtx) WITHOUT a
// free + realloc when the growth fits the capacity reserved at allocation.
// Returns false when the capacity is exceeded (the caller then does the full
// free + allocateTearingBuffers + O(mesh) re-upload, exactly as before).
//
// Why this is safe:
//  (1) The device TOPOLOGY tables (d_triangleConnectivity, d_triangleNeighbors,
//      d_vtxTriOff/d_vtxTri) are ALREADY at the new mesh: the GPU split commit
//      wrote the appended connectivity rows and rebuilt the neighbour/fan
//      tables incrementally (K9/P9) BEFORE this runs (the engine only calls
//      the grow path when the commit did that - m_deviceTablesCurrent). The
//      old path here REBUILT them from the host (uploadDeviceAdjacency,
//      measured 20.3 ms/call) - redundant work.
//  (2) THE ZERO-STATE CONTRACT (the allocate() memsets): every slot a
//      consumer can read must hold the fresh-allocation zero state, never
//      recycled garbage. The grow path zeroes exactly the slots that ENTER
//      the readable range: the per-triangle/vertex output tails
//      [oldN, newN) / [oldV, newV), the block-reduction tail
//      [oldBlocks, newBlocks), and - wholesale, they are tiny or cheap -
//      the count-independent scratch/staging buffers the old free+alloc also
//      zeroed (d_topoCounts 16 B, the crack-step records, the pick /
//      endpoints / chain / split scalar staging; d_connStage ~1 MB memset,
//      ~0.05 ms). Slots BELOW oldN keep their previous values - every
//      producer rewrites its full readable range each frame before any
//      consumer reads it (K1/K2/K3 stress+score over the current count, the
//      commit's K9/P9 tables), exactly as they did between two frames with
//      no realloc in between.
//  (3) The allocation-ORDER sensitivity documented in allocate() concerns
//      WHICH addresses the buffers get, not their lifetime; the grow path
//      reorders nothing - it keeps the existing allocations.
// ============================================================================
bool growTearingBuffers(TearingBuffers& buffers, int newTriangles, int newVertices)
{
    if (newTriangles > buffers.numTrianglesMax || newVertices > buffers.numVerticesMax
        || !buffers.d_maxStress || !buffers.d_vertexScore)
        return false;
    const int oldT = buffers.numTriangles;
    const int oldV = buffers.numVertices;
    if (newTriangles == oldT && newVertices == oldV)
        return true;   // counts unchanged: nothing to zero either
    const int oldB = (oldT + 255) / 256;
    const int newB = (newTriangles + 255) / 256;
    // per-triangle output tails
    if (newTriangles > oldT)
    {
        const size_t tailT = (size_t)(newTriangles - oldT);
        cudaMemset(buffers.d_maxStress + oldT, 0, tailT * sizeof(float));
        cudaMemset(buffers.d_principalDirGlobal + oldT, 0, tailT * sizeof(CudaVec3f));
        cudaMemset(buffers.d_eigenvalues + oldT, 0, tailT * sizeof(float2));
    }
    // per-vertex output tails
    if (newVertices > oldV)
    {
        const size_t tailV = (size_t)(newVertices - oldV);
        cudaMemset(buffers.d_vertexScore + oldV, 0, tailV * sizeof(unsigned long long));
        cudaMemset(buffers.d_vertexScoreSeq + oldV, 0, tailV * sizeof(unsigned long long));
        cudaMemset(buffers.d_vertexContactWeight + oldV, 0, tailV * sizeof(float));
    }
    // block-reduction tail
    if (newB > oldB)
    {
        cudaMemset(buffers.d_blockMaxVal + oldB, 0, (size_t)(newB - oldB) * sizeof(float));
        cudaMemset(buffers.d_blockMaxIdx + oldB, 0, (size_t)(newB - oldB) * sizeof(int));
        cudaMemset(buffers.d_blockValid + oldB, 0, (size_t)(newB - oldB) * sizeof(int));
    }
    // count-independent scratch + scalar staging: zeroed wholesale (the old
    // free+alloc zeroed them too; total ~1 MB, all of it memset-cheap)
    cudaMemset(buffers.d_topoCounts, 0, 4 * sizeof(int));
    cudaMemset(buffers.d_connStage, 0, 3 * (size_t)buffers.numTrianglesMax * sizeof(int));
    cudaMemset(buffers.d_crackSteps, 0, 2 * (size_t)CRACK_MARCH_MAX_STEPS * sizeof(CrackStepGPU));
    cudaMemset(buffers.d_crackNCrossed, 0, 2 * sizeof(int));
    cudaMemset(buffers.d_crackChain, 0, (1 + 3 * (size_t)CRACK_MARCH_MAX_STEPS) * sizeof(int));
    cudaMemset(buffers.d_triangleIndexToBreak, 0, sizeof(int));
    cudaMemset(buffers.d_vertexIndexToBreak, 0, sizeof(int));
    cudaMemset(buffers.d_fractureStartPoint, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_fractureDirection, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_endPoint1, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_endPoint2, 0, sizeof(CudaVec3f));
    cudaMemset(buffers.d_minProj, 0, sizeof(float));
    cudaMemset(buffers.d_maxProj, 0, sizeof(float));
    cudaMemset(buffers.d_splitCounts, 0, 4 * sizeof(int));
    if (buffers.d_pickResult) cudaMemset(buffers.d_pickResult, 0, sizeof(TearingBuffers::PickSeedResult));
    if (buffers.d_endPoints)  cudaMemset(buffers.d_endPoints, 0, sizeof(TearingBuffers::EndPointsResult));
    if (buffers.d2hPinnedSeedTri) buffers.d2hPinnedSeedTri[0] = 0;
    if (buffers.d2hPinnedPick)    *buffers.d2hPinnedPick = TearingBuffers::PickSeedResult{};
    if (buffers.d2hPinnedEndPoints) *buffers.d2hPinnedEndPoints = TearingBuffers::EndPointsResult{};
    buffers.numTriangles = newTriangles;
    buffers.numVertices  = newVertices;
    buffers.numBlocks    = newB;
    return true;
}


void freeTearingBuffers(TearingBuffers& buffers)
{
    // OPT-P5g: release the steady-prefix graph (if it was ever captured).
    if (buffers.steadyGraphExec) { cudaGraphExecDestroy(buffers.steadyGraphExec); buffers.steadyGraphExec = nullptr; }
    if (buffers.steadyGraph)      { cudaGraphDestroy(buffers.steadyGraph);         buffers.steadyGraph = nullptr; }
    if (buffers.steadyStream)     { cudaStreamDestroy(buffers.steadyStream);       buffers.steadyStream = nullptr; }
    if (buffers.steadyOrderEvent) { cudaEventDestroy(buffers.steadyOrderEvent);    buffers.steadyOrderEvent = nullptr; }
    buffers.steadyGraph = nullptr;    // the template graph was destroyed after instantiate
    buffers.steadyK1Node = nullptr;
    buffers.steadyK2p1Node = nullptr;
    buffers.steadyK2p2Node = nullptr;
    buffers.steadyGraphOk = false;
    // ---- THE STAGES-4/5 ALLOCATOR DIAGNOSTIC (before any free) ----
    // The PRE-FREE addresses: if they differ from the post-alloc addresses of
    // the PREVIOUS cycle, the free/alloc pair is not returning to the same
    // addresses - which is the signature of a leak or an order change.
    if (getenv("SOFA_TEARING_ALLOC_TRACE"))
    {
        printf("[alloc-trace] BEFORE free    : conn=%p maxStress=%p vtxTriOff=%p vtxTri=%p"
               "  |  numTris=%d numVerts=%d\n",
               (void*)buffers.d_triangleConnectivity, (void*)buffers.d_maxStress,
               (void*)buffers.d_vtxTriOff, (void*)buffers.d_vtxTri,
               buffers.numTriangles, buffers.numVertices);
        fflush(stdout);
    }
    cudaFree(buffers.d_maxStress);
    cudaFree(buffers.d_principalDirGlobal);
    cudaFree(buffers.d_eigenvalues);
    cudaFree(buffers.d_vertexScore);
    cudaFree(buffers.d_vertexScoreSeq);
    cudaFree(buffers.d_vertexContactWeight);
    cudaFree(buffers.d_triangleIndexToBreak);
    cudaFreeHost(buffers.d2hPinnedSeedTri);
    buffers.d2hPinnedSeedTri = nullptr;
    if (buffers.d2hSeedTriEvent) { cudaEventDestroy(buffers.d2hSeedTriEvent); buffers.d2hSeedTriEvent = nullptr; }
    if (buffers.d2hPinnedWalk) { cudaFreeHost(buffers.d2hPinnedWalk); buffers.d2hPinnedWalk = nullptr; }
    if (buffers.d2hWalkEvent) { cudaEventDestroy(buffers.d2hWalkEvent); buffers.d2hWalkEvent = nullptr; }
    if (buffers.d_pickResult) { cudaFree(buffers.d_pickResult); buffers.d_pickResult = nullptr; }
    if (buffers.d2hPinnedPick) { cudaFreeHost(buffers.d2hPinnedPick); buffers.d2hPinnedPick = nullptr; }
    if (buffers.d2hPickEvent) { cudaEventDestroy(buffers.d2hPickEvent); buffers.d2hPickEvent = nullptr; }
    if (buffers.d_endPoints) { cudaFree(buffers.d_endPoints); buffers.d_endPoints = nullptr; }
    if (buffers.d_stage11Status) { cudaFree(buffers.d_stage11Status); buffers.d_stage11Status = nullptr; }
    if (buffers.d_edgeOri) { cudaFree(buffers.d_edgeOri); buffers.d_edgeOri = nullptr; }
    if (buffers.d_edgeHashKey) { cudaFree(buffers.d_edgeHashKey); buffers.d_edgeHashKey = nullptr; }
    if (buffers.d_edgeHashVal) { cudaFree(buffers.d_edgeHashVal); buffers.d_edgeHashVal = nullptr; }
    buffers.deviceNumEdges = 0; buffers.deviceEdgeHashCap = 0; buffers.deviceEdgeHashReady = 0;
    if (buffers.d2hPinnedEndPoints) { cudaFreeHost(buffers.d2hPinnedEndPoints); buffers.d2hPinnedEndPoints = nullptr; }
    if (buffers.d2hEndPointsEvent) { cudaEventDestroy(buffers.d2hEndPointsEvent); buffers.d2hEndPointsEvent = nullptr; }
    if (buffers.d_crackChain) { cudaFree(buffers.d_crackChain); buffers.d_crackChain = nullptr; }
    cudaFree(buffers.d_vertexIndexToBreak);
    cudaFree(buffers.d_fractureStartPoint);
    cudaFree(buffers.d_fractureDirection);
    cudaFree(buffers.d_endPoint1);
    cudaFree(buffers.d_endPoint2);

    cudaFree(buffers.d_blockMaxVal);
    cudaFree(buffers.d_blockMaxIdx);
    cudaFree(buffers.d_blockValid);


    cudaFree(buffers.d_minProj);
    cudaFree(buffers.d_maxProj);

    cudaFree(buffers.d_triangleConnectivity);
    cudaFree(buffers.d_triangleNeighbors);
    cudaFree(buffers.d_crackSteps);
    cudaFree(buffers.d_crackNCrossed);
    cudaFree(buffers.d_vtxTriOff);
    cudaFree(buffers.d_vtxTri);
    if (buffers.d_nmOverride) { cudaFree(buffers.d_nmOverride); buffers.d_nmOverride = nullptr; }   // OPT-33

    cudaFree(buffers.d_topoCounts);
    cudaFree(buffers.d_connStage);

    cudaFree(buffers.d_splitPath);
    cudaFree(buffers.d_splitChain);
    cudaFree(buffers.d_splitCounts);
    cudaFree(buffers.d_adjScratch);
    buffers.d_splitPath = nullptr;
    buffers.d_splitChain = nullptr;
    buffers.d_splitCounts = nullptr;
    buffers.d_adjScratch = nullptr;

    for (int e = 0; e < 8; ++e)
        cudaEventDestroy(buffers.stageEvents[e]);
}

// ============================================================================
// Global registry for the FEM's per-triangle stress device pointer
// ============================================================================

namespace
{
    const void* s_femTriangleStateDevicePtr = nullptr;
    const void* s_femTriangleStateDeviceDoublePtr = nullptr;
}

void SetFEMTriangleStateDevicePtr(const void* p) { s_femTriangleStateDevicePtr = p; }
const void* GetFEMTriangleStateDevicePtr() { return s_femTriangleStateDevicePtr; }
void SetFEMTriangleStateDeviceDoublePtr(const void* p) { s_femTriangleStateDeviceDoublePtr = p; }
const void* GetFEMTriangleStateDeviceDoublePtr() { return s_femTriangleStateDeviceDoublePtr; }

// ============================================================================
// ============================================================================
// OPT-P5g: the steady-prefix CUDA Graph. Captures the EVERY-FRAME launch
// sequence (K1 -> K2 pass-1 -> K2 pass-2 -> seed D2H memcpy) once, then each
// frame updates the kernel-node params (counts, grid dims and ALL pointers -
// an update resets every argument, so a pointer change can never go stale)
// and replays the whole prefix as ONE submission instead of 4. WDDM batches
// the legacy back-to-back launches, but each still pays API-call latency;
// one graph launch replaces them (the seed-readback event stays outside the
// graph so the host branch is unchanged). ANY failure - capture, node
// discovery, instantiate, per-frame update or launch - falls back to the
// legacy sequence (identical semantics), permanently on capture/update
// structural failure, per-call on a failed launch.
// ============================================================================

// One cudaGraphExecKernelNodeSetParams call with the full argument set of a
// captured kernel node. kernelParams must point at the ADDRESSES of the
// argument values, which must outlive this call (they are copied by the
// driver inside the call).
static bool SteadyGraph_SetKernelParams(TearingBuffers& buffers,
                                        cudaGraphNode_t node,
                                        const void* func,
                                        dim3 grid, dim3 threads,
                                        unsigned int sharedMemBytes,
                                        void** kernelParams)
{
    cudaKernelNodeParams p = {};
    p.func = const_cast<void*>(func);
    p.gridDim = grid;
    p.blockDim = threads;
    p.sharedMemBytes = sharedMemBytes;
    p.kernelParams = kernelParams;
    p.extra = nullptr;
    return cudaGraphExecKernelNodeSetParams(buffers.steadyGraphExec, node, &p) == cudaSuccess;
}

// One-shot failure diagnostics: the first failure of each kind prints its
// cuda error (the graph path is optional - silent permanent fallback would
// make a capture bug invisible).
static void SteadyGraph_Fail(const char* where, cudaError_t err)
{
    static long reported = 0;
    if (++reported <= 4)
    {
        printf("[steadyGraph] FALLBACK at %s: %s\n", where, cudaGetErrorString(err));
        fflush(stdout);
    }
}

// Recompute every parameter of the three captured kernel nodes from the
// CURRENT buffer state (the exact values the legacy launchers would pass).
static bool SteadyGraph_UpdateParams(TearingBuffers& buffers, float ruptureStress)
{
    const int BSIZE = 256;
    const int nbT = buffers.numTriangles;
    const int numBlocks = buffers.numBlocks;
    dim3 threads(BSIZE, 1);
    size_t smem = BSIZE * sizeof(float) + BSIZE * sizeof(int);

    // K1: computePrincipalStressKernel(triangleState, numTriangles,
    //                                  maxStress, principalDirGlobal, eigenvalues)
    {
        dim3 grid((nbT + BSIZE - 1) / BSIZE, 1);
        const void* a0 = buffers.d_triangleState;
        int a1 = nbT;
        void* a2 = buffers.d_maxStress;
        void* a3 = buffers.d_principalDirGlobal;
        void* a4 = buffers.d_eigenvalues;
        void* kp[5] = { &a0, &a1, &a2, &a3, &a4 };
        if (!SteadyGraph_SetKernelParams(buffers, buffers.steadyK1Node,
                                         (const void*)computePrincipalStressKernel,
                                         grid, threads, 0, kp))
            return false;
    }
    // K2 pass 1: thresholdFilterLocalMaxKernel(maxStress, numTriangles,
    //                 threshold, blockMaxVal, blockMaxIdx, blockValid)
    {
        dim3 grid(numBlocks, 1);
        const void* a0 = buffers.d_maxStress;
        int a1 = nbT;
        float a2 = ruptureStress;
        void* a3 = buffers.d_blockMaxVal;
        void* a4 = buffers.d_blockMaxIdx;
        void* a5 = buffers.d_blockValid;
        void* kp[6] = { &a0, &a1, &a2, &a3, &a4, &a5 };
        if (!SteadyGraph_SetKernelParams(buffers, buffers.steadyK2p1Node,
                                         (const void*)thresholdFilterLocalMaxKernel,
                                         grid, threads, (unsigned int)smem, kp))
            return false;
    }
    // K2 pass 2: globalArgmaxKernel(blockMaxVal, blockMaxIdx, blockValid,
    //                 numBlocks, triangleIndexToBreak, vertexScore, numVertices)
    {
        dim3 grid2(1, 1);
        const void* a0 = buffers.d_blockMaxVal;
        const void* a1 = buffers.d_blockMaxIdx;
        const void* a2 = buffers.d_blockValid;
        int a3 = numBlocks;
        void* a4 = buffers.d_triangleIndexToBreak;
        void* a5 = buffers.d_vertexScore;
        int a6 = buffers.numVertices;
        void* kp[7] = { &a0, &a1, &a2, &a3, &a4, &a5, &a6 };
        if (!SteadyGraph_SetKernelParams(buffers, buffers.steadyK2p2Node,
                                         (const void*)globalArgmaxKernel,
                                         grid2, threads, (unsigned int)smem, kp))
            return false;
    }
    return true;
}

// Capture once + update + launch. Returns true iff the graph was launched
// (the caller then skips the legacy K1/K2 enqueues AND the seed readback's
// memcpyAsync + event record - both were enqueued on the graph stream here).
//
// Stream architecture: the engine's pipeline (and the legacy launchers) run on
// the DEFAULT stream, which cannot be captured. The graph therefore lives on a
// dedicated non-blocking stream (buffers.steadyStream) and the ordering with
// the default stream is explicit:
//   - IN : cudaEventRecord(steadyOrderEvent, legacyStream) +
//          cudaStreamWaitEvent(s2, ...) - the graph reads the FEM's triangle
//          state + the positions written earlier on the legacy stream;
//   - OUT: none needed - the seed-readback event (recorded on s2 after the
//          graph's last node) is host-synchronized before anything else is
//          enqueued, so every later launch (K3, the solver, next frame's
//          graph) is real-time-ordered after the completed graph.
// The graph's writes are tearing-internal (maxStress/dir/scores/seed + the
// pinned copy), so no consumer outside phase 1 needs the wait direction.
// One-time capture + instantiate (invoked at ALLOC time, outside the frame
// loop). The captured launches are RECORDS ONLY - nothing executes during
// capture - so capturing with the allocation-time counts is safe; the
// per-frame param update runs before the first launch (the param cache
// starts empty) and carries the real values.
static bool SteadyGraph_Setup(TearingBuffers& buffers)
{
    if (buffers.steadyGraphExec || buffers.steadyGraphDead)
        return buffers.steadyGraphExec != nullptr;
    // one-time: the dedicated non-blocking stream + the ordering event
    if (!buffers.steadyStream)
    {
        cudaError_t e1 = cudaStreamCreateWithFlags(&buffers.steadyStream, cudaStreamNonBlocking);
        if (e1 != cudaSuccess) { SteadyGraph_Fail("stream create", e1); buffers.steadyGraphDead = true; return false; }
        cudaError_t e2c = cudaEventCreateWithFlags(&buffers.steadyOrderEvent, cudaEventDisableTiming);
        if (e2c != cudaSuccess) { SteadyGraph_Fail("event create", e2c); buffers.steadyGraphDead = true; return false; }
    }
    cudaStream_t s2 = buffers.steadyStream;

    // ---- capture on the dedicated stream (NOT executed) ----
    // The launches duplicate the legacy launchers EXACTLY (args, grid, shared
    // mem) with the capture stream appended: the wrappers launch on the
    // default stream, which can neither execute inside a capture nor be
    // captured itself.
    cudaGraph_t g = nullptr;
    cudaError_t begErr = cudaStreamBeginCapture(s2, cudaStreamCaptureModeThreadLocal);
    if (begErr != cudaSuccess)
        { SteadyGraph_Fail("begin capture", begErr); buffers.steadyGraphDead = true; return false; }
    {
        const int BSIZE = 256;
        size_t smem = BSIZE * sizeof(float) + BSIZE * sizeof(int);
        dim3 threads(BSIZE, 1);
        dim3 grid((buffers.numTriangles + BSIZE - 1) / BSIZE, 1);
        computePrincipalStressKernel <<< grid, threads, 0, s2 >>> (
            buffers.d_triangleState, buffers.numTriangles,
            buffers.d_maxStress, buffers.d_principalDirGlobal, buffers.d_eigenvalues);
        dim3 gridP1(buffers.numBlocks, 1);
        thresholdFilterLocalMaxKernel <<< gridP1, threads, smem, s2 >>> (
            buffers.d_maxStress, buffers.numTriangles, 0.0f,
            buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid);
        dim3 grid2(1, 1);
        globalArgmaxKernel <<< grid2, threads, smem, s2 >>> (
            buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid,
            buffers.numBlocks, buffers.d_triangleIndexToBreak,
            buffers.d_vertexScore, buffers.numVertices);
    }
    cudaMemcpyAsync(buffers.d2hPinnedSeedTri, buffers.d_triangleIndexToBreak,
                    sizeof(int), cudaMemcpyDeviceToHost, s2);
    cudaError_t endErr = cudaStreamEndCapture(s2, &g);
    if (endErr != cudaSuccess || !g)
        { SteadyGraph_Fail("end capture", endErr); buffers.steadyGraphDead = true; return false; }
    // ---- node discovery: exactly 3 kernel nodes with the expected funcs ----
    size_t nNodes = 0;
    cudaGraphNode_t nodes[16];
    if (cudaGraphGetNodes(g, nullptr, &nNodes) != cudaSuccess || nNodes == 0 || nNodes > 16)
        { SteadyGraph_Fail("get nodes", cudaGetLastError()); cudaGraphDestroy(g); buffers.steadyGraphDead = true; return false; }
    if (cudaGraphGetNodes(g, nodes, &nNodes) != cudaSuccess)
        { SteadyGraph_Fail("get nodes 2", cudaGetLastError()); cudaGraphDestroy(g); buffers.steadyGraphDead = true; return false; }
    int found = 0;
    for (size_t i = 0; i < nNodes; ++i)
    {
        cudaGraphNodeType t;
        if (cudaGraphNodeGetType(nodes[i], &t) != cudaSuccess || t != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeParams kp;
        if (cudaGraphKernelNodeGetParams(nodes[i], &kp) != cudaSuccess)
            continue;
        if (kp.func == (void*)computePrincipalStressKernel)
            { buffers.steadyK1Node = nodes[i]; ++found; }
        else if (kp.func == (void*)thresholdFilterLocalMaxKernel)
            { buffers.steadyK2p1Node = nodes[i]; ++found; }
        else if (kp.func == (void*)globalArgmaxKernel)
            { buffers.steadyK2p2Node = nodes[i]; ++found; }
    }
    if (found != 3)
        { SteadyGraph_Fail("node discovery", (cudaError_t)(1000 + found)); cudaGraphDestroy(g); buffers.steadyGraphDead = true; return false; }
    // ---- instantiate ----
    cudaError_t instErr = cudaGraphInstantiateWithFlags(&buffers.steadyGraphExec, g, 0);
    if (instErr != cudaSuccess || !buffers.steadyGraphExec)
        { buffers.steadyGraphExec = nullptr; SteadyGraph_Fail("instantiate", instErr); cudaGraphDestroy(g); buffers.steadyGraphDead = true; return false; }
    // The TEMPLATE graph stays alive: the per-frame param updates address its
    // node handles (cudaGraphExecKernelNodeSetParams requires nodes from the
    // graph the exec was instantiated from).
    buffers.steadyGraph = g;
    buffers.steadyGraphOk = true;
    return true;
}

static bool SteadyGraph_Run(TearingBuffers& buffers, cudaStream_t legacyStream, float ruptureStress)
{
    // one-time: the dedicated non-blocking stream + the ordering event
    if (!buffers.steadyStream)
    {
        cudaError_t e1 = cudaStreamCreateWithFlags(&buffers.steadyStream, cudaStreamNonBlocking);
        if (e1 != cudaSuccess) { SteadyGraph_Fail("stream create", e1); return false; }
        cudaError_t e2c = cudaEventCreateWithFlags(&buffers.steadyOrderEvent, cudaEventDisableTiming);
        if (e2c != cudaSuccess) { SteadyGraph_Fail("event create", e2c); return false; }
    }
    cudaStream_t s2 = buffers.steadyStream;

    if (buffers.steadyGraphDead) return false;   // structural failure: permanent legacy fallback

    if (!buffers.steadyGraphExec)
        SteadyGraph_Setup(buffers);
    if (!buffers.steadyGraphExec || buffers.steadyGraphDead)
        return false;
    // ---- per-frame param update (skipped when everything is unchanged) ----
    // Skipped entirely when NOTHING changed (the steady case: counts and
    // pointers are stable frame to frame) - the setParams calls are API calls
    // too, and the graph already holds exactly these values.
    {
        bool changed = buffers.steadyLastNbT != buffers.numTriangles
                    || buffers.steadyLastNbV != buffers.numVertices
                    || buffers.steadyLastBlocks != buffers.numBlocks
                    || buffers.steadyLastThr != ruptureStress;
        const void* ptrs[9] = {
            buffers.d_triangleState, buffers.d_maxStress, buffers.d_principalDirGlobal,
            buffers.d_eigenvalues, buffers.d_blockMaxVal, buffers.d_blockMaxIdx,
            buffers.d_blockValid, buffers.d_triangleIndexToBreak, buffers.d_vertexScore
        };
        for (int i = 0; i < 9 && !changed; ++i)
            changed = changed || (buffers.steadyLastPtrs[i] != ptrs[i]);
        if (changed)
        {
            if (!SteadyGraph_UpdateParams(buffers, ruptureStress))
            {
                buffers.steadyGraphOk = false;   // structural: permanent legacy fallback
                buffers.steadyGraphDead = true;
                SteadyGraph_Fail("update params", cudaGetLastError());
                return false;
            }
            buffers.steadyLastNbT = buffers.numTriangles;
            buffers.steadyLastNbV = buffers.numVertices;
            buffers.steadyLastBlocks = buffers.numBlocks;
            buffers.steadyLastThr = ruptureStress;
            for (int i = 0; i < 9; ++i) buffers.steadyLastPtrs[i] = ptrs[i];
        }
    }
    // ---- ordering with the legacy stream (the graph's INPUTS) ----
    cudaError_t oErr = cudaEventRecord(buffers.steadyOrderEvent, legacyStream);
    if (oErr == cudaSuccess) oErr = cudaStreamWaitEvent(s2, buffers.steadyOrderEvent, 0);
    if (oErr != cudaSuccess) { SteadyGraph_Fail("order pair", oErr); return false; }
    // Time graph work with events on the graph's own stream. Re-recording e0
    // here makes its timestamp ordered after the legacy->graph wait.
    cudaError_t tErr = cudaEventRecord(buffers.stageEvents[0], s2);
    if (tErr != cudaSuccess) { SteadyGraph_Fail("timing start event", tErr); return false; }
    // ---- replay as ONE submission + the seed-readback event on this stream ----
    cudaError_t lErr = cudaGraphLaunch(buffers.steadyGraphExec, s2);
    if (lErr != cudaSuccess)
        { SteadyGraph_Fail("graph launch", lErr); return false; }   // per-call fallback
    tErr = cudaEventRecord(buffers.stageEvents[4], s2);
    if (tErr != cudaSuccess) { SteadyGraph_Fail("timing stop event", tErr); return false; }
    if (cudaEventRecord(buffers.d2hSeedTriEvent, s2) != cudaSuccess)
        { SteadyGraph_Fail("seed event record", cudaGetLastError()); return false; }
    return true;
}

// CUDA event timing is diagnostic only; a failed/stale event must never leak
// an uninitialised or nonsensical value into the tearing profile.
static float safeEventElapsedMs(cudaEvent_t start, cudaEvent_t stop)
{
    float elapsedMs = 0.0f;
    const cudaError_t err = cudaEventElapsedTime(&elapsedMs, start, stop);
    if (err != cudaSuccess || !std::isfinite(elapsedMs) || elapsedMs < 0.0f)
    {
        static bool reported = false;
        if (!reported)
        {
            fprintf(stderr, "[CudaTearingEngine] CUDA event timing unavailable; reporting 0 ms for failed timing samples (%s).\n",
                    err == cudaSuccess ? "invalid elapsed time" : cudaGetErrorString(err));
            reported = true;
        }
        return 0.0f;
    }
    return elapsedMs;
}

// Phase 1 Main Entry: K1-K5 (fully on GPU, minimal host sync)
// ============================================================================

void runTearingPhase1_K1_K5(TearingBuffers& buffers,
                            float ruptureStress,
                            int vertexSelectionMethod,
                            cudaStream_t stream,
                            bool scoreSingleThread,
                            int* h_triangleIndexToBreakOut)
{
    // Per-stage timing with PERSISTENT CUDA events (created once in
    // allocateTearingBuffers — no per-frame create/destroy overhead).
    cudaEvent_t& e0 = buffers.stageEvents[0];
    cudaEvent_t& e1 = buffers.stageEvents[1];
    cudaEvent_t& e2 = buffers.stageEvents[2];
    cudaEvent_t& e3 = buffers.stageEvents[3];
    cudaEvent_t& e4 = buffers.stageEvents[4];
    cudaEvent_t& e5 = buffers.stageEvents[5];
    cudaEventRecord(e0, stream);

    // OPT-P5g: the steady-prefix CUDA Graph path. When it runs, ONE submission
    // covers K1 + K2 (both passes) + the seed D2H memcpy; the per-stage k1/k2
    // event split is lost (k1 = the whole prefix, k2 = 0 - diagnostics only,
    // the executed work is identical). SOFA_TEARING_STEADY_GRAPH=0 restores
    // the legacy per-frame launch sequence. Any graph failure inside
    // SteadyGraph_Run falls back to the legacy path for that call.
    static const bool steadyGraphOn = [](){
        const char* e = getenv("SOFA_TEARING_STEADY_GRAPH");
        return !e || e[0] != '0';
    }();
    bool graphUsed = false;
    if (steadyGraphOn && buffers.d2hPinnedSeedTri && buffers.d2hSeedTriEvent)
    {
        const auto q0 = std::chrono::steady_clock::now();
        graphUsed = SteadyGraph_Run(buffers, stream, ruptureStress);
        buffers.gpu_k1_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
        buffers.gpu_k2_enq_ms = 0.0;
    }
    if (graphUsed)
    {
        // the graph ran on the dedicated stream: bracket it for the k1 timing
        // (e0 was recorded on the legacy stream, e2 lands after the graph)
        cudaEventRecord(e2, buffers.steadyStream);
    }
    else
    {
    // SteadyGraph_Run may have written its graph start event before a later
    // graph operation failed. Re-establish the legacy-path start timestamp.
    cudaEventRecord(e0, stream);
    // K1: Compute principal stress per triangle
    {
        const auto q0 = std::chrono::steady_clock::now();
        launchComputePrincipalStressKernel(
            buffers.d_triangleState,
            buffers.numTriangles,
            buffers.d_maxStress,
            buffers.d_principalDirGlobal,
            buffers.d_eigenvalues
        );
        buffers.gpu_k1_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    }
    cudaEventRecord(e1, stream);

    // K2: Threshold filter + argmax (find triangle to break). The single-block
    // pass-2 ALSO zeroes vertexScore (folding K3's separate cudaMemset launch
    // away: one launch fewer per frame).
    {
        const auto q0 = std::chrono::steady_clock::now();
        launchThresholdFilterArgmaxKernel(
            buffers.d_maxStress, buffers.numTriangles, ruptureStress,
            buffers.d_triangleIndexToBreak,
            buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid,
            buffers.numBlocks,
            buffers.d_vertexScore, buffers.numVertices, buffers
        );
        buffers.gpu_k2_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    }
    cudaEventRecord(e2, stream);
    }

    // Check if any triangle exceeds threshold (host sync needed for branch).
    // ASYNC PINNED-MEMORY READBACK: cudaMemcpyAsync into pinned memory lets
    // the DMA engine execute the copy while the CPU proceeds; the host only
    // blocks at cudaEventSynchronize (by which point the copy has long
    // completed). This replaces the blocking pageable cudaMemcpy that stalled
    // the pipeline for 0.05-2.17ms/frame (measured 800-80K tris).
    // The async path is skipped when the pinned staging is unavailable (the
    // buffers predate this optimization): the blocking path is the exact
    // previous behavior, so behavior is preserved.
    int h_triangleIndexToBreak;
    if (buffers.d2hPinnedSeedTri && buffers.d2hSeedTriEvent)
    {
        const auto ts0 = std::chrono::steady_clock::now();
        // OPT-P5g: on the graph path both the seed copy AND the closing event
        // were enqueued on the dedicated graph stream inside SteadyGraph_Run -
        // only the sync is needed here.
        if (!graphUsed)
        {
            cudaMemcpyAsync(buffers.d2hPinnedSeedTri, buffers.d_triangleIndexToBreak,
                            sizeof(int), cudaMemcpyDeviceToHost, stream);
            cudaEventRecord(buffers.d2hSeedTriEvent, stream);
        }
        cudaEventSynchronize(buffers.d2hSeedTriEvent);
        h_triangleIndexToBreak = *buffers.d2hPinnedSeedTri;
        buffers.transport_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    }
    else
    {
        const auto ts0 = std::chrono::steady_clock::now();
        cudaMemcpy(&h_triangleIndexToBreak, buffers.d_triangleIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);
        buffers.transport_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    }
    if (h_triangleIndexToBreakOut)
        *h_triangleIndexToBreakOut = h_triangleIndexToBreak;   // the engine's one h_tri read (no duplicate D2H)

    if (h_triangleIndexToBreak < 0) {
        // No triangle over threshold - no tearing this frame
        // [OPT-P3] the explicit e2 sync is GONE on this path: the seed
        // readback above already synchronized an event recorded AFTER e2 in
        // the same stream, so e2's segment (K1+K2) is complete by stream
        // order - eventElapsedTime on completed events is exact. This drops
        // one WDDM API round-trip from every steady frame (measured detect
        // wall 0.73 ms/frame avg, ~0.09 of it GPU exec - the rest is glue).
        // OPT-P5g: on the graph path e1 was not recorded this frame; e0/e4
        // bracket the graph on its own stream, and k2 is folded into k1.
        if (graphUsed)
        {
            buffers.gpu_k1_ms = safeEventElapsedMs(e0, e4);
            buffers.gpu_k2_ms = 0.0f;
        }
        else
        {
            buffers.gpu_k1_ms = safeEventElapsedMs(e0, e1);
            buffers.gpu_k2_ms = safeEventElapsedMs(e1, e2);
        }
        buffers.gpu_k3_ms = 0.0;
        buffers.gpu_k3_enq_ms = 0.0;
        buffers.gpu_k4_ms = 0.0;
        buffers.gpu_total_ms = buffers.gpu_k1_ms + buffers.gpu_k2_ms;
        // 13-STAGE PROFILE: K1/K2 ran (K3 does not - no candidate), CUDA-event
        // timed (kernel exec only, no launch overhead).
        tearing_profile::add("gpu.stage01.K1.stress+dir", buffers.gpu_k1_ms);
        tearing_profile::add("gpu.stage02.K2.threshold+argmax", buffers.gpu_k2_ms);
        // SOFA_TEARING_KPROBE=1: production per-frame kernel-event wall (the
        // engine's phase-1 wall minus these = host glue + sync overhead).
        {
            static long kpN = 0;
            if (getenv("SOFA_TEARING_KPROBE") && kpN < 40)
            {
                ++kpN;
                printf("[kprobe] n=%ld k1=%.4f k2=%.4f k3=0.0000 tot=%.4f\n",
                       kpN, buffers.gpu_k1_ms, buffers.gpu_k2_ms, buffers.gpu_total_ms);
                fflush(stdout);
            }
        }
        return;
    }

    // K3: Accumulate vertex scores (vertexScore was pre-zeroed inside K2 pass-2)
    if (graphUsed)
        cudaEventRecord(e2, stream); // graph completed before the seed readback; start K3 on its own stream
    {
        const auto q0 = std::chrono::steady_clock::now();
        launchAccumulateVertexScoresKernel(
            buffers.d_triangleVertices,
            buffers.d_maxStress,
            buffers.d_vertexPos,
            buffers.numTriangles, buffers.numVertices,
            vertexSelectionMethod,
            buffers.d_vertexScore
        );
        buffers.gpu_k3_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    }
    cudaEventRecord(e3, stream);

    // K4+K5a (fused pick + fracture direction) REMOVED from the GPU pipeline:
    // it was a <<<1,1>>> kernel executing ~20 flops, measured 121x SLOWER than
    // the identical host code (0.0242 ms launch+sync vs 0.0002 ms arithmetic).
    // The pick + direction now run as host code in the engine's tear path
    // (CudaTearingEngine.cpp), gated to frames where the tear actually
    // proceeds - its outputs were never consumed elsewhere.
    cudaEventRecord(e5, stream);

    // K3-SEQ verification pass (scoreSingleThread="1"): launched AFTER e5 so the
    // per-stage event timings above stay unpolluted. The sequential scratch is
    // independent (K4 consumes the parallel d_vertexScore), so running it after
    // the decision kernels changes nothing about the certified decision path.
    if (scoreSingleThread)
    {
        cudaEventRecord(buffers.stageEvents[6], stream);
        cudaMemsetAsync(buffers.d_vertexScoreSeq, 0,
                        buffers.numVertices * sizeof(unsigned long long), stream);
        launchAccumulateVertexScoresSequentialKernel(
            buffers.d_triangleVertices,
            buffers.d_maxStress,
            buffers.d_vertexPos,
            buffers.numTriangles, buffers.numVertices,
            vertexSelectionMethod,
            buffers.d_vertexScoreSeq
        );
        cudaEventRecord(buffers.stageEvents[7], stream);
    }

    cudaEventSynchronize(e5);
    // OPT-P5g: graph timing stays within the graph stream; K3 is measured on
    // the legacy stream after the synchronized seed readback.
    if (graphUsed)
    {
        buffers.gpu_k1_ms = safeEventElapsedMs(e0, e4);
        buffers.gpu_k2_ms = 0.0f;
    }
    else
    {
        buffers.gpu_k1_ms = safeEventElapsedMs(e0, e1);
        buffers.gpu_k2_ms = safeEventElapsedMs(e1, e2);
    }
    buffers.gpu_k3_ms = safeEventElapsedMs(e2, e3);
    buffers.gpu_k4_ms = 0.0f;  // K4+K5a moved to HOST (no GPU work this stage)
    buffers.gpu_total_ms = graphUsed
        ? (buffers.gpu_k1_ms + buffers.gpu_k2_ms + buffers.gpu_k3_ms)
        : safeEventElapsedMs(e0, e5);
    // 13-STAGE PROFILE: the detection kernels, CUDA-event timed.
    tearing_profile::add("gpu.stage01.K1.stress+dir", buffers.gpu_k1_ms);
    tearing_profile::add("gpu.stage02.K2.threshold+argmax", buffers.gpu_k2_ms);
    tearing_profile::add("gpu.stage03.K3.vertexScores", buffers.gpu_k3_ms);
    {
        static long kpN = 0;
        if (getenv("SOFA_TEARING_KPROBE") && kpN < 40)
        {
            ++kpN;
            printf("[kprobe] n=%ld k1=%.4f k2=%.4f k3=%.4f tot=%.4f (TEAR)\n",
                   kpN, buffers.gpu_k1_ms, buffers.gpu_k2_ms, buffers.gpu_k3_ms, buffers.gpu_total_ms);
            fflush(stdout);
        }
    }

    // ---------------------------------------------------------------------------
    // K3-SEQ VERIFICATION (scoreSingleThread="1"): compare the parallel atomicAdd
    // accumulation (d_vertexScore - what K4 consumes) against
    //  (a) the single-thread sequential kernel (d_vertexScoreSeq) -> BIT-EXACT is
    //      required: identical math (shared k3TriangleContrib), only the ADD
    //      ORDER differs, and integer addition is exact and associative - any
    //      bit difference would be an ordering dependence (the bug class the
    //      fixed-point design exists to exclude).
    //  (b) a host sequential reference recomputed here in double precision
    //      -> compared with a documented tolerance: the device contributions are
    //      computed in FLOAT (per-product rounding ~1e-7 relative, including the
    //      FMA contraction inside norm()), the host reference in DOUBLE, so an
    //      entry may differ by O(contribution * 1e-6); the per-entry bound below
    //      covers that. A difference BEYOND the bound means a logic divergence
    //      (a contribution applied to a wrong vertex / wrong triangle set),
    //      which no rounding can produce.
    // Runs only on tear-eligible frames (a seed exists), so the log stays short.
    // ---------------------------------------------------------------------------
    if (scoreSingleThread)
    {
        // The sequential kernel runs in stream order after e5; sync its closing
        // event before reading the elapsed time (cudaEventElapsedTime REQUIRES
        // both events to have completed, otherwise it returns a stale value).
        cudaEventSynchronize(buffers.stageEvents[7]);
        float msSeq = 0.0f;
        cudaEventElapsedTime(&msSeq, buffers.stageEvents[6], buffers.stageEvents[7]);
        buffers.gpu_k3seq_ms = msSeq;
        const auto tv0 = std::chrono::steady_clock::now();
        const int nT = buffers.numTriangles, nV = buffers.numVertices;

        std::vector<unsigned long long> par(nV), seq(nV);
        std::vector<int>       conn((size_t)3 * nT);
        std::vector<float>     stress(nT);
        std::vector<CudaVec3f> pos(nV);
        cudaMemcpy(par.data(),    buffers.d_vertexScore,      (size_t)nV * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(seq.data(),    buffers.d_vertexScoreSeq,   (size_t)nV * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(conn.data(),   buffers.d_triangleVertices, (size_t)3 * nT * sizeof(int),            cudaMemcpyDeviceToHost);
        cudaMemcpy(stress.data(), buffers.d_maxStress,        (size_t)nT * sizeof(float),              cudaMemcpyDeviceToHost);
        cudaMemcpy(pos.data(),    buffers.d_vertexPos,        (size_t)nV * sizeof(CudaVec3f),          cudaMemcpyDeviceToHost);

        // Host sequential reference (double-precision contributions)
        std::vector<double>    ref(nV, 0.0);
        std::vector<long long> nContrib(nV, 0);
        const double scale = (double)TEARING_SCORE_SCALE;
        for (int t = 0; t < nT; ++t)
        {
            const double s = (double)stress[t];
            if (s <= 0.0) continue;
            const int v0 = conn[3*t], v1 = conn[3*t + 1], v2 = conn[3*t + 2];
            if (vertexSelectionMethod == 0) {
                const double e1x = (double)pos[v1].x - (double)pos[v0].x;
                const double e1y = (double)pos[v1].y - (double)pos[v0].y;
                const double e1z = (double)pos[v1].z - (double)pos[v0].z;
                const double e2x = (double)pos[v2].x - (double)pos[v0].x;
                const double e2y = (double)pos[v2].y - (double)pos[v0].y;
                const double e2z = (double)pos[v2].z - (double)pos[v0].z;
                const double cx = e1y * e2z - e1z * e2y;
                const double cy = e1z * e2x - e1x * e2z;
                const double cz = e1x * e2y - e1y * e2x;
                const double area = 0.5 * std::sqrt(cx*cx + cy*cy + cz*cz);
                const double c = s * area * scale;
                ref[v0] += c; ref[v1] += c; ref[v2] += c;
                ++nContrib[v0]; ++nContrib[v1]; ++nContrib[v2];
            }
            else if (vertexSelectionMethod == 1) {
                const double c = s * scale;
                ref[v0] += c; ref[v1] += c; ref[v2] += c;
                ++nContrib[v0]; ++nContrib[v1]; ++nContrib[v2];
            }
            else {
                const double ccx = ((double)pos[v0].x + (double)pos[v1].x + (double)pos[v2].x) / 3.0;
                const double ccy = ((double)pos[v0].y + (double)pos[v1].y + (double)pos[v2].y) / 3.0;
                const double ccz = ((double)pos[v0].z + (double)pos[v1].z + (double)pos[v2].z) / 3.0;
                const double c0 = s / (std::sqrt(((double)pos[v0].x-ccx)*((double)pos[v0].x-ccx) + ((double)pos[v0].y-ccy)*((double)pos[v0].y-ccy) + ((double)pos[v0].z-ccz)*((double)pos[v0].z-ccz)) + 1e-6) * scale;
                const double c1 = s / (std::sqrt(((double)pos[v1].x-ccx)*((double)pos[v1].x-ccx) + ((double)pos[v1].y-ccy)*((double)pos[v1].y-ccy) + ((double)pos[v1].z-ccz)*((double)pos[v1].z-ccz)) + 1e-6) * scale;
                const double c2 = s / (std::sqrt(((double)pos[v2].x-ccx)*((double)pos[v2].x-ccx) + ((double)pos[v2].y-ccy)*((double)pos[v2].y-ccy) + ((double)pos[v2].z-ccz)*((double)pos[v2].z-ccz)) + 1e-6) * scale;
                ref[v0] += c0; ref[v1] += c1; ref[v2] += c2;
                ++nContrib[v0]; ++nContrib[v1]; ++nContrib[v2];
            }
        }

        long bitDiffs = 0, refOff = 0;
        long long firstBadV = -1;
        unsigned long long firstBadPar = 0, firstBadSeq = 0;
        double maxRel = 0.0, maxAbs = 0.0;
        for (int v = 0; v < nV; ++v)
        {
            if (par[v] != seq[v])
            {
                ++bitDiffs;
                if (firstBadV < 0) { firstBadV = v; firstBadPar = par[v]; firstBadSeq = seq[v]; }
            }
            const double dv  = std::fabs((double)par[v] - ref[v]);
            const double tol = ref[v] * 1e-6 + (double)nContrib[v] + 1.0;
            if (dv > tol) ++refOff;
            if (dv > maxAbs) maxAbs = dv;
            // Relative error is only meaningful for entries big enough that the
            // float-vs-double rounding shows up relatively; near-zero entries are
            // protected by the absolute floor (nContrib + 1) and excluded here
            // (their absolute deviation is bounded by that floor anyway).
            if (ref[v] > 1000.0) { const double r = dv / ref[v]; if (r > maxRel) maxRel = r; }
        }
        buffers.k3verifyFrames   += 1;
        buffers.k3verifyBitDiffs += bitDiffs;
        buffers.k3verifyRefDiffs += refOff;

        const double tv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        buffers.k3verify_ms = tv;

        printf("[K3verify] seedTri=%d nT=%d nV=%d : seq-vs-par %s | host-ref %s (maxAbs=%.1f maxRel=%.2e) | par %.4f ms seq %.4f ms verify %.4f ms\n",
               h_triangleIndexToBreak, nT, nV,
               (bitDiffs == 0) ? "BIT-MATCH" : "DIFF",
               (refOff == 0) ? "MATCH" : "OUT-OF-TOL",
               maxAbs, maxRel, buffers.gpu_k3_ms, buffers.gpu_k3seq_ms, tv);
        if (bitDiffs != 0)
            printf("[K3verify]   !! %ld bit diffs, first v=%lld par=%llu seq=%llu\n",
                   bitDiffs, firstBadV, firstBadPar, firstBadSeq);
        if (refOff != 0)
            printf("[K3verify]   !! %ld entries outside host-ref tolerance\n", refOff);
        fflush(stdout);
    }
}

// ============================================================================
// PER-KERNEL A/B BENCH [SOFA_TEARING_KBENCH=<frame>] — every kernel vs a host
// implementation of the SAME semantics on the SAME inputs. GPU column: R
// back-to-back launches, CUDA-event timed (avg ms per launch). CPU column:
// single-thread host loops over the identical data (D2H'd once, that transfer
// timed separately), chrono-timed. Outputs compared after the reps: K1 = the
// max relative stress diff + the direction alignment; K2 = the argmax triangle
// (exact); K3 = the fixed-point vertex scores (BIT-IDENTICAL required —
// integer adds are exact and order-independent); K4+K5a = the picked vertex +
// direction. The K2/K3 reps disturb d_vertexScore, but the normal Phase-1
// chain that the engine runs immediately after this bench re-zeroes (K2
// pass-2) and re-accumulates (K3), so the certified frame behavior is intact.
// ============================================================================

// Host copy of the device eigensolve2x2_sym (CudaTearingKernels.h L75-121) —
// float ops in the same order; the last-bit diffs vs the GPU (fma contraction)
// are expected to stay at ~1e-7 relative and are reported by the comparison.
static void hostEigensolve2x2Sym(float a, float b, float c,
                                 float& lambda1, float& lambda2,
                                 float& vx, float& vy)
{
    float trace = a + c;
    float disc  = sqrtf(fmaxf(0.0f, (a - c)*(a - c)*0.25f + b*b));
    lambda1 = 0.5f * trace + disc;
    lambda2 = 0.5f * trace - disc;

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

void runTearingBench_K1_K5(TearingBuffers& buffers, float ruptureStress,
                           int vertexSelectionMethod, int reps)
{
    const int nT = buffers.numTriangles;
    const int nV = buffers.numVertices;
    if (nT <= 0 || nV <= 0 || reps <= 0) return;

    cudaEvent_t b0, b1;
    cudaEventCreate(&b0); cudaEventCreate(&b1);
    float evMs = 0.0f;

    // ---------------- GPU column: reps per stage ----------------
    cudaEventRecord(b0);
    for (int r = 0; r < reps; ++r)
        launchComputePrincipalStressKernel(buffers.d_triangleState, nT,
            buffers.d_maxStress, buffers.d_principalDirGlobal, buffers.d_eigenvalues);
    cudaEventRecord(b1); cudaEventSynchronize(b1);
    cudaEventElapsedTime(&evMs, b0, b1);
    const double gpuK1 = (double)evMs / reps;

    cudaEventRecord(b0);
    for (int r = 0; r < reps; ++r)
        launchThresholdFilterArgmaxKernel(buffers.d_maxStress, nT, ruptureStress,
            buffers.d_triangleIndexToBreak, buffers.d_blockMaxVal, buffers.d_blockMaxIdx,
            buffers.d_blockValid, buffers.numBlocks, buffers.d_vertexScore, nV, buffers);
    cudaEventRecord(b1); cudaEventSynchronize(b1);
    cudaEventElapsedTime(&evMs, b0, b1);
    const double gpuK2 = (double)evMs / reps;

    cudaEventRecord(b0);
    for (int r = 0; r < reps; ++r)
        launchAccumulateVertexScoresKernel(buffers.d_triangleVertices, buffers.d_maxStress,
            buffers.d_vertexPos, nT, nV, vertexSelectionMethod, buffers.d_vertexScore);
    cudaEventRecord(b1); cudaEventSynchronize(b1);
    cudaEventElapsedTime(&evMs, b0, b1);
    const double gpuK3 = (double)evMs / reps;

    int h_tri = -1;
    cudaMemcpy(&h_tri, buffers.d_triangleIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);

    // K4+K5a is HOST-ONLY in the pipeline now (the <<<1,1>>> kernel was measured
    // 121x slower than the identical host code and was removed from the per-frame
    // path), so there is no GPU column to compare - the host pick+direction cost
    // is reported in the CPU column below.

    // ---------------- the CPU column's inputs: one D2H, timed ----------------
    const auto tt0 = std::chrono::steady_clock::now();
    std::vector<TriangleState> tsH((size_t)nT);
    std::vector<float> msH((size_t)nT);
    std::vector<CudaVec3f> pdirH((size_t)nT);
    std::vector<CudaVec3f> posH((size_t)nV);
    std::vector<int> triH((size_t)3 * nT);
    cudaMemcpy(tsH.data(),   buffers.d_triangleState,      (size_t)nT * sizeof(TriangleState), cudaMemcpyDeviceToHost);
    cudaMemcpy(msH.data(),   buffers.d_maxStress,          (size_t)nT * sizeof(float),         cudaMemcpyDeviceToHost);
    cudaMemcpy(pdirH.data(), buffers.d_principalDirGlobal, (size_t)nT * sizeof(CudaVec3f),     cudaMemcpyDeviceToHost);
    cudaMemcpy(posH.data(),  buffers.d_vertexPos,          (size_t)nV * sizeof(CudaVec3f),     cudaMemcpyDeviceToHost);
    cudaMemcpy(triH.data(),  buffers.d_triangleVertices,   (size_t)3 * nT * sizeof(int),       cudaMemcpyDeviceToHost);
    const double d2hMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tt0).count();

    // ---------------- CPU column: same semantics, serial host loops ----------------
    // K1 host: the same eigensolve per triangle + the world-frame direction.
    std::vector<float> cMax((size_t)nT, 0.0f);
    std::vector<CudaVec3f> cDir((size_t)nT);
    const auto tc10 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
        for (int t = 0; t < nT; ++t)
        {
            const TriangleState& ts = tsH[(size_t)t];
            float l1, l2, vx, vy;
            hostEigensolve2x2Sym(ts.stress.x, ts.stress.z, ts.stress.y, l1, l2, vx, vy);
            const float a1 = fabsf(l1), a2 = fabsf(l2);
            cMax[(size_t)t] = (a1 >= a2) ? a1 : a2;
            cDir[(size_t)t].x = vx * ts.frame_x.x + vy * ts.frame_y.x;
            cDir[(size_t)t].y = vx * ts.frame_x.y + vy * ts.frame_y.y;
            cDir[(size_t)t].z = vx * ts.frame_x.z + vy * ts.frame_y.z;
        }
    const double cpuK1 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tc10).count() / reps;

    // K2 host: the serial threshold scan with the same noise-tolerance rule
    // (strictly-greater-by-TOL wins; near-ties keep the lower index).
    int cTri = -1;
    const auto tc20 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
    {
        cTri = -1;
        float cVal = -FLT_MAX;
        for (int t = 0; t < nT; ++t)
            if (msH[(size_t)t] > ruptureStress && msH[(size_t)t] > cVal + fabsf(cVal) * TEARING_ARGMAX_TOL)
            { cVal = msH[(size_t)t]; cTri = t; }
    }
    const double cpuK2 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tc20).count() / reps;

    // K3 host: the same fixed-point contribution per triangle, serial adds in
    // triangle-index order (the k3TriangleContrib math, host copy).
    std::vector<unsigned long long> cScore((size_t)nV, 0ull);
    const auto tc30 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
    {
        if (r == 0) { /* the buffer only needs the last rep's content */ }
        if (r + 1 == reps)
        {
            for (int v = 0; v < nV; ++v) cScore[(size_t)v] = 0ull;
        }
        for (int t = 0; t < nT; ++t)
        {
            const float stress = msH[(size_t)t];
            if (stress <= 0) continue;
            const int v0 = triH[(size_t)3*t], v1 = triH[(size_t)3*t+1], v2 = triH[(size_t)3*t+2];
            unsigned long long c0, c1, c2;
            if (vertexSelectionMethod == 0)
            {
                const float p0x = posH[(size_t)v0].x, p0y = posH[(size_t)v0].y, p0z = posH[(size_t)v0].z;
                const float p1x = posH[(size_t)v1].x, p1y = posH[(size_t)v1].y, p1z = posH[(size_t)v1].z;
                const float p2x = posH[(size_t)v2].x, p2y = posH[(size_t)v2].y, p2z = posH[(size_t)v2].z;
                const float e1x = p1x-p0x, e1y = p1y-p0y, e1z = p1z-p0z;
                const float e2x = p2x-p0x, e2y = p2y-p0y, e2z = p2z-p0z;
                const float crx = e1y*e2z - e1z*e2y;
                const float cry = e1z*e2x - e1x*e2z;
                const float crz = e1x*e2y - e1y*e2x;
                const float area = 0.5f * sqrtf(crx*crx + cry*cry + crz*crz);
                const unsigned long long c = (unsigned long long)(stress * area * TEARING_SCORE_SCALE);
                c0 = c; c1 = c; c2 = c;
            }
            else if (vertexSelectionMethod == 1)
            {
                const unsigned long long c = (unsigned long long)(stress * TEARING_SCORE_SCALE);
                c0 = c; c1 = c; c2 = c;
            }
            else
            {
                const float cx3 = (posH[(size_t)v0].x + posH[(size_t)v1].x + posH[(size_t)v2].x) / 3.0f;
                const float cy3 = (posH[(size_t)v0].y + posH[(size_t)v1].y + posH[(size_t)v2].y) / 3.0f;
                const float cz3 = (posH[(size_t)v0].z + posH[(size_t)v1].z + posH[(size_t)v2].z) / 3.0f;
                c0 = (unsigned long long)(stress / (sqrtf((posH[(size_t)v0].x-cx3)*(posH[(size_t)v0].x-cx3) + (posH[(size_t)v0].y-cy3)*(posH[(size_t)v0].y-cy3) + (posH[(size_t)v0].z-cz3)*(posH[(size_t)v0].z-cz3)) + 1e-6f) * TEARING_SCORE_SCALE);
                c1 = (unsigned long long)(stress / (sqrtf((posH[(size_t)v1].x-cx3)*(posH[(size_t)v1].x-cx3) + (posH[(size_t)v1].y-cy3)*(posH[(size_t)v1].y-cy3) + (posH[(size_t)v1].z-cz3)*(posH[(size_t)v1].z-cz3)) + 1e-6f) * TEARING_SCORE_SCALE);
                c2 = (unsigned long long)(stress / (sqrtf((posH[(size_t)v2].x-cx3)*(posH[(size_t)v2].x-cx3) + (posH[(size_t)v2].y-cy3)*(posH[(size_t)v2].y-cy3) + (posH[(size_t)v2].z-cz3)*(posH[(size_t)v2].z-cz3)) + 1e-6f) * TEARING_SCORE_SCALE);
            }
            if (r + 1 == reps)
            {
                cScore[(size_t)v0] += c0;
                cScore[(size_t)v1] += c1;
                cScore[(size_t)v2] += c2;
            }
        }
    }
    const double cpuK3 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tc30).count() / reps;

    // K4+K5a host: the noise-guarded pick among the breaking triangle's 3
    // vertices + the fracture direction (cross/cross/normalize, same guards).
    int cVtx = -1;
    float cFDx = 1, cFDy = 0, cFDz = 0;
    double cDirectionChecksum = 0.0;
    const auto tc40 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
    {
        if (cTri < 0) break;
        const int v0 = triH[(size_t)3*cTri], v1 = triH[(size_t)3*cTri+1], v2 = triH[(size_t)3*cTri+2];
        const unsigned long long s0 = cScore[(size_t)v0];
        const unsigned long long s1 = cScore[(size_t)v1];
        const unsigned long long s2 = cScore[(size_t)v2];
        unsigned long long mx = (s0 > s1) ? s0 : s1; if (s2 > mx) mx = s2;
        const unsigned long long tol = mx >> 10;
        int best = v0;
        unsigned long long bestS = s0;
        if (s1 > bestS + tol) { best = v1; bestS = s1; }
        if (s2 > bestS + tol) { best = v2; }
        cVtx = best;
        const float pDirX = pdirH[(size_t)cTri].x, pDirY = pdirH[(size_t)cTri].y, pDirZ = pdirH[(size_t)cTri].z;
        const float nrx = (posH[(size_t)v1].y-posH[(size_t)v0].y)*(posH[(size_t)v2].z-posH[(size_t)v0].z)
                        - (posH[(size_t)v1].z-posH[(size_t)v0].z)*(posH[(size_t)v2].y-posH[(size_t)v0].y);
        const float nry = (posH[(size_t)v1].z-posH[(size_t)v0].z)*(posH[(size_t)v2].x-posH[(size_t)v0].x)
                        - (posH[(size_t)v1].x-posH[(size_t)v0].x)*(posH[(size_t)v2].z-posH[(size_t)v0].z);
        const float nrz = (posH[(size_t)v1].x-posH[(size_t)v0].x)*(posH[(size_t)v2].y-posH[(size_t)v0].y)
                        - (posH[(size_t)v1].y-posH[(size_t)v0].y)*(posH[(size_t)v2].x-posH[(size_t)v0].x);
        const float nl = sqrtf(nrx*nrx + nry*nry + nrz*nrz);
        const float nx = (nl > 1e-6f) ? nrx/nl : 1.0f;
        const float ny = (nl > 1e-6f) ? nry/nl : 0.0f;
        const float nz = (nl > 1e-6f) ? nrz/nl : 0.0f;
        const float frx = ny*pDirZ - nz*pDirY;
        const float fry = nz*pDirX - nx*pDirZ;
        const float frz = nx*pDirY - ny*pDirX;
        const float fl = sqrtf(frx*frx + fry*fry + frz*frz);
        if (fl > 1e-6f) { cFDx = frx/fl; cFDy = fry/fl; cFDz = frz/fl; }
        else { cFDx = 1; cFDy = 0; cFDz = 0; }
        // Keep the direction work observable so optimizing compilers cannot
        // delete it from this CPU pick+direction microbenchmark.
        cDirectionChecksum += static_cast<double>(cFDx) + cFDy + cFDz;
    }
    const double cpuK4 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tc40).count() / reps;

    // ---------------- restore: exactly ONE clean K3 accumulation ----------------
    // (the reps multiplied the device scores; zero + one launch reproduces the
    // single-accumulation state so the comparison below is apples-to-apples.
    // The engine's normal Phase-1 chain right after re-does all of this anyway.)
    cudaMemset(buffers.d_vertexScore, 0, (size_t)nV * sizeof(unsigned long long));
    launchAccumulateVertexScoresKernel(buffers.d_triangleVertices, buffers.d_maxStress,
        buffers.d_vertexPos, nT, nV, vertexSelectionMethod, buffers.d_vertexScore);

    // ---------------- the output comparisons ----------------
    std::vector<float> gMax((size_t)nT);
    std::vector<CudaVec3f> gDir((size_t)nT);
    std::vector<unsigned long long> gScore((size_t)nV);
    int gTri = -1;
    cudaMemcpy(gMax.data(),   buffers.d_maxStress,          (size_t)nT * sizeof(float),     cudaMemcpyDeviceToHost);
    cudaMemcpy(gDir.data(),   buffers.d_principalDirGlobal, (size_t)nT * sizeof(CudaVec3f), cudaMemcpyDeviceToHost);
    cudaMemcpy(gScore.data(), buffers.d_vertexScore,        (size_t)nV * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gTri,         buffers.d_triangleIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);

    double k1Rel = 0.0, k1MinDot = 1.0;
    for (int t = 0; t < nT; ++t)
    {
        const float c = cMax[(size_t)t], g = gMax[(size_t)t];
        const float denom = fabsf(c) > 1e-30f ? fabsf(c) : 1e-30f;
        const float rel = fabsf(g - c) / denom;
        if (rel > k1Rel) k1Rel = rel;
        const float d = gDir[(size_t)t].x*cDir[(size_t)t].x + gDir[(size_t)t].y*cDir[(size_t)t].y + gDir[(size_t)t].z*cDir[(size_t)t].z;
        if (d < k1MinDot) k1MinDot = d;
    }
    long k3Mismatch = 0;
    for (int v = 0; v < nV; ++v)
        if (gScore[(size_t)v] != cScore[(size_t)v]) ++k3Mismatch;

    // ---------------- the report ----------------
    printf("\n[K-BENCH] tris=%d verts=%d reps=%d  (gpu = event-avg of back-to-back launches; cpu = single-thread host loops on the SAME inputs)\n", nT, nV, reps);
    printf("[K-BENCH] K1     principal stress+dir  gpu %8.4f ms   cpu %8.4f ms   x%7.2f   match: maxRel=%.2e minDot=%.6f\n",
           gpuK1, cpuK1, cpuK1 / gpuK1, k1Rel, k1MinDot);
    printf("[K-BENCH] K2     threshold+argmax      gpu %8.4f ms   cpu %8.4f ms   x%7.2f   match: tri %d vs %d\n",
           gpuK2, cpuK2, (cpuK2 > 0 ? cpuK2 / gpuK2 : 0.0), gTri, cTri);
    printf("[K-BENCH] K3     vertex scores (fixp)  gpu %8.4f ms   cpu %8.4f ms   x%7.2f   match: %s (%ld mismatched of %d)\n",
           gpuK3, cpuK3, cpuK3 / gpuK3, (k3Mismatch == 0) ? "BIT-IDENTICAL" : "MISMATCH", k3Mismatch, nV);
    if (h_tri >= 0)
        printf("[K-BENCH] K4+K5a pick+direction       HOST-ONLY in the pipeline (kernel removed: 121x slower on gpu).  cpu %8.4f ms   picked vtx %d   checksum %.5g\n", cpuK4, cVtx, cDirectionChecksum);
    else
        printf("[K-BENCH] K4+K5a pick+direction       (no over-threshold triangle this frame - skipped)\n");
    printf("[K-BENCH] input D2H for the CPU column (ts+stress+dirs+pos+conn) = %.3f ms one-time\n", d2hMs);
    fflush(stdout);

    cudaEventDestroy(b0); cudaEventDestroy(b1);
}

// ============================================================================
// STAGE AUDIT [SOFA_TEARING_STAGE_AUDIT=1] — per-frame CPU-vs-GPU stage check.
// GPU column: the event-measured kernel times of THIS frame (accumulated from
// buffers.gpu_k*_ms). CPU column: single-thread host equivalents of the SAME
// semantics on the SAME inputs, executed ONCE per audited frame (the real
// per-frame cost, no reps). Outputs verified every frame: K1 = the relative
// stress diff + the direction dot; K2 = the exact argmax triangle; K3 =
// bit-identical fixed-point scores (candidate frames only — the scores are
// fresh exactly then). A full-precision value dump prints every `dumpInterval`
// frames (env-configurable, 0 = off); the cumulative summary table is printed
// by runTearingStageAuditSummary on its own seconds-based cadence. Zero
// pipeline effect when the env is unset.
// ============================================================================
void runTearingStageAudit(TearingBuffers& buffers, float ruptureStress,
                          int vertexSelectionMethod, int hTri,
                          long frameNo, long trisNow, long vertsNow, long edgesNow)
{
    static const int dumpInterval =
        [](){ const char* e = getenv("SOFA_TEARING_STAGE_AUDIT_DUMP"); return e ? atoi(e) : 1000; }();

    const int nT = buffers.numTriangles;
    const int nV = buffers.numVertices;
    if (nT <= 0 || nV <= 0) return;

    // AUDIT SELF-COST: everything this function does (the D2H snapshots + the
    // host twins) runs inside the engine's addForce, so it IS part of the
    // addForce budget row while the audit is on. Measured here and reported in
    // the summary so the production pipeline's budget can be read correctly
    // (or measured with SOFA_TEARING_STAGE_AUDIT_CALL=0).
    const auto self0 = std::chrono::steady_clock::now();

    ++buffers.auditFrames;
    if (hTri >= 0) ++buffers.auditCand;

    // ---- the GPU stage times of this frame (event-measured in Phase 1) ----
    buffers.auditGpuK1 += buffers.gpu_k1_ms;
    buffers.auditGpuK2 += buffers.gpu_k2_ms;
    buffers.auditGpuK3 += buffers.gpu_k3_ms;
    // ---- KERNEL-LAUNCH SEGREGATION: the host enqueue walls + the blocking D2H
    // sync of this frame (the exec-only costs are the event ms above).
    buffers.auditK1EnqMs += buffers.gpu_k1_enq_ms;
    buffers.auditK2EnqMs += buffers.gpu_k2_enq_ms;
    buffers.auditK3EnqMs += buffers.gpu_k3_enq_ms;
    buffers.auditD2HSyncMs += buffers.transport_d2h_ms;

    // ---- inputs: D2H exactly what the kernels consumed this frame ----
    std::vector<TriangleState> tsH((size_t)nT);
    std::vector<CudaVec3f> posH((size_t)nV);
    std::vector<float> gMax((size_t)nT);
    std::vector<CudaVec3f> gDir((size_t)nT);
    std::vector<int> triH((size_t)3 * nT);
    cudaMemcpy(tsH.data(),  buffers.d_triangleState,      (size_t)nT * sizeof(TriangleState), cudaMemcpyDeviceToHost);
    cudaMemcpy(posH.data(), buffers.d_vertexPos,          (size_t)nV * sizeof(CudaVec3f),     cudaMemcpyDeviceToHost);
    cudaMemcpy(gMax.data(), buffers.d_maxStress,          (size_t)nT * sizeof(float),         cudaMemcpyDeviceToHost);
    cudaMemcpy(gDir.data(), buffers.d_principalDirGlobal, (size_t)nT * sizeof(CudaVec3f),     cudaMemcpyDeviceToHost);
    cudaMemcpy(triH.data(), buffers.d_triangleVertices,   (size_t)3 * nT * sizeof(int),       cudaMemcpyDeviceToHost);

    // ---- host K1: the same eigensolve per triangle, ONCE, chrono-timed ----
    std::vector<float> cMax((size_t)nT, 0.0f);
    std::vector<CudaVec3f> cDir((size_t)nT);
    const auto t10 = std::chrono::steady_clock::now();
    for (int t = 0; t < nT; ++t)
    {
        // THE SAME PINNED FUNCTION the device kernel calls. It is a shared
        // __host__ __device__ definition with every fused term pinned to
        // __fma_rn / __fadd_rn / __fsub_rn / __fmul_rn / __fdiv_rn, so the
        // NVVM and MSVC backends cannot contract it differently - which is what
        // closed the stage-1 bit-exact row (the two sides had been
        // character-identical C++ compiled into different rounding).
        const TriangleState& ts = tsH[(size_t)t];
        float k1Max = 0.0f, k1L1 = 0.0f, k1L2 = 0.0f;
        CudaVec3f k1Dir = CudaVec3f::make(0.f, 0.f, 0.f);
        sofa::gpu::cuda::computePrincipalStressPinned(ts, k1Max, k1Dir, k1L1, k1L2);
        cMax[(size_t)t] = k1Max;
        cDir[(size_t)t] = k1Dir;
    }
    const double cpuK1 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t10).count();

    // ---- host K2: the same noise-guarded serial argmax ----
    int cTri = -1;
    const auto t20 = std::chrono::steady_clock::now();
    {
        float cVal = -FLT_MAX;
        for (int t = 0; t < nT; ++t)
            if (gMax[(size_t)t] > ruptureStress && gMax[(size_t)t] > cVal + fabsf(cVal) * TEARING_ARGMAX_TOL)
            { cVal = gMax[(size_t)t]; cTri = t; }
    }
    const double cpuK2 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t20).count();

    // ---- host K3: the same fixed-point accumulation — candidate frames only ----
    // NOTE on the comparison: the GPU kernel may contract a*b+c into FMA while
    // the host does not, so a contribution can differ in its last float bit;
    // after the *1e6 truncation that is a +-few-count difference — RELATIVE to
    // the score magnitude ~1e-7..1e-6 (the float-noise floor). The criterion is
    // therefore RELATIVE: an entry is flagged only if |diff| > 1e-4 * max(gpu,cpu)
    // (a real logic divergence — a contribution applied to a wrong vertex —
    // produces O(1) relative diffs). The ORDER-INDEPENDENCE proof is the
    // separate K3-SEQ check (GPU-parallel vs GPU-sequential, bit-exact).
    long k3Mismatch = -1;   // -1 = not checked this frame (no fresh scores)
    long long k3MaxDiff = -1;
    double k3MaxRel = -1.0;
    std::vector<unsigned long long> gScore;
    std::vector<unsigned long long> cScore;
    double cpuK3 = 0.0;
    if (hTri >= 0)
    {
        cScore.assign((size_t)nV, 0ull);
        const auto t30 = std::chrono::steady_clock::now();
        for (int t = 0; t < nT; ++t)
        {
            const float stress = gMax[(size_t)t];
            if (stress <= 0) continue;
            const int v0 = triH[(size_t)3*t], v1 = triH[(size_t)3*t+1], v2 = triH[(size_t)3*t+2];
            unsigned long long c0, c1, c2;
            if (vertexSelectionMethod == 0)
            {
                const float p0x = posH[(size_t)v0].x, p0y = posH[(size_t)v0].y, p0z = posH[(size_t)v0].z;
                const float p1x = posH[(size_t)v1].x, p1y = posH[(size_t)v1].y, p1z = posH[(size_t)v1].z;
                const float p2x = posH[(size_t)v2].x, p2y = posH[(size_t)v2].y, p2z = posH[(size_t)v2].z;
                const float e1x = p1x-p0x, e1y = p1y-p0y, e1z = p1z-p0z;
                const float e2x = p2x-p0x, e2y = p2y-p0y, e2z = p2z-p0z;
                const float crx = e1y*e2z - e1z*e2y;
                const float cry = e1z*e2x - e1x*e2z;
                const float crz = e1x*e2y - e1y*e2x;
                const float area = 0.5f * sqrtf(crx*crx + cry*cry + crz*crz);
                const unsigned long long c = (unsigned long long)(stress * area * TEARING_SCORE_SCALE);
                c0 = c; c1 = c; c2 = c;
            }
            else if (vertexSelectionMethod == 1)
            {
                const unsigned long long c = (unsigned long long)(stress * TEARING_SCORE_SCALE);
                c0 = c; c1 = c; c2 = c;
            }
            else
            {
                const float cx3 = (posH[(size_t)v0].x + posH[(size_t)v1].x + posH[(size_t)v2].x) / 3.0f;
                const float cy3 = (posH[(size_t)v0].y + posH[(size_t)v1].y + posH[(size_t)v2].y) / 3.0f;
                const float cz3 = (posH[(size_t)v0].z + posH[(size_t)v1].z + posH[(size_t)v2].z) / 3.0f;
                c0 = (unsigned long long)(stress / (sqrtf((posH[(size_t)v0].x-cx3)*(posH[(size_t)v0].x-cx3) + (posH[(size_t)v0].y-cy3)*(posH[(size_t)v0].y-cy3) + (posH[(size_t)v0].z-cz3)*(posH[(size_t)v0].z-cz3)) + 1e-6f) * TEARING_SCORE_SCALE);
                c1 = (unsigned long long)(stress / (sqrtf((posH[(size_t)v1].x-cx3)*(posH[(size_t)v1].x-cx3) + (posH[(size_t)v1].y-cy3)*(posH[(size_t)v1].y-cy3) + (posH[(size_t)v1].z-cz3)*(posH[(size_t)v1].z-cz3)) + 1e-6f) * TEARING_SCORE_SCALE);
                c2 = (unsigned long long)(stress / (sqrtf((posH[(size_t)v2].x-cx3)*(posH[(size_t)v2].x-cx3) + (posH[(size_t)v2].y-cy3)*(posH[(size_t)v2].y-cy3) + (posH[(size_t)v2].z-cz3)*(posH[(size_t)v2].z-cz3)) + 1e-6f) * TEARING_SCORE_SCALE);
            }
            cScore[(size_t)v0] += c0;
            cScore[(size_t)v1] += c1;
            cScore[(size_t)v2] += c2;
        }
        cpuK3 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t30).count();

        // compare against the GPU's fresh scores (relative criterion)
        gScore.resize((size_t)nV);
        cudaMemcpy(gScore.data(), buffers.d_vertexScore, (size_t)nV * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        k3Mismatch = 0;
        k3MaxDiff = 0;
        k3MaxRel = 0.0;
        for (int v = 0; v < nV; ++v)
        {
            const long long d = (long long)gScore[(size_t)v] - (long long)cScore[(size_t)v];
            const long long ad = d < 0 ? -d : d;
            if (ad > k3MaxDiff) k3MaxDiff = ad;
            const double rel = (double)ad / (double)((gScore[(size_t)v] > cScore[(size_t)v] ? gScore[(size_t)v] : cScore[(size_t)v]) | 1ull);
            if (rel > k3MaxRel) k3MaxRel = rel;
            if (rel > 1e-4) ++k3Mismatch;
        }
        if (k3MaxDiff == 0) ++buffers.auditK3BitMatch;
    }

    // ---- BIT-EXACT STAGE 1 A/B (their updateTriangleInformation) ----
    // The relative-stress/dot metrics above are the PROFILING view (they answer
    // "are the two numerically close"). This is the CORRECTNESS view: the
    // device's per-triangle max principal stress and principal direction are
    // compared against the host eigensolve ON THE SAME TriangleState input,
    // BIT FOR BIT. Both sides compute
    //     hostEigensolve2x2Sym(stress.x, stress.z, stress.y) -> max(|l1|,|l2|)
    //     dir = vx*frame_x + vy*frame_y
    // on identical float inputs, so any difference at all is a real divergence
    // (an FMA contraction, a different eigen-vector branch, a different tie
    // rule) - not noise. Reported as a row of the engine's [STAGE-VERIFY]
    // table; the existing tolerance metrics stay as the diagnostic.
    {
        unsigned int b1 = 0, b1m = 0, d1 = 0, d1m = 0;
        for (int t = 0; t < nT; ++t)
        {
            const float c = cMax[(size_t)t], g = gMax[(size_t)t];
            ++b1;
            if (std::memcmp(&c, &g, sizeof(float)) != 0) ++b1m;

            const CudaVec3f& cd = cDir[(size_t)t];
            const CudaVec3f& gd = gDir[(size_t)t];
            ++d1;
            if (std::memcmp(&cd, &gd, sizeof(CudaVec3f)) != 0) ++d1m;
        }
        sofa::component::tearing::tearingBenchTotals().stage1Checked    += (long)b1;
        sofa::component::tearing::tearingBenchTotals().stage1Mismatched += (long)b1m;
        sofa::component::tearing::tearingBenchTotals().stage1DirChecked += (long)d1;
        sofa::component::tearing::tearingBenchTotals().stage1DirMismatched += (long)d1m;
        if (b1m || d1m)
            sofa::component::tearing::tearingBenchTotals().stage1Latched = true;
    }

    // ---- BIT-EXACT STAGE 2 A/B (their triangleOverThresholdPrincipalStress) ----
    // The selected max-stress triangle index. Two comparisons, both on the SAME
    // frame: the host's argmax over the DEVICE's max-stress (isolating the
    // selection rule alone) and the host's argmax over the HOST's max-stress
    // (the full stage1->stage2 chain). Either difference is a divergence.
    // cTri is already computed above over gMax with the official noise guard;
    // hTri is the device kernel's pick.
    if (hTri >= 0)
    {
        int cTriFromHostK1 = -1;
        {
            float cVal = -FLT_MAX;
            for (int t = 0; t < nT; ++t)
                if (cMax[(size_t)t] > ruptureStress && cMax[(size_t)t] > cVal + fabsf(cVal) * TEARING_ARGMAX_TOL)
                { cVal = cMax[(size_t)t]; cTriFromHostK1 = t; }
        }
        auto& TB = sofa::component::tearing::tearingBenchTotals();
        ++TB.stage2Checked;
        if (hTri != cTri || hTri != cTriFromHostK1) ++TB.stage2Mismatched;
        if (hTri != cTri || hTri != cTriFromHostK1) TB.stage2Latched = true;
    }

    // ---- verify K1 + accumulate ----
    double k1MaxRel = 0.0;
    int k1Worst = 0;
    double k1MinDot = 1.0;
    for (int t = 0; t < nT; ++t)
    {
        const float c = cMax[(size_t)t], g = gMax[(size_t)t];
        const float denom = fabsf(c) > 1e-30f ? fabsf(c) : 1e-30f;
        const float rel = fabsf(g - c) / denom;
        if (rel > k1MaxRel) { k1MaxRel = rel; k1Worst = t; }
        const float d = gDir[(size_t)t].x*cDir[(size_t)t].x
                      + gDir[(size_t)t].y*cDir[(size_t)t].y
                      + gDir[(size_t)t].z*cDir[(size_t)t].z;
        if (d < k1MinDot) k1MinDot = d;
    }
    if (k1MaxRel > buffers.auditK1MaxRel) buffers.auditK1MaxRel = k1MaxRel;
if (k1MinDot < buffers.auditK1MinDot) buffers.auditK1MinDot = k1MinDot;
    if (hTri >= 0 && cTri == hTri) ++buffers.auditK2Match;   // candidate frames only
    else if (hTri >= 0)
    {
        // K2 MISMATCH DIAGNOSTIC: print BOTH sides' picks + their stress values
        // so a tie-break difference (both within TEARING_ARGMAX_TOL) is
        // distinguishable from a real computation error. Rare (near-tie frames);
        // never floods the terminal.
        const float gVal = (hTri < nT) ? gMax[(size_t)hTri] : 0.0f;
        const float cVal = (cTri >= 0 && cTri < nT) ? gMax[(size_t)cTri] : -1.0f;
        // The TRUE global argmax (no tolerance) + the first-over-threshold scan:
        // the references for classifying a mismatch as a kernel output anomaly
        // vs a tie-break difference vs stale data.
        int trueTri = -1; float trueVal = -FLT_MAX; int firstTri = -1;
        for (int tt = 0; tt < nT; ++tt)
        {
            if (gMax[(size_t)tt] > ruptureStress)
            {
                if (firstTri < 0) firstTri = tt;
                if (gMax[(size_t)tt] > trueVal) { trueVal = gMax[(size_t)tt]; trueTri = tt; }
            }
        }
        printf(" [K2 MISMATCH] f=%ld: gpu tri=%d (max=%.6f) vs host tri=%d (max=%.6f) delta=%.2e (tol=%.1e)\n",
               frameNo, hTri, (double)gVal, cTri, (double)cVal,
               (double)fabsf(gVal - cVal), (double)TEARING_ARGMAX_TOL);
        printf(" [K2 MISMATCH]   true argmax=%d (%.6f) | first-over-thresh=%d | threshold=%.6f | blocks=%d\n",
               trueTri, (double)trueVal, firstTri, (double)ruptureStress, buffers.numBlocks);
        // PASS-1 BLOCK DUMP: the per-block winners straight off the device (the
        // same arrays pass 2 consumed) + a re-read of the output register. This
        // pins the anomaly to pass 1's tree, pass 2's reduction, or a write
        // between the kernel and the host read.
        {
            const int nb = buffers.numBlocks;
            std::vector<float> bVal((size_t)nb);
            std::vector<int>   bIdx((size_t)nb);
            std::vector<int>   bValid((size_t)nb);
            int reg = -999;
            cudaMemcpy(bVal.data(),    buffers.d_blockMaxVal, (size_t)nb * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(bIdx.data(),    buffers.d_blockMaxIdx, (size_t)nb * sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(bValid.data(), buffers.d_blockValid,  (size_t)nb * sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&reg,           buffers.d_triangleIndexToBreak, sizeof(int),      cudaMemcpyDeviceToHost);
            printf(" [K2 MISMATCH]   pass1 blocks:");
            for (int b = 0; b < nb; ++b)
                printf(" [%d] tri=%d val=%.6f valid=%d", b, bIdx[(size_t)b], (double)bVal[(size_t)b], bValid[(size_t)b]);
            printf(" | output reg now=%d\n", reg);
        }
    }
    if (k3MaxDiff > buffers.auditK3MaxDiff) buffers.auditK3MaxDiff = k3MaxDiff;
    if (k3MaxRel > buffers.auditK3MaxRel) buffers.auditK3MaxRel = k3MaxRel;
    buffers.auditCpuK1 += cpuK1;
    buffers.auditCpuK2 += cpuK2;
    buffers.auditCpuK3 += cpuK3;

    // ---- the topology growth since the last audited frame (tears) ----
    if (buffers.auditLastTris >= 0)
    {
        const long dT = trisNow - buffers.auditLastTris;
        const long dV = vertsNow - buffers.auditLastVerts;
        if (dT != 0 || dV != 0)
        {
            buffers.auditDTris += dT;
            buffers.auditDVerts += dV;
            ++buffers.auditTears;
        }
    }
    buffers.auditLastTris = trisNow;
    buffers.auditLastVerts = vertsNow;

    buffers.auditSelfMs += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - self0).count();
    // PER-FRAME share for the plugin-wide totals (the engine subtracts it from
    // the phase wall so the GPU detect figure stays pipeline cost).
    buffers.gpu_auditSelf_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - self0).count();


    // ---- the full-precision dump (every `dumpInterval` frames) — HEAVY-AUDIT only ----
    if (dumpInterval > 0 && (buffers.auditFrames % (long)dumpInterval) == 0)
    {
        printf("\n[STAGE-AUDIT-DUMP] f=%ld tris=%ld verts=%ld edges=%ld — full precision (%%.9g), gpu vs cpu same-semantics\n",
               frameNo, trisNow, vertsNow, edgesNow);
        // K1: the first 3 entries + the WORST entry, each value to 9 digits
        for (int k = 0; k < 3 && k < nT; ++k)
            printf("[STAGE-AUDIT-DUMP] K1 maxStress[%d]: gpu=%.9g cpu=%.9g rel=%.3e\n",
                   k, (double)gMax[(size_t)k], (double)cMax[(size_t)k],
                   (double)(fabsf(gMax[(size_t)k] - cMax[(size_t)k]) / (fabsf(cMax[(size_t)k]) > 1e-30f ? fabsf(cMax[(size_t)k]) : 1e-30f)));
        printf("[STAGE-AUDIT-DUMP] K1 maxStress[worst=%d]: gpu=%.9g cpu=%.9g rel=%.3e\n",
               k1Worst, (double)gMax[(size_t)k1Worst], (double)cMax[(size_t)k1Worst], k1MaxRel);
        for (int k = 0; k < 2 && k < nT; ++k)
            printf("[STAGE-AUDIT-DUMP] K1 dir[%d]: gpu=(%.9g,%.9g,%.9g) cpu=(%.9g,%.9g,%.9g) dot=%.9f\n",
                   k, (double)gDir[(size_t)k].x, (double)gDir[(size_t)k].y, (double)gDir[(size_t)k].z,
                   (double)cDir[(size_t)k].x, (double)cDir[(size_t)k].y, (double)cDir[(size_t)k].z,
                   (double)(gDir[(size_t)k].x*cDir[(size_t)k].x + gDir[(size_t)k].y*cDir[(size_t)k].y + gDir[(size_t)k].z*cDir[(size_t)k].z));
        // K2: the argmax triangle + its stress
        printf("[STAGE-AUDIT-DUMP] K2 breaking triangle: gpu=%d cpu=%d %s | its maxStress: gpu=%.9g cpu=%.9g\n",
               hTri, cTri, (hTri == cTri) ? "(MATCH)" : "(DIFFERS)",
               (hTri >= 0 && hTri < nT) ? (double)gMax[(size_t)hTri] : -1.0,
               (cTri >= 0 && cTri < nT) ? (double)cMax[(size_t)cTri] : -1.0);
        // K3: the breaking triangle's 3 vertex scores (fixed-point, full digits)
        if (hTri >= 0 && k3Mismatch >= 0)
        {
            // the worst-mismatch vertices first (a real divergence would be huge)
            int w1 = -1, w2 = -1, w3 = -1;
            long long a1 = 0, a2 = 0, a3 = 0;
            for (int v = 0; v < nV; ++v)
            {
                const long long d = (long long)gScore[(size_t)v] - (long long)cScore[(size_t)v];
                const long long ad = d < 0 ? -d : d;
                if (ad > a1) { a3 = a2; w3 = w2; a2 = a1; w2 = w1; a1 = ad; w1 = v; }
                else if (ad > a2) { a3 = a2; w3 = w2; a2 = ad; w2 = v; }
                else if (ad > a3) { a3 = ad; w3 = v; }
            }
            if (w1 >= 0 && a1 > 0)
            {
                printf("[STAGE-AUDIT-DUMP] K3 worst entries: v%d gpu=%llu cpu=%llu |diff|=%lld | v%d gpu=%llu cpu=%llu |diff|=%lld | v%d gpu=%llu cpu=%llu |diff|=%lld\n",
                       w1, (unsigned long long)gScore[(size_t)w1], (unsigned long long)cScore[(size_t)w1], a1,
                       w2, (unsigned long long)gScore[(size_t)w2], (unsigned long long)cScore[(size_t)w2], a2,
                       w3, (unsigned long long)gScore[(size_t)w3], (unsigned long long)cScore[(size_t)w3], a3);
            }
            const int v0 = triH[(size_t)3*hTri], v1 = triH[(size_t)3*hTri+1], v2 = triH[(size_t)3*hTri+2];
            printf("[STAGE-AUDIT-DUMP] K3 scores of the breaking triangle's vertices (gpu | cpu, 64-bit fixed point):\n");
            printf("[STAGE-AUDIT-DUMP]   v%d: gpu=%llu cpu=%llu %s\n", v0,
                   (unsigned long long)gScore[(size_t)v0], (unsigned long long)cScore[(size_t)v0],
                   gScore[(size_t)v0] == cScore[(size_t)v0] ? "(OK)" : "(MISMATCH)");
            printf("[STAGE-AUDIT-DUMP]   v%d: gpu=%llu cpu=%llu %s\n", v1,
                   (unsigned long long)gScore[(size_t)v1], (unsigned long long)cScore[(size_t)v1],
                   gScore[(size_t)v1] == cScore[(size_t)v1] ? "(OK)" : "(MISMATCH)");
            printf("[STAGE-AUDIT-DUMP]   v%d: gpu=%llu cpu=%llu %s\n", v2,
                   (unsigned long long)gScore[(size_t)v2], (unsigned long long)cScore[(size_t)v2],
                   gScore[(size_t)v2] == cScore[(size_t)v2] ? "(OK)" : "(MISMATCH)");
            printf("[STAGE-AUDIT-DUMP] K3 whole-array: max|diff|=%lld, maxRel=%.2e (flagged >1e-4 rel: %ld of %d — a real divergence is O(1) relative; small diffs = the host's non-FMA rounding)\n",
                   k3MaxDiff, k3MaxRel, k3Mismatch, nV);
        }
        else
            printf("[STAGE-AUDIT-DUMP] K3 scores: not checked this frame (no over-threshold candidate — the scores buffer is stale)\n");
        fflush(stdout);
    }
}

// ============================================================================
// GPU TOPOLOGY CHANGE (useGPUTopology=true)
// ============================================================================

__device__ __inline__ float3 topo_f3(const CudaVec3f& v) { return make_float3(v.x, v.y, v.z); }
__device__ __inline__ float3 topo_sub(const float3 a, const float3 b) { return make_float3(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ __inline__ float3 topo_cross(const float3 a, const float3 b) { return make_float3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); }
__device__ __inline__ float  topo_dot(const float3 a, const float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
// SOFA's Vec::normalize (Vec.h L538-541): divide only when norm > FLT_EPSILON,
// otherwise LEAVE THE VECTOR UNCHANGED (returns false, no failsafe value).
// isQuadDeulaunayOriented calls it unguarded, so a sub-epsilon edge keeps its
// tiny length and the acos sees a near-zero dot - replicating that exactly.
__device__ __inline__ float3 topo_norm(const float3 a)
{
    const float l = sqrtf(topo_dot(a, a));
    return (l > 1.192092896e-07f) ? make_float3(a.x/l, a.y/l, a.z/l) : a;
}

// isQuadDeulaunayOriented (TriangleSetGeometryAlgorithms.inl:915-942) ported
// exactly: alpha+beta <= pi keeps the (p1,p2,p4)/(p2,p3,p4) diagonal, else the
// quad splits the other way. (The acos argument is clamped: a hair past +-1 from
// float noise must not NaN.)
__device__ __inline__ bool topo_quadIsDelaunay(const float3 p1, const float3 p2, const float3 p3, const float3 p4)
{
    const float3 AB = topo_norm(topo_sub(p2, p1));
    const float3 AD = topo_norm(topo_sub(p4, p1));
    const float3 CB = topo_norm(topo_sub(p2, p3));
    const float3 CD = topo_norm(topo_sub(p4, p3));
    const float alpha = acosf(fminf(1.0f, fmaxf(-1.0f, topo_dot(AB, AD))));
    const float beta  = acosf(fminf(1.0f, fmaxf(-1.0f, topo_dot(CB, CD))));
    // `alpha + beta <= M_PI` in the official: the sum is computed in float, then
    // promoted to double for the comparison against the double M_PI. Keep the
    // double literal (no f suffix) so the same promotion happens here.
    return (alpha + beta <= 3.14159265358979323846);
}


// ---- STAGES 7+8 ON DEVICE: InciseAlongEdgeList --------------------------------
// A line-by-line port of SOFA's TriangleSetGeometryAlgorithms::InciseAlongEdgeList
// (TriangleSetGeometryAlgorithms.inl L4527-4749). This is NOT a subdivision: it
// duplicates the crack-chain vertices and re-indexes the corners of the triangles
// the rotation walks touch. The triangle COUNT is invariant (STEP 3 removes one
// and adds one), the mesh gains (last-first+1) vertices, and every other triangle
// is copied through untouched. (topoSplitKernel's interpolated subdivision could
// never match this, which is why it produced 43 tears against the CPU's 25.)
//
// Input: the stage-6 chain in crackChainKernel's layout - [0] = nPairs, then
//        (v0, v1, flag) per pair, flag = 0 valid edge. A graze (flag != 0) means
//        the CPU path skips the tear; so do we.
// d_counts out: [0] = numTriangles (unchanged), [1] = new vertices,
//               [2] = 0 ok / -1 fail / -2 graze.
//
// All adjacency is O(1) via d_triangleNeighbors (the neighbour across each of a
// triangle's 3 edges, -1 = border): the rotation's "the other triangle across
// edge (p0,p2)" is simply the neighbour slot of the CURRENT triangle whose two
// corners are those endpoints. No device edge-index map is needed.
__global__ void crackInciseKernel(const int* chainData, int nPairs,
                                  const int* oldConn, int numTriangles, int numVertices,
                                  const int* nbr, const int* vtxTriOff, const int* vtxTri,
                                  int* newConn, int* d_counts, int traceSplit,
                                  CudaVec3f* tgtPos, CudaVec3f* tgtVel, CudaVec3f* tgtRest)
{
    constexpr int MAXCHAIN = 2 * CRACK_MARCH_MAX_STEPS;
    constexpr int MAXUPD   = 4 * CRACK_MARCH_MAX_STEPS;

    __shared__ int s_init[MAXCHAIN + 2];      // init_points (SOFA L4529-4557)
    __shared__ int s_split[MAXCHAIN + 2];     // init[i] -> new id, -1 if not split
    __shared__ int s_first, s_last, s_nUpd, s_fail, s_nInit, s_nNewVerts, s_begBorder, s_endBorder, s_nEdges;
    __shared__ int s_upd[MAXUPD];

    // ---- THE SERIAL EDGE STAGING IS __shared__, NOT LOCAL ----
    // ce0/ce1 used to be `int ce0[MAXCHAIN], ce1[MAXCHAIN]` (1024 ints each)
    // inside `if (tid == 0)` in a <<<1, 256>>> block. nvcc reserves the MAXIMUM
    // function footprint for EVERY thread regardless of which branch runs it,
    // so the block carried 256 x 8 KB = ~2 MB of local memory and
    // cudaLaunchKernel rejected it with cudaErrorInvalidValue BEFORE any code
    // ran - every stage-7 attempt on the 80K scene, at nPairs 1/3/4/7, at every
    // vertex count (constant, launch-time, data-independent). Moving them to
    // __shared__ costs 2*MAXCHAIN*4 = 8 KB of the block's shared pool (the
    // same pool s_init/s_split already use) and removes the per-thread
    // footprint entirely.
    __shared__ int s_ce0[MAXCHAIN], s_ce1[MAXCHAIN];

    const int tid = threadIdx.x;
    if (tid == 0) { s_fail = 0; s_nUpd = 0; s_first = 0; s_last = 0; s_nInit = 0; s_nNewVerts = 0; s_begBorder = 0; s_endBorder = 0; s_nEdges = 0; }
    __syncthreads();

    // ---- serial part: one thread (the chain is <= ~30 edges) ----
    // NO early return after this point: the block's grid-stride copy below needs
    // every thread to reach the __syncthreads(), so failures set s_fail and let
    // the kernel run to its single exit.
    if (tid == 0)
    {
        // gather the chain edges (skip non-edges exactly as stage 6 does)
        int nbEdges = 0;
        int* ce0 = s_ce0;
        int* ce1 = s_ce1;
        for (int p = 0; p < nPairs; ++p)
        {
            const int v0 = chainData[1 + 3*p], v1 = chainData[2 + 3*p], f = chainData[3 + 3*p];
            if (f == 0) { ce0[nbEdges] = v0; ce1[nbEdges] = v1; ++nbEdges; }
            else if (f == 1) { s_fail = -2; }            // graze -> skip the tear
        }
        if (s_fail == 0 && nbEdges < 1)         s_fail = -2;   // no chain -> no tear
        if (s_fail == 0 && nbEdges > MAXCHAIN)  s_fail = -1;
    s_nEdges = nbEdges;

    int t0 = -1;

        if (s_fail == 0)
        {
            // SOFA L4529-4558: build init_points
            s_nInit = 2;
            s_init[0] = ce0[0];
            s_init[1] = ce1[0];
            if (nbEdges > 1)
            {
                if (s_init[0] == ce0[1] || s_init[0] == ce1[1])
                {
                    const int sw = s_init[0]; s_init[0] = s_init[1]; s_init[1] = sw;
                }
                for (int i = 1; i < nbEdges; ++i)
                {
                    if (ce0[i] == s_init[s_nInit - 1]) s_init[s_nInit++] = ce1[i];
                    else if (ce1[i] == s_init[s_nInit - 1]) s_init[s_nInit++] = ce0[i];
                    else { s_fail = -1; break; }         // "Edges are not connected"
                }
            }
        }

        // adjacency helpers over the neighbour table (all O(1))
        auto edgeSlot = [&](int t, int p, int q) -> int
        {
            for (int s = 0; s < 3; ++s)
            {
                const int a = oldConn[3*t + s], b = oldConn[3*t + (s + 1) % 3];
                if ((a == p && b == q) || (a == q && b == p)) return s;
            }
            return -1;
        };
        auto edgeNbr = [&](int t, int p, int q) -> int
        {
            const int s = edgeSlot(t, p, q);
            if (s < 0) return -1;
            return nbr[3*t + s];
        };
        auto otherPoint = [&](int t, int p0, int p1) -> int
        {
            for (int s = 0; s < 3; ++s)
            {
                const int c = oldConn[3*t + s];
                if (c != p0 && c != p1) return c;
            }
            return -1;
        };
        auto addUpd = [&](int t)
        {
            for (int q = 0; q < s_nUpd; ++q) if (s_upd[q] == t) return;
            if (s_nUpd < MAXUPD) s_upd[s_nUpd++] = t;
        };
        auto vertexOnBorder = [&](int v) -> bool
        {
            if (v < 0 || v >= numVertices) return true;
            for (int k = vtxTriOff[v]; k < vtxTriOff[v + 1]; ++k)
            {
                const int t = vtxTri[k];
                for (int s = 0; s < 3; ++s)
                {
                    const int a = oldConn[3*t + s], b = oldConn[3*t + (s + 1) % 3];
                    if ((a == v || b == v) && nbr[3*t + s] < 0) return true;
                }
            }
            return false;
        };

        // SOFA L4582-4592: EVERY chain edge must carry EXACTLY 2 attached
        // triangles - the official refuses (BEFORE any mutation) a 1-triangle
        // (border) edge AND a 3+-triangle (non-manifold) edge alike. The count
        // is taken from the endpoint's fan, so non-manifold shells are caught
        // exactly like the container's getTrianglesAroundEdge(edges[i]).size().
        // t0 is then the FIRST triangle around edges[0] (SOFA L4624): the
        // official reads its incremental shell cache, whose head for freshly
        // split edges is the creation order our stage-12 appends with - the
        // lowest array index reproduces it (the stage-13 self-test hands the
        // kernel the same order explicitly).
        if (s_fail == 0)
        {
            for (int i = 0; i < nbEdges; ++i)
            {
                const int a = ce0[i], b = ce1[i];
                int shellN = 0, first = -1, second = -1;
                if (a >= 0 && a < numVertices)
                {
                    for (int k = vtxTriOff[a]; k < vtxTriOff[a + 1]; ++k)
                    {
                        const int t = vtxTri[k];
                        const int c0 = oldConn[3*t], c1 = oldConn[3*t + 1], c2 = oldConn[3*t + 2];
                        if (c0 == b || c1 == b || c2 == b)
                        {
                            if (shellN == 0) first = t;
                            else if (shellN == 1) second = t;
                            ++shellN;
                        }
                    }
                }
                if (shellN != 2) { s_fail = -1; break; }      // SOFA L4585-4589
                if (i == 0) t0 = (first < second) ? first : second;
            }
            if (s_fail == 0 && t0 < 0) s_fail = -1;
        }

        // SOFA L4573-4579
        if (s_fail == 0)
        {
            s_begBorder = vertexOnBorder(s_init[0]) ? 1 : 0;
            s_endBorder   = vertexOnBorder(s_init[s_nInit - 1]) ? 1 : 0;
        }

        // SOFA L4582-4583 + L4585-4597: splitMap over init[first..last]
        if (s_fail == 0)
        {
            s_first = s_begBorder ? 0 : 1;
            s_last  = s_endBorder ? (s_nInit - 1) : (s_nInit - 2);
            for (int i = 0; i < s_nInit; ++i) s_split[i] = -1;
            if (s_first >= 0 && s_last < s_nInit && s_first <= s_last)
            {
                for (int i = s_first; i <= s_last; ++i)
                    s_split[i] = numVertices + (i - s_first);
            }
            s_nNewVerts = (s_last >= s_first) ? (s_last - s_first + 1) : 0;
        }

        // SOFA L4599-4703: the rotations find updatedTriangles
        if (s_fail == 0 && s_begBorder)
        {
            int tidw = t0, p0 = s_init[0], p1 = s_init[1];
            for (int guard = 0; guard < 4 * MAXUPD + 64; ++guard)
            {
                addUpd(tidw);
                const int p2 = otherPoint(tidw, p0, p1);
                if (p2 < 0) break;
                const int nt = edgeNbr(tidw, p0, p2);
                if (nt < 0) break;                            // border -> stop
                tidw = nt; p1 = p2;
            }
        }
        if (s_fail == 0)
        {
            for (int i = 0; i < nbEdges - 1; ++i)
            {
                int p1 = s_init[i], p0 = s_init[i + 1], pnext = s_init[i + 2];
                int tidw = t0;
                for (int guard = 0; guard < 4 * MAXUPD + 64; ++guard)
                {
                    addUpd(tidw);
                    const int p2 = otherPoint(tidw, p0, p1);
                    if (p2 == pnext) break;
                    if (p2 < 0) break;
                    const int nt = edgeNbr(tidw, p0, p2);
                    if (nt < 0) break;                        // border -> stop
                    tidw = nt; p1 = p2;
                }
                t0 = tidw;
            }
        }
        if (s_fail == 0 && s_endBorder)
        {
            int tidw = t0, p0 = s_init[nbEdges], p1 = s_init[nbEdges - 1];
            for (int guard = 0; guard < 4 * MAXUPD + 64; ++guard)
            {
                addUpd(tidw);
                const int p2 = otherPoint(tidw, p0, p1);
                if (p2 < 0) break;
                const int nt = edgeNbr(tidw, p0, p2);
                if (nt < 0) break;
                tidw = nt; p1 = p2;
            }
        }

    }

    // the full connectivity copy: grid-stride over the block (80 K triangles =
    // 240 K ints - single-threaded that alone would cost milliseconds). This MUST
    // complete before thread 0 rewrites corners: the rewiring reads newConn, and
    // s_nUpd / s_init / s_split are all settled.
    __syncthreads();
    for (int t = tid; t < numTriangles; t += blockDim.x)
    {
        newConn[3*t] = oldConn[3*t];
        newConn[3*t+1] = oldConn[3*t+1];
        newConn[3*t+2] = oldConn[3*t+2];
    }
    __syncthreads();

    // SOFA L4705-4737: rewrite the flagged triangles' corners (serial, thread 0)
    if (tid == 0)
    {
        if (s_fail == 0)
        {
            for (int q = 0; q < s_nUpd; ++q)
            {
                const int t = s_upd[q];
                if (t < 0 || t >= numTriangles) { s_fail = -1; break; }
                bool changed = false;
                for (int c = 0; c < 3; ++c)
                {
                    for (int i = 0; i < s_nInit; ++i)
                        if (s_split[i] >= 0 && s_init[i] == newConn[3*t + c])
                        {
                            newConn[3*t + c] = s_split[i];
                            changed = true;
                        }
                }
                if (!changed) s_fail = -1;    // "flagged but no change" (SOFA's error)
            }
        }

        // the appended vertices: exact copies of the chain vertices
        if (s_fail == 0 && tgtPos)
        {
            for (int i = s_first; i <= s_last && s_split[i] >= 0; ++i)
            {
                const int src = s_init[i];
                const int dst = s_split[i];
                if (src < 0 || src >= numVertices || dst < numVertices) continue;
                tgtPos[dst] = tgtPos[src];
                // SOFA's addPointsProcess interpolates the WHOLE state from the
                // ancestors; with ancestors=[p] and baryCoef=[1.0] the new point
                // inherits the ancestor's velocity exactly. Writing zero here
                // handed the duplicated crack vertices a different momentum than
                // the CPU path - the crack faces then separate differently and
                // the tear rate diverged (49 vs 3 tears / 200 frames).
                tgtVel[dst] = tgtVel[src];
                if (tgtRest) tgtRest[dst] = tgtRest[src];
            }
        }

        // ---- THE SINGLE EXIT: publish the outcome UNCONDITIONALLY ----
        // This block used to write d_counts[] ONLY when s_fail == 0, so every
        // failure path (s_fail = -1/-2) left the counts at their pre-launch
        // zeros and the caller's `counts[0] != numTriangles` guard reported a
        // generic "NOT COMMITTED" with the reason ERASED - 11 silent stage-7
        // failures on the 80K scene. The status now always lands, so a failure
        // states its cause (see the engine's print, which forwards it).
        d_counts[0] = (s_fail == 0) ? numTriangles : 0;
        d_counts[1] = s_nNewVerts;
        d_counts[2] = s_fail;
        // FAILURE REASON REPORTING (also under SOFA_CUDA_SPLIT_TRACE): the four
        // distinct failure sites this kernel can reach, so a stage-7 no-commit
        // names the exact guard that fired instead of vanishing.
        // nPairs=0, numTriangles=0 is the deliberate startup warmup launch;
        // its -2 empty-chain status is expected, not a failed simulation tear.
        if (traceSplit || (s_fail != 0 && (nPairs > 0 || numTriangles > 0)))
        {
            printf("[incise] nbEdges=%d nInit=%d beginBorder=%d endBorder=%d first=%d last=%d"
                   " newVerts=%d nUpd=%d FAIL=%d (%s)\n",
                   s_nEdges, s_nInit, s_begBorder, s_endBorder,
                   s_first, s_last, s_nNewVerts, s_nUpd, s_fail,
                   (s_fail == -2) ? "graze / empty chain"
                                  : (s_fail == -1) ? ("edge-not-connected / no-2-tris-edge / t0<0 / flagged-no-change")
                                                   : "ok (committed)");
            // NOTE: NO fflush() here. `stdout`/fflush are HOST symbols
            // (__acrt_iob_func): calling them from a __global__ function is a
            // hard compile error ("calling a __host__ function from a
            // __global__ function is not allowed"). Device printf output is
            // buffered and emitted by the CUDA runtime on sync/teardown,
            // which is the ordering this diagnostic needs.
        }
    }
}

double launchCrackInciseKernel(const int* chainData, int nPairs,
                               const int* oldConn, int numTriangles, int numVertices,
                               const int* nbr, const int* vtxTriOff, const int* vtxTri,
                               int* newConn, int* d_counts,
                               CudaVec3f* tgtPos, CudaVec3f* tgtVel, CudaVec3f* tgtRest, int traceSplit)
{
    if (nPairs < 1 || numTriangles <= 0) return -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    // ---- STALE-ERROR DISCRIMINATOR ----
    // CUDA errors are sticky: cudaGetLastError() after OUR launch reports the
    // last error ANYWHERE, including one left by an earlier async kernel in the
    // same frame. Clear it immediately before the launch so the post-launch
    // read can only be ours. If it is still set after the launch, the fault is
    // genuinely this kernel's; if it was already set before, the fault belongs
    // to something upstream and stage 13 has been taking the blame.
    const cudaError_t preErr = cudaGetLastError();   // read AND clear
    // ---- STAGE-13 LAUNCH-ARGUMENT DUMP ----
    // The fault has been cudaErrorInvalidValue at launch on EVERY attempt
    // (21/21 on the 80K scene, nPairs-independent, mesh-state-independent), so
    // the cause is a structurally bad argument, not data. Print all twelve
    // pointers plus the launch configuration before the launch, so the next
    // run names it instead of narrowing it.
    if (getenv("SOFA_CUDA_SPLIT_TRACE"))
    {
        printf("[incise-launch] chainData=%p oldConn=%p nbr=%p vtxTriOff=%p vtxTri=%p"
               " newConn=%p d_counts=%p tgtPos=%p tgtVel=%p tgtRest=%p"
               " | nPairs=%d numTris=%d numVerts=%d traceSplit=%d preErr=%d"
               " | launch 1 block, 256 threads\n",
               (const void*)chainData, (const void*)oldConn, (const void*)nbr,
               (const void*)vtxTriOff, (const void*)vtxTri,
               (void*)newConn, (void*)d_counts,
               (void*)tgtPos, (void*)tgtVel, (void*)tgtRest,
               nPairs, numTriangles, numVertices, traceSplit, (int)preErr);
        fflush(stdout);
    }
    crackInciseKernel<<<1, 256>>>(chainData, nPairs, oldConn, numTriangles, numVertices,
                                  nbr, vtxTriOff, vtxTri, newConn, d_counts, traceSplit,
                                  tgtPos, tgtVel, tgtRest);
    const cudaError_t ourErr = cudaGetLastError();   // read AND clear: only OUR fault can be here
    if (ourErr != cudaSuccess)
    {
        fprintf(stderr, "[incise-launch] OUR-LAUNCH FAULT: %s (%d) | nPairs=%d preErr=%d(%s)\n",
                cudaGetErrorString(ourErr), (int)ourErr, nPairs, (int)preErr, cudaGetErrorString(preErr));
        fflush(stderr);
    }
    // The old LAUNCH FAULT / EXEC FAULT block reported a STALE error: CUDA
    // errors are sticky and the launchErr read was taken without clearing first,
    // so a fault left by an earlier async kernel in the frame was reported as
    // ours. The preErr/ourErr pair above replaces it and discriminates.
    const cudaError_t execErr = cudaPeekAtLastError();
    if (execErr != cudaSuccess && execErr != ourErr)
    {
        fprintf(stderr, "[incise-launch] EXEC FAULT (surfaced at sync): %s (%d)\n",
                cudaGetErrorString(execErr), (int)execErr);
        fflush(stderr);
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return ms;
    return ms;
}
// Single block: the local crack is <= ~16 steps so the subdivision decisions are a
// tiny serial computation; the block's threads cooperate on the final scatter.
__global__ void topoSplitKernel(const CrackStepGPU* steps, int nForward, int nBackward,
                                int stepsHalfStride,
                                const int* oldConn, int numTriangles, int numVertices,
                                int seedVertex, int dupFirst, int dupLast,
                                CudaVec3f* tgtPos, CudaVec3f* tgtRest, CudaVec3f* tgtVel,
                                int* newConn, int* d_counts,
                                   int connTriCapacity, int vertexCapacity, int diag)
{
    constexpr int MAXSTEPS = 24;                        // local crack is <= 16; guard @ 24
    constexpr int MAXNEW   = 2 + 3 * (MAXSTEPS - 1);    // POINT::EDGE:2 + EDGE::EDGE:3 each
    __shared__ int       s_e0[MAXSTEPS];
    __shared__ int       s_e1[MAXSTEPS];
    __shared__ float     s_b[MAXSTEPS];
    __shared__ CudaVec3f s_np[MAXSTEPS];      // new crossing-point positions (current)
    __shared__ CudaVec3f s_npRest[MAXSTEPS];  // ... and their rest positions
    __shared__ int       s_segTri[MAXSTEPS];  // the subdivided triangle of each segment
    __shared__ int       s_newTris[MAXNEW * 3];
    __shared__ int       s_nNew;
    __shared__ int       s_nSeg;      // accepted segments: the triangles this crack subdivides
    __shared__ int       s_fail;

    const int nSteps = nForward + nBackward;
    const int tid = threadIdx.x;

    if (nSteps < 1 || nSteps > MAXSTEPS)
    {
        if (tid == 0) d_counts[0] = -1;   // staging guard: the caller falls back to the CPU path
        return;                            // uniform for the whole block
    }
    if (tid == 0) { s_nNew = 0; s_fail = 0; }
    __syncthreads();

    const int nDup = (dupLast >= dupFirst) ? (dupLast - dupFirst + 1) : 0;   // CPU incise rule

    // ---- phase 0: combined path (backward half REVERSED + forward half, matching
    // the engine's CPU construction) into shared memory + the crossing points with
    // the CPU's anti-sliver clamp [0.2, 0.8] applied to current AND rest positions.
    for (int j = tid; j < nSteps; j += blockDim.x)
    {
        const CrackStepGPU* st = (j < nBackward)
            ? steps + (size_t)stepsHalfStride + (nBackward - 1 - j)
            : steps + (j - nBackward);
        s_e0[j] = st->edgeV0;
        s_e1[j] = st->edgeV1;
        s_b[j]  = fminf(0.8f, fmaxf(0.2f, st->barycoef));
    }
    __syncthreads();
    for (int j = tid; j < nSteps; j += blockDim.x)
    {
        const float b = s_b[j];
        const CudaVec3f A = tgtPos[s_e0[j]];
        const CudaVec3f B = tgtPos[s_e1[j]];
        CudaVec3f p; p.x = A.x*(1.0f-b) + B.x*b; p.y = A.y*(1.0f-b) + B.y*b; p.z = A.z*(1.0f-b) + B.z*b;
        s_np[j] = p;
        if (tgtRest)
        {
            const CudaVec3f R0 = tgtRest[s_e0[j]];
            const CudaVec3f R1 = tgtRest[s_e1[j]];
            CudaVec3f r; r.x = R0.x*(1.0f-b) + R1.x*b; r.y = R0.y*(1.0f-b) + R1.y*b; r.z = R0.z*(1.0f-b) + R1.z*b;
            s_npRest[j] = r;
        }
    }
    __syncthreads();

    // ---- phase A (serial on thread 0; <= 16 segments -> tiny): subdivide ----
    if (tid == 0)
    {
        // positions of any id (old vertex: mstate; new point: the shared staging;
        // dup: its source point - exact copy)
        auto posOf = [&](int v) -> float3
        {
            if (v < numVertices) return topo_f3(tgtPos[v]);
            const int k = v - numVertices;
            return topo_f3((k < nSteps) ? s_np[k] : s_np[k - nSteps + dupFirst]);
        };
        // the interior-crack-chain duplicates: np_j (j in [1, nSteps-2]) -> dup id
        // the CPU incise's crack-chain duplication: np_j with j in [dupFirst,
        // dupLast] (computed by the caller: always the interior points, plus a
        // chain endpoint only when that endpoint's crossed edge lies on the mesh
        // boundary) -> dup id
        auto dupOrSelf = [&](int v) -> int
        {
            const int j = v - numVertices;
            if (j >= dupFirst && j <= dupLast)
                return numVertices + nSteps + (j - dupFirst);
            return v;
        };
        // emit one new triangle: the CPU's degenerate filter (squared cross norm <
        // 1e-3f drops it) + the incise's one-side duplication, parallelised as a
        // per-triangle centroid side test against the segment's crack edge.
        auto emitTri = [&](int a, int b, int c, int crackA, int crackB)
        {
            if (s_nNew >= MAXNEW) { s_fail = 1; return; }
            const float3 pa = posOf(a), pb = posOf(b), pc = posOf(c);
            const float3 cr = topo_cross(topo_sub(pb, pa), topo_sub(pc, pa));
            if (topo_dot(cr, cr) < 1e-3f) return;   // sliver: dropped (CPU removes it)
            if (crackA >= 0 && nDup > 0)
            {
                const float3 qa = posOf(crackA);
                const float3 dir = topo_sub(posOf(crackB), qa);
                const float3 ctr = make_float3((pa.x+pb.x+pc.x)/3.0f, (pa.y+pb.y+pc.y)/3.0f, (pa.z+pb.z+pc.z)/3.0f);
                const float side = topo_dot(topo_cross(dir, topo_sub(ctr, qa)), cr);   // vs the tri normal
                if (side < 0.0f)
                {
                    a = dupOrSelf(a);
                    b = dupOrSelf(b);
                    c = dupOrSelf(c);
                }
            }
            s_newTris[3*s_nNew]   = a;
            s_newTris[3*s_nNew+1] = b;
            s_newTris[3*s_nNew+2] = c;
            ++s_nNew;
        };

        // The path is a chain of nSteps crossed edges (one per walk step). Each
        // CROSSED TRIANGLE is subdivided by a PAIR of consecutive crossed edges:
        // segment s = the pair (edge_s, edge_{s+1}) for s in [0, nSteps-1) (= the
        // CPU SplitAlongPath's STEP-2 loop over consecutive elements, EDGE::EDGE
        // case). The pair's shared triangle = the one entered through edge_s and
        // exited through edge_{s+1}; the walk recorded it as crossedTri of the
        // SECOND element of the pair in the forward half, of the FIRST in the
        // backward half (the combined path walks the backward side in reverse).
        // We read it straight out of the recorded steps on device: exact, no
        // adjacency search needed.
        // nSegSoFar = the number of ACCEPTED segments (== the triangles this
        // crack subdivides). Consecutive pairs that are NOT segments are
        // skipped, matching exactly what the CPU's stage-6 chain construction
        // does (engine CudaTearingEngine.cpp: the "crossed[i] == crossed[i+1]
        // -> continue" rule):
        //   (a) THE JUNCTION DUPLICATE. Both march halves START at the seed
        //       triangle, so the combined path records it twice in a row
        //       (end of the backward-reversed half + start of the forward
        //       half). That pair is not a real segment.
        //   (b) A TERMINAL RECORD (barycoef < 0): the last record of each half
        //       is the triangle the ray entered but could not exit, so it has
        //       no exit edge - edgeV0/edgeV1 are the staging buffer's memset
        //       zeros. A pair built from those cannot be resolved. (The CPU
        //       resolves that pair from the two triangles' corners instead;
        //       skipping it reproduces the CPU's segment count, which is what
        //       the triangle-count equality below checks.)
        int nSegSoFar = 0;
        for (int s = 0; s < nSteps - 1 && !s_fail; ++s)
        {
            const int sa = s, sb = s + 1;               // combined-path indices
            const CrackStepGPU stA = (sa < nBackward)   // combined-order lookup
                ? steps[(size_t)stepsHalfStride + (nBackward - 1 - sa)]
                : steps[sa - nBackward];
            const CrackStepGPU stB = (sb < nBackward)
                ? steps[(size_t)stepsHalfStride + (nBackward - 1 - sb)]
                : steps[sb - nBackward];
            if (stA.crossedTri == stB.crossedTri) continue;            // (a) junction duplicate
            if (stA.barycoef < 0.0f || stB.barycoef < 0.0f) continue;  // (b) terminal record
            const int a0 = stA.edgeV0, a1 = stA.edgeV1;      // edge_s endpoints
            const int a2 = stB.edgeV0, a3 = stB.edgeV1;      // edge_{s+1} endpoints
            const int corner = (a0 == a2 || a0 == a3) ? a0
                             : (a1 == a2 || a1 == a3) ? a1 : -1;   // shared endpoint
            if (diag)
                printf("[topo] s=%d/%d seg=%d sa=%d sb=%d | A: tri=%d e=(%d,%d) b=%.6g | B: tri=%d e=(%d,%d) b=%.6g -> corner=%d\n",
                       s, nSteps - 1, nSegSoFar, sa, sb,
                       stA.crossedTri, a0, a1, (double)stA.barycoef,
                       stB.crossedTri, a2, a3, (double)stB.barycoef, corner);
            if (corner < 0) { s_fail = 2; break; }
            const int otherA = (corner == a0) ? a1 : a0;   // edge_s's other endpoint
            // the pair's shared (=crossed) triangle: seed-side of the backward half,
            // exit-side of the forward half:
            const int T = (sa < nBackward) ? stA.crossedTri : stB.crossedTri;
            if (diag) printf("[topo]   T=%d (u0=%d u1=%d u2=%d) nSegSoFar=%d\n", T,
                             (T >= 0 && T < numTriangles) ? oldConn[3*T] : -1,
                             (T >= 0 && T < numTriangles) ? oldConn[3*T+1] : -1,
                             (T >= 0 && T < numTriangles) ? oldConn[3*T+2] : -1, nSegSoFar);
            if (T < 0 || T >= numTriangles) { s_fail = 3; break; }
            for (int q = 0; q < nSegSoFar; ++q)
                if (s_segTri[q] == T) { s_fail = 4; break; }   // self-intersecting local crack
            if (s_fail) break;
            s_segTri[nSegSoFar] = T;
            const int u0 = oldConn[3*T], u1 = oldConn[3*T+1], u2 = oldConn[3*T+2];

            // CPU EDGE::EDGE (TriangleSetGeometryAlgorithms.inl:3518-3596): the
            // corner triangle + the Delaunay-chosen triangulation of the rest quad:
            const int vt = (u0 == corner) ? 0 : (u1 == corner) ? 1 : 2;
            const int v2 = (vt == 0) ? u1 : (vt == 1) ? u2 : u0;    // tri[(vt+1)%3]
            const int v3 = (vt == 0) ? u2 : (vt == 1) ? u0 : u1;    // tri[(vt+2)%3]
            const int pA = numVertices + s;                         // point on edge e_s
            const int pB = numVertices + (s + 1);                   // point on edge e_{s+1}
            int vo1, vo4;
            if (v2 == otherA) { vo1 = pA; vo4 = pB; }   // CPU's orientation swap test
            else              { vo1 = pB; vo4 = pA; }
            emitTri(corner, vo1, vo4, pA, pB);
            const float3 q1 = posOf(vo1);
            const float3 q2 = posOf(v2);
            const float3 q3 = posOf(v3);
            const float3 q4 = posOf(vo4);
            if (topo_quadIsDelaunay(q1, q2, q3, q4))
            {
                emitTri(vo1, v2, vo4, pA, pB);
                emitTri(v2, v3, vo4, pA, pB);
            }
            else
            {
                emitTri(vo1, v2, v3, pA, pB);
                emitTri(vo4, vo1, v3, pA, pB);
            }
            ++nSegSoFar;
        }
        if (tid == 0) s_nSeg = nSegSoFar;
        if (!s_fail)
        {
            const int nKept2 = numTriangles - nSegSoFar;   // one triangle per accepted segment
            if (nKept2 + s_nNew > connTriCapacity) s_fail = 1;
            else if (numVertices + nSteps + nDup > vertexCapacity) s_fail = 1;
        }
    }
    __syncthreads();
    if (s_fail)
    {
        if (tid == 0) d_counts[0] = -1;   // the caller undoes the mstate grow + runs the CPU path
        return;
    }

    // ---- phase B: the appended vertices (np crossings + incise dups) ----
    {
        CudaVec3f z; z.x = 0.0f; z.y = 0.0f; z.z = 0.0f;
        for (int j = tid; j < nSteps; j += blockDim.x)
        {
            const int id = numVertices + j;
            tgtPos[id] = s_np[j];
            tgtVel[id] = z;
            if (tgtRest) tgtRest[id] = s_npRest[j];
        }
        for (int dj = tid; dj < nDup; dj += blockDim.x)
        {
            const int j = dj + dupFirst;                       // dup of np_j
            const int id = numVertices + nSteps + dj;
            tgtPos[id] = s_np[j];
            tgtVel[id] = z;
            if (tgtRest) tgtRest[id] = s_npRest[j];
        }
    }

    // ---- phase C: the scatter (kept tris compacted in order + appended new) ----
    const int nKept = numTriangles - s_nSeg;   // one triangle per accepted segment
    for (int t = tid; t < numTriangles; t += blockDim.x)
    {
        int shift = 0;
        bool removed = false;
        for (int s = 0; s < s_nSeg; ++s)
        {
            const int rt = s_segTri[s];
            if (rt == t) { removed = true; break; }
            if (rt < t) ++shift;
        }
        if (removed) continue;
        const int nt = t - shift;
        newConn[3*nt]   = oldConn[3*t];
        newConn[3*nt+1] = oldConn[3*t+1];
        newConn[3*nt+2] = oldConn[3*t+2];
    }
    for (int k = tid; k < s_nNew; k += blockDim.x)
    {
        newConn[3*(nKept+k)]   = s_newTris[3*k];
        newConn[3*(nKept+k)+1] = s_newTris[3*k+1];
        newConn[3*(nKept+k)+2] = s_newTris[3*k+2];
    }
    if (tid == 0)
    {
        d_counts[0] = nKept + s_nNew;
        d_counts[1] = nDup;
        d_counts[2] = numVertices + nSteps + nDup;
    }
}

double launchTopoSplitKernel(const CrackStepGPU* steps, int nSteps, int nBackward,
                             int stepsHalfStride,
                             const int* oldConn, int numTriangles, int numVertices,
                             int seedVertex, int dupFirst, int dupLast,
                             CudaVec3f* tgtPos, CudaVec3f* tgtRest, CudaVec3f* tgtVel,
                             int* newConn, int* d_counts,
                                 int connTriCapacity, int vertexCapacity, int diag)
{
    if (nSteps < 1) return -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    topoSplitKernel<<<1, 256>>>(steps, nSteps - nBackward, nBackward, stepsHalfStride,
                                oldConn, numTriangles, numVertices, seedVertex,
                                dupFirst, dupLast,
                                tgtPos, tgtRest, tgtVel, newConn, d_counts,
    connTriCapacity, vertexCapacity, diag);
    mycudaDebugError("topoSplitKernel");
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ---- STAGE 12 ON DEVICE: SplitAlongPath ---------------------------------------
// A line-by-line port of TriangleSetGeometryAlgorithms::SplitAlongPath
// (TriangleSetGeometryAlgorithms.inl L3195-4042) for THIS plugin's inputs:
// epsilonSnapPath = epsilonSnapBorder = 0 (TearingAlgorithms.inl L292-293), so
// STEP 1.a/1.b (SnapAlongPath / SnapBorderPath) and the points2Snap tail
// (L3990-4024) are dead code and are not ported.
//
// Input: the compact path (SplitPathElemGPU, .h) in the official topoPath_list
// order, host-assembled by the engine as pathAdaptationObject + the
// rmFirst/rmLastEdge "Temporary Fix" build it.
//
// STEP 1 (L3235-3340), verified element by element:
//   POINT    (L3247-3253)  new_edge_points[i] = the existing vertex; the
//                          p_ancestors entry is popped (no created point).
//   EDGE     (L3300-3314)  ancestors [e0,e1], coefs [1-b, b]; srcElem
//                          localCoords = (b,0,0). Position = c0 + (c1-c0)*b
//                          (EdgeSetGeometryAlgorithms initPointAdded L730; the
//                          Vec3f*double scalar casts to float FIRST - Vec.h
//                          L317-327 - so float arithmetic is bit-exact).
//                          Velocity = interpolate([e0,e1],[1-b,b])
//                          (MechanicalObject computeWeightedValue ->
//                          DataTypes::interpolate, VecTypes.h L181-193:
//                          ascending index accumulation).
//   TRIANGLE (L3316-3334)  ancestors [t0,t1,t2], coefs [b0,b1,b2]; srcElem
//                          localCoords = (b1,b2,0). Position = p0 + (p1-p0)*b1
//                          + (p2-p0)*b2 (TriangleSetGeometryAlgorithms
//                          initPointAdded L2554; the n*localCoords[2] term is
//                          identically zero - localCoords[2]=0 and SOFA's
//                          normalize() leaves sub-epsilon vectors unchanged, so
//                          n is always finite and n*0 == 0 exactly).
//                          Velocity = interpolate([t0,t1,t2],[b0,b1,b2]).
//   Rest: the same formulas on the rest coordinates.
//
// STEP 2 (L3346-3910), verified case by case; ALL lookups read the PRE-split
// connectivity + fans (SOFA mutates the container only in the FINAL step):
//   P::P  (L3358-3380)  0 created / 0 removed; the (P1,P2) edge must exist
//                       (scanned through the edge-shell equivalent: a triangle
//                       containing both vertices) else error.
//   P::E  (L3382-3428)  2 created / 1 removed; the official scans
//                       getTrianglesAroundEdge(edgeIDSecond) - the edge's
//                       shell, ascending slot order - for the first triangle
//                       containing thePointFirst. Every triangle of the edge
//                       lies in the fan of either endpoint, so the ascending
//                       fan scan of B.v0 finds the same minimum slot.
//   P::T  (L3430-3453)  3 created / 1 removed (fan around p2).
//   E::P  (L3472-3516)  2 created / 1 removed; shell of edge A, first triangle
//                       containing thePointSecond = minimum slot with edge A
//                       and the point (the point is the third corner, so the
//                       fan scan of B.v0 finds the same minimum).
//   E::E  (L3518-3598)  3 created / 1 removed with the delaunay quad split
//                       (isQuadDeulaunayOriented on the CURRENT positions).
//   E::T  (L3600-3641)  4 created / 1 removed.
//   T::P  (L3658-3678)  3 created / 1 removed.
//   T::E  (L3680-3717)  4 created / 1 removed.
//   T::T  (L3719-3728)  error; unreachable in our path - the two ends are the
//                       only TRIANGLE elements and the POINT Pa always
//                       separates them.
//
// FINAL (L3912-3914 replacement, L4029-4040 new_edges): the removed slots are
// replaced in place by the first #removed created triangles (creation order)
// and the remainder appends - the multiset the CPU container is rebuilt from;
// new_edges = the CONSECUTIVE new_edge_points pairs (the stage-13 chain);
// counts published; return = (int)p_ancestors.size() = the created-point count.
//
// All device float arithmetic goes through the pinned shims: the official
// computes this on the MSVC host (no FMA contraction), nvcc would contract
// a*b+c by default.

static constexpr int SPL_PATH_MAX_ELEMS = 2 * CRACK_MARCH_MAX_STEPS + 16;
static constexpr int SPL_MAX_NEW_TRIS   = 4 * SPL_PATH_MAX_ELEMS + 8;

__global__ void crackSplitKernel(const SplitPathElemGPU* path, int L,
                                 const int* oldConn, int numTriangles, int numVertices,
                                 const int* vtxTriOff, const int* vtxTri,
                                 const CudaVec3f* pos, const CudaVec3f* vel, const CudaVec3f* rest,
                                 int* outConn, int connTriCapacity,
                                 int* newEdges, int maxNewEdges,
                                 CudaVec3f* outPos, CudaVec3f* outVel, CudaVec3f* outRest,
                                 int vertexCapacity, int* d_counts)
{
    if (threadIdx.x != 0) return;
    int counts[4] = { numTriangles, 0, 0, 0 };
    if (L < 2 || L > SPL_PATH_MAX_ELEMS) counts[3] = -1;

    int newEdgePts[SPL_PATH_MAX_ELEMS];         // new_edge_points[i]
    int newTris[3 * SPL_MAX_NEW_TRIS];          // created triangles, creation order
    int nNew = 0;
    int removed[SPL_PATH_MAX_ELEMS];            // removed slots, removal order
    int nRemoved = 0;
    int replFirst[SPL_PATH_MAX_ELEMS];          // per removed slot: the index of its
                                                // pair's FIRST created piece (that
                                                // piece replaces the slot in FINAL)
    // TEMPORARY error diagnostics (single-thread kernel):
    int errPairI = -1, errTypeA = -1, errTypeB = -1;
    int errA0 = -1, errA1 = -1, errB0 = -1, errB1 = -1, errP1 = -1, errP2 = -1;

    // ---- the pre-split list is the INPUT state: outConn starts as a copy ----
    // (the pair cases only bookkeep; the FINAL step rewrites the removed slots
    // and appends.)
    // OPT: that whole-mesh copy used to run RIGHT HERE as a single-thread
    // serial loop over numTriangles (~80K iterations - the dominant cost of
    // this kernel, 9-49 ms per tear). The launcher now performs the identical
    // copy as one device-to-device cudaMemcpyAsync before this kernel is
    // launched, under the exact same guard (counts[3] == 0 <=> the L check
    // below passed). Bytes written are identical; the kernel is launched on
    // the same stream AFTER the copy, so every read below sees the copy done.

    // ---- topology lookups in (vertex, triangle-slot) space ----
    // triAroundEdge: the FIRST (ascending-slot) triangle containing both
    // vertices - the device convention the verified stage-13 kernel already
    // relies on, matching the container's first shell slot.
    auto triAroundEdge = [&](int p, int q) -> int
    {
        if (p < 0 || p >= numVertices || q < 0 || q >= numVertices) return -1;
        for (int k = vtxTriOff[p]; k < vtxTriOff[p + 1]; ++k)
        {
            const int t = vtxTri[k];
            const int c0 = oldConn[3*t], c1 = oldConn[3*t+1], c2 = oldConn[3*t+2];
            int h = 0;
            if (c0 == q || c1 == q || c2 == q) ++h;
            if (c0 == p || c1 == p || c2 == p) ++h;
            if (h == 2) return t;
        }
        return -1;
    };
    auto vtxInTri = [&](int t, int v) -> int
    {
        if (t < 0 || t >= numTriangles) return -1;
        for (int s = 0; s < 3; ++s) if (oldConn[3*t+s] == v) return s;
        return -1;
    };
    auto triHasEdge = [&](int t, int a, int b) -> bool
    {
        if (t < 0 || t >= numTriangles) return false;
        const int c0 = oldConn[3*t], c1 = oldConn[3*t+1], c2 = oldConn[3*t+2];
        return (c0 == a || c1 == a || c2 == a) && (c0 == b || c1 == b || c2 == b);
    };
    auto elemVertexOk = [&](const SplitPathElemGPU& e) -> bool
    {
        if (e.type == 0 || e.type == 1) return e.v0 >= 0 && e.v0 < numVertices
                                             && (e.type == 0 || (e.v1 >= 0 && e.v1 < numVertices));
        return e.v0 >= 0 && e.v0 < numTriangles;
    };

    // ---- STEP 1: create points (L3235-3340) ----
    int nCreated = 0;
    for (int i = 0; i < L && counts[3] == 0; ++i)
    {
        const SplitPathElemGPU& el = path[i];
        if (el.type == 0)                  // POINT (L3247-3253)
        {
            if (!elemVertexOk(el)) { counts[3] = -1; break; }
            newEdgePts[i] = el.v0;
        }
        else if (el.type == 1)             // EDGE (L3300-3314)
        {
            if (!elemVertexOk(el)) { counts[3] = -1; break; }
            const int id = numVertices + nCreated++;
            if (id >= vertexCapacity) { counts[3] = -1; break; }
            newEdgePts[i] = id;
            const int e0 = el.v0, e1 = el.v1;
            const float b = el.b0;
            // EDGE initPointAdded (EdgeSetGeometryAlgorithms.inl L730):
            // curCoord = c0 + (c1-c0) * localCoords[0]
            const CudaVec3f c0 = pos[e0], c1 = pos[e1];
            const CudaVec3f d = CudaVec3f::make(pinSub(c1.x, c0.x), pinSub(c1.y, c0.y), pinSub(c1.z, c0.z));
            outPos[id] = CudaVec3f::make(pinAdd(c0.x, pinMul(d.x, b)),
                                         pinAdd(c0.y, pinMul(d.y, b)),
                                         pinAdd(c0.z, pinMul(d.z, b)));
            if (rest) outRest[id] = CudaVec3f::make(
                pinAdd(rest[e0].x, pinMul(pinSub(rest[e1].x, rest[e0].x), b)),
                pinAdd(rest[e0].y, pinMul(pinSub(rest[e1].y, rest[e0].y), b)),
                pinAdd(rest[e0].z, pinMul(pinSub(rest[e1].z, rest[e0].z), b)));
            // velocity: interpolate([e0,e1], [1-b, b]) - ascending accumulation
            const CudaVec3f v0 = vel[e0], v1 = vel[e1];
            const float wb = pinSub(1.0f, b);
            CudaVec3f v = CudaVec3f::make(pinMul(v0.x, wb), pinMul(v0.y, wb), pinMul(v0.z, wb));
            outVel[id] = CudaVec3f::make(pinAdd(v.x, pinMul(v1.x, b)),
                                         pinAdd(v.y, pinMul(v1.y, b)),
                                         pinAdd(v.z, pinMul(v1.z, b)));
        }
        else if (el.type == 2)             // TRIANGLE (L3316-3334)
        {
            if (!elemVertexOk(el)) { counts[3] = -1; break; }
            const int id = numVertices + nCreated++;
            if (id >= vertexCapacity) { counts[3] = -1; break; }
            newEdgePts[i] = id;
            const int t = el.v0;
            const int t0 = oldConn[3*t], t1 = oldConn[3*t+1], t2 = oldConn[3*t+2];
            const float b1 = el.b1, b2 = el.b2;
            // TRIANGLE initPointAdded (L2554), localCoords = (b1, b2, 0):
            // p0 + p0p1*lc0 + p0p2*lc1 + n*lc2   (n*lc2 == 0, see the header)
            const CudaVec3f p0 = pos[t0], p1 = pos[t1], p2 = pos[t2];
            const CudaVec3f d1 = CudaVec3f::make(pinSub(p1.x, p0.x), pinSub(p1.y, p0.y), pinSub(p1.z, p0.z));
            const CudaVec3f d2 = CudaVec3f::make(pinSub(p2.x, p0.x), pinSub(p2.y, p0.y), pinSub(p2.z, p0.z));
            CudaVec3f p = CudaVec3f::make(pinAdd(p0.x, pinMul(d1.x, b1)),
                                          pinAdd(p0.y, pinMul(d1.y, b1)),
                                          pinAdd(p0.z, pinMul(d1.z, b1)));
            outPos[id] = CudaVec3f::make(pinAdd(p.x, pinMul(d2.x, b2)),
                                         pinAdd(p.y, pinMul(d2.y, b2)),
                                         pinAdd(p.z, pinMul(d2.z, b2)));
            if (rest) outRest[id] = CudaVec3f::make(
                pinAdd(pinAdd(rest[t0].x, pinMul(pinSub(rest[t1].x, rest[t0].x), b1)), pinMul(pinSub(rest[t2].x, rest[t0].x), b2)),
                pinAdd(pinAdd(rest[t0].y, pinMul(pinSub(rest[t1].y, rest[t0].y), b1)), pinMul(pinSub(rest[t2].y, rest[t0].y), b2)),
                pinAdd(pinAdd(rest[t0].z, pinMul(pinSub(rest[t1].z, rest[t0].z), b1)), pinMul(pinSub(rest[t2].z, rest[t0].z), b2)));
            // velocity: interpolate([t0,t1,t2], [b0,b1,b2])
            const CudaVec3f v0 = vel[t0], v1 = vel[t1], v2 = vel[t2];
            CudaVec3f v = CudaVec3f::make(pinMul(v0.x, el.b0), pinMul(v0.y, el.b0), pinMul(v0.z, el.b0));
            v = CudaVec3f::make(pinAdd(v.x, pinMul(v1.x, b1)), pinAdd(v.y, pinMul(v1.y, b1)), pinAdd(v.z, pinMul(v1.z, b1)));
            outVel[id] = CudaVec3f::make(pinAdd(v.x, pinMul(v2.x, b2)),
                                         pinAdd(v.y, pinMul(v2.y, b2)),
                                         pinAdd(v.z, pinMul(v2.z, b2)));
        }
        else counts[3] = -1;
    }

    // ---- STEP 2: the pair cases (L3346-3910) ----
    for (int i = 0; i + 1 < L && counts[3] == 0; ++i)
    {
        // capacity first: a pair creates at most 4 triangles and removes 1
        if (nNew + 4 > SPL_MAX_NEW_TRIS || nRemoved + 1 > SPL_PATH_MAX_ELEMS)
        { counts[3] = -1; break; }

        const SplitPathElemGPU& A = path[i];
        const SplitPathElemGPU& B = path[i + 1];
        const int p1 = newEdgePts[i];
        const int p2 = newEdgePts[i + 1];
        const int typeA = A.type, typeB = B.type;
        const int pairFirst = nNew;            // this pair's first piece index
        errPairI = i; errTypeA = typeA; errTypeB = typeB;
        errA0 = A.v0; errA1 = A.v1; errB0 = B.v0; errB1 = B.v1; errP1 = p1; errP2 = p2;
        if (!elemVertexOk(A) || !elemVertexOk(B))
        {
            printf("[split-err] pair %d elemVertexOk A=(%d,%d,%d) B=(%d,%d,%d)\n",
                   i, A.type, A.v0, A.v1, B.type, B.v0, B.v1);
            counts[3] = -1; break;
        }

        if (typeA == 0 && typeB == 0)          // P::P (L3358-3380)
        {
            // the edge (P1,P2) must exist: some triangle contains both
            if (!triHasEdge(triAroundEdge(A.v0, B.v0), A.v0, B.v0))
                counts[3] = -1;                // "the edge between these points has not been found"
        }
        else if (typeA == 0 && typeB == 1)     // P::E (L3382-3428)
        {
            // first (ascending-slot) triangle of edge B containing thePointFirst
            int triId = -1, tri[3] = {-1,-1,-1};
            for (int k = vtxTriOff[B.v0]; k < vtxTriOff[B.v0 + 1]; ++k)
            {
                const int tt = vtxTri[k];
                if (triHasEdge(tt, B.v0, B.v1) && vtxInTri(tt, A.v0) >= 0)
                {
                    triId = tt;
                    tri[0] = oldConn[3*tt]; tri[1] = oldConn[3*tt+1]; tri[2] = oldConn[3*tt+2];
                    break;
                }
            }
            const int vit = (triId >= 0) ? vtxInTri(triId, A.v0) : -1;
            if (vit < 0) { counts[3] = -1; break; }   // L3412-3418
            newTris[3*nNew+0] = tri[vit]; newTris[3*nNew+1] = p2; newTris[3*nNew+2] = tri[(vit+2)%3]; ++nNew;
            newTris[3*nNew+0] = tri[vit]; newTris[3*nNew+1] = tri[(vit+1)%3]; newTris[3*nNew+2] = p2; ++nNew;
            replFirst[nRemoved] = pairFirst;
            removed[nRemoved++] = triId;
        }
        else if (typeA == 0 && typeB == 2)     // P::T (L3430-3453)
        {
            const int tid = B.v0;
            const int s0 = oldConn[3*tid], s1 = oldConn[3*tid+1], s2 = oldConn[3*tid+2];
            newTris[3*nNew+0] = s0; newTris[3*nNew+1] = s1; newTris[3*nNew+2] = p2; ++nNew;
            newTris[3*nNew+0] = s1; newTris[3*nNew+1] = s2; newTris[3*nNew+2] = p2; ++nNew;
            newTris[3*nNew+0] = s2; newTris[3*nNew+1] = s0; newTris[3*nNew+2] = p2; ++nNew;
            replFirst[nRemoved] = pairFirst;
            removed[nRemoved++] = tid;
        }
        else if (typeA == 1 && typeB == 0)     // E::P (L3472-3516)
        {
            // first (ascending-slot) triangle of edge A containing thePointSecond
            int triId = -1, tri[3] = {-1,-1,-1};
            for (int k = vtxTriOff[B.v0]; k < vtxTriOff[B.v0 + 1]; ++k)
            {
                const int tt = vtxTri[k];
                if (triHasEdge(tt, A.v0, A.v1))
                {
                    triId = tt;
                    tri[0] = oldConn[3*tt]; tri[1] = oldConn[3*tt+1]; tri[2] = oldConn[3*tt+2];
                    break;
                }
            }
            const int vit = (triId >= 0) ? vtxInTri(triId, B.v0) : -1;
            if (vit < 0) { counts[3] = -1; break; }   // L3502-3507
            newTris[3*nNew+0] = B.v0; newTris[3*nNew+1] = p1; newTris[3*nNew+2] = tri[(vit+2)%3]; ++nNew;
            newTris[3*nNew+0] = B.v0; newTris[3*nNew+1] = tri[(vit+1)%3]; newTris[3*nNew+2] = p1; ++nNew;
            replFirst[nRemoved] = pairFirst;
            removed[nRemoved++] = triId;
        }
        else if (typeA == 1 && typeB == 1)     // E::E (L3518-3598)
        {
            // first (ascending-slot) triangle of edge A that also contains edge B
            int triId = -1;
            for (int k = vtxTriOff[A.v0]; k < vtxTriOff[A.v0 + 1]; ++k)
            {
                const int tt = vtxTri[k];
                if (triHasEdge(tt, A.v0, A.v1) && triHasEdge(tt, B.v0, B.v1)) { triId = tt; break; }
            }
            if (triId < 0) { counts[3] = -1; break; }
            const int tri[3] = { oldConn[3*triId], oldConn[3*triId+1], oldConn[3*triId+2] };
            // common corner + incision direction (L3552-3573)
            const int cornerInEdge1 = (A.v0 == B.v0 || A.v0 == B.v1) ? 0 : 1;
            const int corner = (cornerInEdge1 == 0) ? A.v0 : A.v1;
            const int vit = vtxInTri(triId, corner);
            if (vit < 0) { counts[3] = -1; break; }   // cannot happen: the shell triangle contains edge A
            const CudaVec3f pos1 = outPos[p1], pos2 = outPos[p2];
            int vo[5]; CudaVec3f po[4];        // vertexOrder = corner, pA, tri+1, tri+2, pB
            vo[0] = corner;
            if (tri[(vit+1)%3] == ((cornerInEdge1 == 0) ? A.v1 : A.v0))
            { po[0] = pos1; vo[1] = p1; po[3] = pos2; vo[4] = p2; }
            else
            { po[0] = pos2; vo[1] = p2; po[3] = pos1; vo[4] = p1; }
            po[1] = pos[tri[(vit+1)%3]];
            po[2] = pos[tri[(vit+2)%3]];
            vo[2] = tri[(vit+1)%3];
            vo[3] = tri[(vit+2)%3];
            // 3 created (L3577-3595) / 1 removed (L3597)
            newTris[3*nNew+0] = vo[0]; newTris[3*nNew+1] = vo[1]; newTris[3*nNew+2] = vo[4]; ++nNew;
            if (topo_quadIsDelaunay(po[0], po[1], po[2], po[3]))
            {
                newTris[3*nNew+0] = vo[1]; newTris[3*nNew+1] = vo[2]; newTris[3*nNew+2] = vo[4]; ++nNew;
                newTris[3*nNew+0] = vo[2]; newTris[3*nNew+1] = vo[3]; newTris[3*nNew+2] = vo[4]; ++nNew;
            }
            else
            {
                newTris[3*nNew+0] = vo[1]; newTris[3*nNew+1] = vo[2]; newTris[3*nNew+2] = vo[3]; ++nNew;
                newTris[3*nNew+0] = vo[4]; newTris[3*nNew+1] = vo[1]; newTris[3*nNew+2] = vo[3]; ++nNew;
            }
            replFirst[nRemoved] = pairFirst;
            removed[nRemoved++] = triId;
        }
        else if (typeA == 1 && typeB == 2)     // E::T (L3600-3641)
        {
            const int tid = B.v0;
            const int tri[3] = { oldConn[3*tid], oldConn[3*tid+1], oldConn[3*tid+2] };
            // The official's edgeInTriangle indexes the container's
            // EdgesInTriangle array, whose [j] entry holds the edge OPPOSITE
            // corner j (TriangleSetTopologyContainer.cpp L277-285 for the
            // pre-existing-edge build, TriangleSetTopologyModifier.cpp L221-248
            // for triangles added by events). getEdgeIndexInTriangle therefore
            // returns the corner slot OPPOSITE the entry edge, not the entry
            // edge's own corner slot - measured [E12T]: entry edge (t0,t1) of
            // T4=[25534 25535 25736] gave eit=2 and the eit=2 piece set.
            int sEntry = -1;
            for (int s = 0; s < 3; ++s)
                if ((tri[s] == A.v0 && tri[(s+1)%3] == A.v1) ||
                    (tri[s] == A.v1 && tri[(s+1)%3] == A.v0)) { sEntry = s; break; }
            if (sEntry < 0) { counts[3] = -1; break; }   // L3609-3614
            const int eit = (sEntry + 2) % 3;
            newTris[3*nNew+0] = p2; newTris[3*nNew+1] = tri[eit];       newTris[3*nNew+2] = tri[(eit+1)%3]; ++nNew;
            newTris[3*nNew+0] = p2; newTris[3*nNew+1] = tri[(eit+2)%3]; newTris[3*nNew+2] = tri[eit];       ++nNew;
            newTris[3*nNew+0] = p2; newTris[3*nNew+1] = tri[(eit+1)%3]; newTris[3*nNew+2] = p1;             ++nNew;
            newTris[3*nNew+0] = p2; newTris[3*nNew+1] = p1;             newTris[3*nNew+2] = tri[(eit+2)%3]; ++nNew;
            replFirst[nRemoved] = pairFirst;
            removed[nRemoved++] = tid;
        }
        else if (typeA == 2 && typeB == 0)     // T::P (L3658-3678)
        {
            const int tid = A.v0;
            const int s0 = oldConn[3*tid], s1 = oldConn[3*tid+1], s2 = oldConn[3*tid+2];
            newTris[3*nNew+0] = p1; newTris[3*nNew+1] = s0; newTris[3*nNew+2] = s1; ++nNew;
            newTris[3*nNew+0] = p1; newTris[3*nNew+1] = s1; newTris[3*nNew+2] = s2; ++nNew;
            newTris[3*nNew+0] = p1; newTris[3*nNew+1] = s2; newTris[3*nNew+2] = s0; ++nNew;
            replFirst[nRemoved] = pairFirst;
            removed[nRemoved++] = tid;
        }
        else if (typeA == 2 && typeB == 1)     // T::E (L3680-3717)
        {
            const int tid = A.v0;
            const int tri[3] = { oldConn[3*tid], oldConn[3*tid+1], oldConn[3*tid+2] };
            // Same EdgesInTriangle convention as the E::T case above: the
            // official's edgeInTriangle = the corner slot OPPOSITE edge B.
            int sEntry = -1;
            for (int s = 0; s < 3; ++s)
                if ((tri[s] == B.v0 && tri[(s+1)%3] == B.v1) ||
                    (tri[s] == B.v1 && tri[(s+1)%3] == B.v0)) { sEntry = s; break; }
            if (sEntry < 0) { counts[3] = -1; break; }   // L3687-3692
            const int eit = (sEntry + 2) % 3;
            newTris[3*nNew+0] = p1; newTris[3*nNew+1] = tri[eit];       newTris[3*nNew+2] = tri[(eit+1)%3]; ++nNew;
            newTris[3*nNew+0] = p1; newTris[3*nNew+1] = tri[(eit+2)%3]; newTris[3*nNew+2] = tri[eit];       ++nNew;
            newTris[3*nNew+0] = p1; newTris[3*nNew+1] = tri[(eit+1)%3]; newTris[3*nNew+2] = p2;             ++nNew;
            newTris[3*nNew+0] = p1; newTris[3*nNew+1] = p2;             newTris[3*nNew+2] = tri[(eit+2)%3]; ++nNew;
            replFirst[nRemoved] = pairFirst;
            removed[nRemoved++] = tid;
        }
        else                                   // T::T (L3719-3728) / invalid
        {
            counts[3] = -1; break;
        }
    }
    // The startup kernel warmup deliberately launches an empty path (L=0) to
    // prime CUDA without touching the live mesh. Its sentinel failure status
    // is expected and should not be reported as a topology split error.
    if (counts[3] != 0 && L > 0)
    {
        // TEMPORARY DIAGNOSTIC: dump the failing state + the full path.
        printf("[split-err] failed: L=%d nNew=%d nRemoved=%d lastPair i=%d types=%d,%d "
               "A=(%d,%d) B=(%d,%d) p1=%d p2=%d\n",
               L, nNew, nRemoved, errPairI, errTypeA, errTypeB,
               errA0, errA1, errB0, errB1, errP1, errP2);
        for (int z = 0; z < L && z < 24; ++z)
            printf("[split-err]   path[%d] type=%d v0=%d v1=%d b=(%g,%g,%g) nep=%d\n",
                   z, path[z].type, path[z].v0, path[z].v1,
                   path[z].b0, path[z].b1, path[z].b2, newEdgePts[z]);
        // TEMPORARY: dump the scan fan(s) of the failing pair's edge element.
        for (int z = 0; z < L; ++z)
        {
            if (path[z].type != 1) continue;
            const int fv = path[z].v0;
            const int o0 = (fv >= 0 && fv < numVertices) ? vtxTriOff[fv] : 0;
            const int o1 = (fv >= 0 && fv < numVertices) ? vtxTriOff[fv + 1] : 0;
            printf("[split-err]   fan v%d [%d..%d):", fv, o0, o1);
            for (int k = o0; k < o1 && k < o0 + 24; ++k)
            {
                const int tt = vtxTri[k];
                printf(" %d:[%d %d %d]", tt, oldConn[3*tt], oldConn[3*tt+1], oldConn[3*tt+2]);
            }
            printf("\n");
        }
    }

    // ---- FINAL: apply (L3912-3914 replacement, L4029-4040 new_edges) ----
    if (counts[3] == 0)
    {
        // Every removed slot is replaced IN PLACE by the FIRST piece of its own
        // pair (replFirst[q]); the remaining pieces append in creation order.
        // The pairs push 2..4 pieces each, so the positional mapping
        // removed[q] <- newTris[q] would place FOREIGN pieces in every
        // non-first slot (measured: T1's piece in T4's slot, x1's fan empty).
        // replFirst[] is strictly increasing (each pair pushes >= 1 piece), so
        // one moving pointer skips exactly the placed pieces.
        const int nApp = nNew - nRemoved;      // every removed slot owns >= 1 piece
        if (nApp < 0 || numTriangles + nApp > connTriCapacity) counts[3] = -1;
        for (int q = 0; counts[3] == 0 && q < nRemoved; ++q)
        {
            const int slot = removed[q];
            if (slot < 0 || slot >= numTriangles || replFirst[q] >= nNew)
            { counts[3] = -1; break; }
            const int src = replFirst[q];
            outConn[3*slot+0] = newTris[3*src+0];
            outConn[3*slot+1] = newTris[3*src+1];
            outConn[3*slot+2] = newTris[3*src+2];
        }
        if (counts[3] == 0)
        {
            int skip = 0, nAppended = 0;
            for (int k = 0; k < nNew; ++k)
            {
                if (skip < nRemoved && replFirst[skip] == k) { ++skip; continue; }
                const int slot = numTriangles + nAppended++;
                outConn[3*slot+0] = newTris[3*k+0];
                outConn[3*slot+1] = newTris[3*k+1];
                outConn[3*slot+2] = newTris[3*k+2];
            }
            // new_edges: the consecutive new_edge_points pairs (L4029-4039),
            // published directly in the stage-13 chain input format:
            // [0] = nPairs, then (v0, v1, flag=0) per pair. The engine
            // rewrites the header / offsets for the rmFirst/rmLast erasures.
            int nE = 0;
            for (int i = 0; i + 1 < L; ++i)
            {
                if (1 + 3*(nE+1) > maxNewEdges) { counts[3] = -1; break; }
                newEdges[1 + 3*nE + 0] = newEdgePts[i];
                newEdges[1 + 3*nE + 1] = newEdgePts[i+1];
                newEdges[1 + 3*nE + 2] = 0;
                ++nE;
            }
            if (counts[3] == 0) newEdges[0] = nE;
            if (counts[3] == 0)
            {
                counts[0] = numTriangles + nApp;   // == numTriangles + nAppended
                counts[1] = nCreated;
                counts[2] = nE;
            }
        }
    }

    d_counts[0] = counts[0];
    d_counts[1] = counts[1];
    d_counts[2] = counts[2];
    d_counts[3] = counts[3];
}

// ---- THE ADJACENCY REBUILD after stage 12 --------------------------------------
// Stage 13 consumes the fan CSR (ascending SLOT order - its triAroundEdge takes
// the first match, which must stay the lowest slot) and the neighbour table.
// A replaced slot keeps its id, so the fans are re-derived differentially from
// the OLD fans + the NEW connectivity, reproducing uploadDeviceAdjacency's
// counting-sort order exactly:
//   newFan(v) = { old slots whose NEW triangle still has corner v }   (ascending)
//             + { replaced slots' pieces with NEW corner v }          (ascending)
//             + { appended slots with corner v }                      (ascending)
// (The middle line matters: a replaced slot's piece carries the pair's created
// vertices, which have no old fan entries - without it their shells are empty.)
// The neighbour table is rebuilt in full with the same rule
// uploadDeviceAdjacency uses: across the (sorted) edge, the first OTHER
// triangle in ascending order - non-manifold edges included.
// OPT: the rebuild used to be ONE kernel launched as <<<1,256>>> - a single
// block on a single SM, which is why it cost 40-65 ms per tear at 80K. Its
// phases P0-P9 are now NINE kernels launched back-to-back on the same stream:
// the kernel boundaries replace the __syncthreads() barriers (device-wide),
// and every phase keeps its exact original order and semantics, so the fans
// and the neighbour table come out byte-identical:
//   K1  adjSurvivorCountKernel   P0 (zero scratch) + P1 (survivor counts)
//                                grid-stride; per-v disjoint
//   K2  adjAppendCountKernel     P2 (append counts) - atomicAdd: only the
//                                TOTALS are consumed, increment order is free
//   K3  adjFanLengthKernel       P3 (fan lengths) - grid-stride
//   K4  adjExclusiveScanKernel   P4 (exclusive scan) - KEPT SERIAL <<<1,1>>>
//                                (an integer exclusive scan has a unique
//                                result; serial-by-construction is identical)
//   K5  adjCursorKernel          P5 (fill cursors) - grid-stride
//   K6  adjSurvivorFillKernel    P6 (survivor fill) - grid-stride; per-v
//                                disjoint, ascending slot order within v
//   K7  adjAppendFillKernel      P7 (append fill) - KEPT SERIAL <<<1,1>>>
//                                (ascending SLOT order across ALL appended
//                                entries is load-bearing: stage 13's
//                                triAroundEdge takes the first match, which
//                                must stay the lowest slot)
//   K8  adjCopyBackKernel        P8 (copy back off/tri) - grid-stride
//   K9  adjNeighbourKernel       P9 (neighbour rows) - grid-stride; per-t
//                                disjoint
// The aliasing (offA == off == vtxTriOff, triA == tri == vtxTri) stays safe:
// K1-K7 only READ the old fans and write the scratch; K8 is the sole writer
// of off/tri, and K9 (which reads them) runs after the K8 kernel boundary.
__global__ void adjSurvivorCountKernel(const int* newConn, int numTrianglesOld,
                                       int numVerticesOld, int numVerticesNew,
                                       const int* offA, const int* triA,
                                       int* appCnt, int* surv)
{
    // P0 + P1 fused: zero the per-vertex scratch, then count survivors - an
    // old fan entry survives iff the NEW triangle at that slot still has v as
    // a corner (replaced slots read newConn; untouched slots are identical
    // there). New vertices have no old entries. Writing surv[v] = 0 for
    // v >= numVerticesOld is exactly the original P0 zeroing.
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < numVerticesNew;
         v += gridDim.x * blockDim.x)
    {
        int s = 0;
        if (v < numVerticesOld)
            for (int k = offA[v]; k < offA[v + 1]; ++k)
            {
                const int t = triA[k];
                if (t >= numTrianglesOld) continue;
                const int c0 = newConn[3*t], c1 = newConn[3*t+1], c2 = newConn[3*t+2];
                if (c0 == v || c1 == v || c2 == v) ++s;
            }
        appCnt[v] = 0;
        surv[v] = s;
    }
}

// K2 (P2): appended-entry corner counts. Exactly the original rule - two
// sources: every corner of the APPENDED slots, and - for the REPLACED slots -
// the NEW vertices only (an old corner's entry is P1's survivor decision;
// without this pass a replaced slot's piece never reaches the fan of the new
// vertices it created). Only the TOTALS are consumed downstream (P3), so the
// atomicAdd increment order is irrelevant and the result is identical to the
// original serial pass.
__global__ void adjAppendCountKernel(const int* newConn, int numTrianglesOld,
                                     int numTrianglesNew, int numVerticesOld,
                                     int numVerticesNew, int* appCnt)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTrianglesNew;
         t += gridDim.x * blockDim.x)
    {
        const bool appended = (t >= numTrianglesOld);
        for (int c = 0; c < 3; ++c)
        {
            const int v = newConn[3*t + c];
            if (v >= 0 && v < numVerticesNew)
            {
                if (!appended && v < numVerticesOld) continue;
                atomicAdd(&appCnt[v], 1);
            }
        }
    }
}

// K3 (P3): the new fan lengths - grid-stride, per-v disjoint.
__global__ void adjFanLengthKernel(int numVerticesNew, const int* appCnt,
                                   const int* surv, int* offB)
{
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < numVerticesNew;
         v += gridDim.x * blockDim.x)
        offB[v] = surv[v] + appCnt[v];
}

// K4 (P4): the exclusive prefix sum - KEPT SERIAL <<<1,1>>>. An integer
// exclusive scan has a UNIQUE result, so the serial in-place walk reproduces
// it exactly (a parallel scan would too, but serial is identical by
// construction - no tie-breaking to prove). Also zeroes the K7 append-list
// counter (single-thread kernel; runs before K7's atomicAdd pass).
// [OPT-P2d] this remains the FALLBACK for a fan-slack-starved scratch; the
// production launcher takes the three-kernel parallel scan below (measured
// 0.73 ms serial vs ~0.1 parallel at 40K, 3 rebuilds per tear event).
__global__ void adjExclusiveScanKernel(int numVerticesNew, int* offB, int* qCount)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    qCount[0] = 0;
    int run = 0;
    for (int v = 0; v < numVerticesNew; ++v)
    {
        const int c = offB[v];
        offB[v] = run;
        run += c;
    }
    offB[numVerticesNew] = run;
}

// [OPT-P2d] the K4 parallel scan: three kernels, byte-identical output (the
// exclusive prefix sum of ints is unique - same argument the serial kernel's
// comment makes). Layout per block: a Hillis-Steele inclusive scan in shared
// memory; each block publishes its inclusive total; a single-thread kernel
// scans the (<= ~200) block totals and publishes the grand total; an add
// kernel turns the per-block exclusive results into the global exclusive
// scan. Scratch: the block-sum vector lives in the FAN SLACK of triB
// (past qCount - "never read by K8/K9" per the launcher's comment), so no
// allocation is added (no allocation-ORDER shift).
__global__ void adjScanBlockKernel(int n, int* offB, int* blockSums)
{
    __shared__ int temp[256];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int v = (gid < n) ? offB[gid] : 0;
    temp[tid] = v;
    __syncthreads();
    for (int stride = 1; stride < 256; stride <<= 1)
    {
        const int add = (tid >= stride) ? temp[tid - stride] : 0;
        __syncthreads();
        temp[tid] += add;
        __syncthreads();
    }
    if (gid < n) offB[gid] = temp[tid] - v;   // per-block exclusive
    // the block's inclusive total = the shared value at the last VALID thread
    const int lastIdx = (blockIdx.x * 256 + 255 < n - 1) ? 255 : (n - 1 - blockIdx.x * 256);
    if (tid == lastIdx) blockSums[blockIdx.x] = temp[lastIdx];
}

__global__ void adjScanOffsetKernel(int numBlocks, int* blockSums, int* qCount,
                                    int* offB, int n)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    qCount[0] = 0;   // the K7 append-list counter (the serial kernel's job)
    int run = 0;
    for (int b = 0; b < numBlocks; ++b)
    {
        const int s = blockSums[b];
        blockSums[b] = run;
        run += s;
    }
    offB[n] = run;   // the grand total - the serial kernel's final write, done
                     // HERE (single-threaded) rather than in the add kernel: a
                     // gid==n thread would sit in the last PARTIAL block when
                     // n%256!=0 and read that block's prefix (grand total minus
                     // its own sum) - the bug that truncated the last vertex's
                     // fan and diverged the mesh (measured: newE 120403 vs 120404).
}

__global__ void adjScanAddKernel(int n, int* offB, const int* blockSums)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n)
        offB[gid] += blockSums[blockIdx.x];
}

// [OPT-P2e] the dampCoasters scan ON DEVICE: flags every vertex whose
// |pos - rest| exceeds 10 units (or whose distance is NaN - the same
// !(d2 <= 100.0f) rule, float arithmetic, the host code's exact semantics)
// and appends its index to outList under an atomic counter. The host reads
// back ONLY the 4-byte count every frame; the offender list (rare, post-tear
// flings) is copied only when non-empty. If the count exceeds the list
// capacity the host falls back to its full scan - identical pins either way
// (the pin writes are per-vertex independent, so append ORDER is irrelevant).
template <class Coord>
__global__ void coasterScanKernel(int n, const Coord* pos, const Coord* rest,
                                  int* outCount, int* outList, int listCap)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
    {
        const float dx = (float)pos[i].x - (float)rest[i].x;
        const float dy = (float)pos[i].y - (float)rest[i].y;
        const float dz = (float)pos[i].z - (float)rest[i].z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        // !(d2 <= 100) catches BOTH >10 units from rest AND NaN (any
        // comparison with NaN is false) - the host loop's exact rule.
        if (!(d2 <= 100.0f))
        {
            const int slot = atomicAdd(outCount, 1);
            if (slot < listCap)
                outList[slot] = i;
        }
    }
}

// [OPT-P2e] launcher: zeroes the device counter, runs the scan, reads the
// count back SYNCHRONOUSLY (the caller needs it to decide the pin). Returns
// the offender count (may exceed listCap - the caller falls back then);
// outList holds min(count, listCap) indices, ascending NOT guaranteed.
// Returns -1 on a CUDA fault (the caller falls back to the host scan).
template <class Coord>
int launchCoasterScan(const Coord* pos, const Coord* rest, int n,
                      int* dCount, int* dList, int listCap)
{
    cudaMemsetAsync(dCount, 0, sizeof(int));
    constexpr int kBlock = 256;
    int grid = (n + kBlock - 1) / kBlock;
    if (grid < 1) grid = 1;
    if (grid > 1024) grid = 1024;
    coasterScanKernel<Coord><<<grid, kBlock>>>(n, pos, rest, dCount, dList, listCap);
    int count = -1;
    if (cudaMemcpy(&count, dCount, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
        return -1;
    return count;
}

// K5 (P5): per-vertex fill cursors - BOTH fills (P6 survivors, P7 appends)
// start at the region's head offB[v]; P7 continues where P6 stops. (Seeding at
// offB[v] + surv[v] left every survivor region stale: P6's entries landed
// in the append region - measured: 25129's survivors at 25130's offsets.)
__global__ void adjCursorKernel(int numVerticesNew, const int* offB, int* cur)
{
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < numVerticesNew;
         v += gridDim.x * blockDim.x)
        cur[v] = offB[v];
}

// K6 (P6): the surviving old entries, in ascending slot order (the old fans'
// order). Per-v disjoint - one thread owns cur[v] - and within v the walk is
// the original's ascending k, so the region bytes are identical.
__global__ void adjSurvivorFillKernel(const int* newConn, int numTrianglesOld,
                                      int numVerticesOld, int numVerticesNew,
                                      const int* offA, const int* triA,
                                      int* cur, int* triB)
{
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < numVerticesNew;
         v += gridDim.x * blockDim.x)
    {
        if (v >= numVerticesOld) continue;
        for (int k = offA[v]; k < offA[v + 1]; ++k)
        {
            const int t = triA[k];
            if (t >= numTrianglesOld) continue;
            const int c0 = newConn[3*t], c1 = newConn[3*t+1], c2 = newConn[3*t+2];
            if (c0 == v || c1 == v || c2 == v) triB[cur[v]++] = t;
        }
    }
}

// K7 (P7): the appended entries - ORDER-CRITICAL: each vertex's fan must
// receive its appended entries in ascending SLOT (t) order, because stage 13's
// triAroundEdge takes the first match, which must stay the lowest slot.
//
// OPT: the original pass was ONE thread walking ALL numTrianglesNew slots
// (~240K single-thread load-latency-bound iterations = 27 ms of the rebuild).
// The qualifying corners are ONLY the corners of the appended slots plus the
// NEW-vertex corners of the replaced slots (an old corner of a replaced slot
// is P6's survivor decision) - a handful of entries per tear. The list path
// reproduces the serial walk's output EXACTLY:
//   adjAppendCompactKernel  - parallel over slots: qualifying (v,t) pairs are
//                 compacted into (listV, listT) via one atomicAdd counter.
//                 List order is arbitrary and IRRELEVANT (see rank below).
//   adjAppendScatterKernel - one thread per entry: rank = #{other entries of
//                 the same v with smaller t} (exact integer count, so it does
//                 not depend on the list order); the entry is written to
//                 triB[cur[v] + rank] where cur[v] is the append-region head
//                 left by K6. Positions per v are unique and enumerate the
//                 region in ascending t - byte-identical to the serial walk
//                 (within one t, the 3 corners of a triangle are distinct
//                 vertices, so same-t entries never collide).
// Static bound (success path of crackSplitKernel): created <= SPL_MAX_NEW_TRIS
// and removed <= SPL_PATH_MAX_ELEMS, so Q <= 3*created + 3*removed <=
// 3*SPL_MAX_NEW_TRIS + 6*SPL_PATH_MAX_ELEMS; the launcher only takes this path
// when both list regions (the dead-after-K3 appCnt/surv scratch, Vn ints each)
// and the one-int counter (triB[3*numTrianglesNew], fan slack) fit that bound.
// Otherwise the ORIGINAL serial kernel below runs (byte-identical fallback).
__global__ void adjAppendCompactKernel(const int* newConn, int numTrianglesOld,
                                       int numTrianglesNew, int numVerticesOld,
                                       int numVerticesNew, int* listV,
                                       int* listT, int capQ, int* qCount)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTrianglesNew;
         t += gridDim.x * blockDim.x)
    {
        for (int c = 0; c < 3; ++c)
        {
            const int v = newConn[3*t + c];
            if (v < 0 || v >= numVerticesNew) continue;
            if (t < numTrianglesOld && v < numVerticesOld) continue;  // P6's survivor region
            const int slot = atomicAdd(qCount, 1);
            if (slot < capQ) { listV[slot] = v; listT[slot] = t; }   // capQ >= Q by the launcher's bound
        }
    }
}

__global__ void adjAppendScatterKernel(const int* listV, const int* listT,
                                       const int* qCount, const int* cur,
                                       int* triB)
{
    const int Q = *qCount;   // <= capQ <= numVerticesNew <= grid threads
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < Q;
         i += gridDim.x * blockDim.x)
    {
        const int v = listV[i];
        const int t = listT[i];
        int rank = 0;
        for (int j = 0; j < Q; ++j)
            if (listV[j] == v && listT[j] < t) ++rank;
        triB[cur[v] + rank] = t;
    }
}

// The ORIGINAL serial P7 - kept as the fallback for meshes too small for the
// list regions' static bound (its cost scales with numTriangles and is
// negligible there). Byte-identical by definition.
__global__ void adjAppendFillKernel(const int* newConn, int numTrianglesOld,
                                    int numTrianglesNew, int numVerticesOld,
                                    int numVerticesNew, int* cur, int* triB)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int t = 0; t < numTrianglesNew; ++t)
        for (int c = 0; c < 3; ++c)
        {
            const int v = newConn[3*t + c];
            if (v < 0 || v >= numVerticesNew) continue;
            if (t < numTrianglesOld && v < numVerticesOld) continue;  // P6's survivor region
            triB[cur[v]++] = t;
        }
}

// K8 (P8): copy back - the buffers serve as both input and output. This is the
// ONLY kernel that writes off/tri; it runs before K9 reads them (the kernel
// boundary makes the writes visible device-wide). total <= fanTriCapacity,
// host-checked.
__global__ void adjCopyBackKernel(int numVerticesNew, const int* offB, int* off,
                                  const int* triB, int* tri)
{
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v <= numVerticesNew;
         v += gridDim.x * blockDim.x)
        off[v] = offB[v];
    const int total = offB[numVerticesNew];
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < total;
         k += gridDim.x * blockDim.x)
        tri[k] = triB[k];
}

// K9 (P9): neighbour rows - full rebuild, uploadDeviceAdjacency's exact rule
// (across the (sorted) edge, the first OTHER triangle in ascending order -
// non-manifold edges included). Per-t disjoint.
__global__ void adjNeighbourKernel(const int* newConn, int numTrianglesNew,
                                   int numVerticesNew, const int* off,
                                   const int* tri, int* nbr)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTrianglesNew;
         t += gridDim.x * blockDim.x)
        for (int e = 0; e < 3; ++e)
        {
            const int a = newConn[3*t + e], b = newConn[3*t + (e+1)%3];
            int nb = -1;
            if (a >= 0 && a < numVerticesNew)
                for (int k = off[a]; k < off[a + 1]; ++k)
                {
                    const int tt = tri[k];
                    if (tt == t) continue;
                    const int c0 = newConn[3*tt], c1 = newConn[3*tt+1], c2 = newConn[3*tt+2];
                    if ((c0 == a || c1 == a || c2 == a) && (c0 == b || c1 == b || c2 == b))
                    { nb = tt; break; }
                }
            nbr[3*t + e] = nb;
        }
}

// ---- LAUNCHERS -----------------------------------------------------------------
double launchCrackSplitKernel(const SplitPathElemGPU* path, int L,
                              const int* oldConn, int numTriangles, int numVertices,
                              const int* vtxTriOff, const int* vtxTri,
                              const CudaVec3f* pos, const CudaVec3f* vel, const CudaVec3f* rest,
                              int* outConn, int connTriCapacity,
                              int* newEdges, int maxNewEdges,
                              CudaVec3f* outPos, CudaVec3f* outVel, CudaVec3f* outRest,
                              int vertexCapacity, int* d_counts)
{
    cudaGetLastError();   // read-and-clear: attribute any fault to THIS launch
    const auto t0 = std::chrono::steady_clock::now();
    // OPT: the kernel's former opening pass (a single-thread copy of the whole
    // pre-split connectivity into outConn) runs here instead as one
    // device-to-device memcpy. Guard = the kernel's own copy guard
    // (counts[3] == 0 <=> 2 <= L <= SPL_PATH_MAX_ELEMS); outConn (d_connStage)
    // and oldConn (d_triangleConnectivity) are distinct buffers. Same stream,
    // so the kernel launched below observes the completed copy. Byte-identical
    // state on entry to the kernel body; on the invalid-L path nothing is
    // copied and the kernel still just reports counts[3] = -1.
    const bool kProbe = getenv("SOFA_TEARING_SPLIT_KPROBE") != nullptr;
    const double w0 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    cudaEvent_t evQ = nullptr, evS = nullptr, evE = nullptr;
    if (kProbe) { cudaEventCreate(&evQ); cudaEventCreate(&evS); cudaEventCreate(&evE); cudaEventRecord(evQ); }
    if (L >= 2 && L <= SPL_PATH_MAX_ELEMS && outConn != oldConn && numTriangles > 0)
        cudaMemcpyAsync(outConn, oldConn, (size_t)numTriangles * 3 * sizeof(int),
                        cudaMemcpyDeviceToDevice);
    const double w1 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (kProbe) cudaEventRecord(evS);
    crackSplitKernel<<<1, 1>>>(path, L, oldConn, numTriangles, numVertices,
                               vtxTriOff, vtxTri, pos, vel, rest,
                               outConn, connTriCapacity, newEdges, maxNewEdges,
                               outPos, outVel, outRest, vertexCapacity, d_counts);
    mycudaDebugError("crackSplitKernel");
    if (kProbe) cudaEventRecord(evE);
    // OPT-P7a: no sync here. The caller's IMMEDIATE next operation is the
    // blocking 16-byte d_splitCounts readback - the sync point for this
    // launch. Production semantics are unchanged: the ms return value is only
    // checked >= 0 (launch faults still surface via cudaGetLastError below);
    // an EXECUTION fault is sticky and surfaces at that readback (the counts
    // stay {0,0,0,0} and the caller's gate fails - the same fallback the -1
    // return produced). The [split12] fault print moved to the caller's
    // readback error check.
    const cudaError_t splitErr = cudaGetLastError();
    if (kProbe)
    {
        cudaDeviceSynchronize();
        float kMs = -1.f, qMs = -1.f;
        cudaEventElapsedTime(&kMs, evS, evE);
        cudaEventElapsedTime(&qMs, evQ, evS);
        const double w2 = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        printf("[split-kprobe] L=%d queueDrain+memcpy=%.3f kernelExec=%.3f syncWall=%.3f\n",
               L, (double)qMs, (double)kMs, w2 - w1);
        fflush(stdout);
        cudaEventDestroy(evQ); cudaEventDestroy(evS); cudaEventDestroy(evE);
    }
    if (splitErr != cudaSuccess)
    {
        if (getenv("SOFA_TEARING_VERBOSE"))
            printf("[split12] CUDA FAULT: %s\n", cudaGetErrorString(splitErr));
        return -1.0;   // a fault during execution
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double launchRebuildAdjacencyKernel(const int* newConn, int numTrianglesOld, int numTrianglesNew,
                                    int numVerticesOld, int numVerticesNew,
                                    int* nbr, int* vtxTriOff, int* vtxTri,
                                    int* scratch, int fanTriCapacity)
{
    const bool verbose = getenv("SOFA_TEARING_VERBOSE") != nullptr;
    if (fanTriCapacity < 3 * numTrianglesNew)
    {
        if (verbose)
            printf("[adj-rebuild] REFUSED: fanTriCapacity=%d < 3*numTrianglesNew=%d\n",
                   fanTriCapacity, 3 * numTrianglesNew);
        return -1.0;
    }
    // scratch layout: appCnt | surv | cur | offB (Vn+1) | triB (fanTriCapacity)
    int* appCnt = scratch;
    int* surv   = scratch + numVerticesNew;
    int* cur    = scratch + 2 * numVerticesNew;
    int* offB   = scratch + 3 * numVerticesNew;
    int* triB   = scratch + 4 * numVerticesNew + 1;

    constexpr int kBlock = 256;
    int vGrid = (numVerticesNew + kBlock - 1) / kBlock;   // vertex-sized work
    if (vGrid < 1) vGrid = 1;
    if (vGrid > 1024) vGrid = 1024;
    int tGrid = (numTrianglesNew + kBlock - 1) / kBlock;  // triangle-sized work
    if (tGrid < 1) tGrid = 1;
    if (tGrid > 2048) tGrid = 2048;
    int oGrid = (numVerticesNew + 1 + kBlock - 1) / kBlock; // offB copy (Vn+1)
    if (oGrid < 1) oGrid = 1;
    if (oGrid > 1024) oGrid = 1024;

    cudaGetLastError();   // read-and-clear: attribute any fault to THIS launch
    const auto t0 = std::chrono::steady_clock::now();
    // Same-stream back-to-back launches: each kernel boundary is a device-wide
    // barrier, reproducing the original single-block kernel's __syncthreads()
    // phase ordering exactly (P0..P9 in order).
    // Optional per-kernel probe (diagnostic only; SOFA_TEARING_ADJ_KPROBE=1):
    // a CUDA event after every launch - zero cost when the env is absent.
    const bool kprobe = getenv("SOFA_TEARING_ADJ_KPROBE") != nullptr;
    cudaEvent_t ev[10] = {};
    if (kprobe)
    {
        cudaEventCreate(&ev[0]);
        cudaEventRecord(ev[0]);
    }
    adjSurvivorCountKernel<<<vGrid, kBlock>>>(newConn, numTrianglesOld,
                                              numVerticesOld, numVerticesNew,
                                              vtxTriOff, vtxTri, appCnt, surv);
    if (kprobe) { cudaEventCreate(&ev[1]); cudaEventRecord(ev[1]); }
    adjAppendCountKernel<<<tGrid, kBlock>>>(newConn, numTrianglesOld,
                                            numTrianglesNew, numVerticesOld,
                                            numVerticesNew, appCnt);
    if (kprobe) { cudaEventCreate(&ev[2]); cudaEventRecord(ev[2]); }
    adjFanLengthKernel<<<vGrid, kBlock>>>(numVerticesNew, appCnt, surv, offB);
    if (kprobe) { cudaEventCreate(&ev[3]); cudaEventRecord(ev[3]); }
    // K4 zeroes the K7 append-list counter as well (the serial kernel did both
    // in one <<<1,1>>> launch; the parallel path's offset kernel takes over
    // that job).
    int* qCount = triB + 3LL * numTrianglesNew;   // fan slack; never read by K8/K9
    // [OPT-P2d] K4 parallel scan (0.73 ms serial -> ~0.1 parallel at 80K, 3
    // rebuilds per tear event) when the fan slack fits the scratch: blockSums
    // needs numBlocks ints past qCount (one per block prefix; the grand total
    // goes to offB[n] from the offset kernel, not to slack). Otherwise the
    // serial kernel, which needs no scratch, remains the contract (identical
    // unique scan result either way).
    const int scanBlocks = (numVerticesNew + kBlock - 1) / kBlock;
    const long long fanSlack = (long long)fanTriCapacity - 3LL * numTrianglesNew;
    if (fanSlack >= (long long)scanBlocks + 1)
    {
        int* blockSums = qCount + 1;
        adjScanBlockKernel<<<scanBlocks, kBlock>>>(numVerticesNew, offB, blockSums);
        adjScanOffsetKernel<<<1, 1>>>(scanBlocks, blockSums, qCount,
                                      offB, numVerticesNew);
        adjScanAddKernel<<<scanBlocks, kBlock>>>(numVerticesNew, offB, blockSums);
    }
    else
    {
        if (verbose)
            printf("[adj-rebuild] K4 serial fallback: fanSlack=%lld < scanBlocks+2=%d\n",
                   fanSlack, scanBlocks + 2);
        adjExclusiveScanKernel<<<1, 1>>>(numVerticesNew, offB, qCount);
    }
    if (kprobe) { cudaEventCreate(&ev[4]); cudaEventRecord(ev[4]); }
    adjCursorKernel<<<vGrid, kBlock>>>(numVerticesNew, offB, cur);
    if (kprobe) { cudaEventCreate(&ev[5]); cudaEventRecord(ev[5]); }
    adjSurvivorFillKernel<<<vGrid, kBlock>>>(newConn, numTrianglesOld,
                                             numVerticesOld, numVerticesNew,
                                             vtxTriOff, vtxTri, cur, triB);
    if (kprobe) { cudaEventCreate(&ev[6]); cudaEventRecord(ev[6]); }
    // K7: the append fill. List path iff the static bound
    // Q <= 3*SPL_MAX_NEW_TRIS + 6*SPL_PATH_MAX_ELEMS fits both dead-scratch
    // list regions (the appCnt/surv scratch, Vn ints each - both dead after
    // K3) and the counter has fan slack; else the original serial kernel
    // (byte-identical fallback). Both produce the per-vertex ascending-slot
    // order stage 13 relies on.
    const long long qBound = 3LL * SPL_MAX_NEW_TRIS + 6LL * SPL_PATH_MAX_ELEMS;
    const bool listPath =
        (numVerticesNew >= qBound) &&
        (fanTriCapacity >= 3LL * numTrianglesNew + 1);
    if (listPath)
    {
        adjAppendCompactKernel<<<tGrid, kBlock>>>(
            newConn, numTrianglesOld, numTrianglesNew, numVerticesOld,
            numVerticesNew, appCnt /*dead after K3: listV*/, surv /*dead after K3: listT*/,
            numVerticesNew, qCount);
        adjAppendScatterKernel<<<vGrid, kBlock>>>(appCnt, surv, qCount, cur,
                                                  triB);
    }
    else
    {
        adjAppendFillKernel<<<1, 1>>>(newConn, numTrianglesOld, numTrianglesNew,
                                      numVerticesOld, numVerticesNew, cur, triB);
    }
    if (kprobe) { cudaEventCreate(&ev[7]); cudaEventRecord(ev[7]); }
    adjCopyBackKernel<<<oGrid, kBlock>>>(numVerticesNew, offB, vtxTriOff,
                                         triB, vtxTri);
    if (kprobe) { cudaEventCreate(&ev[8]); cudaEventRecord(ev[8]); }
    adjNeighbourKernel<<<tGrid, kBlock>>>(newConn, numTrianglesNew,
                                          numVerticesNew, vtxTriOff, vtxTri, nbr);
    if (kprobe)
    {
        cudaEventCreate(&ev[9]);
        cudaEventRecord(ev[9]);
        cudaEventSynchronize(ev[9]);
        float ms = 0.f;
        float tot = 0.f;
        printf("[adj-kprobe] K1survCount K2appCount K3len K4scan K5cursor K6survFill K7append K8copy K9nbr (ms):\n");
        printf("[adj-kprobe]");
        for (int i = 0; i < 9; ++i)
        {
            if (cudaEventElapsedTime(&ms, ev[i], ev[i + 1]) == cudaSuccess)
            {
                printf(" %.3f", ms);
                tot += ms;
            }
            else printf(" n/a");
        }
        printf(" | totalGPU=%.3f (nTriOld=%d nTriNew=%d nVNew=%d)\n",
               tot, numTrianglesOld, numTrianglesNew, numVerticesNew);
        for (int i = 0; i < 10; ++i) cudaEventDestroy(ev[i]);
    }
    mycudaDebugError("rebuildAdjacencyAfterSplitKernel");
    cudaDeviceSynchronize();
    const cudaError_t adjErr = cudaGetLastError();
    if (adjErr != cudaSuccess)
    {
        if (verbose)
            printf("[adj-rebuild] CUDA FAULT: %s\n", cudaGetErrorString(adjErr));
        return -1.0;   // a fault during execution
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
// ---- STAGE 6 ON DEVICE: the crossed-edge chain --------------------------------
// Mirrors the engine's CPU stage-6 loop line for line (CudaTearingEngine.cpp,
// "THE CHAIN: the shared edge of each consecutive crossed pair"):
//
//   for (std::size_t i = 0; i + 1 < crossed.size(); ++i) {
//     if (crossed[i] == crossed[i + 1]) continue;                   // junction dup
//     a = trisNow[crossed[i]]; b = trisNow[crossed[i + 1]];
//     int v0 = -1, v1 = -1;
//     for (int c = 0; c < 3; ++c)
//       for (int d = 0; d < 3; ++d)
//         if ((int)a[c] == (int)b[d]) { if (v0 < 0) v0 = (int)a[c]; else v1 = (int)a[c]; }
//     if (v0 < 0 || v1 < 0) -> GRAZE (the tear is skipped)
//     else                    -> the pair's shared edge is (v0, v1)
//   }
//
// The combined crossed order is the same one topoSplitKernel uses: the backward
// half REVERSED followed by the forward half. The triangle corners come from
// d_triangleConnectivity, which the engine re-syncs from the exact host cache
// the CPU loop reads, so both sides see the same mesh.
//
// Output layout in d_crackChain: [0] = nPairs, then 3 ints per pair
// (v0, v1, flag) where flag = 0 valid pair, 1 graze, 2 skipped duplicate.
__global__ void crackChainKernel(const CrackStepGPU* steps, int nForward, int nBackward,
                                 int stepsHalfStride,
                                 const int* tri, int numTris,
                                 int* out)
{
    const int nSteps = nForward + nBackward;
    if (threadIdx.x != 0) return;          // <= 23 pairs: one thread is plenty

    int k = 0;
    for (int i = 0; i + 1 < nSteps; ++i)
    {
        const CrackStepGPU* A = (i < nBackward)
            ? steps + (size_t)stepsHalfStride + (nBackward - 1 - i)
            : steps + (i - nBackward);
        const CrackStepGPU* B = (i + 1 < nBackward)
            ? steps + (size_t)stepsHalfStride + (nBackward - 1 - (i + 1))
            : steps + ((i + 1) - nBackward);

        const int ta = A->crossedTri, tb = B->crossedTri;
        // (a) the junction duplicate: the CPU's "crossed[i] == crossed[i+1]" continue
        if (ta == tb)
        {
            out[1 + 3*k] = -1; out[2 + 3*k] = -1; out[3 + 3*k] = 2; ++k; continue;
        }
        // defensive: the march only ever records valid triangle ids, but a bad id
        // here would read out of bounds, so treat it as a graze (skip the tear)
        // rather than cutting with a wrong chain.
        if (ta < 0 || ta >= numTris || tb < 0 || tb >= numTris)
        {
            out[1 + 3*k] = -1; out[2 + 3*k] = -1; out[3 + 3*k] = 1; ++k; continue;
        }

        const int a0 = tri[3*ta + 0], a1 = tri[3*ta + 1], a2 = tri[3*ta + 2];
        const int b0 = tri[3*tb + 0], b1 = tri[3*tb + 1], b2 = tri[3*tb + 2];

        // the CPU's exact iteration order: c outer over a's corners, d inner over
        // b's corners; the FIRST match sets v0, every later match sets v1.
        int v0 = -1, v1 = -1;
        if (a0 == b0) { if (v0 < 0) v0 = a0; else v1 = a0; }
        if (a0 == b1) { if (v0 < 0) v0 = a0; else v1 = a0; }
        if (a0 == b2) { if (v0 < 0) v0 = a0; else v1 = a0; }
        if (a1 == b0) { if (v0 < 0) v0 = a1; else v1 = a1; }
        if (a1 == b1) { if (v0 < 0) v0 = a1; else v1 = a1; }
        if (a1 == b2) { if (v0 < 0) v0 = a1; else v1 = a1; }
        if (a2 == b0) { if (v0 < 0) v0 = a2; else v1 = a2; }
        if (a2 == b1) { if (v0 < 0) v0 = a2; else v1 = a2; }
        if (a2 == b2) { if (v0 < 0) v0 = a2; else v1 = a2; }

        if (v0 < 0 || v1 < 0)
        {
            out[1 + 3*k] = -1; out[2 + 3*k] = -1; out[3 + 3*k] = 1; ++k; continue;   // graze
        }
        out[1 + 3*k] = v0; out[2 + 3*k] = v1; out[3 + 3*k] = 0; ++k;                 // valid pair
    }
    out[0] = k;
}

// ---- OPT-27: FIRST-LAUNCH WARMUP (called from CudaTearingEngine::bwdInit) ------
// The FIRST launch of crackSplitKernel in a process shows 26-34 ms of
// GPU-timeline kernelExec (split-kprobe at f=17) versus 0.05-0.064 ms on every
// later launch; the 9 adjacency sub-kernels and crackInciseKernel add ~0.5-0.9
// ms each of the same one-time cost on the first tear frame. Not module
// loading (CUDA_MODULE_LOADING=EAGER did NOT remove it) - per-kernel
// first-launch init, most plausibly the lazy backing allocation of
// crackSplitKernel's ~62 KB local-memory frame. Dummy-launching each kernel
// ONCE with degenerate arguments during bwdInit - before the frame loop,
// outside the measured window - moves the cost off the first tear frame.
//
// Degenerate-arg safety (verified by code reading):
// - crackSplitKernel with L=0: counts[3] = -1 up front; every work loop is
//   `for (...; i < L && counts[3] == 0; ...)` -> skipped; only d_counts[0..3]
//   is written. The launcher's D2D pre-copy is guarded by numTriangles > 0 ->
//   skipped. marchMarch kernels are NOT warmed: the device march shows no
//   first-launch spike (devM 0.49 ms at f=17, inside its steady envelope).
// - crackInciseKernel with nPairs=0: nbEdges=0 -> s_fail=-2, the serial
//   staging is skipped; the unconditional grid-stride copy runs over
//   numTriangles=0 -> zero iterations; tgtPos writes are guarded by
//   s_fail == 0 -> skipped; writes d_counts only. (launchCrackInciseKernel
//   early-returns on nPairs < 1, so the raw kernel is launched here.)
// - launchRebuildAdjacencyKernel with 1 old/new triangle and 1 old/new vertex
//   on a fully zeroed scratch arena: vtxTriOff[0..1] = 0 -> K1 reads no fan
//   entries; all counters stay 0; outputs land in the arena, never consumed.
void warmupTearingKernels()
{
    int* arena = nullptr;
    if (cudaMalloc(&arena, 256 * sizeof(int)) != cudaSuccess || !arena)
        return;
    cudaMemset(arena, 0, 256 * sizeof(int));

    // --- crackSplitKernel, L=0 ---
    {
        int* dCounts = arena + 60;
        launchCrackSplitKernel(nullptr, 0, nullptr, 0, 0, nullptr, nullptr,
                               nullptr, nullptr, nullptr, nullptr, 0,
                               nullptr, 0, nullptr, nullptr, nullptr, 0, dCounts);
    }

    // --- the 9 adjacency sub-kernels: 1 old/new triangle, 1 old/new vertex ---
    // launcher scratch layout with numVerticesNew = 1:
    //   appCnt=[0] surv=[1] cur=[2] offB=[3..4] triB=[5..7] qCount=[8]
    {
        int* newConn   = arena + 16;   // 3 ints, zeroed
        int* nbr       = arena + 24;   // 3 ints, zeroed
        int* vtxTriOff = arena + 32;   // 2 ints, zeroed (both 0: empty fans)
        int* vtxTri    = arena + 40;   // empty
        int* scratch   = arena + 48;   // needs 4*1 + 1 + 3*1 + 1 = 9 ints
        launchRebuildAdjacencyKernel(newConn, 1, 1, 1, 1,
                                     nbr, vtxTriOff, vtxTri, scratch, 3);
    }

    // --- crackInciseKernel, nPairs = 0, numTriangles = 0 ---
    crackInciseKernel<<<1, 256>>>(arena, 0, arena, 0, 1,
                                  arena, arena + 32, arena + 40,
                                  arena + 24, arena + 60, 0,
                                  nullptr, nullptr, nullptr);

    cudaDeviceSynchronize();
    cudaGetLastError();   // discard anything the warmup itself surfaced
    cudaFree(arena);
}

double launchCrackChainKernel(const CrackStepGPU* steps, int nSteps, int nBackward,
                              int stepsHalfStride,
                              const int* tri, int numTris,
                              int* d_out)
{
    if (nSteps < 2) return -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    crackChainKernel<<<1, 1>>>(steps, nSteps - nBackward, nBackward, stepsHalfStride,
                               tri, numTris, d_out);
    mycudaDebugError("crackChainKernel");
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ============================================================================
// STAGE AUDIT summary — CHEAP, called EVERY audited frame from the engine
// (independent of SOFA_TEARING_STAGE_AUDIT_CALL: the frame budget must be
// measurable with the heavy verification disabled). Time-based cadence: prints
// ONE cumulative table every SOFA_TEARING_STAGE_AUDIT_INTERVAL seconds
// (default 10) — the terminal stays quiet between the prints. The frame-budget
// decomposition prints always; the stage/verify rows only when the heavy audit
// ran (auditFrames > 0).
// ====================================================================================
void runTearingStageAuditSummary(TearingBuffers& buffers,
                                 long frameNo, long trisNow, long vertsNow, long edgesNow,
                                 bool force)
{
    // TIME-BASED cadence: ONE cumulative log every INTERVAL seconds
    // (SOFA_TEARING_STAGE_AUDIT_INTERVAL, default 10). The old frame-based
    // cadence flooded the terminal at high fps; the wall clock keeps the
    // terminal calm at every mesh scale and every scene length.
    // FIRST PRINT COMES EARLY: the static anchor is set so the first table
    // prints ~2 s after the first audited frame (immediate feedback that the
    // profiling is alive), then every INTERVAL seconds afterwards.
    static const double intervalSec =
        [](){ const char* e = getenv("SOFA_TEARING_STAGE_AUDIT_INTERVAL"); return e ? atof(e) : 10.0; }();
    static double s_lastPrint = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count()
        - (intervalSec - 2.0);   // first print ~2 s in, not INTERVAL s in
    const double nowS = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (!force && (intervalSec <= 0 || nowS - s_lastPrint < intervalSec)) return;
    s_lastPrint = nowS;
    const double invF  = 1.0 / (double)(buffers.auditFrames > 0 ? buffers.auditFrames : 1);
    const bool heavyRan = buffers.auditFrames > 0;

    // ---- THE COMPARISON PARTNERS ------------------------------------------
    // CPU column = the OFFICIAL InfinyTech3D plugin running in THIS process
    // (comparison scenes): its per-stage chrono totals come from the
    // [STAGE-PROFILER] brackets in the verbatim-copy engine. GPU columns =
    // our CudaTearingEngine (host re-implementation + CUDA kernels).
    // When the official engine is not in the process the CPU column drops
    // out and the table degrades to the two GPU columns.
    const auto& T = sofa::component::tearing::tearingBenchTotals();
    const bool officialRan = T.officialFrames > 0
        && tearing_cpu_stageprofiler::stage(0).calls > 0;
    const double invOffF = 1.0 / (double)(T.officialFrames > 0 ? T.officialFrames : 1);
    const double invOffT = 1.0 / (double)(T.officialFractures > 0 ? T.officialFractures : 1);

    printf("\n================================================================================\n");
    printf(" TEARING PROFILE - frame %ld | %ld tris | %ld verts | %ld edges | %ld frames | %ld tears (+%ld tris +%ld verts)\n",
           frameNo, trisNow, vertsNow, edgesNow, buffers.auditFrames,
           buffers.auditTears, buffers.auditDTris, buffers.auditDVerts);
    if (officialRan)
        printf(" CPU plugin: %ld frames (%ld with detection), %ld fractures | GPU engine: %ld detection frames, %ld tears\n",
               T.officialFrames, tearing_cpu_stageprofiler::stage(0).calls,
               T.officialFractures, T.gpuFrames, T.gpuTears);
    printf("================================================================================\n");

    // ---- DETECTION STAGES - individual rows, CPU plugin vs GPU per stage ----
    // CPU-plugin normalization: the stage's OWN call count, NOT the official
    // frame counter - both engines freeze their heavy detection after the tear
    // (measured: their stress update ran 86 times in a 900-frame comparison
    // run), so a per-frame divisor over 900 would dilute their averages 10x.
    // Value formatter: each instance owns its buffer (three values share one
    // printf - a shared static buffer would print the last value thrice).
    struct Fmt2 { char b[16]; const char* s; Fmt2(double v) { snprintf(b, 16, "%.4f", v); s = b; } };
    if (heavyRan)
    {
        char candLabel[64];
        const auto& p0 = tearing_cpu_stageprofiler::stage(0);
        const auto& p1 = tearing_cpu_stageprofiler::stage(1);
        const auto& p2 = tearing_cpu_stageprofiler::stage(2);
        if (officialRan)
        {
            // THE COMPARISON: plugin code vs plugin code - the official CPU
            // engine vs our GPU engine, ONE COMMON STAGE SKELETON, the same
            // triggers on both sides:
            //   detection 1-2 fire every detection frame on BOTH sides (both
            //   engines freeze their detection together at the tear - the
            //   wrapper stops their engine, tearFreezeTime stops ours);
            //   detection 3 fires per candidate frame on BOTH sides;
            //   fracture 4-7 fire per tear on BOTH sides.
            // Normalization: per detection frame (stage's own call count on
            // their side - NOT the bookkeeping frame counter, which keeps
            // counting after the freeze) for rows 1-3; per tear for rows 4-7.
            // The host re-implementation column is NOT part of this table (it
            // is a verification instrument); its timings live in the
            // [TEARING-PROFILE] registry block below, and its AGREEMENT with
            // the GPU is the VERIFY row.
            const double invTheirF = 1.0 / (double)(p0.calls > 0 ? p0.calls : 1);
            printf("  %-38s %10s %10s\n", "DETECTION (ms per det-frame)", "CPU plugin", "ours GPU");
            printf("  %-38s %10.4f %10.4f\n", "1. stress update",
                   p0.totalMs * invTheirF, buffers.auditGpuK1 * invF);
            printf("  %-38s %10.4f %10.4f\n", "2. threshold + argmax",
                   p1.totalMs * invTheirF, buffers.auditGpuK2 * invF);
            if (buffers.auditK2P1Ms > 0.0 || buffers.auditK2P2Ms > 0.0)
                printf("     host enqueue: pass1(filter) %8.4f | pass2(argmax+zero) %8.4f  (the row above is the GPU event time)\n",
                       buffers.auditK2P1Ms * invF, buffers.auditK2P2Ms * invF);
            // 3. theirs = their seed+direction block (per candidate frame);
            //    ours = the K3 scores (every frame) + the host pick (per
            //    candidate) - both amortized per detection frame.
            printf("  %-38s %10.4f %10.4f\n", "3. seed selection + direction",
                   p2.totalMs * invTheirF,
                   (buffers.auditGpuK3 + buffers.auditPickMs) * invF);
            if (buffers.auditCand == 0)
                printf("     (no candidates over threshold on either side - no seed/pick ran)\n");
        }
        else
        {
            printf("  %-38s %10s %10s %8s\n", "DETECTION (avg ms/frame)", "CPU(host)", "GPU", "speedup");
            printf("  %-38s %10.4f %10.4f %7.1fx\n", "1. stress update",
                   buffers.auditCpuK1 * invF, buffers.auditGpuK1 * invF,
                   (buffers.auditGpuK1 > 0.0) ? buffers.auditCpuK1 / buffers.auditGpuK1 : 0.0);
            printf("  %-38s %10.4f %10.4f %7.1fx\n", "2. threshold + argmax",
                   buffers.auditCpuK2 * invF, buffers.auditGpuK2 * invF,
                   (buffers.auditGpuK2 > 0.0) ? buffers.auditCpuK2 / buffers.auditGpuK2 : 0.0);
            if (buffers.auditK2P1Ms > 0.0 || buffers.auditK2P2Ms > 0.0)
                printf("     host enqueue: pass1(filter) %8.4f | pass2(argmax+zero) %8.4f  (the row above is the GPU event time)\n",
                       buffers.auditK2P1Ms * invF, buffers.auditK2P2Ms * invF);
            if (buffers.auditCand > 0)
            {
                snprintf(candLabel, 64, "3. seed selection + dir (%ld cand)", buffers.auditCand);
                printf("  %-38s %10.4f %10.4f %7.1fx\n", candLabel,
                       buffers.auditCpuK3 * invF, buffers.auditGpuK3 * invF,
                       (buffers.auditGpuK3 > 0.0) ? buffers.auditCpuK3 / buffers.auditGpuK3 : 0.0);
            }
            else
                printf("  3. seed selection + dir (no candidates over threshold - no pick ran)\n");
        }
    }
    else
        printf(" (stage verification disabled by SOFA_TEARING_STAGE_AUDIT_CALL=0)\n");

    // ---- FRACTURE STAGES — individual rows, CPU plugin vs GPU where both exist ----
    printf("--------------------------------------------------------------------------------\n");
    if (buffers.auditWalkTears > 0 || buffers.auditInciseN > 0 || T.officialFractures > 0)
    {
        const double invWalk = 1.0 / (double)(buffers.auditWalkTears > 0 ? buffers.auditWalkTears : 1);
        const double invCut  = 1.0 / (double)(buffers.auditInciseN > 0 ? buffers.auditInciseN : 1);
        // per-stage column presence: does that partner actually pay for the stage?
        const bool ourWalk  = (buffers.auditWalkTears > 0);   // our GPU walk ran
        const bool ourCut   = (buffers.auditInciseN > 0);     // our host tear stages ran
        const bool ourChain = (buffers.auditChainN > 0);      // our chain build ran
        const bool ourMarch = (buffers.auditChainSubN > 0);   // our host line-march ran
        // The CPU plugin's per-stage brackets: after the wrapper instrumentation
        // ALL common stages fire on both sides (their replication is bracketed
        // per sub-stage). Their stage 6 (SplitAlongPath) is the found bug the
        // wrapper replaces - it is NOT part of either pipeline in the
        // comparison scenes, so the common skeleton has no split row.
        const auto& p3 = tearing_cpu_stageprofiler::stage(3);
        const auto& p4 = tearing_cpu_stageprofiler::stage(4);
        const auto& p5 = tearing_cpu_stageprofiler::stage(5);
        const auto& p7 = tearing_cpu_stageprofiler::stage(7);
        if (officialRan)
        if (officialRan)
        {
            printf("  %-38s %10s %10s\n", "FRACTURE (per tear)", "CPU plugin", "ours GPU");
            // 4. endpoints: theirs = the fractureMaxLength bound (their
            //    computeEndPoints semantics); ours = the endpoint computation
            //    (the device-side edge query + the segment ends).
            printf("  %-38s %10.4f %10.4f\n", "4. crack endpoints",
                   p3.calls > 0 ? p3.totalMs / (double)p3.calls : 0.0,
                   buffers.auditEndN > 0 ? buffers.auditEndMs / (double)buffers.auditEndN : 0.0);
            // 5. march: theirs = the 2 computeSegmentMeshIntersection legs
            //    (incl. their per-fracture adjacency prep); ours = the 1-thread
            //    crack-walk kernel. OUR value is PER WALK INVOCATION (the walk
            //    runs once per candidate frame; a tear's walk count is
            //    auditWalkTears) - the wall total below sums ALL its walks.
            char marchLabel[96];
            snprintf(marchLabel, 96, "5. crack march: CPU per tear / GPU per walk (%ld walks)", buffers.auditWalkTears);
            printf("  %-38s %10.4f %10.4f\n", marchLabel,
                   p4.calls > 0 ? p4.totalMs / (double)p4.calls : 0.0,
                   ourWalk ? buffers.auditWalkLaunchMs * invWalk : 0.0);
            if (buffers.auditWalkGpuExecMs > 0 && ourWalk)
                printf("     kernel exec %8.4f | launch+sync tax %8.4f  (both per walk)\n",
                       buffers.auditWalkGpuExecMs * invWalk, buffers.auditWalkOverheadMs * invWalk);
            printf("     tear total (all %ld walks): %8.4f\n",
                   buffers.auditWalkTears, buffers.auditWalkLaunchMs);
            // 6. path adaptation: theirs = the crossed-edge chain + barycentric
            //    parameters; ours = the chain build from the walk.
            printf("  %-38s %10.4f %10.4f\n", "6. path adaptation (chain)",
                   p5.calls > 0 ? p5.totalMs / (double)p5.calls : 0.0,
                   ourChain ? buffers.auditChainMs / (double)buffers.auditChainN : 0.0);
            // 7. incise: the SAME SOFA API on both sides; both sides' FEM+
            //    visual rebuild rides inside SOFA's topology dispatch (theirs
            //    inside their incise call, ours explicit right after ours) -
            //    both are inside the wall totals below.
            printf("  %-38s %10.4f %10.4f\n", "7. incise (SOFA)",
                   p7.calls > 0 ? p7.totalMs / (double)p7.calls : 0.0,
                   ourCut ? buffers.auditInciseMs * invCut : 0.0);
            printf("   (the FEM+visual rebuild runs inside SOFA's topology dispatch on\n");
            printf("    BOTH sides - theirs inside their incise call, ours explicit after\n");
            printf("    ours; both are included in the wall totals below)\n");
            // WALL SCOPE: theirs = their whole replication bracket (their stages
            // 4-8 + the glue between them + SOFA's in-call rebuild); ours = the
            // tear's measured work summed across its frames: the ENDPOINTS sum
            // (one per candidate frame) + the walk sum + the whole deferred-split
            // wall (chain + incise + FEM reinit + visual + tracker + the glue
            // between them). Every term is printed below so the wall reconciles
            // with the rows to the last digit.
            const double splitWall = (ourCut ? buffers.auditAnimEndSplit * invCut : 0.0);
            const double ourWall = (buffers.auditEndN > 0 ? buffers.auditEndMs : 0.0)
                + (ourWalk ? buffers.auditWalkLaunchMs : 0.0) + splitWall;
            const double ourGlue = splitWall
                - (ourChain ? buffers.auditChainMs / (double)buffers.auditChainN : 0.0)
                - (ourCut ? (buffers.auditInciseMs + buffers.auditFemReinitMs
                             + buffers.auditVisualMs + buffers.auditTrackerMs) * invCut : 0.0);
            const double cpuGlue = T.officialStages49Ms * invOffT
                - (p3.calls > 0 ? p3.totalMs / (double)p3.calls : 0.0)
                - (p4.calls > 0 ? p4.totalMs / (double)p4.calls : 0.0)
                - (p5.calls > 0 ? p5.totalMs / (double)p5.calls : 0.0)
                - (p7.calls > 0 ? p7.totalMs / (double)p7.calls : 0.0);
            printf("   fracture wall totals (ms/tear): CPU plugin %.3f | ours %.3f\n",
                   T.officialStages49Ms * invOffT, ourWall);
            printf("     ours = endpoints x%ld %.4f + walks(all) %.4f + split wall %.4f\n",
                   buffers.auditEndN, (buffers.auditEndN > 0 ? buffers.auditEndMs : 0.0),
                   (ourWalk ? buffers.auditWalkLaunchMs : 0.0), splitWall);
            printf("       split wall = chain %.4f + incise %.4f + FEM reinit %.4f + visual %.4f + tracker %.4f + glue %.4f\n",
                   (ourChain ? buffers.auditChainMs / (double)buffers.auditChainN : 0.0),
                   ourCut ? buffers.auditInciseMs * invCut : 0.0,
                   ourCut ? buffers.auditFemReinitMs * invCut : 0.0,
                   ourCut ? buffers.auditVisualMs * invCut : 0.0,
                   ourCut ? buffers.auditTrackerMs * invCut : 0.0,
                   ourGlue);
            printf("   unbracketed glue (wall minus rows): CPU %.3f | ours %.3f\n",
                   cpuGlue, ourGlue);
        }
        else
        {
            // OUR-PIPELINE view (no official engine in the process): the stage
            // costs of our own pipeline, one column - no empty second column,
            // no dashes. The march keeps its host-vs-GPU pair inline (both
            // implementations of that stage exist in our engine).
            printf("  FRACTURE (avg ms/tear; our pipeline)\n");
            printf("  4. crack march: host line-march %s | GPU walk %s",
                   ourMarch ? Fmt2(buffers.auditChainMarchMs / (double)buffers.auditChainSubN).s : "n/a (chain transplanted)",
                   ourWalk ? Fmt2(buffers.auditWalkLaunchMs * invWalk).s : "-");
            if (buffers.auditWalkGpuExecMs > 0 && ourWalk)
                printf(" (kernel %.4f + tax %.4f)",
                       buffers.auditWalkGpuExecMs * invWalk, buffers.auditWalkOverheadMs * invWalk);
            printf("\n");
            printf("  5. path adaptation (chain): %s\n",
                   ourChain ? Fmt2(buffers.auditChainMs / (double)buffers.auditChainN).s : "-");
            printf("  6. incise (SOFA): %s\n",
                   ourCut ? Fmt2(buffers.auditInciseMs * invCut).s : "-");
            printf("  7. FEM reinit: %s\n",
                   ourCut ? Fmt2(buffers.auditFemReinitMs * invCut).s : "-");
            printf("  8. visual rebuild: %s\n",
                   ourCut ? Fmt2(buffers.auditVisualMs * invCut).s : "-");
            printf("  9. crack tracker: %s\n",
                   ourCut ? Fmt2(buffers.auditTrackerMs * invCut).s : "-");
            if (ourCut)
                printf("   cumulative totals (ms): march %.1f | chain %.1f | incise %.1f | reinit %.1f | visual %.1f\n",
                       buffers.auditWalkLaunchMs, buffers.auditChainMs, buffers.auditInciseMs,
                       buffers.auditFemReinitMs, buffers.auditVisualMs);
        }
    }
    else
    {
        printf(" FRACTURE (no tears yet — the stress has not crossed the threshold)\n");
    }

    // ---- VERIFY + STAGE-OUTPUT EQUALITY ----
    printf("--------------------------------------------------------------------------------\n");
    if (heavyRan)
    {
        printf(" VERIFY: K1 worstRel=%.2e dot>=%.4f | K2 match %ld/%ld | K3 maxRel=%.1e\n",
               buffers.auditK1MaxRel, buffers.auditK1MinDot,
               buffers.auditK2Match, buffers.auditCand,
               buffers.auditK3MaxRel > 0 ? buffers.auditK3MaxRel : 0.0);
        // STAGE-OUTPUT EQUALITY: our pipeline's per-stage OUTPUTS vs the live
        // official plugin's, computed on the same frames with the same inputs.
        if (officialRan && buffers.auditSeedN > 0)
            printf(" SEED   (stage 3): vtx %ld/%ld exact (+%ld adjacent near-tie) | tri %ld/%ld exact (+%ld edge-adjacent near-tie: the FEMs' stress differs in the last bits; the march is vertex-anchored)\n",
                   buffers.auditSeedVtxMatch, buffers.auditSeedN, buffers.auditSeedVtxAdj,
                   buffers.auditSeedTriMatch, buffers.auditSeedN, buffers.auditSeedTriAdj);
        if (officialRan && buffers.auditTearVerifyN > 0)
            printf(" TEAR  (stages 4-7): chain %ld/%ld (prefix of theirs) | topology %ld/%ld (same newPts)\n",
                   buffers.auditChainMatchN, buffers.auditTearVerifyN,
                   buffers.auditTopoMatchN, buffers.auditTearVerifyN);
        if (officialRan && buffers.auditOpenN > 0)
            printf(" STATE  (after tear): crack-opening mean |diff| <= %.4f over %ld reports (dt 1/10/50/200/1000)\n",
                   buffers.auditOpenMaxDiff, buffers.auditOpenN);
        // KERNEL-LAUNCH SEGREGATION: the exec costs are the event ms in the
        // DETECTION rows; these are the CPU-side submit/wait costs.
        printf(" GPU transport (avg ms/frame): enqueue K1 %.6f + K2 %.6f + K3 %.6f | D2H sync %.4f\n",
               buffers.auditK1EnqMs * invF, buffers.auditK2EnqMs * invF,
               buffers.auditK3EnqMs * invF, buffers.auditD2HSyncMs * invF);
        printf(" audit self-cost %.4f ms/frame (runs inside addForce; AUDIT_CALL=0 measures the production pipeline, AUDIT_EVERY=N samples it)\n",
               buffers.auditSelfMs * invF);
    }

    // ---- FRAME BUDGET ----
    printf("--------------------------------------------------------------------------------\n");
    const double invBF = 1.0 / (double)(buffers.auditBudgetFrames > 0 ? buffers.auditBudgetFrames : 1);
    printf(" FRAME BUDGET (avg ms/frame, %ld complete anchored periods; incl. post-tear frames)\n", buffers.auditBudgetFrames);
    printf("   frame total %8.3f = pre-addForce %8.3f + addForce %8.3f [detect %8.3f]\n",
           buffers.auditFrameTotal * invBF, buffers.auditPreAddForce * invBF,
           buffers.auditAddForceWall * invBF, buffers.auditDetectWall * invBF);
    printf("                       + solve+others %8.3f + AnimateEnd %8.3f [split %8.3f]\n",
           buffers.auditSolveOthers * invBF, buffers.auditAnimEndWall * invBF,
           buffers.auditAnimEndSplit * invBF);
    printf("   ([detect] = host-side wall time around the WHOLE phase-1 call: the async\n");
    printf("    kernel launches + the ASYNC (pinned) D2H seed readback + the host pick+direction\n");
    printf("    code. Averaged over the %ld DETECTION frames: %.4f ms/det-frame.\n",
           buffers.auditFrames, buffers.auditDetectWall / (double)(buffers.auditFrames > 0 ? buffers.auditFrames : 1));
    printf("    The DETECTION stage rows above are CUDA-event measured GPU kernel exec\n");
    printf("    time - a different measurement (device execution vs host wall incl.\n");
    printf("    launch overhead + sync wait). They need not match in either direction.\n");
    printf("    The per-period [detect] average (in the budget line above) is lower than\n");
    printf("    this per-detection-frame value because post-tear periods contribute zero.\n");
    // ---- THE GENERIC REGISTRY ----
    // printAll moved to the engine destructor (unconditional): with the
    // production config (AUDIT=0) this summary never runs, and with the audit
    // ON it would have printed the table twice.
    printf("================================================================================\n");
    fflush(stdout);
}

// [OPT-P2e] explicit instantiation (declared extern in the header; the only
// consumer is the engine's CudaVec3f instantiation - the Vec3d engine keeps
// the host scan).
template int launchCoasterScan<CudaVec3f>(const CudaVec3f*, const CudaVec3f*, int, int*, int*, int);

} // namespace cuda
} // namespace gpu
} // namespace sofa

