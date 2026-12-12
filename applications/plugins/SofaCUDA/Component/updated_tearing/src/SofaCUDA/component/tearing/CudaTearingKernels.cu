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

// THEIR STAGES 4/5: computeTriangleToSkip + processTjunctionTriangle (BaseTearingEngine.inl L390-444)
// - the per-triangle "ignore" set.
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

// K1: computePrincipalStressKernel launch - FUSED with stage-2 pass 1.
void launchComputePrincipalStressKernel(const TriangleState* triangleState,
                                        int numTriangles,
                                        double* maxStress,
                                        CudaVec3d* principalDirGlobal,
                                        double2* eigenvalues,
                                        double threshold,
                                        double* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                        const int* skipFlag,
                                        int useSkipFlag,
                                        const int* skipList,
                                        int numSkip)
{
    const int BSIZE = 256;
    dim3 threads(BSIZE, 1);
    dim3 grid((numTriangles + BSIZE - 1) / BSIZE, 1);
    size_t smem = BSIZE * sizeof(double) + BSIZE * sizeof(int);

    computePrincipalStressKernel <<< grid, threads, smem >>> (
        triangleState,
        numTriangles,
        maxStress,
        principalDirGlobal,
        eigenvalues,
        threshold,
        blockMaxVal, blockMaxIdx, blockValid,
        skipFlag, useSkipFlag, skipList, numSkip
    );
    mycudaDebugError("computePrincipalStressKernel");
}

// K2: thresholdFilterArgmaxKernel launch (two-pass reduction using pre-allocated buffers).
void launchThresholdFilterArgmaxKernel(const double* maxStress, int numTriangles, double threshold,
                                       int* triangleIndexToBreak,
                                       double* blockMaxVal, int* blockMaxIdx, int* blockValid,
                                       int numBlocks,
                                       unsigned long long* vertexScore, int numVertices,
                                       TearingBuffers& buffers,
                                       const int* skipFlag,
                                       int useSkipFlag,
                                       const int* skipList,
                                       int numSkip)
{
    const int BSIZE = 256;
    size_t sharedMemPerBlock = BSIZE * sizeof(double) + BSIZE * sizeof(int);
    dim3 threads(BSIZE, 1);
    dim3 grid(numBlocks, 1);

// Pass 1: Block-wise filter + local max (STAGE-AUDIT: per-pass launch wall)
    const double p10 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    thresholdFilterLocalMaxKernel <<< grid, threads, sharedMemPerBlock >>> (
        maxStress, numTriangles, threshold,
        blockMaxVal, blockMaxIdx, blockValid,
        skipFlag, useSkipFlag, skipList, numSkip
    );
    mycudaDebugError("thresholdFilterLocalMaxKernel");
    buffers.auditK2P1Ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - p10;

    // Pass 2: Single block global reduction + vertexScore zeroing (K3 prep)
    dim3 grid2(1, 1);
    size_t sharedMemPerBlock2 = BSIZE * sizeof(double) + BSIZE * sizeof(int);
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
                                        const double* maxStress,
                                        const CudaVec3d* vertPos,
                                        int numTriangles, int numVertices,
                                        int method,
                                        unsigned long long* vertexScore)
{
    const int BSIZE = 256;    dim3 threads(BSIZE, 1);
    dim3 grid((numTriangles + BSIZE - 1) / BSIZE, 1);

    // NOTE: vertexScore is pre-zeroed inside K2 pass-2 (globalArgmaxKernel) in the
    // same stream ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ no separate cudaMemset launch needed here (one launch fewer).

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
                                                  const double* maxStress,
                                                  const CudaVec3d* vertPos,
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
                                          const CudaVec3d* principalDirGlobal,
                                          const CudaVec3d* vertPos,
                                          int triangleIndexToBreak,
                                          int vertexIndexToBreak,
                                          CudaVec3d* startPoint,
                                          CudaVec3d* fractureDirection)
{
    computeFractureDirectionKernel <<< 1, 1 >>> (
        triangleVertices, principalDirGlobal, vertPos,
        triangleIndexToBreak, vertexIndexToBreak,
        startPoint, fractureDirection
    );
    mycudaDebugError("computeFractureDirectionKernel");
}


__global__ void pickSeedKernel(const int* triangleVertices,
                               const unsigned long long* vertexScore,
                               const CudaVec3d* principalDirGlobal,
                               const CudaVec3d* vertPos,
                               int triangleIndexToBreak,
                               TearingBuffers::PickSeedResult* out,
                               int* vertexIndexToBreakOut,
                               CudaVec3d* startPointOut,
                               CudaVec3d* fractureDirectionOut)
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

    const CudaVec3d bestP = vertPos[best];
    out->px = bestP.x; out->py = bestP.y; out->pz = bestP.z;

    // n = normalize(cross(p1-p0, p2-p0)), explicit components in host order.
    const CudaVec3d p0 = vertPos[v0], p1 = vertPos[v1], p2 = vertPos[v2];
    const double d0x = __dsub_rn(p1.x, p0.x), d0y = __dsub_rn(p1.y, p0.y), d0z = __dsub_rn(p1.z, p0.z);
    const double e0x = __dsub_rn(p2.x, p0.x), e0y = __dsub_rn(p2.y, p0.y), e0z = __dsub_rn(p2.z, p0.z);
    const double nrx = __dsub_rn(__dmul_rn(d0y, e0z), __dmul_rn(d0z, e0y));
    const double nry = __dsub_rn(__dmul_rn(d0z, e0x), __dmul_rn(d0x, e0z));
    const double nrz = __dsub_rn(__dmul_rn(d0x, e0y), __dmul_rn(d0y, e0x));
    const double nl  = sqrt(__dadd_rn(__dadd_rn(__dmul_rn(nrx,nrx), __dmul_rn(nry,nry)), __dmul_rn(nrz,nrz)));
    const double nx  = (nl > 1e-6) ? nrx/nl : 1.0;
    const double ny  = (nl > 1e-6) ? nry/nl : 0.0;
    const double nz  = (nl > 1e-6) ? nrz/nl : 0.0;

    // fracture direction = normalize(cross(n, pDir))
    const CudaVec3d pDir = principalDirGlobal[triangleIndexToBreak];
    const double frx = __dsub_rn(__dmul_rn(ny, pDir.z), __dmul_rn(nz, pDir.y));
    const double fry = __dsub_rn(__dmul_rn(nz, pDir.x), __dmul_rn(nx, pDir.z));
    const double frz = __dsub_rn(__dmul_rn(nx, pDir.y), __dmul_rn(ny, pDir.x));
    const double fl  = sqrt(__dadd_rn(__dadd_rn(__dmul_rn(frx,frx), __dmul_rn(fry,fry)), __dmul_rn(frz,frz)));
    if (fl > 1e-6) { out->dx = frx/fl; out->dy = fry/fl; out->dz = frz/fl; }
    else { out->dx = 1.0; out->dy = 0.0; out->dz = 0.0; }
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

// PHASE 4: THE OFFICIAL PICK (their computeVertexBy{InverseDistance, Unweighted,Area}_WeightedAverage,
// BaseTearingEngine.inl L447-581) ON DEVICE.
__global__ void officialPickKernel(
    const int* __restrict__ triVerts,
    const CudaVec3d* __restrict__ pos,
    const CudaVec3d* __restrict__ rest,
    const double* __restrict__ maxStress,
    const CudaVec3d* __restrict__ principalDir,
    const int* __restrict__ fanOff,
    const int* __restrict__ fanTris,
    const int* __restrict__ ignoreFlag,
    const int* __restrict__ skipList,
    const int numSkip,
    const int hvt,
    const int numTriangles,
    const int numVertices,
    const int selMethod,
    const int useMask,
    int* outVtx,
    CudaVec3d* outPos,
    CudaVec3d* outDir,
    TearingBuffers::OfficialPickVerify* verifyOut)
{
    if (blockIdx.x || threadIdx.x) return;   // <<<1,1>>>
    if (verifyOut) { verifyOut->ok = 0; verifyOut->fanTrunc = 0; }   // stale-state reset (buffer persists across frames)
    if (hvt < 0 || hvt >= numTriangles) return;
    const int selT[3] = { triVerts[3 * hvt + 0], triVerts[3 * hvt + 1], triVerts[3 * hvt + 2] };

    // their d_trianglesToIgnore for this frame: the fixed-vertex flag row
    // (useMask) + the tjunction admissions + the user list - the same
    // predicate the host twin's isSkipped computes.
    auto skipped = [&](const int t) -> bool
    {
        if (useMask && t >= 0 && t < numTriangles && ignoreFlag[t]) return true;
        for (int q = 0; q < numSkip; ++q)
            if (skipList[q] == t) return true;
        return false;
    };

    // pass 1: the per-corner VALID fan sizes (their ValidTrianglesAround), in
    // the container's fan order; the verify lists are captured here. The fans
    // arrive PACKED per corner (fanOff has exactly 4 entries; the engine
    // gathered the 3 corners' container shells this frame - see the engine's
    // pack step), so the iteration is by CORNER INDEX, not vertex id.
    int validN[3] = { 0, 0, 0 };
    for (int c = 0; c < 3; ++c)
    {
        int n = 0;
        for (int q = fanOff[c]; q < fanOff[c + 1]; ++q)
        {
            const int t = fanTris[q];
            if (t < 0 || t >= numTriangles || skipped(t)) continue;
            if (verifyOut)
            {
                if (n < TearingBuffers::OPV_FAN_CAP)
                    verifyOut->fan[c][n] = t;
                else
                    verifyOut->fanTrunc = 1;
            }
            ++n;
        }
        validN[c] = n;
        if (verifyOut) verifyOut->fanN[c] = n;
    }
    int maxFan = validN[0];
    if (validN[1] > maxFan) maxFan = validN[1];
    if (validN[2] > maxFan) maxFan = validN[2];
    // the host's prefix D2H window: prefixStress has min(maxFan, nTris) rows
    const int nPrefix = (maxFan < numTriangles) ? maxFan : numTriangles;

    // their initTriangleInfo rest area (the `if (area)` gate), indexed by the VALID-fan loop counter k -
    // the prefix bug, order-semantic.
    auto prefixArea = [&](const int k) -> double
    {
        if (k < 0 || k >= numTriangles) return 0.0;
        const int a  = triVerts[3 * k + 0];
        const int b  = triVerts[3 * k + 1];
        const int cc = triVerts[3 * k + 2];
        if (a < 0 || a >= numVertices || b < 0 || b >= numVertices || cc < 0 || cc >= numVertices)
            return 0.0;
        const double ax = rest[a].x,  ay = rest[a].y,  az = rest[a].z;
        const double abx = rest[b].x - ax, aby = rest[b].y - ay, abz = rest[b].z - az;
        const double acx = rest[cc].x - ax, acy = rest[cc].y - ay, acz = rest[cc].z - az;
        const double nx = __dsub_rn(__dmul_rn(aby, acz), __dmul_rn(abz, acy));
        const double ny = __dsub_rn(__dmul_rn(abz, acx), __dmul_rn(abx, acz));
        const double nz = __dsub_rn(__dmul_rn(abx, acy), __dmul_rn(aby, acx));
        const double yx = __dsub_rn(__dmul_rn(ny, abz), __dmul_rn(nz, aby));
        const double yy = __dsub_rn(__dmul_rn(nz, abx), __dmul_rn(nx, abz));
        const double yz = __dsub_rn(__dmul_rn(nx, aby), __dmul_rn(ny, abx));
        const double yl = __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(yx, yx), __dmul_rn(yy, yy)), __dmul_rn(yz, yz)));
        const double al = __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(abx, abx), __dmul_rn(aby, aby)), __dmul_rn(abz, abz)));
        if (yl == 0.0 || al == 0.0) return 0.0;   // degenerate rest triangle
        const double cy = __ddiv_rn(__dadd_rn(__dadd_rn(__dmul_rn(acx, yx), __dmul_rn(acy, yy)), __dmul_rn(acz, yz)), yl);
        return __dmul_rn(__dmul_rn(0.5, al), cy);
    };

    double scores[3] = { 0.0, 0.0, 0.0 };
    for (int c = 0; c < 3; ++c)
    {
        const int v = selT[c];
        if (v < 0 || v >= numVertices) continue;   // unreachable: corrupt conn
        const double px = pos[v].x, py = pos[v].y, pz = pos[v].z;
        // FMA-SAFE: see the prefixArea note - every mul/add/div/sqrt below is
        // a round-to-nearest intrinsic so nvcc cannot contract a*b+c into a
        // one-rounding FMA (the host twin rounds twice; bit-exactness is the
        // A/B contract).
        double averageStress = 0.0;
        double sumArea = 0.0;
        int k = 0;   // the VALID-fan loop counter (their prefix index)
        for (int q = fanOff[c]; q < fanOff[c + 1]; ++q)
        {
            const int t = fanTris[q];
            if (t < 0 || t >= numTriangles || skipped(t)) continue;
            const double pA = prefixArea(k);
            if (pA != 0.0)                       // their `if (tFEMinfo.area)`
            {
                const double ps = (k < nPrefix) ? maxStress[k] : 0.0;
                if (selMethod == 0)
                {
                    // their weight (L584-629). The barycenter corners are
                    // container ids (unreachable OOB) - clamped only so a
                    // corrupt fan cannot fault the GPU; the host would UB on
                    // the same input.
                    const int t0 = triVerts[3 * t + 0];
                    const int t1 = triVerts[3 * t + 1];
                    const int t2 = triVerts[3 * t + 2];
                    const int g0 = (t0 >= 0 && t0 < numVertices) ? t0 : 0;
                    const int g1 = (t1 >= 0 && t1 < numVertices) ? t1 : 0;
                    const int g2 = (t2 >= 0 && t2 < numVertices) ? t2 : 0;
                    // their barycenter: double adds + double /3 (left-assoc:
                    // (p0 + p1) + p2, then the divide - each rounded)
                    const double bx = __ddiv_rn(__dadd_rn(__dadd_rn(pos[g0].x, pos[g1].x), pos[g2].x), 3.0);
                    const double by = __ddiv_rn(__dadd_rn(__dadd_rn(pos[g0].y, pos[g1].y), pos[g2].y), 3.0);
                    const double bz = __ddiv_rn(__dadd_rn(__dadd_rn(pos[g0].z, pos[g1].z), pos[g2].z), 3.0);
                    // their difference: double subtract, THEN the exact cast
                    // to double; the square in double is exact (a double's
                    // square fits the 53-bit mantissa) = their std::pow(p,2)
                    const double dx = (double)__dsub_rn(bx, px);
                    const double dy = (double)__dsub_rn(by, py);
                    const double dz = (double)__dsub_rn(bz, pz);
                    const double distance = __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz)));
                    const double epsilon = 1e-8;
                    const double w = (distance < epsilon)
                                   ? __ddiv_rn(1.0, __dadd_rn(distance, epsilon))
                                   : __ddiv_rn(1.0, distance);
                    // their accumulation: double += double per term, i.e. the
                    // double averageStress is promoted, the product rounds in
                    // double, the sum rounds in double, then one cast to double
                    averageStress = (double)__dadd_rn((double)averageStress,
                                                     __dmul_rn((double)fabs(ps), w));
                }
                else if (selMethod == 1)
                    averageStress = __dadd_rn(averageStress, fabs(ps));
                else
                {
                    // their method 2: double product + double accumulate, the
                    // sumArea in double (double->double exact, adds exact-order)
                    averageStress = __dadd_rn(averageStress, __dmul_rn(fabs(ps), pA));
                    sumArea = __dadd_rn(sumArea, (double)pA);
                }
            }
            ++k;   // advances for EVERY valid fan entry (their loop counter)
        }
        if (selMethod == 2 && sumArea != 0.0)
            averageStress = (double)__ddiv_rn((double)averageStress, sumArea);
        scores[c] = averageStress;
    }

    // THEIR TIE RULE (L493-494): a later corner wins.
    int kk = (scores[0] > scores[1]) ? 0 : 1;
    kk = (scores[kk] > scores[2]) ? kk : 2;
    const int picked = selT[kk];
    if (picked < 0 || picked >= numVertices) return;   // unreachable: corrupt fan
    *outVtx = picked;
    *outPos = pos[picked];

    // the fracture direction: n = the breaking triangle's normal from the
    // SAME three corner positions the host readback reads, dir =
    // normalize(cross(n, principalDirGlobal[hvt])) - the host's exact
    // expression and guards.
    const int a0 = selT[0], a1 = selT[1], a2 = selT[2];
    if (a0 >= 0 && a0 < numVertices && a1 >= 0 && a1 < numVertices && a2 >= 0 && a2 < numVertices)
    {
        const double p0x = pos[a0].x, p0y = pos[a0].y, p0z = pos[a0].z;
        const double p1x = pos[a1].x, p1y = pos[a1].y, p1z = pos[a1].z;
        const double p2x = pos[a2].x, p2y = pos[a2].y, p2z = pos[a2].z;
        // FMA-SAFE (see prefixArea): the host's two-rounding cross/normalize
        const double nrx = __dsub_rn(__dmul_rn(__dsub_rn(p1y, p0y), __dsub_rn(p2z, p0z)),
                                    __dmul_rn(__dsub_rn(p1z, p0z), __dsub_rn(p2y, p0y)));
        const double nry = __dsub_rn(__dmul_rn(__dsub_rn(p1z, p0z), __dsub_rn(p2x, p0x)),
                                    __dmul_rn(__dsub_rn(p1x, p0x), __dsub_rn(p2z, p0z)));
        const double nrz = __dsub_rn(__dmul_rn(__dsub_rn(p1x, p0x), __dsub_rn(p2y, p0y)),
                                    __dmul_rn(__dsub_rn(p1y, p0y), __dsub_rn(p2x, p0x)));
        const double nl = __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(nrx, nrx), __dmul_rn(nry, nry)), __dmul_rn(nrz, nrz)));
        const double nx2 = (nl > 1e-6) ? __ddiv_rn(nrx, nl) : 1.0;
        const double ny2 = (nl > 1e-6) ? __ddiv_rn(nry, nl) : 0.0;
        const double nz2 = (nl > 1e-6) ? __ddiv_rn(nrz, nl) : 0.0;
        const CudaVec3d pDir = principalDir[hvt];
        const double frx = __dsub_rn(__dmul_rn(ny2, pDir.z), __dmul_rn(nz2, pDir.y));
        const double fry = __dsub_rn(__dmul_rn(nz2, pDir.x), __dmul_rn(nx2, pDir.z));
        const double frz = __dsub_rn(__dmul_rn(nx2, pDir.y), __dmul_rn(ny2, pDir.x));
        const double fl = __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(frx, frx), __dmul_rn(fry, fry)), __dmul_rn(frz, frz)));
        CudaVec3d od;
        if (fl > 1e-6) { od.x = __ddiv_rn(frx, fl); od.y = __ddiv_rn(fry, fl); od.z = __ddiv_rn(frz, fl); }
        else            { od.x = 1.0;     od.y = 0.0;     od.z = 0.0;     }
        *outDir = od;
        if (verifyOut)
        {
            verifyOut->px = pos[picked].x;
            verifyOut->py = pos[picked].y;
            verifyOut->pz = pos[picked].z;
            verifyOut->dx = od.x;
            verifyOut->dy = od.y;
            verifyOut->dz = od.z;
        }
    }

    if (verifyOut)
    {
        verifyOut->ok = 1;   // only a completed run is trusted by the A/B
        verifyOut->vertex = picked;
        verifyOut->s0 = __float_as_int((float)scores[0]);
        verifyOut->s1 = __float_as_int((float)scores[1]);
        verifyOut->s2 = __float_as_int((float)scores[2]);
        verifyOut->sd0 = scores[0];
        verifyOut->sd1 = scores[1];
        verifyOut->sd2 = scores[2];
        verifyOut->maxFan = maxFan;
        verifyOut->nPrefix = nPrefix;
    }
}

void launchOfficialPickKernel(TearingBuffers& buffers, int triangleIndexToBreak,
                              int selMethod, int useMask,
                              int numTriangles, int numVertices,
                              bool wantVerify, bool probeScores)
{
    officialPickKernel <<< 1, 1 >>> (
        buffers.d_triangleVertices, buffers.d_vertexPos, buffers.d_vertexRest,
        buffers.d_maxStress, buffers.d_principalDirGlobal,
        buffers.d_pickFanOff, buffers.d_pickFan,
        buffers.d_ignoreFlag, buffers.d_pickSkipList, buffers.numPickSkip,
        triangleIndexToBreak, numTriangles, numVertices,
        selMethod, useMask,
        buffers.d_vertexIndexToBreak, buffers.d_fractureStartPoint,
        buffers.d_fractureDirection,
        (wantVerify || probeScores) ? buffers.d_officialPickVerify : nullptr
    );
    mycudaDebugError("officialPickKernel");
    // no sync - the same-stream consumer follows (production: the
    // endpoints/march chain; verify: the blocking verify-struct D2H)
}

// STAGE 7: computeEndPoints - the Losange construction, ON DEVICE
__global__ void endPointsKernel(const CudaVec3d* x, const int* tri,
                                const int* vtxTriOff, const int* vtxTri,
                                int numTris, int seed,
                                double paX, double paY, double paZ,
                                double ux, double uy, double uz,
                                double fractureMaxLength,
                                const CudaVec3d* paBuf, const CudaVec3d* dirBuf,
                                const int* idxBuf,
                                TearingBuffers::EndPointsResult* out)
{
    if (!(threadIdx.x == 0 && blockIdx.x == 0)) return;
    // DEVICE-RESIDENT INPUTS (stage-11-on-GPU redesign): the seed, Pa and the
    // leg unit vector come from the buffers the pick kernel wrote; the host
    // double args are ignored legacy (they carried the same bytes while the
    // fused readbacks ran). The unit vector recomputes Engine L3557-3560
    // bit-exactly: pinned intrinsics, no FMA (MSVC /fp:precise on the host).
    {
        seed = *idxBuf;
        const CudaVec3d PaD = *paBuf;
        paX = PaD.x; paY = PaD.y; paZ = PaD.z;
        const CudaVec3d hd = *dirBuf;
        const double dn = sqrt(__dadd_rn(__dadd_rn(__dmul_rn(hd.x, hd.x), __dmul_rn(hd.y, hd.y)), __dmul_rn(hd.z, hd.z)));
        ux = (dn > 1e-12) ? __ddiv_rn(hd.x, dn) : 0.0;
        uy = (dn > 1e-12) ? __ddiv_rn(hd.y, dn) : 0.0;
        uz = (dn > 1e-12) ? __ddiv_rn(hd.z, dn) : 0.0;
    }
    const CudaVec3d Pa = CudaVec3d::make(paX, paY, paZ);
    // Body factored into devComputeEndPoints (CudaTearingKernels.h) so the
    // march-time refresh kernel runs the IDENTICAL expressions - see that
    // function's header comment. Lines 372-422 verbatim moved, nothing changed.
    devComputeEndPoints(x, tri, vtxTriOff, vtxTri, numTris, seed,
                        Pa, ux, uy, uz, fractureMaxLength,
                        reinterpret_cast<EndPointsDev*>(out));
}

void launchEndPointsKernel(TearingBuffers& buffers, int numTris, int seed,
                           double paX, double paY, double paZ,
                           double ux, double uy, double uz, double fractureMaxLength)
{
    // WEDGE FORENSICS gate (read once): SOFA_CUDA_EP_WEDGE=1 makes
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

// refreshSeedGeometryKernel - THE SAME-TIME GEOMETRY FIX.
__global__ void refreshSeedGeometryKernel(const CudaVec3d* x, const int* tri,
                                          const int* vtxTriOff, const int* vtxTri,
                                          int numTris,
                                          const int* idxBuf, const CudaVec3d* dirBuf,
                                          CudaVec3d* paBuf, EndPointsDev* epBuf,
                                          double fml, bool useLiteralOriginEndpoints)
{
    if (!(threadIdx.x == 0 && blockIdx.x == 0)) return;
    if (epBuf->ok == 0) return;              // their stage-4 admission: no march this frame
    const int seed = *idxBuf;
    if (seed < 0) return;
    // the endpoints kernel's own normalization of d_fractureDirection (L362-371):
    // pinned ops, bit-identical
    const CudaVec3d hd = *dirBuf;
    const double dn = sqrt(__dadd_rn(__dadd_rn(__dmul_rn(hd.x, hd.x), __dmul_rn(hd.y, hd.y)), __dmul_rn(hd.z, hd.z)));
    const double ux = (dn > 1e-12) ? __ddiv_rn(hd.x, dn) : 0.0;
    const double uy = (dn > 1e-12) ? __ddiv_rn(hd.y, dn) : 0.0;
    const double uz = (dn > 1e-12) ? __ddiv_rn(hd.z, dn) : 0.0;
    const CudaVec3d Pa = x[seed];            // THE FIX: current position, not pick-time
    *paBuf = Pa;                             // publish: stage-11 reads paBuf
    EndPointsDev fresh;
    devComputeEndPoints(x, tri, vtxTriOff, vtxTri, numTris, seed,
                        Pa, ux, uy, uz, fml, &fresh);
    // The upstream literal path leaves the two endpoint arguments at their
    // default origin value. Reproduce that only in the explicitly requested
    // literal-compatibility mode; the normal repaired path must retain the
    // actual seed +/- direction*length endpoints computed above.
    if (useLiteralOriginEndpoints && fresh.ok)
    {
        fresh.endBx = fresh.endBy = fresh.endBz = 0.;
        fresh.endCx = fresh.endCy = fresh.endCz = 0.;
    }
    // [MARCH-GATE forensic] the refresh can FLIP the device stage-4 verdict to 0 (their admission fails on
    // the refreshed post-solve geometry even though it passed at pick time).
    if (fresh.ok == 0)
        printf("[seed-refresh] devComputeEndPoints FAILED at march time (seed=%d Pa=(%.5,%.5,%.5)) - commit march will early-return on ep.ok==0, steps buffers keep the add-force fan-pick legs\n",
               seed, Pa.x, Pa.y, Pa.z);
    *epBuf = fresh;                          // publish: march + stage-11 read epBuf
}

void launchRefreshSeedGeometryKernel(TearingBuffers& buffers, int numTris, double fml, bool useLiteralOriginEndpoints)
{
    refreshSeedGeometryKernel <<< 1, 1 >>> (
        buffers.d_vertexPos, buffers.d_triangleVertices,
        buffers.d_vtxTriOff, buffers.d_vtxTri, numTris,
        buffers.d_vertexIndexToBreak, buffers.d_fractureDirection,
        buffers.d_fractureStartPoint,
        reinterpret_cast<EndPointsDev*>(buffers.d_endPoints), fml, useLiteralOriginEndpoints
    );
    mycudaDebugError("refreshSeedGeometryKernel");
}
void launchPickVertexAndFractureDirectionKernel(const int* triangleVertices,
                                                const unsigned long long* vertexScore,
                                                const CudaVec3d* principalDirGlobal,
                                                const CudaVec3d* vertPos,
                                                int triangleIndexToBreak,
                                                int* vertexIndexToBreak,
                                                CudaVec3d* startPoint,
                                                CudaVec3d* fractureDirection)
{
    pickVertexAndFractureDirectionKernel <<< 1, 1 >>> (
        triangleVertices, vertexScore, principalDirGlobal, vertPos,
        triangleIndexToBreak, vertexIndexToBreak,
        startPoint, fractureDirection
    );
    mycudaDebugError("pickVertexAndFractureDirectionKernel");
}

void launchMinMaxProjectionKernel(const CudaVec3d* vertPos, int numVertices,
                                   const CudaVec3d* fractureDirection,
                                   double* minProjOut, double* maxProjOut)
{
    // Initialize outputs: cudaMemset is BYTE-wise, so 0xFF bytes would produce the
    // NaN bit pattern 0xFFFFFFFF ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ NOT DBL_MAX. Initialize properly via a tiny
    // host->device copy (+DBL_MAX for the min-reduction init, -DBL_MAX for max).
    const double fPlusMax  =  DBL_MAX;
    const double fMinusMax = -DBL_MAX;
    cudaMemcpy(minProjOut, &fPlusMax,  sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(maxProjOut, &fMinusMax, sizeof(double), cudaMemcpyHostToDevice);

    const int BSIZE = 256;
    int numBlocks = min(65535, (numVertices + BSIZE - 1) / BSIZE);

minMaxProjectionKernel <<< numBlocks, BSIZE >>> (
        vertPos, numVertices, fractureDirection, minProjOut, maxProjOut
    );
    mycudaDebugError("minMaxProjectionKernel");
}

void launchComputeEndpointsKernel(const CudaVec3d* startPoint,
                                   const CudaVec3d* fractureDirection,
                                   double minProj, double maxProj,
                                   CudaVec3d* endPoint1, CudaVec3d* endPoint2)
{
    computeEndpointsKernel <<< 1, 1 >>> (
        startPoint, fractureDirection, minProj, maxProj, endPoint1, endPoint2
    );
    mycudaDebugError("computeEndpointsKernel");
}


// THE CRACK MARCH launcher the replicated official segment-mesh walk (see the kernel in
// CudaTearingKernels.h for the line-by-line provenance).
__global__ void marchPrecomputeKernel(const CudaVec3d* x, const int* tri, int numTris,
                                      const CudaVec3d* paBuf, double radius,
                                      MarchTriPrecomp* pre, unsigned char* preOk)
{
    const CudaVec3d Pa = *paBuf;
    const double r2 = radius * radius;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTris;
         t += gridDim.x * blockDim.x)
    {
        const CudaVec3d p0 = x[tri[3 * t + 0]];
        const CudaVec3d p1 = x[tri[3 * t + 1]];
        const CudaVec3d p2 = x[tri[3 * t + 2]];
        // centroid distance filter (plain math - heuristic only, see above)
        const double cx = (p0.x + p1.x + p2.x) / 3.0;
        const double cy = (p0.y + p1.y + p2.y) / 3.0;
        const double cz = (p0.z + p1.z + p2.z) / 3.0;
        const double dx = cx - Pa.x, dy = cy - Pa.y, dz = cz - Pa.z;
        const double d2 = dx * dx + dy * dy + dz * dz;
        unsigned char ok = (d2 <= r2) ? 1 : 0;

        // THE INVARIANTS - identical expression trees to marchLeg's inline
        CudaVec3d v_normal = cross(p2 - p0, p1 - p0);
        const double nvn = norm(v_normal);
        MarchTriPrecomp P;
        P.nvn = nvn;
        if (nvn >= 1e-10)
        {
            // componentwise division, not *(1/nvn) - the official's
            // `v_normal /= norm_v_normal` (see marchLeg)
            v_normal = CudaVec3d::make(__ddiv_rn(v_normal.x, nvn),
                                       __ddiv_rn(v_normal.y, nvn),
                                       __ddiv_rn(v_normal.z, nvn));
            const CudaVec3d v_01 = p1 - p0, v_12 = p2 - p1, v_20 = p0 - p2;
            P.v_normal = v_normal;
            P.v_01 = v_01; P.v_12 = v_12; P.v_20 = v_20;
            // [2M-VRAM] the edge normals are NOT stored: marchLeg recomputes
            // cross(v_ij, v_normal) from the loaded values - the identical
            // expression this kernel used to store (bit-exact, see the
            // struct comment).
        }
        else
        {
            ok = 0;   // degenerate: the march's inline path handles the break
            const CudaVec3d z = CudaVec3d::make(0.0, 0.0, 0.0);
            P.v_normal = z;
            P.v_01 = z; P.v_12 = z; P.v_20 = z;
        }
        pre[t] = P;
        preOk[t] = ok;
    }
}

void launchMarchPrecomputeKernel(TearingBuffers& buffers, int numTris, double radius)
{
    if (radius <= 0.0 || !buffers.d_marchPrecomp || !buffers.d_marchPrecompOk
        || numTris <= 0 || numTris > buffers.d_marchPrecompCap)
        return;   // feature off / no room: the march runs fully inline (production-identical)
    static bool announced = false;
    if (!announced)
    {
        announced = true;
        printf("[march-precomp] ACTIVE radius=%g (per-triangle invariant table, "
               "grid-stride over %d tris)\n", radius, numTris);
        fflush(stdout);
    }
    int blocks = (numTris + 255) / 256;
    if (blocks > 1024) blocks = 1024;   // grid-stride covers the rest
    // INSTRUMENTATION only under the tear-frame dump (production stays
    // sync-free: an event sync here would insert a pipeline bubble between
    // the precompute and the walk that production never pays).
    static const bool prof = getenv("SOFA_TEARING_TEARFRAME_DUMP") != nullptr;
    cudaEvent_t p0 = nullptr, p1 = nullptr;
    if (prof)
    {
        cudaEventCreate(&p0); cudaEventCreate(&p1);
        cudaEventRecord(p0);
    }
    marchPrecomputeKernel <<< blocks, 256 >>> (
        buffers.d_vertexPos, buffers.d_triangleConnectivity, numTris,
        buffers.d_fractureStartPoint, radius,
        buffers.d_marchPrecomp, buffers.d_marchPrecompOk);
    if (prof)
    {
        cudaEventRecord(p1);
        cudaEventSynchronize(p1);   // profiling-only sync (see the comment above)
        float pcMs = 0.0;
        if (cudaEventElapsedTime(&pcMs, p0, p1) == cudaSuccess)
            tearing_profile::add("gpu.stage11.marchPrecomp", (double)pcMs);
        cudaEventDestroy(p0); cudaEventDestroy(p1);
    }
    mycudaDebugError("marchPrecomputeKernel");
}

// [PHASE-6h v2: MARCH LINE-PROJECTION PREFILTER] fill kernel - the professor's refinement of the
// blast-radius idea, in its behavior-preserving form (the v1 pure tau-model diverged - see
__global__ void marchLinePrecomputeKernel(const CudaVec3d* x, const int* tri, int numTris,
                                          const EndPointsDev* epBuf,
                                          const CudaVec3d* paBuf, const CudaVec3d* dirBuf,
                                          double radius,
                                          MarchLineProj* lproj, unsigned char* lprojOk,
                                          int cap)
{
    const EndPointsDev ep = *epBuf;
    if (ep.ok == 0) return;   // their stage-4 admission: no march this frame
    const CudaVec3d Pa = *paBuf;
    const CudaVec3d hd = *dirBuf;
    // the walk's own unit direction (crackMarch2Kernel's prologue, verbatim)
    const double dn = sqrt(pinAdd(pinAdd(pinMul(hd.x, hd.x), pinMul(hd.y, hd.y)), pinMul(hd.z, hd.z)));
    const double ux = (dn > 1e-12) ? pinDiv(hd.x, dn) : 0.0;
    const double uy = (dn > 1e-12) ? pinDiv(hd.y, dn) : 0.0;
    const double uz = (dn > 1e-12) ? pinDiv(hd.z, dn) : 0.0;
    const CudaVec3d uC = CudaVec3d::make(ux, uy, uz);      // forward leg direction
    const CudaVec3d uB = CudaVec3d::make(-ux, -uy, -uz);   // backward leg direction

    const double r2 = radius * radius;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTris;
         t += gridDim.x * blockDim.x)
    {
        const CudaVec3d p0 = x[tri[3 * t + 0]];
        const CudaVec3d p1 = x[tri[3 * t + 1]];
        const CudaVec3d p2 = x[tri[3 * t + 2]];
        // centroid distance filter (plain math - heuristic only, see above)
        const double cx = (p0.x + p1.x + p2.x) / 3.0;
        const double cy = (p0.y + p1.y + p2.y) / 3.0;
        const double cz = (p0.z + p1.z + p2.z) / 3.0;
        const double dx = cx - Pa.x, dy = cy - Pa.y, dz = cz - Pa.z;
        unsigned char ok = (dx * dx + dy * dy + dz * dz <= r2) ? 1 : 0;

        CudaVec3d v_normal = cross(p2 - p0, p1 - p0);
        const double nvn = norm(v_normal);
        if (nvn >= 1e-10)
        {
            // componentwise division (the official's /=), see marchLeg
            v_normal = CudaVec3d::make(__ddiv_rn(v_normal.x, nvn),
                                       __ddiv_rn(v_normal.y, nvn),
                                       __ddiv_rn(v_normal.z, nvn));
        }
        else
        {
            ok = 0;   // degenerate: the march's inline path owns the official break
        }

        MarchLineProj P;
        if (ok)
        {
            const CudaVec3d pfirst[3] = { p0, p1, p2 };
            for (int leg = 0; leg < 2; ++leg)
            {
                const CudaVec3d u_R = (leg == 0) ? uC : uB;
                // the leg's ray projected into the triangle plane + its in-plane
                // normal (the two vectors every stored scalar derives from)
                const CudaVec3d u_T = u_R - v_normal * dot(u_R, v_normal);
                const CudaVec3d N_T = cross(u_T, v_normal);
                P.U2 = dot(u_T, u_T);
                P.B  = dot(u_R, N_T);
                for (int e = 0; e < 3; ++e)
                {
                    // the march's edge orientations: e = 0 -> (p0,p1), 1 -> (p1,p2),
                    // 2 -> (p2,p0)
                    const CudaVec3d pa = pfirst[e];
                    const CudaVec3d pb = pfirst[(e + 1) % 3];
                    P.A[e] = dot(pa - Pa, N_T);
                    P.G[e] = dot(pa - pb, N_T);
                }
                lproj[(size_t)leg * cap + t] = P;
                lprojOk[(size_t)leg * cap + t] = 1;
            }
        }
        else
        {
            // zero both halves (defined state; never consumed - ok = 0)
            P.U2 = 0.0; P.B = 0.0;
            P.A[0] = 0.0; P.A[1] = 0.0; P.A[2] = 0.0;
            P.G[0] = 0.0; P.G[1] = 0.0; P.G[2] = 0.0;
            lproj[t] = P;
            lproj[(size_t)cap + t] = P;
            lprojOk[t] = 0;
            lprojOk[(size_t)cap + t] = 0;
        }
    }
}

void launchMarchLinePrecomputeKernel(TearingBuffers& buffers, int numTris, double radius)
{
    if (radius <= 0.0 || !buffers.d_marchLineProj || !buffers.d_marchLineProjOk
        || numTris <= 0 || numTris > buffers.d_marchLineProjCap)
        return;   // feature off / no room: the march runs fully inline (production-identical)
    static bool announced = false;
    if (!announced)
    {
        announced = true;
        printf("[march-lineproj] ACTIVE radius=%g (per-(leg,triangle) line-projection prefilter table, "
               "grid-stride over %d tris, 2 legs x %d entries x 64 B)\n",
               radius, numTris, buffers.d_marchLineProjCap);
        fflush(stdout);
    }
    int blocks = (numTris + 255) / 256;
    if (blocks > 1024) blocks = 1024;   // grid-stride covers the rest
    // INSTRUMENTATION only under the tear-frame dump (production stays
    // sync-free - the same contract as launchMarchPrecomputeKernel above).
    static const bool prof = getenv("SOFA_TEARING_TEARFRAME_DUMP") != nullptr;
    cudaEvent_t p0 = nullptr, p1 = nullptr;
    if (prof)
    {
        cudaEventCreate(&p0); cudaEventCreate(&p1);
        cudaEventRecord(p0);
    }
    marchLinePrecomputeKernel <<< blocks, 256 >>> (
        buffers.d_vertexPos, buffers.d_triangleConnectivity, numTris,
        reinterpret_cast<const EndPointsDev*>(buffers.d_endPoints),
        buffers.d_fractureStartPoint, buffers.d_fractureDirection,
        radius,
        buffers.d_marchLineProj, buffers.d_marchLineProjOk,
        buffers.d_marchLineProjCap);
    if (prof)
    {
        cudaEventRecord(p1);
        cudaEventSynchronize(p1);   // profiling-only sync (see the comment above)
        float pcMs = 0.0;
        if (cudaEventElapsedTime(&pcMs, p0, p1) == cudaSuccess)
            tearing_profile::add("gpu.stage11.marchLinePrecomp", (double)pcMs);
        cudaEventDestroy(p0); cudaEventDestroy(p1);
    }
    mycudaDebugError("marchLinePrecomputeKernel");
}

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
                                 int startTriFwd, int startTriBwd,
                                 int traceTri,
                                 const void* marchPrecompDevice,
                                 const unsigned char* marchPrecompOkDevice,
                                 const void* marchLineProjDevice,
                                 const unsigned char* marchLineProjOkDevice,
                                 bool forceOfficialWalk)
{

    const auto t0 = std::chrono::steady_clock::now();
    // DETERMINISM: zero the FULL steps buffer before every march - MOVED INTO
    // the kernel (after the ep.ok admission) by the stage-11-on-GPU redesign:
    // a skipped launch (ok == 0) must leave the steps/nCrossed buffers STALE,
    // which is the exact byte state the det walkN/walkSteps hashes recorded
    // for those frames in the certified baseline.
    cudaEvent_t w0, w1;
    cudaEventCreate(&w0); cudaEventCreate(&w1);
    // [MARCH-FIRST-FAIL] env gate: SOFA_TEARING_MARCH_TRACE=1 makes marchLeg
    // print the first-iteration state of any leg that dies at n==1. Set/reset
    // around THIS launch only (stream-ordered symbol writes), like the wedge
    // forensics gate in launchEndPointsKernel.
    static const bool marchTrace = (getenv("SOFA_TEARING_MARCH_TRACE") != nullptr);
    if (marchTrace)
    {
        int v = 1; cudaMemcpyToSymbol(g_marchTrace, &v, sizeof(int));
    }
    // [MARCH-WALK] full per-step walk dump gate (diagnostic only).
    static const bool marchWalk = (getenv("SOFA_TEARING_MARCH_WALK") != nullptr);
    if (marchWalk)
    {
        int v = 1; cudaMemcpyToSymbol(g_marchWalk, &v, sizeof(int));
    }
    // [ROBUST-HOP] env gate: SOFA_TEARING_MARCH_ROBUSTHOP=1 raises marchLeg's
    static const bool marchRobustHop = (getenv("SOFA_TEARING_MARCH_ROBUSTHOP") != nullptr);
    if (marchRobustHop)
    {
        double v = 1e-4; cudaMemcpyToSymbol(g_marchHopMinT, &v, sizeof(double));
    }
    // [PHASE-6h v2: LP-ASSERT] dev-only margin-violation harness (see
    // g_marchLpAssert in the header): the march runs the EXACT inline test on
    // line-projection-rejected edges too and prints the first 16 disagreements.
    // Zero hits over a whole battery = empirical proof the prefilter margins
    // hold on the real workload. The hit counter resets every launch.
    static const bool lpAssert = (getenv("SOFA_TEARING_MARCH_LP_ASSERT") != nullptr);
    if (lpAssert)
    {
        int v = 1; cudaMemcpyToSymbol(g_marchLpAssert, &v, sizeof(int));
        int z = 0; cudaMemcpyToSymbol(g_marchLpAssertHits, &z, sizeof(int));
    }
    cudaEventRecord(w0);
    // [PHASE-6h] split the LP table into its two leg halves: the fill kernel
    // lays out [0..cap) = the forward leg, [cap..2*cap) = the backward leg,
    // striding by the ALLOCATION capacity (not numTris, which varies).
    const MarchLineProj* lpF = nullptr;  const unsigned char* lpOkF = nullptr;
    const MarchLineProj* lpB = nullptr;  const unsigned char* lpOkB = nullptr;
    const bool endpointDirections = std::getenv("SOFA_LEGACY_MARCH") == nullptr;
    if (!endpointDirections && marchLineProjDevice && marchLineProjOkDevice && buffers.d_marchLineProjCap > 0)
    {
        const size_t half = (size_t)buffers.d_marchLineProjCap;
        lpF = static_cast<const MarchLineProj*>(marchLineProjDevice);
        lpB = lpF + half;
        lpOkF = marchLineProjOkDevice;
        lpOkB = lpOkF + half;
    }
    crackMarch2Kernel <<< 1, 2 >>> (
        (const CudaVec3d*)xDevice, triDevice, nbrDevice,
        vtxTriOffDevice, vtxTriDevice,
        numTris,
        CudaVec3d::make(paX, paY, paZ), indexA,
        CudaVec3d::make(endCx, endCy, endCz), CudaVec3d::make(endBx, endBy, endBz),
        CudaVec3d::make(rayDirCx, rayDirCy, rayDirCz), CudaVec3d::make(rayDirBx, rayDirBy, rayDirBz),
        (CrackStepGPU*)stepsDevice, nCrossedDevice, capacity,
        buffers.d_nmOverride,
        reinterpret_cast<const EndPointsDev*>(buffers.d_endPoints),
        buffers.d_fractureStartPoint, buffers.d_fractureDirection,
        buffers.d_vertexIndexToBreak,
        (const MarchTriPrecomp*)marchPrecompDevice, marchPrecompOkDevice,
        lpF, lpOkF, lpB, lpOkB,
        startTriFwd, startTriBwd, traceTri, endpointDirections, forceOfficialWalk
    );
    cudaEventRecord(w1);
    if (marchTrace)
    {
        int v = 0; cudaMemcpyToSymbol(g_marchTrace, &v, sizeof(int));
        cudaDeviceSynchronize();   // the device printf buffer drains before the flag resets
        fflush(stdout);
    }
    if (marchWalk)
    {
        int v = 0; cudaMemcpyToSymbol(g_marchWalk, &v, sizeof(int));
        cudaDeviceSynchronize();
        fflush(stdout);
    }
    mycudaDebugError("crackMarch2Kernel");
    // OPT-P7a: the sync here was unconditional; in production the DOWNSTREAM
    if (auditIt) cudaDeviceSynchronize();
    if (auditIt) fflush(stdout);   // device printf writes to stdout; keep it out of the C runtime buffer
    float wMs = 0.0;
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

// STAGE 11 ON DEVICE - the path assembly launcher (their pathAdaptationObject).
void launchStage11PathKernel(const void* xDevice, const int* triDevice,
                             const int* nbrDevice, TearingBuffers& buffers,
                             int numTris, int numVerts)
{
    static const bool triTraceEnv = (getenv("SOFA_TEARING_TRI_TRACE") != nullptr);
    static bool triTraceSet = false;
    if (triTraceEnv && !triTraceSet)
    {
        int v = 1;
        cudaMemcpyToSymbol(g_triTrace, &v, sizeof(int));
        triTraceSet = true;
    }
    assembleStage11PathKernel <<< 1, 1 >>> (
        (const CudaVec3d*)xDevice, triDevice, nbrDevice,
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

// [OPT-P2b] see insertEdgeHashKernel + the header comment.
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

// [SUGGESTION-3: PARALLEL SPLIT FINAL] the global staging buffer: thread 0
static constexpr int SPL_PATH_MAX_ELEMS = 2 * CRACK_MARCH_MAX_STEPS + 16;
static constexpr int SPL_MAX_NEW_TRIS   = 4 * SPL_PATH_MAX_ELEMS + 8;

// [OFFICIAL T/X-JUNCTION] the largest vertex fan the junction kernel can
// represent, and the header size of TearingBuffers::d_junction (kind, nSide2 and
// the side2 ids for diagnostics). The canonical values live on TearingBuffers
// (the engine reads the same header). Defined here BEFORE allocateTearingBuffers,
// which sizes the buffer.
static constexpr int JUNC_MAX_CANDS    = TearingBuffers::JunctionMaxCands;
static constexpr int JUNC_STAGE_HEADER = TearingBuffers::JunctionStageHeader;

struct SplitFinalScratchGPU
{
    int nNew;         // staged only when counts3 == 0 (the verdict is always written)
    int nRemoved;
    int L;
    int nCreated;
    int counts3;      // thread 0's verdict: 0 = stage valid, -1 = skip FINAL
    int newTris[3 * SPL_MAX_NEW_TRIS];    // created triangles, creation order
    int removed[SPL_PATH_MAX_ELEMS];      // removed slots, removal order
    int replFirst[SPL_PATH_MAX_ELEMS];    // per removed slot: its pair's FIRST piece
    int newEdgePts[SPL_PATH_MAX_ELEMS];   // the consecutive new_edge_points pairs
    // Official removeTrianglesProcess(removeIsolatedPoints=true): the isolated
    // points it discovers while erasing the removed slots' shells. A vertex is
    // pushed once, when its shell empties, and removePointsWarning sorts the
    // list DESCENDING before the DOF handler swaps the tail values down.
    // Capacity: every removal can push at most its 3 corners.
    int nPtsRemoved;                              // count published in d_counts[4]
    int removedPts[3 * SPL_PATH_MAX_ELEMS];       // DOF indices, sorted descending
    // [2M-VRAM] thread 0's STEP 1+2 WORKING ARRAYS.
    int work[3 * SPL_PATH_MAX_ELEMS + 3 * SPL_MAX_NEW_TRIS];
};

void allocateTearingBuffers(TearingBuffers& buffers, int numTriangles, int numVertices, int numEdges)
{
    // [2M-VRAM] env-gated free-memory probes: SOFA_TEARING_ALLOC_TRACE prints
    // the free VRAM at entry/exit so an OOM at 2M can be attributed to THIS
    // function's allocations vs everything else the scene loads.
    const bool allocTrace = (getenv("SOFA_TEARING_ALLOC_TRACE") != nullptr);
    if (allocTrace)
    {
        size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
        fprintf(stderr, "[alloc-mem] allocateTearingBuffers ENTER tris=%d vtx=%d free=%.0 MB\n",
                numTriangles, numVertices, fr / (1024.0 * 1024.0));
    }
    buffers.numTriangles = numTriangles;
    buffers.numVertices = numVertices;
    buffers.numEdges = numEdges;
    buffers.numBlocks = (numTriangles + 255) / 256;

    // OPT-26: the per-count capacities FIRST (the per-triangle/vertex output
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
    cudaMalloc(&buffers.d_maxStress, triCap * sizeof(double));
    cudaMalloc(&buffers.d_principalDirGlobal, triCap * sizeof(CudaVec3d));
    cudaMalloc(&buffers.d_eigenvalues, triCap * sizeof(double2));
    cudaMalloc(&buffers.d_vertexScore, vcap * sizeof(unsigned long long));
    cudaMalloc(&buffers.d_vertexScoreSeq, vcap * sizeof(unsigned long long));
    cudaMalloc(&buffers.d_vertexContactWeight, vcap * sizeof(double));
    cudaMalloc(&buffers.d_triangleIndexToBreak, sizeof(int));
    // Pinned-memory staging for the async seed-tri readback (see the .h)
    cudaMallocHost(&buffers.d2hPinnedSeedTri, sizeof(int));
    cudaEventCreate(&buffers.d2hSeedTriEvent);
    // OPT-9: pinned staging for the batched walk readback (see the .h)
    cudaMallocHost(&buffers.d2hPinnedWalk, sizeof(TearingBuffers::WalkReadback));
    cudaEventCreate(&buffers.d2hWalkEvent);
    // ZERO-INITIALISE EVERY BUFFER.
    cudaMemset(buffers.d_maxStress, 0, (size_t)numTriangles * sizeof(double));
    cudaMemset(buffers.d_principalDirGlobal, 0, (size_t)numTriangles * sizeof(CudaVec3d));
    cudaMemset(buffers.d_eigenvalues, 0, (size_t)numTriangles * sizeof(double2));
    cudaMemset(buffers.d_vertexScore, 0, (size_t)numVertices * sizeof(unsigned long long));
    cudaMemset(buffers.d_vertexScoreSeq, 0, (size_t)numVertices * sizeof(unsigned long long));
    cudaMemset(buffers.d_vertexContactWeight, 0, (size_t)numVertices * sizeof(double));
    cudaMemset(buffers.d_triangleIndexToBreak, 0, sizeof(int));
    cudaMemset(buffers.d_vertexIndexToBreak, 0, sizeof(int));
    cudaMemset(buffers.d_fractureStartPoint, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_fractureDirection, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_endPoint1, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_endPoint2, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_blockMaxVal, 0, (size_t)buffers.numBlocks * sizeof(double));
    cudaMemset(buffers.d_blockMaxIdx, 0, (size_t)buffers.numBlocks * sizeof(int));
    cudaMemset(buffers.d_blockValid, 0, (size_t)buffers.numBlocks * sizeof(int));    cudaMemset(buffers.d_minProj, 0, sizeof(double));
    cudaMemset(buffers.d_maxProj, 0, sizeof(double));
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
    cudaMalloc(&buffers.d_fractureStartPoint, sizeof(CudaVec3d));
    cudaMalloc(&buffers.d_fractureDirection, sizeof(CudaVec3d));
    cudaMalloc(&buffers.d_endPoint1, sizeof(CudaVec3d));
    cudaMalloc(&buffers.d_endPoint2, sizeof(CudaVec3d));

    // Temp buffers for K2 reduction (OPT-26: +8 block headroom so numBlocks
    // growth within the triangle capacity never needs a realloc)
    cudaMalloc(&buffers.d_blockMaxVal, blkCap * sizeof(double));
    cudaMalloc(&buffers.d_blockMaxIdx, blkCap * sizeof(int));
    cudaMalloc(&buffers.d_blockValid, blkCap * sizeof(int));

    // Min/max projection
    cudaMalloc(&buffers.d_minProj, sizeof(double));
    cudaMalloc(&buffers.d_maxProj, sizeof(double));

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
    // The per-vertex fan (CSR) the device equivalent of the container's getTrianglesAroundVertex, used by
    // the march's getTriangleInDirection replication.
    cudaMalloc(&buffers.d_vtxTriOff, (vcap + 1) * sizeof(int));
    cudaMalloc(&buffers.d_vtxTri, 3 * (size_t)triCap * sizeof(int));

    // [SUGGESTION-2: BLAST-RADIUS MARCH PRECOMPUTE] the per-triangle march invariant table + validity
    // bytes (see MarchTriPrecomp).
    if (getenv("SOFA_TEARING_MARCH_PRECOMP") != nullptr)
    {
        cudaMalloc(&buffers.d_marchPrecomp, (size_t)triCap * sizeof(MarchTriPrecomp));
        cudaMalloc(&buffers.d_marchPrecompOk, (size_t)triCap * sizeof(unsigned char));
        buffers.d_marchPrecompCap = triCap;
    }
    else
    {
        buffers.d_marchPrecomp = nullptr;
        buffers.d_marchPrecompOk = nullptr;
        buffers.d_marchPrecompCap = 0;
    }

    // [PHASE-6h: MARCH LINE-PROJECTION] the per-(leg, triangle) line-projection table
    // (see MarchLineProj): ~130 B/triangle, allocated only when its env var is set.
    if (getenv("SOFA_TEARING_MARCH_LINEPROJ") != nullptr)
    {
        cudaMalloc(&buffers.d_marchLineProj, 2 * (size_t)triCap * sizeof(MarchLineProj));
        cudaMalloc(&buffers.d_marchLineProjOk, 2 * (size_t)triCap * sizeof(unsigned char));
        buffers.d_marchLineProjCap = triCap;
    }
    else
    {
        buffers.d_marchLineProj = nullptr;
        buffers.d_marchLineProjOk = nullptr;
        buffers.d_marchLineProjCap = 0;
    }

    // [SUGGESTION-3: PARALLEL SPLIT FINAL] the global staging buffer for
    // crackSplitKernel (thread 0's STEP 1+2 results -> 256-thread FINAL).
    // ~62 KB, allocated once here with the other stage-12 buffers.
    cudaMalloc(&buffers.d_splitScratch, sizeof(SplitFinalScratchGPU));
    cudaMemset(buffers.d_splitScratch, 0, sizeof(SplitFinalScratchGPU));

    // OPT-33: the non-manifold edge override (see d_nmOverride in the header).
    // Zero-allocated: count = 0 -> the walk's hop falls back to
    // d_triangleNeighbors everywhere -> behaviour identical until the engine's
    // first upload. Re-uploaded wholesale by the engine from the container's
    // getTrianglesAroundEdge shells whenever the topology changes.
    cudaMalloc(&buffers.d_nmOverride, (1 + TearingBuffers::NM_REC_STRIDE * (size_t)TearingBuffers::NM_OVERRIDE_CAP) * sizeof(int));
    cudaMemset(buffers.d_nmOverride, 0, (1 + TearingBuffers::NM_REC_STRIDE * (size_t)TearingBuffers::NM_OVERRIDE_CAP) * sizeof(int));

    // GPU TOPOLOGY CHANGE buffers (useGPUTopology=true).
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
    // freeTearingBuffers ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ creating/destroying 6 events per frame cost WDDM overhead)
    for (int e = 0; e < 8; ++e)
        cudaEventCreate(&buffers.stageEvents[e]);

    // GPU relief-propagation cut buffers Pick-result staging (device-side seed pick + fracture direction)
    // - pickSeedKernel replaces the eight scattered blocking D2H reads with ONE async readback.
    cudaMalloc(&buffers.d_pickResult, sizeof(TearingBuffers::PickSeedResult));
    cudaMallocHost(&buffers.d2hPinnedPick, sizeof(TearingBuffers::PickSeedResult));
    cudaEventCreate(&buffers.d2hPickEvent);

    // STAGE 7 (computeEndPoints) result staging.
    cudaMalloc(&buffers.d_endPoints, sizeof(TearingBuffers::EndPointsResult));
    cudaMallocHost(&buffers.d2hPinnedEndPoints, sizeof(TearingBuffers::EndPointsResult));
    cudaEventCreate(&buffers.d2hEndPointsEvent);

    // STAGE 6 (the crossed-edge chain) output staging.
    cudaMalloc(&buffers.d_crackChain, (1 + 3 * CRACK_MARCH_MAX_STEPS) * sizeof(int));
    cudaMemset(buffers.d_crackChain, 0, (1 + 3 * CRACK_MARCH_MAX_STEPS) * sizeof(int));

    // STAGE 12 (SplitAlongPath) buffers.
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
        cudaMalloc(&buffers.d_splitCounts, 5 * sizeof(int));
        cudaMalloc(&buffers.d_adjScratch,  adjBytes);
        cudaMemset(buffers.d_splitPath,   0, pathCap * sizeof(SplitPathElemGPU));
        cudaMemset(buffers.d_splitChain,  0, (1 + pathCap * 3) * sizeof(int));
        cudaMemset(buffers.d_splitCounts, 0, 5 * sizeof(int));
        cudaMemset(buffers.d_adjScratch,  0, adjBytes);
    }

    // [OFFICIAL T/X-JUNCTION] the junction stage's small result header (kind,
    // nSide2, the side2 ids) and the explicit official-order vertex fan it
    // iterates. APPENDED LAST so every earlier pointer keeps its identity (see
    // the allocator diagnostic below).
    cudaMalloc(&buffers.d_junction, (size_t)JUNC_STAGE_HEADER * sizeof(int));
    cudaMemset(buffers.d_junction, 0, (size_t)JUNC_STAGE_HEADER * sizeof(int));
    // A vertex fan has at most one entry per triangle, so triCap ints suffice.
    buffers.numJunctionFanMax = triCap;
    cudaMalloc(&buffers.d_junctionFan, (size_t)buffers.numJunctionFanMax * sizeof(int));
    cudaMemset(buffers.d_junctionFan, 0, (size_t)buffers.numJunctionFanMax * sizeof(int));

    // ---- THE STAGES-4/5 ALLOCATOR DIAGNOSTIC ---- Two allocation theories for the ignore-flag pair have
    // been tested and falsified (mid-list insert -> 28 tears; append-at-end -> 40423 vs 40431).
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

    // OPT-P5g: capture the steady-prefix graph HERE (outside the frame loop): the one-time
    // capture/instantiate cost must not land on frame 1, which participates in the worst-30 metric.
    if (getenv("SOFA_TEARING_STEADY_GRAPH") == nullptr
        || getenv("SOFA_TEARING_STEADY_GRAPH")[0] != '0')
        SteadyGraph_Setup(buffers);
    if (allocTrace)
    {
        size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
        fprintf(stderr, "[alloc-mem] allocateTearingBuffers EXIT  free=%.0 MB\n", fr / (1024.0 * 1024.0));
    }
}

// OPT-26: THE GROW PATH - bring the buffers to (newTri, newVtx) WITHOUT a free + realloc when the
// growth fits the capacity reserved at allocation.
bool growTearingBuffers(TearingBuffers& buffers, int newTriangles, int newVertices)
{
    if (newTriangles > buffers.numTrianglesMax || newVertices > buffers.numVerticesMax
        || !buffers.d_maxStress || !buffers.d_vertexScore)
        return false;
    const int oldT = buffers.numTriangles;
    const int oldV = buffers.numVertices;
    const int oldB = (oldT + 255) / 256;
    const int newB = (newTriangles + 255) / 256;
    if (buffers.numBlocks != newB) buffers.numBlocks = newB;
    if (newTriangles == oldT && newVertices == oldV)
        return true;   // counts unchanged: nothing to zero either
    // per-triangle output tails
    if (newTriangles > oldT)
    {
        const size_t tailT = (size_t)(newTriangles - oldT);
        cudaMemset(buffers.d_maxStress + oldT, 0, tailT * sizeof(double));
        cudaMemset(buffers.d_principalDirGlobal + oldT, 0, tailT * sizeof(CudaVec3d));
        cudaMemset(buffers.d_eigenvalues + oldT, 0, tailT * sizeof(double2));
    }
    // per-vertex output tails
    if (newVertices > oldV)
    {
        const size_t tailV = (size_t)(newVertices - oldV);
        cudaMemset(buffers.d_vertexScore + oldV, 0, tailV * sizeof(unsigned long long));
        cudaMemset(buffers.d_vertexScoreSeq + oldV, 0, tailV * sizeof(unsigned long long));
        cudaMemset(buffers.d_vertexContactWeight + oldV, 0, tailV * sizeof(double));
    }
    // block-reduction tail
    if (newB > oldB)
    {
        cudaMemset(buffers.d_blockMaxVal + oldB, 0, (size_t)(newB - oldB) * sizeof(double));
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
    cudaMemset(buffers.d_fractureStartPoint, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_fractureDirection, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_endPoint1, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_endPoint2, 0, sizeof(CudaVec3d));
    cudaMemset(buffers.d_minProj, 0, sizeof(double));
    cudaMemset(buffers.d_maxProj, 0, sizeof(double));
    cudaMemset(buffers.d_splitCounts, 0, 5 * sizeof(int));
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
    // PHASE 4 official-pick buffers (lazily allocated - see the header note)
    if (buffers.d_officialPickVerify) { cudaFree(buffers.d_officialPickVerify); buffers.d_officialPickVerify = nullptr; }
    if (buffers.d2hPinnedOfficialPick) { cudaFreeHost(buffers.d2hPinnedOfficialPick); buffers.d2hPinnedOfficialPick = nullptr; }
    if (buffers.d_pickFanOff) { cudaFree(buffers.d_pickFanOff); buffers.d_pickFanOff = nullptr; }
    buffers.d_pickFanOffCap = 0;
    if (buffers.d_pickFan) { cudaFree(buffers.d_pickFan); buffers.d_pickFan = nullptr; }
    buffers.d_pickFanCap = 0;
    if (buffers.d_pickSkipList) { cudaFree(buffers.d_pickSkipList); buffers.d_pickSkipList = nullptr; }
    buffers.numPickSkip = 0;
    buffers.d_pickSkipListCap = 0;
    buffers.d_vertexRest = nullptr;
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
    if (buffers.d_marchPrecomp) { cudaFree(buffers.d_marchPrecomp); buffers.d_marchPrecomp = nullptr; }
    if (buffers.d_marchPrecompOk) { cudaFree(buffers.d_marchPrecompOk); buffers.d_marchPrecompOk = nullptr; }
    if (buffers.d_marchLineProj) { cudaFree(buffers.d_marchLineProj); buffers.d_marchLineProj = nullptr; }
    if (buffers.d_marchLineProjOk) { cudaFree(buffers.d_marchLineProjOk); buffers.d_marchLineProjOk = nullptr; }
    buffers.d_marchPrecompCap = 0;
    buffers.d_marchLineProjCap = 0;
    if (buffers.d_splitScratch) { cudaFree(buffers.d_splitScratch); buffers.d_splitScratch = nullptr; }
    if (buffers.d_junction)     { cudaFree(buffers.d_junction);     buffers.d_junction = nullptr; }   // T/X-junction
    if (buffers.d_junctionFan)  { cudaFree(buffers.d_junctionFan);  buffers.d_junctionFan = nullptr; buffers.numJunctionFanMax = 0; }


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

    // DOUBLE-PRECISION BRIDGE (see the header): mirrors + split staging.
    if (buffers.d_vertexPosF)      { cudaFree(buffers.d_vertexPosF);      buffers.d_vertexPosF = nullptr; }
    if (buffers.d_vertexRestF)     { cudaFree(buffers.d_vertexRestF);     buffers.d_vertexRestF = nullptr; }
    if (buffers.d_triangleStateF)  { cudaFree(buffers.d_triangleStateF);  buffers.d_triangleStateF = nullptr; }
    if (buffers.d_splitPosF)       { cudaFree(buffers.d_splitPosF);       buffers.d_splitPosF = nullptr; }
    if (buffers.d_splitVelF)       { cudaFree(buffers.d_splitVelF);       buffers.d_splitVelF = nullptr; }
    if (buffers.d_splitRestF)      { cudaFree(buffers.d_splitRestF);      buffers.d_splitRestF = nullptr; }
    buffers.d_vertexPosFCap = 0;
    buffers.d_vertexRestFCap = 0;
    buffers.d_triangleStateFCap = 0;
    buffers.d_splitStagingCap = 0;
}

// ============================================================================
// DOUBLE-PRECISION BRIDGE: device-side value conversions between a double
// scene's state and the certified float32 tearing kernels (see the header).
// ============================================================================

namespace
{
// (double x,y,z)[] -> CudaVec3d[count]. CudaVec3d (Vec3d) and CudaVec3d
// (CudaVec3<double>) are both three contiguous scalars; the kernels only touch
// the values, never the containers.
__global__ void doubleVec3ToFloatKernel(const double* src, CudaVec3d* dst, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = CudaVec3d::make((double)src[3 * (size_t)i],
                                 (double)src[3 * (size_t)i + 1],
                                 (double)src[3 * (size_t)i + 2]);
}

// TriangleState<double>[] -> TriangleState[]. Both records are 9 contiguous
// scalars in the same field order (frame_x, frame_y, stress) - see the FEM's
// struct definition - so a flat value cast preserves the layout.
__global__ void doubleTriangleStateToFloatKernel(const double* src, TriangleState* dst, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        const double* s = src + 9 * (size_t)i;
        double* d = reinterpret_cast<double*>(dst) + 9 * (size_t)i;
        d[0] = (double)s[0]; d[1] = (double)s[1]; d[2] = (double)s[2];
        d[3] = (double)s[3]; d[4] = (double)s[4]; d[5] = (double)s[5];
        d[6] = (double)s[6]; d[7] = (double)s[7]; d[8] = (double)s[8];
    }
}

// rows [first, first+count) of a double[] -> the same rows of (double x,y,z)[].
__global__ void floatRowsToDoubleVec3Kernel(const CudaVec3d* src, double* dst, int first, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        const int j = first + i;
        dst[3 * (size_t)j]     = (double)src[j].x;
        dst[3 * (size_t)j + 1] = (double)src[j].y;
        dst[3 * (size_t)j + 2] = (double)src[j].z;
    }
}
} // namespace

bool ensureDoubleBridgeBuffers(TearingBuffers& buffers, int numVertices, int numTriangles, int splitVertices)
{
    // Grow one device array to `need` elements, reserving the same one-event
    // slack the split bounds use so consecutive tear events do not reallocate.
    auto grow = [](void** p, int& cap, size_t elemSize, int need) -> bool
    {
        if (need <= cap || need <= 0) return true;
        const int newCap = need + 4 * CRACK_MARCH_MAX_STEPS + 32;
        void* np = nullptr;
        if (cudaMalloc(&np, (size_t)newCap * elemSize) != cudaSuccess || !np)
        {
            if (np) cudaFree(np);
            return false;
        }
        if (*p) cudaFree(*p);
        *p = np;
        cap = newCap;
        return true;
    };
    if (numVertices > 0)
    {
        if (!grow((void**)&buffers.d_vertexPosF, buffers.d_vertexPosFCap, sizeof(CudaVec3d), numVertices)) return false;
        if (!grow((void**)&buffers.d_vertexRestF, buffers.d_vertexRestFCap, sizeof(CudaVec3d), numVertices)) return false;
    }
    if (numTriangles > 0)
    {
        if (!grow((void**)&buffers.d_triangleStateF, buffers.d_triangleStateFCap, sizeof(TriangleState), numTriangles)) return false;
    }
    if (splitVertices > 0 && splitVertices > buffers.d_splitStagingCap)
    {
        const int newCap = splitVertices + 4 * CRACK_MARCH_MAX_STEPS + 32;
        CudaVec3d* np = nullptr;
        CudaVec3d* nv = nullptr;
        CudaVec3d* nr = nullptr;
        const bool ok = cudaMalloc((void**)&np, (size_t)newCap * sizeof(CudaVec3d)) == cudaSuccess
                     && cudaMalloc((void**)&nv, (size_t)newCap * sizeof(CudaVec3d)) == cudaSuccess
                     && cudaMalloc((void**)&nr, (size_t)newCap * sizeof(CudaVec3d)) == cudaSuccess;
        if (!ok)
        {
            if (np) cudaFree(np);
            if (nv) cudaFree(nv);
            if (nr) cudaFree(nr);
            return false;
        }
        if (buffers.d_splitPosF)  cudaFree(buffers.d_splitPosF);
        if (buffers.d_splitVelF)  cudaFree(buffers.d_splitVelF);
        if (buffers.d_splitRestF) cudaFree(buffers.d_splitRestF);
        buffers.d_splitPosF = np;
        buffers.d_splitVelF = nv;
        buffers.d_splitRestF = nr;
        buffers.d_splitStagingCap = newCap;
    }
    return true;
}

void launchDoubleToFloatVec3(const void* srcDoubleVec3, CudaVec3d* dst, int count)
{
    if (!srcDoubleVec3 || !dst || count <= 0) return;
    constexpr int kB = 256;
    const int grid = (count + kB - 1) / kB;
    doubleVec3ToFloatKernel<<<grid, kB>>>((const double*)srcDoubleVec3, dst, count);
    mycudaDebugError("doubleVec3ToFloatKernel");
}

void launchDoubleToFloatTriangleState(const void* srcDoubleState, TriangleState* dst, int count)
{
    if (!srcDoubleState || !dst || count <= 0) return;
    constexpr int kB = 256;
    const int grid = (count + kB - 1) / kB;
    doubleTriangleStateToFloatKernel<<<grid, kB>>>((const double*)srcDoubleState, dst, count);
    mycudaDebugError("doubleTriangleStateToFloatKernel");
}

void launchFloatRowsToDoubleVec3(const CudaVec3d* src, void* dstDoubleVec3, int first, int count)
{
    if (!src || !dstDoubleVec3 || count <= 0) return;
    constexpr int kB = 256;
    const int grid = (count + kB - 1) / kB;
    floatRowsToDoubleVec3Kernel<<<grid, kB>>>(src, (double*)dstDoubleVec3, first, count);
    mycudaDebugError("floatRowsToDoubleVec3Kernel");
}

// ============================================================================
// Global registry for the FEM's per-triangle stress device pointer
// ============================================================================

// FEM stress pointer registry is exported by SofaCUDA.Component and imported
// through the declarations in this header. Keeping another copy in this DLL
// would leave the tearer looking at a different, always-null registry.

// OPT-P5g: the steady-prefix CUDA Graph.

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

// Recompute every parameter of the two captured kernel nodes (fused K1 +
// stage-2 pass 2) from the CURRENT buffer state (the exact values the legacy
// launchers would pass).
static bool SteadyGraph_UpdateParams(TearingBuffers& buffers, double ruptureStress,
                                     const int* skipFlag, int useSkipFlag,
                                     const int* skipList, int numSkip)
{
    const int BSIZE = 256;
    const int nbT = buffers.numTriangles;
    const int numBlocks = buffers.numBlocks;
    dim3 threads(BSIZE, 1);
    size_t smem = BSIZE * sizeof(double) + BSIZE * sizeof(int);

    // K1 (fused with stage-2 pass 1): computePrincipalStressKernel(
    //                  triangleState, numTriangles, maxStress, principalDirGlobal,
    //                  eigenvalues, threshold, blockMaxVal, blockMaxIdx,
    //                  blockValid, skipFlag, useSkipFlag, skipList, numSkip)
    {
        dim3 grid((nbT + BSIZE - 1) / BSIZE, 1);
        size_t smemK1 = BSIZE * sizeof(double) + BSIZE * sizeof(int);
        const void* a0 = buffers.d_triangleState;
        int a1 = nbT;
        void* a2 = buffers.d_maxStress;
        void* a3 = buffers.d_principalDirGlobal;
        void* a4 = buffers.d_eigenvalues;
        double a5 = ruptureStress;
        void* a6 = buffers.d_blockMaxVal;
        void* a7 = buffers.d_blockMaxIdx;
        void* a8 = buffers.d_blockValid;
        const int* a9 = skipFlag;
        int a10 = useSkipFlag;
        const int* a11 = skipList;
        int a12 = numSkip;
        void* kp[13] = { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8,
                         &a9, &a10, &a11, &a12 };
        if (!SteadyGraph_SetKernelParams(buffers, buffers.steadyK1Node,
                                         (const void*)computePrincipalStressKernel,
                                         grid, threads, (unsigned int)smemK1, kp))
            return false;
    }
    // (stage-2 pass 1 is FUSED into K1 above - there is no separate
    // thresholdFilterLocalMaxKernel node in the graph anymore.)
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

// Capture once + update + launch.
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
        size_t smem = BSIZE * sizeof(double) + BSIZE * sizeof(int);
        dim3 threads(BSIZE, 1);
        dim3 grid((buffers.numTriangles + BSIZE - 1) / BSIZE, 1);
        // K1 FUSED with stage-2 pass 1 (block-max candidates written here);
        // pass 2 merges the per-block maxima. There is no separate
        // thresholdFilterLocalMaxKernel node anymore.
        computePrincipalStressKernel <<< grid, threads, smem, s2 >>> (
            buffers.d_triangleState, buffers.numTriangles,
            buffers.d_maxStress, buffers.d_principalDirGlobal, buffers.d_eigenvalues,
            0.0,
            buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid,
            nullptr, 0, nullptr, 0);   // skip gate: the per-frame param update
                                       // installs the live d_ignoreFlag row + list
                                       // before the first replay (the capture is a
                                       // record only - nothing executes here)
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
    // ---- node discovery: exactly 2 kernel nodes with the expected funcs ----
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
        else if (kp.func == (void*)globalArgmaxKernel)
            { buffers.steadyK2p2Node = nodes[i]; ++found; }
    }
    if (found != 2)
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

static bool SteadyGraph_Run(TearingBuffers& buffers, cudaStream_t legacyStream, double ruptureStress,
                            const int* skipFlag, int useSkipFlag, const int* skipList, int numSkip)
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
        // THE SKIP GATE is part of the param set: the K2 candidate filter now
        bool changed = buffers.steadyLastNbT != buffers.numTriangles
                    || buffers.steadyLastNbV != buffers.numVertices
                    || buffers.steadyLastBlocks != buffers.numBlocks
                    || buffers.steadyLastThr != ruptureStress
                    || buffers.steadyLastUseSkip != useSkipFlag
                    || buffers.steadyLastNumSkip != numSkip
                    || (useSkipFlag && buffers.steadyLastSkipPtr != (const void*)skipFlag)
                    || (skipList && buffers.steadyLastSkipListPtr != (const void*)skipList);
        const void* ptrs[9] = {
            buffers.d_triangleState, buffers.d_maxStress, buffers.d_principalDirGlobal,
            buffers.d_eigenvalues, buffers.d_blockMaxVal, buffers.d_blockMaxIdx,
            buffers.d_blockValid, buffers.d_triangleIndexToBreak,
            buffers.d_vertexScore
        };
        for (int i = 0; i < 9 && !changed; ++i)
            changed = changed || (buffers.steadyLastPtrs[i] != ptrs[i]);
        if (changed)
        {
            if (!SteadyGraph_UpdateParams(buffers, ruptureStress, skipFlag, useSkipFlag, skipList, numSkip))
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
            buffers.steadyLastUseSkip = useSkipFlag;
            buffers.steadyLastNumSkip = numSkip;
            buffers.steadyLastSkipPtr = (const void*)skipFlag;
            buffers.steadyLastSkipListPtr = (const void*)skipList;
            for (int i = 0; i < 9; ++i) buffers.steadyLastPtrs[i] = ptrs[i];
        }
    }
    // ---- ordering with the legacy stream (the graph's INPUTS) ----
    cudaError_t oErr = cudaEventRecord(buffers.steadyOrderEvent, legacyStream);
    if (oErr == cudaSuccess) oErr = cudaStreamWaitEvent(s2, buffers.steadyOrderEvent, 0);
    if (oErr != cudaSuccess) { SteadyGraph_Fail("order pair", oErr); return false; }
    // ---- replay as ONE submission + the seed-readback event on this stream ----
    cudaError_t lErr = cudaGraphLaunch(buffers.steadyGraphExec, s2);
    if (lErr != cudaSuccess)
        { SteadyGraph_Fail("graph launch", lErr); return false; }   // per-call fallback
    if (cudaEventRecord(buffers.d2hSeedTriEvent, s2) != cudaSuccess)
        { SteadyGraph_Fail("seed event record", cudaGetLastError()); return false; }
    return true;
}

// Phase 1 Main Entry: K1-K5 (fully on GPU, minimal host sync)
// ============================================================================

void runTearingPhase1_K1_K5(TearingBuffers& buffers,
                            double ruptureStress,
                            int vertexSelectionMethod,
                            cudaStream_t stream,
                            bool scoreSingleThread,
                            bool runVertexScores,
                            int* h_triangleIndexToBreakOut,
                            bool stressFromHost,
                            const int* h_skipFlag,
                            int useSkipFlag,
                            const int* h_skipList,
                            int numSkip)
{
    // Per-stage timing with PERSISTENT CUDA events (created once in
    // allocateTearingBuffers ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ no per-frame create/destroy overhead).
    cudaEvent_t& e0 = buffers.stageEvents[0];
    cudaEvent_t& e1 = buffers.stageEvents[1];
    cudaEvent_t& e2 = buffers.stageEvents[2];
    cudaEvent_t& e3 = buffers.stageEvents[3];
    cudaEvent_t& e4 = buffers.stageEvents[4];
    cudaEvent_t& e5 = buffers.stageEvents[5];
    float ms;

    cudaEventRecord(e0, stream);

    // OPT-P5g: the steady-prefix CUDA Graph path.
    static const bool steadyGraphOn = [](){
        const char* e = getenv("SOFA_TEARING_STEADY_GRAPH");
        return !e || e[0] != '0';
    }() && !stressFromHost;   // the graph fuses K1+K2: unusable when the engine
                              // uploads its own stage-1 table (stressFromHost)
    bool graphUsed = false;
    if (steadyGraphOn && buffers.d2hPinnedSeedTri && buffers.d2hSeedTriEvent)
    {
        // K1-TIMING FIX: the graph runs on the DEDICATED steadyStream, so the k1 bracket must live on THAT
        // stream.
        cudaEventRecord(e4, buffers.steadyStream);
        const auto q0 = std::chrono::steady_clock::now();
        graphUsed = SteadyGraph_Run(buffers, stream, ruptureStress,
                                    h_skipFlag, useSkipFlag, h_skipList, numSkip);
        buffers.gpu_k1_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
        buffers.gpu_k2_enq_ms = 0.0;
    }
    if (graphUsed)
    {
        // the graph ran on the dedicated stream: bracket it for the k1 timing
        // (e0 was recorded on the legacy stream, e2 lands after the graph)
        cudaEventRecord(e2, buffers.steadyStream);
    }
    else if (stressFromHost)
    {
    // K1 SKIPPED (stressSource="officialFEM"): the engine uploaded
    {
        const auto q0 = std::chrono::steady_clock::now();
        launchThresholdFilterArgmaxKernel(
            buffers.d_maxStress, buffers.numTriangles, ruptureStress,
            buffers.d_triangleIndexToBreak,
            buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid,
            buffers.numBlocks,
            buffers.d_vertexScore, buffers.numVertices,
            buffers,
            h_skipFlag, useSkipFlag, h_skipList, numSkip);
        buffers.gpu_k1_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    }
    cudaEventRecord(e1, stream);

    // K2 pass 2 was launched inside the two-pass launcher above.
    cudaEventRecord(e2, stream);
    }
    else
    {
    // K1: Compute principal stress per triangle - FUSED with stage-2 pass 1:
    {
        const auto q0 = std::chrono::steady_clock::now();
        launchComputePrincipalStressKernel(
            buffers.d_triangleState,
            buffers.numTriangles,
            buffers.d_maxStress,
            buffers.d_principalDirGlobal,
            buffers.d_eigenvalues,
            ruptureStress,
            buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid,
            h_skipFlag, useSkipFlag, h_skipList, numSkip
        );
        buffers.gpu_k1_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    }
    cudaEventRecord(e1, stream);

    // K2: global argmax merge (pass 2 ONLY - pass 1 is fused into K1 above).
    // The single-block pass ALSO zeroes vertexScore (folding K3's separate
    // cudaMemset launch away: one launch fewer per frame).
    {
        const auto q0 = std::chrono::steady_clock::now();
        const int BSIZE = 256;
        size_t smemP2 = BSIZE * sizeof(double) + BSIZE * sizeof(int);
        globalArgmaxKernel <<< dim3(1, 1), dim3(BSIZE, 1), smemP2 >>> (
            buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid,
            buffers.numBlocks, buffers.d_triangleIndexToBreak,
            buffers.d_vertexScore, buffers.numVertices
        );
        mycudaDebugError("globalArgmaxKernel");
        buffers.auditK2P2Ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
        buffers.gpu_k2_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    }
    cudaEventRecord(e2, stream);
    }

    // [STRESS-TRACE DIAG] env-gated (SOFA_TEARING_STRESS_TRACE=1): the frame's
    // global max per-triangle stress, to compare against the official CPU
    // side's rawMaxStress. A full D2H of d_maxStress - diagnostic only.
    {
        static const bool s_stressTrace = [](){
            const char* e = getenv("SOFA_TEARING_STRESS_TRACE");
            return e && e[0] == '1';
        }();
        static long s_stressTraceFrame = 0;
        if (s_stressTrace && buffers.d_maxStress && buffers.numTriangles > 0)
        {
            std::vector<double> msHost((size_t)buffers.numTriangles, 0.0);
            if (cudaMemcpy(msHost.data(), buffers.d_maxStress,
                           (size_t)buffers.numTriangles * sizeof(double),
                           cudaMemcpyDeviceToHost) == cudaSuccess)
            {
                double mx = 0.0;
                int mxIdx = -1;
                bool hasNaN = false;
                for (int i = 0; i < buffers.numTriangles; ++i)
                {
                    const double v = msHost[(size_t)i];
                    if (std::isnan(v)) { hasNaN = true; continue; }
                    if (v > mx) { mx = v; mxIdx = i; }
                }
                // [STRESS-TRACE] argmax identity: a tri id >= the original count
                // is a SPLIT-CREATED element - if the post-tear stress max sits
                // there, the split created the degenerate element (and not the
                // crack tip). area = the deformed area of the argmax triangle.
                long argTri = -1; double argArea = -1.;
                int conn[3] = { -1,-1,-1 };
                CudaVec3d pv[3] = {};
                if (mxIdx >= 0)
                {
                    argTri = mxIdx;
                    if (cudaMemcpy(conn, buffers.d_triangleVertices + 3 * (size_t)mxIdx,
                                   3 * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess)
                    {
                        for (int c = 0; c < 3; ++c)
                            cudaMemcpy(&pv[c], buffers.d_vertexPos + conn[c],
                                       sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
                        const double e1x = pv[1].x - pv[0].x, e1y = pv[1].y - pv[0].y, e1z = pv[1].z - pv[0].z;
                        const double e2x = pv[2].x - pv[0].x, e2y = pv[2].y - pv[0].y, e2z = pv[2].z - pv[0].z;
                        const double cx = e1y*e2z - e1z*e2y, cy = e1z*e2x - e1x*e2z, cz = e1x*e2y - e1y*e2x;
                        argArea = 0.5 * sqrt(cx*cx + cy*cy + cz*cz);
                    }
                }
                printf("[ourStress] frame=%ld max=%.4 thr=%.4 argTri=%ld conn=(%d,%d,%d)"
                       " p=(%.4,%.4,%.4|%.4,%.4,%.4|%.4,%.4,%.4) area=%.6g nanStress=%d\n",
                       s_stressTraceFrame++, mx, ruptureStress, argTri,
                       conn[0], conn[1], conn[2],
                       pv[0].x, pv[0].y, pv[0].z, pv[1].x, pv[1].y, pv[1].z,
                       pv[2].x, pv[2].y, pv[2].z, argArea, (int)hasNaN);
                fflush(stdout);
            }
        }
    }

    // Check if any triangle exceeds threshold (host sync needed for branch).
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
        if (graphUsed)
        {
            // K1-TIMING FIX: k1 = elapsed(e4, e2), BOTH on steadyStream (e2 is
            // complete - the seed readback above synced it - and e4 precedes
            // the graph on the same stream). The old elapsed(e0, e2) spanned
            // two streams and read e0 before its stream had completed it.
            const cudaError_t rc = cudaEventElapsedTime(&ms, e4, e2);
            buffers.gpu_k1_ms = (rc == cudaSuccess) ? ms : -1.0;
            buffers.gpu_k2_ms = 0.0;
        }
        else
        {
            if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess) buffers.gpu_k1_ms = ms; else buffers.gpu_k1_ms = -1.0;
            if (cudaEventElapsedTime(&ms, e1, e2) == cudaSuccess) buffers.gpu_k2_ms = ms; else buffers.gpu_k2_ms = -1.0;
        }
        buffers.gpu_k3_ms = 0.0;
        buffers.gpu_k3_enq_ms = 0.0;
        buffers.gpu_k4_ms = 0.0;
        buffers.gpu_total_ms = buffers.gpu_k1_ms + buffers.gpu_k2_ms;
        // 13-STAGE PROFILE: K1/K2 ran (K3 does not - no candidate), CUDA-event
        // timed (kernel exec only, no launch overhead). A failed elapsed
        // (-1.0) is SKIPPED, never accumulated (the 2.8e23 garbage bug).
        if (buffers.gpu_k1_ms >= 0.0)
            tearing_profile::add("gpu.stage01.K1.stress+dir", buffers.gpu_k1_ms);
        if (buffers.gpu_k2_ms >= 0.0)
            tearing_profile::add("gpu.stage02.K2.threshold+argmax", buffers.gpu_k2_ms);
        // SOFA_TEARING_KPROBE=1: production per-frame kernel-event wall (the
        // engine's phase-1 wall minus these = host glue + sync overhead).
        {
            static long kpN = 0;
            if (getenv("SOFA_TEARING_KPROBE") && kpN < 40)
            {
                ++kpN;
                printf("[kprobe] n=%ld k1=%.4 k2=%.4 k3=0.0000 tot=%.4\n",
                       kpN, buffers.gpu_k1_ms, buffers.gpu_k2_ms, buffers.gpu_total_ms);
                fflush(stdout);
            }
        }
        return;
    }

    // K3: Accumulate vertex scores (vertexScore was pre-zeroed inside K2 pass-2).
    {
        const auto q0 = std::chrono::steady_clock::now();
        if (runVertexScores)
        {
            launchAccumulateVertexScoresKernel(
                buffers.d_triangleVertices,
                buffers.d_maxStress,
                buffers.d_vertexPos,
                buffers.numTriangles, buffers.numVertices,
                vertexSelectionMethod,
                buffers.d_vertexScore
            );
        }
        buffers.gpu_k3_enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    }
    cudaEventRecord(e3, stream);

    // K4+K5a (fused pick + fracture direction) REMOVED from the GPU pipeline:
    cudaEventRecord(e5, stream);

    // K3-SEQ verification pass (scoreSingleThread="1"): launched AFTER e5 so the per-stage event timings
    // above stay unpolluted.
    if (scoreSingleThread && runVertexScores)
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
    // OPT-P5g: graph path - e1 stale this frame (never recorded): k1 = e0..e2
    // (the whole graph prefix), k2 = 0. Legacy path unchanged.
    if (graphUsed)
    {
        // K1-TIMING FIX: same-stream bracket (e4 -> e2 on steadyStream); e5's
        // sync completed the legacy stream (e0/e3 valid too), so this equals
        // the old e0..e2 span when that read was valid - but cannot return
        // cudaErrorNotReady.
        const cudaError_t rc = cudaEventElapsedTime(&ms, e4, e2);
        buffers.gpu_k1_ms = (rc == cudaSuccess) ? ms : -1.0;
        buffers.gpu_k2_ms = 0.0;
    }
    else
    {
        if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess) buffers.gpu_k1_ms = ms; else buffers.gpu_k1_ms = -1.0;
        if (cudaEventElapsedTime(&ms, e1, e2) == cudaSuccess) buffers.gpu_k2_ms = ms; else buffers.gpu_k2_ms = -1.0;
    }
    if (cudaEventElapsedTime(&ms, e2, e3) == cudaSuccess) buffers.gpu_k3_ms = ms; else buffers.gpu_k3_ms = -1.0;
    buffers.gpu_k4_ms = 0.0;  // K4+K5a moved to HOST (no GPU work this stage)
    if (cudaEventElapsedTime(&ms, e0, e5) == cudaSuccess) buffers.gpu_total_ms = ms; else buffers.gpu_total_ms = -1.0;
    // 13-STAGE PROFILE: the detection kernels, CUDA-event timed. Failed
    // elapses (-1.0) are SKIPPED, never accumulated.
    if (buffers.gpu_k1_ms >= 0.0)
        tearing_profile::add("gpu.stage01.K1.stress+dir", buffers.gpu_k1_ms);
    if (buffers.gpu_k2_ms >= 0.0)
        tearing_profile::add("gpu.stage02.K2.threshold+argmax", buffers.gpu_k2_ms);
    if (buffers.gpu_k3_ms >= 0.0)
        tearing_profile::add("gpu.stage03.K3.vertexScores", buffers.gpu_k3_ms);
    {
        static long kpN = 0;
        if (getenv("SOFA_TEARING_KPROBE") && kpN < 40)
        {
            ++kpN;
            printf("[kprobe] n=%ld k1=%.4 k2=%.4 k3=%.4 tot=%.4 (TEAR)\n",
                   kpN, buffers.gpu_k1_ms, buffers.gpu_k2_ms, buffers.gpu_k3_ms, buffers.gpu_total_ms);
            fflush(stdout);
        }
    }

    // K3-SEQ VERIFICATION (scoreSingleThread="1"): compare the parallel atomicAdd
    if (scoreSingleThread)
    {
        // The sequential kernel runs in stream order after e5; sync its closing
        // event before reading the elapsed time (cudaEventElapsedTime REQUIRES
        // both events to have completed, otherwise it returns a stale value).
        cudaEventSynchronize(buffers.stageEvents[7]);
        float msSeq = 0.0;
        cudaEventElapsedTime(&msSeq, buffers.stageEvents[6], buffers.stageEvents[7]);
        buffers.gpu_k3seq_ms = msSeq;
        const auto tv0 = std::chrono::steady_clock::now();
        const int nT = buffers.numTriangles, nV = buffers.numVertices;

        std::vector<unsigned long long> par(nV), seq(nV);
        std::vector<int>       conn((size_t)3 * nT);
        std::vector<double>     stress(nT);
        std::vector<CudaVec3d> pos(nV);
        cudaMemcpy(par.data(),    buffers.d_vertexScore,      (size_t)nV * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(seq.data(),    buffers.d_vertexScoreSeq,   (size_t)nV * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(conn.data(),   buffers.d_triangleVertices, (size_t)3 * nT * sizeof(int),            cudaMemcpyDeviceToHost);
        cudaMemcpy(stress.data(), buffers.d_maxStress,        (size_t)nT * sizeof(double),              cudaMemcpyDeviceToHost);
        cudaMemcpy(pos.data(),    buffers.d_vertexPos,        (size_t)nV * sizeof(CudaVec3d),          cudaMemcpyDeviceToHost);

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
            // double-vs-double rounding shows up relatively; near-zero entries are
            // protected by the absolute floor (nContrib + 1) and excluded here
            // (their absolute deviation is bounded by that floor anyway).
            if (ref[v] > 1000.0) { const double r = dv / ref[v]; if (r > maxRel) maxRel = r; }
        }
        buffers.k3verifyFrames   += 1;
        buffers.k3verifyBitDiffs += bitDiffs;
        buffers.k3verifyRefDiffs += refOff;

        const double tv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        buffers.k3verify_ms = tv;

        printf("[K3verify] seedTri=%d nT=%d nV=%d : seq-vs-par %s | host-ref %s (maxAbs=%.1 maxRel=%.2e) | par %.4 ms seq %.4 ms verify %.4 ms\n",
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

// PER-KERNEL A/B BENCH [SOFA_TEARING_KBENCH=<frame>] every kernel vs a host implementation of the SAME
// semantics on the SAME inputs.

// Host copy of the device eigensolve2x2_sym (CudaTearingKernels.h L75-121) ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½
// double ops in the same order; the last-bit diffs vs the GPU (fma contraction)
// are expected to stay at ~1e-7 relative and are reported by the comparison.
static void hostEigensolve2x2Sym(double a, double b, double c,
                                 double& lambda1, double& lambda2,
                                 double& vx, double& vy)
{
    double trace = a + c;
    double disc  = sqrt(fmax(0.0, (a - c)*(a - c)*0.25 + b*b));
    lambda1 = 0.5 * trace + disc;
    lambda2 = 0.5 * trace - disc;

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

void runTearingBench_K1_K5(TearingBuffers& buffers, double ruptureStress,
                           int vertexSelectionMethod, int reps)
{
    const int nT = buffers.numTriangles;
    const int nV = buffers.numVertices;
    if (nT <= 0 || nV <= 0 || reps <= 0) return;

    cudaEvent_t b0, b1;
    cudaEventCreate(&b0); cudaEventCreate(&b1);
    float evMs = 0.0;
    double gpuK2p2 = 0.0;   // pass-2-only (the production stage-2 residual)

    // ---------------- GPU column: reps per stage ----------------
    // K1: the FUSED production kernel (principal stress + stage-2 pass-1 block
    // reduction in ONE launch). The K2 row below still measures the LEGACY
    // two-pass structure (pass 1 + pass 2) for A/B; K2p2 = pass 2 only = the
    // production stage-2 residual after the fusion.
    cudaEventRecord(b0);
    for (int r = 0; r < reps; ++r)
        launchComputePrincipalStressKernel(buffers.d_triangleState, nT,
            buffers.d_maxStress, buffers.d_principalDirGlobal, buffers.d_eigenvalues,
            ruptureStress, buffers.d_blockMaxVal, buffers.d_blockMaxIdx,
            buffers.d_blockValid, nullptr, 0, nullptr, 0);
    cudaEventRecord(b1); cudaEventSynchronize(b1);
    cudaEventElapsedTime(&evMs, b0, b1);
    const double gpuK1 = (double)evMs / reps;

    cudaEventRecord(b0);
    for (int r = 0; r < reps; ++r)
        launchThresholdFilterArgmaxKernel(buffers.d_maxStress, nT, ruptureStress,
            buffers.d_triangleIndexToBreak, buffers.d_blockMaxVal, buffers.d_blockMaxIdx,
            buffers.d_blockValid, buffers.numBlocks, buffers.d_vertexScore, nV, buffers,
            nullptr, 0, nullptr, 0);
    cudaEventRecord(b1); cudaEventSynchronize(b1);
    cudaEventElapsedTime(&evMs, b0, b1);
    const double gpuK2 = (double)evMs / reps;

    // K2p2: pass 2 ONLY - the production stage-2 residual (pass 1 lives in the
    // fused K1 row above). Legacy gpuK2 - gpuK2p2 = the per-frame pass-1
    // launch + maxStress re-read the fusion removed.
    {
        const int BSIZE = 256;
        size_t smemP2 = BSIZE * sizeof(double) + BSIZE * sizeof(int);
        cudaEventRecord(b0);
        for (int r = 0; r < reps; ++r)
            globalArgmaxKernel <<< dim3(1, 1), dim3(BSIZE, 1), smemP2 >>> (
                buffers.d_blockMaxVal, buffers.d_blockMaxIdx, buffers.d_blockValid,
                buffers.numBlocks, buffers.d_triangleIndexToBreak,
                buffers.d_vertexScore, nV);
        cudaEventRecord(b1); cudaEventSynchronize(b1);
        cudaEventElapsedTime(&evMs, b0, b1);
        gpuK2p2 = (double)evMs / reps;
    }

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
    std::vector<double> msH((size_t)nT);
    std::vector<CudaVec3d> pdirH((size_t)nT);
    std::vector<CudaVec3d> posH((size_t)nV);
    std::vector<int> triH((size_t)3 * nT);
    cudaMemcpy(tsH.data(),   buffers.d_triangleState,      (size_t)nT * sizeof(TriangleState), cudaMemcpyDeviceToHost);
    cudaMemcpy(msH.data(),   buffers.d_maxStress,          (size_t)nT * sizeof(double),         cudaMemcpyDeviceToHost);
    cudaMemcpy(pdirH.data(), buffers.d_principalDirGlobal, (size_t)nT * sizeof(CudaVec3d),     cudaMemcpyDeviceToHost);
    cudaMemcpy(posH.data(),  buffers.d_vertexPos,          (size_t)nV * sizeof(CudaVec3d),     cudaMemcpyDeviceToHost);
    cudaMemcpy(triH.data(),  buffers.d_triangleVertices,   (size_t)3 * nT * sizeof(int),       cudaMemcpyDeviceToHost);
    const double d2hMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tt0).count();

    // ---------------- CPU column: same semantics, serial host loops ----------------
    // K1 host: the same eigensolve per triangle + the world-frame direction.
    std::vector<double> cMax((size_t)nT, 0.0);
    std::vector<CudaVec3d> cDir((size_t)nT);
    const auto tc10 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
        for (int t = 0; t < nT; ++t)
        {
            const TriangleState& ts = tsH[(size_t)t];
            double l1, l2, vx, vy;
            hostEigensolve2x2Sym(ts.stress.x, ts.stress.z, ts.stress.y, l1, l2, vx, vy);
            const double a1 = fabs(l1), a2 = fabs(l2);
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
        double cVal = -DBL_MAX;
        for (int t = 0; t < nT; ++t)
            if (msH[(size_t)t] > ruptureStress && msH[(size_t)t] > cVal + fabs(cVal) * TEARING_ARGMAX_TOL)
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
            const double stress = msH[(size_t)t];
            if (stress <= 0) continue;
            const int v0 = triH[(size_t)3*t], v1 = triH[(size_t)3*t+1], v2 = triH[(size_t)3*t+2];
            unsigned long long c0, c1, c2;
            if (vertexSelectionMethod == 0)
            {
                const double p0x = posH[(size_t)v0].x, p0y = posH[(size_t)v0].y, p0z = posH[(size_t)v0].z;
                const double p1x = posH[(size_t)v1].x, p1y = posH[(size_t)v1].y, p1z = posH[(size_t)v1].z;
                const double p2x = posH[(size_t)v2].x, p2y = posH[(size_t)v2].y, p2z = posH[(size_t)v2].z;
                const double e1x = p1x-p0x, e1y = p1y-p0y, e1z = p1z-p0z;
                const double e2x = p2x-p0x, e2y = p2y-p0y, e2z = p2z-p0z;
                const double crx = e1y*e2z - e1z*e2y;
                const double cry = e1z*e2x - e1x*e2z;
                const double crz = e1x*e2y - e1y*e2x;
                const double area = 0.5 * sqrt(crx*crx + cry*cry + crz*crz);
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
                const double cx3 = (posH[(size_t)v0].x + posH[(size_t)v1].x + posH[(size_t)v2].x) / 3.0;
                const double cy3 = (posH[(size_t)v0].y + posH[(size_t)v1].y + posH[(size_t)v2].y) / 3.0;
                const double cz3 = (posH[(size_t)v0].z + posH[(size_t)v1].z + posH[(size_t)v2].z) / 3.0;
                c0 = (unsigned long long)(stress / (sqrt((posH[(size_t)v0].x-cx3)*(posH[(size_t)v0].x-cx3) + (posH[(size_t)v0].y-cy3)*(posH[(size_t)v0].y-cy3) + (posH[(size_t)v0].z-cz3)*(posH[(size_t)v0].z-cz3)) + 1e-6) * TEARING_SCORE_SCALE);
                c1 = (unsigned long long)(stress / (sqrt((posH[(size_t)v1].x-cx3)*(posH[(size_t)v1].x-cx3) + (posH[(size_t)v1].y-cy3)*(posH[(size_t)v1].y-cy3) + (posH[(size_t)v1].z-cz3)*(posH[(size_t)v1].z-cz3)) + 1e-6) * TEARING_SCORE_SCALE);
                c2 = (unsigned long long)(stress / (sqrt((posH[(size_t)v2].x-cx3)*(posH[(size_t)v2].x-cx3) + (posH[(size_t)v2].y-cy3)*(posH[(size_t)v2].y-cy3) + (posH[(size_t)v2].z-cz3)*(posH[(size_t)v2].z-cz3)) + 1e-6) * TEARING_SCORE_SCALE);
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
    double cFDx = 1, cFDy = 0, cFDz = 0;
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
        const double pDirX = pdirH[(size_t)cTri].x, pDirY = pdirH[(size_t)cTri].y, pDirZ = pdirH[(size_t)cTri].z;
        const double nrx = (posH[(size_t)v1].y-posH[(size_t)v0].y)*(posH[(size_t)v2].z-posH[(size_t)v0].z)
                        - (posH[(size_t)v1].z-posH[(size_t)v0].z)*(posH[(size_t)v2].y-posH[(size_t)v0].y);
        const double nry = (posH[(size_t)v1].z-posH[(size_t)v0].z)*(posH[(size_t)v2].x-posH[(size_t)v0].x)
                        - (posH[(size_t)v1].x-posH[(size_t)v0].x)*(posH[(size_t)v2].z-posH[(size_t)v0].z);
        const double nrz = (posH[(size_t)v1].x-posH[(size_t)v0].x)*(posH[(size_t)v2].y-posH[(size_t)v0].y)
                        - (posH[(size_t)v1].y-posH[(size_t)v0].y)*(posH[(size_t)v2].x-posH[(size_t)v0].x);
        const double nl = sqrt(nrx*nrx + nry*nry + nrz*nrz);
        const double nx = (nl > 1e-6) ? nrx/nl : 1.0;
        const double ny = (nl > 1e-6) ? nry/nl : 0.0;
        const double nz = (nl > 1e-6) ? nrz/nl : 0.0;
        const double frx = ny*pDirZ - nz*pDirY;
        const double fry = nz*pDirX - nx*pDirZ;
        const double frz = nx*pDirY - ny*pDirX;
        const double fl = sqrt(frx*frx + fry*fry + frz*frz);
        if (fl > 1e-6) { cFDx = frx/fl; cFDy = fry/fl; cFDz = frz/fl; }
        else { cFDx = 1; cFDy = 0; cFDz = 0; }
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
    std::vector<double> gMax((size_t)nT);
    std::vector<CudaVec3d> gDir((size_t)nT);
    std::vector<unsigned long long> gScore((size_t)nV);
    int gTri = -1;
    cudaMemcpy(gMax.data(),   buffers.d_maxStress,          (size_t)nT * sizeof(double),     cudaMemcpyDeviceToHost);
    cudaMemcpy(gDir.data(),   buffers.d_principalDirGlobal, (size_t)nT * sizeof(CudaVec3d), cudaMemcpyDeviceToHost);
    cudaMemcpy(gScore.data(), buffers.d_vertexScore,        (size_t)nV * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gTri,         buffers.d_triangleIndexToBreak, sizeof(int), cudaMemcpyDeviceToHost);

    double k1Rel = 0.0, k1MinDot = 1.0;
    for (int t = 0; t < nT; ++t)
    {
        const double c = cMax[(size_t)t], g = gMax[(size_t)t];
        const double denom = fabs(c) > 1e-30 ? fabs(c) : 1e-30;
        const double rel = fabs(g - c) / denom;
        if (rel > k1Rel) k1Rel = rel;
        const double d = gDir[(size_t)t].x*cDir[(size_t)t].x + gDir[(size_t)t].y*cDir[(size_t)t].y + gDir[(size_t)t].z*cDir[(size_t)t].z;
        if (d < k1MinDot) k1MinDot = d;
    }
    long k3Mismatch = 0;
    for (int v = 0; v < nV; ++v)
        if (gScore[(size_t)v] != cScore[(size_t)v]) ++k3Mismatch;

    // ---------------- the report ----------------
    printf("\n[K-BENCH] tris=%d verts=%d reps=%d  (gpu = event-avg of back-to-back launches; cpu = single-thread host loops on the SAME inputs)\n", nT, nV, reps);
    printf("[K-BENCH] K1     principal stress+dir  gpu %8.4 ms   cpu %8.4 ms   x%7.2   match: maxRel=%.2e minDot=%.6\n",
           gpuK1, cpuK1, cpuK1 / gpuK1, k1Rel, k1MinDot);
    printf("[K-BENCH] K2     threshold+argmax      gpu %8.4 ms   cpu %8.4 ms   x%7.2   match: tri %d vs %d\n",
           gpuK2, cpuK2, (cpuK2 > 0 ? cpuK2 / gpuK2 : 0.0), gTri, cTri);
    printf("[K-BENCH] K2p2   argmax merge only     gpu %8.4 ms   (production stage-2 residual; pass 1 fused into K1; legacy two-pass K2 above for A/B)\n",
           gpuK2p2);
    printf("[K-BENCH] K3     vertex scores (fixp)  gpu %8.4 ms   cpu %8.4 ms   x%7.2   match: %s (%ld mismatched of %d)\n",
           gpuK3, cpuK3, cpuK3 / gpuK3, (k3Mismatch == 0) ? "BIT-IDENTICAL" : "MISMATCH", k3Mismatch, nV);
    if (h_tri >= 0)
        printf("[K-BENCH] K4+K5a pick+direction       HOST-ONLY in the pipeline (kernel removed: 121x slower on gpu).  cpu %8.4 ms   picked vtx %d\n", cpuK4, cVtx);
    else
        printf("[K-BENCH] K4+K5a pick+direction       (no over-threshold triangle this frame - skipped)\n");
    printf("[K-BENCH] input D2H for the CPU column (ts+stress+dirs+pos+conn) = %.3 ms one-time\n", d2hMs);
    fflush(stdout);

    cudaEventDestroy(b0); cudaEventDestroy(b1);
}

// STAGE AUDIT [SOFA_TEARING_STAGE_AUDIT=1] per-frame CPU-vs-GPU stage check.
void runTearingStageAudit(TearingBuffers& buffers, double ruptureStress,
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
    std::vector<CudaVec3d> posH((size_t)nV);
    std::vector<double> gMax((size_t)nT);
    std::vector<CudaVec3d> gDir((size_t)nT);
    std::vector<int> triH((size_t)3 * nT);
    cudaMemcpy(tsH.data(),  buffers.d_triangleState,      (size_t)nT * sizeof(TriangleState), cudaMemcpyDeviceToHost);
    cudaMemcpy(posH.data(), buffers.d_vertexPos,          (size_t)nV * sizeof(CudaVec3d),     cudaMemcpyDeviceToHost);
    cudaMemcpy(gMax.data(), buffers.d_maxStress,          (size_t)nT * sizeof(double),         cudaMemcpyDeviceToHost);
    cudaMemcpy(gDir.data(), buffers.d_principalDirGlobal, (size_t)nT * sizeof(CudaVec3d),     cudaMemcpyDeviceToHost);
    cudaMemcpy(triH.data(), buffers.d_triangleVertices,   (size_t)3 * nT * sizeof(int),       cudaMemcpyDeviceToHost);

    // ---- host K1: the same eigensolve per triangle, ONCE, chrono-timed ----
    std::vector<double> cMax((size_t)nT, 0.0);
    std::vector<CudaVec3d> cDir((size_t)nT);
    const auto t10 = std::chrono::steady_clock::now();
    for (int t = 0; t < nT; ++t)
    {
        // THE SAME PINNED FUNCTION the device kernel calls.
        const TriangleState& ts = tsH[(size_t)t];
        double k1Max = 0.0, k1L1 = 0.0, k1L2 = 0.0;
        CudaVec3d k1Dir = CudaVec3d::make(0., 0., 0.);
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
        double cVal = -DBL_MAX;
        for (int t = 0; t < nT; ++t)
            if (gMax[(size_t)t] > ruptureStress && gMax[(size_t)t] > cVal + fabs(cVal) * TEARING_ARGMAX_TOL)
            { cVal = gMax[(size_t)t]; cTri = t; }
    }
    const double cpuK2 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t20).count();

    // ---- host K3: the same fixed-point accumulation candidate frames only ----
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
            const double stress = gMax[(size_t)t];
            if (stress <= 0) continue;
            const int v0 = triH[(size_t)3*t], v1 = triH[(size_t)3*t+1], v2 = triH[(size_t)3*t+2];
            unsigned long long c0, c1, c2;
            if (vertexSelectionMethod == 0)
            {
                const double p0x = posH[(size_t)v0].x, p0y = posH[(size_t)v0].y, p0z = posH[(size_t)v0].z;
                const double p1x = posH[(size_t)v1].x, p1y = posH[(size_t)v1].y, p1z = posH[(size_t)v1].z;
                const double p2x = posH[(size_t)v2].x, p2y = posH[(size_t)v2].y, p2z = posH[(size_t)v2].z;
                const double e1x = p1x-p0x, e1y = p1y-p0y, e1z = p1z-p0z;
                const double e2x = p2x-p0x, e2y = p2y-p0y, e2z = p2z-p0z;
                const double crx = e1y*e2z - e1z*e2y;
                const double cry = e1z*e2x - e1x*e2z;
                const double crz = e1x*e2y - e1y*e2x;
                const double area = 0.5 * sqrt(crx*crx + cry*cry + crz*crz);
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
                const double cx3 = (posH[(size_t)v0].x + posH[(size_t)v1].x + posH[(size_t)v2].x) / 3.0;
                const double cy3 = (posH[(size_t)v0].y + posH[(size_t)v1].y + posH[(size_t)v2].y) / 3.0;
                const double cz3 = (posH[(size_t)v0].z + posH[(size_t)v1].z + posH[(size_t)v2].z) / 3.0;
                c0 = (unsigned long long)(stress / (sqrt((posH[(size_t)v0].x-cx3)*(posH[(size_t)v0].x-cx3) + (posH[(size_t)v0].y-cy3)*(posH[(size_t)v0].y-cy3) + (posH[(size_t)v0].z-cz3)*(posH[(size_t)v0].z-cz3)) + 1e-6) * TEARING_SCORE_SCALE);
                c1 = (unsigned long long)(stress / (sqrt((posH[(size_t)v1].x-cx3)*(posH[(size_t)v1].x-cx3) + (posH[(size_t)v1].y-cy3)*(posH[(size_t)v1].y-cy3) + (posH[(size_t)v1].z-cz3)*(posH[(size_t)v1].z-cz3)) + 1e-6) * TEARING_SCORE_SCALE);
                c2 = (unsigned long long)(stress / (sqrt((posH[(size_t)v2].x-cx3)*(posH[(size_t)v2].x-cx3) + (posH[(size_t)v2].y-cy3)*(posH[(size_t)v2].y-cy3) + (posH[(size_t)v2].z-cz3)*(posH[(size_t)v2].z-cz3)) + 1e-6) * TEARING_SCORE_SCALE);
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

    // ---- BIT-EXACT STAGE 1 A/B (their updateTriangleInformation) ---- The relative-stress/dot metrics
    // above are the PROFILING view (they answer "are the two numerically close").
    {
        unsigned int b1 = 0, b1m = 0, d1 = 0, d1m = 0;
        for (int t = 0; t < nT; ++t)
        {
            const double c = cMax[(size_t)t], g = gMax[(size_t)t];
            ++b1;
            if (std::memcmp(&c, &g, sizeof(double)) != 0) ++b1m;

            const CudaVec3d& cd = cDir[(size_t)t];
            const CudaVec3d& gd = gDir[(size_t)t];
            ++d1;
            if (std::memcmp(&cd, &gd, sizeof(CudaVec3d)) != 0) ++d1m;
        }
        sofa::component::tearing::tearingBenchTotals().stage1Checked    += (long)b1;
        sofa::component::tearing::tearingBenchTotals().stage1Mismatched += (long)b1m;
        sofa::component::tearing::tearingBenchTotals().stage1DirChecked += (long)d1;
        sofa::component::tearing::tearingBenchTotals().stage1DirMismatched += (long)d1m;
        if (b1m || d1m)
            sofa::component::tearing::tearingBenchTotals().stage1Latched = true;
    }

    // ---- BIT-EXACT STAGE 2 A/B (their triangleOverThresholdPrincipalStress) ---- The selected max-stress
    // triangle index.
    if (hTri >= 0)
    {
        int cTriFromHostK1 = -1;
        {
            double cVal = -DBL_MAX;
            for (int t = 0; t < nT; ++t)
                if (cMax[(size_t)t] > ruptureStress && cMax[(size_t)t] > cVal + fabs(cVal) * TEARING_ARGMAX_TOL)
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
        const double c = cMax[(size_t)t], g = gMax[(size_t)t];
        const double denom = fabs(c) > 1e-30 ? fabs(c) : 1e-30;
        const double rel = fabs(g - c) / denom;
        if (rel > k1MaxRel) { k1MaxRel = rel; k1Worst = t; }
        const double d = gDir[(size_t)t].x*cDir[(size_t)t].x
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
        const double gVal = (hTri < nT) ? gMax[(size_t)hTri] : 0.0;
        const double cVal = (cTri >= 0 && cTri < nT) ? gMax[(size_t)cTri] : -1.0;
        // The TRUE global argmax (no tolerance) + the first-over-threshold scan:
        // the references for classifying a mismatch as a kernel output anomaly
        // vs a tie-break difference vs stale data.
        int trueTri = -1; double trueVal = -DBL_MAX; int firstTri = -1;
        for (int tt = 0; tt < nT; ++tt)
        {
            if (gMax[(size_t)tt] > ruptureStress)
            {
                if (firstTri < 0) firstTri = tt;
                if (gMax[(size_t)tt] > trueVal) { trueVal = gMax[(size_t)tt]; trueTri = tt; }
            }
        }
        printf(" [K2 MISMATCH] f=%ld: gpu tri=%d (max=%.6) vs host tri=%d (max=%.6) delta=%.2e (tol=%.1e)\n",
               frameNo, hTri, (double)gVal, cTri, (double)cVal,
               (double)fabs(gVal - cVal), (double)TEARING_ARGMAX_TOL);
        printf(" [K2 MISMATCH]   true argmax=%d (%.6) | first-over-thresh=%d | threshold=%.6 | blocks=%d\n",
               trueTri, (double)trueVal, firstTri, (double)ruptureStress, buffers.numBlocks);
        // PASS-1 BLOCK DUMP: the per-block winners straight off the device (the
        // same arrays pass 2 consumed) + a re-read of the output register. This
        // pins the anomaly to pass 1's tree, pass 2's reduction, or a write
        // between the kernel and the host read.
        {
            const int nb = buffers.numBlocks;
            std::vector<double> bVal((size_t)nb);
            std::vector<int>   bIdx((size_t)nb);
            std::vector<int>   bValid((size_t)nb);
            int reg = -999;
            cudaMemcpy(bVal.data(),    buffers.d_blockMaxVal, (size_t)nb * sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(bIdx.data(),    buffers.d_blockMaxIdx, (size_t)nb * sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(bValid.data(), buffers.d_blockValid,  (size_t)nb * sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&reg,           buffers.d_triangleIndexToBreak, sizeof(int),      cudaMemcpyDeviceToHost);
            printf(" [K2 MISMATCH]   pass1 blocks:");
            for (int b = 0; b < nb; ++b)
                printf(" [%d] tri=%d val=%.6 valid=%d", b, bIdx[(size_t)b], (double)bVal[(size_t)b], bValid[(size_t)b]);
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


    // ---- the full-precision dump (every `dumpInterval` frames) ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ HEAVY-AUDIT only ----
    if (dumpInterval > 0 && (buffers.auditFrames % (long)dumpInterval) == 0)
    {
        printf("\n[STAGE-AUDIT-DUMP] f=%ld tris=%ld verts=%ld edges=%ld ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ full precision (%%.9g), gpu vs cpu same-semantics\n",
               frameNo, trisNow, vertsNow, edgesNow);
        // K1: the first 3 entries + the WORST entry, each value to 9 digits
        for (int k = 0; k < 3 && k < nT; ++k)
            printf("[STAGE-AUDIT-DUMP] K1 maxStress[%d]: gpu=%.9g cpu=%.9g rel=%.3e\n",
                   k, (double)gMax[(size_t)k], (double)cMax[(size_t)k],
                   (double)(fabs(gMax[(size_t)k] - cMax[(size_t)k]) / (fabs(cMax[(size_t)k]) > 1e-30 ? fabs(cMax[(size_t)k]) : 1e-30)));
        printf("[STAGE-AUDIT-DUMP] K1 maxStress[worst=%d]: gpu=%.9g cpu=%.9g rel=%.3e\n",
               k1Worst, (double)gMax[(size_t)k1Worst], (double)cMax[(size_t)k1Worst], k1MaxRel);
        for (int k = 0; k < 2 && k < nT; ++k)
            printf("[STAGE-AUDIT-DUMP] K1 dir[%d]: gpu=(%.9g,%.9g,%.9g) cpu=(%.9g,%.9g,%.9g) dot=%.9\n",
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
            printf("[STAGE-AUDIT-DUMP] K3 whole-array: max|diff|=%lld, maxRel=%.2e (flagged >1e-4 rel: %ld of %d ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ a real divergence is O(1) relative; small diffs = the host's non-FMA rounding)\n",
                   k3MaxDiff, k3MaxRel, k3Mismatch, nV);
        }
        else
            printf("[STAGE-AUDIT-DUMP] K3 scores: not checked this frame (no over-threshold candidate ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ the scores buffer is stale)\n");
        fflush(stdout);
    }
}

// ============================================================================
// GPU TOPOLOGY CHANGE (useGPUTopology=true)
// ============================================================================

__device__ __inline__ double3 topo_f3(const CudaVec3d& v) { return make_double3(v.x, v.y, v.z); }
__device__ __inline__ double3 topo_sub(const double3 a, const double3 b) { return make_double3(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ __inline__ double3 topo_cross(const double3 a, const double3 b) { return make_double3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); }
__device__ __inline__ double  topo_dot(const double3 a, const double3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
// SOFA's Vec::normalize (Vec.h L538-541): divide only when norm > FLT_EPSILON,
// otherwise LEAVE THE VECTOR UNCHANGED (returns false, no failsafe value).
// isQuadDeulaunayOriented calls it unguarded, so a sub-epsilon edge keeps its
// tiny length and the acos sees a near-zero dot - replicating that exactly.
__device__ __inline__ double3 topo_norm(const double3 a)
{
    const double l = sqrt(topo_dot(a, a));
    return (l > 1.192092896e-07) ? make_double3(a.x/l, a.y/l, a.z/l) : a;
}

// isQuadDeulaunayOriented (TriangleSetGeometryAlgorithms.inl:915-942) ported
// exactly: alpha+beta <= pi keeps the (p1,p2,p4)/(p2,p3,p4) diagonal, else the
// quad splits the other way. (The acos argument is clamped: a hair past +-1 from
// double noise must not NaN.)
__device__ __inline__ bool topo_quadIsDelaunay(const double3 p1, const double3 p2, const double3 p3, const double3 p4)
{
    const double3 AB = topo_norm(topo_sub(p2, p1));
    const double3 AD = topo_norm(topo_sub(p4, p1));
    const double3 CB = topo_norm(topo_sub(p2, p3));
    const double3 CD = topo_norm(topo_sub(p4, p3));
    const double alpha = acos(fmin(1.0, fmax(-1.0, topo_dot(AB, AD))));
    const double beta  = acos(fmin(1.0, fmax(-1.0, topo_dot(CB, CD))));
    // `alpha + beta <= M_PI` in the official: the sum is computed in double, then
    // promoted to double for the comparison against the double M_PI. Keep the
    // double literal (no f suffix) so the same promotion happens here.
    return (alpha + beta <= 3.14159265358979323846);
}


// ---- STAGES 7+8 ON DEVICE: InciseAlongEdgeList --------------------------------
__global__ void crackInciseKernel(const int* chainData, int nPairs,
                                  const int* oldConn, int numTriangles, int numVertices,
                                  const int* nbr, const int* vtxTriOff, const int* vtxTri,
                                  int* newConn, int* d_counts, int traceSplit,
                                  CudaVec3d* tgtPos, CudaVec3d* tgtVel, CudaVec3d* tgtRest,
                                  int connPrefilled)
{
    constexpr int MAXCHAIN = 2 * CRACK_MARCH_MAX_STEPS;
    constexpr int MAXUPD   = 4 * CRACK_MARCH_MAX_STEPS;

    __shared__ int s_init[MAXCHAIN + 2];      // init_points (SOFA L4529-4557)
    __shared__ int s_split[MAXCHAIN + 2];     // init[i] -> new id, -1 if not split
    __shared__ int s_first, s_last, s_nUpd, s_fail, s_nInit, s_nNewVerts, s_begBorder, s_endBorder, s_nEdges;
    __shared__ int s_nCopy;   // [SUGGESTION-3] appended-vertex copy count (the serial prefix length)
    __shared__ int s_upd[MAXUPD];

    // ---- THE SERIAL EDGE STAGING IS __shared__, NOT LOCAL ---- ce0/ce1 used to be `int ce0[MAXCHAIN],
    // ce1[MAXCHAIN]` (1024 ints each) inside `if (tid == 0)` in a <<<1, 256>>> block.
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
        auto triAroundEdge = [&](int p, int q) -> int
        {
            if (p < 0 || p >= numVertices) return -1;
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

    // The full connectivity copy: grid-stride over the block (80 K triangles =
    // 240 K ints - single-threaded that alone would cost milliseconds). This MUST
    // complete before thread 0 rewrites corners: the rewiring reads newConn, and
    // s_nUpd / s_init / s_split are all settled. When the caller already holds a
    // prefilled mirror (production: the split output was copied into the input
    // upstream), the copy is skipped.
    __syncthreads();
    if (!connPrefilled)
    {
        for (int t = tid; t < numTriangles; t += blockDim.x)
        {
            newConn[3*t] = oldConn[3*t];
            newConn[3*t+1] = oldConn[3*t+1];
            newConn[3*t+2] = oldConn[3*t+2];
        }
    }
    __syncthreads();

    // SOFA L4705-4737: rewrite the flagged triangles' corners.
    __shared__ int s_failStage;   // the STAGING verdict, snapshotted before any vote
    if (tid == 0) s_failStage = s_fail;
    __syncthreads();
    if (s_failStage == 0)
    {
        for (int q = tid; q < s_nUpd; q += blockDim.x)
        {
            const int t = s_upd[q];
            bool bad = (t < 0 || t >= numTriangles);
            bool changed = false;
            if (!bad)
            {
                for (int c = 0; c < 3; ++c)
                {
                    for (int i = 0; i < s_nInit; ++i)
                        if (s_split[i] >= 0 && s_init[i] == newConn[3*t + c])
                        {
                            newConn[3*t + c] = s_split[i];
                            changed = true;
                        }
                }
            }
            if (bad || !changed) atomicMin(&s_fail, -1);   // "flagged but no change" (SOFA's error)
        }
    }
    __syncthreads();

    // the appended vertices: exact copies of the chain vertices (parallel rows).
    // The serial stop-at-first-unsplit prefix is preserved: thread 0 counts it
    // (shared memory, a few hundred ns), the copies then run one row per thread
    // over that same prefix. Rows only land when NO rewrite voted failure -
    // exactly the serial guard (s_fail == 0 after the rewrites).
    if (tid == 0)
    {
        s_nCopy = 0;
        if (s_fail == 0 && tgtPos)
            for (int i = s_first; i <= s_last && s_split[i] >= 0; ++i) ++s_nCopy;
    }
    __syncthreads();
    if (tgtPos && s_nCopy > 0)
    {
        for (int i = s_first + tid; i < s_first + s_nCopy; i += blockDim.x)
        {
            const int src = s_init[i];
            const int dst = s_split[i];
            if (src < 0 || src >= numVertices || dst < numVertices) continue;
            tgtPos[dst] = tgtPos[src];
            // SOFA's addPointsProcess interpolates the WHOLE state from the ancestors; with ancestors=[p] and
            // baryCoef=[1.0] the new point inherits the ancestor's velocity exactly.
            tgtVel[dst] = tgtVel[src];
            if (tgtRest) tgtRest[dst] = tgtRest[src];
        }
    }
    __syncthreads();

    // ---- THE SINGLE EXIT: publish the outcome UNCONDITIONALLY ----
    if (tid == 0)
    {
        // This block used to write d_counts[] ONLY when s_fail == 0, so every
        d_counts[0] = (s_fail == 0) ? numTriangles : 0;
        d_counts[1] = s_nNewVerts;
        d_counts[2] = s_fail;
        // FAILURE REASON REPORTING (also under SOFA_CUDA_SPLIT_TRACE): the four
        // distinct failure sites this kernel can reach, so a stage-7 no-commit
        // names the exact guard that fired instead of vanishing.
        if (traceSplit || s_fail != 0)
        {
            printf("[incise] nbEdges=%d nInit=%d beginBorder=%d endBorder=%d first=%d last=%d"
                   " newVerts=%d nUpd=%d FAIL=%d (%s)\n",
                   s_nEdges, s_nInit, s_begBorder, s_endBorder,
                   s_first, s_last, s_nNewVerts, s_nUpd, s_fail,
                   (s_fail == -2) ? "graze / empty chain"
                                  : (s_fail == -1) ? ("edge-not-connected / no-2-tris-edge / t0<0 / flagged-no-change")
                                                   : "ok (committed)");
            // NOTE: NO fflush() here.
        }
    }
}

double launchCrackInciseKernel(const int* chainData, int nPairs,
                               const int* oldConn, int numTriangles, int numVertices,
                               const int* nbr, const int* vtxTriOff, const int* vtxTri,
                               int* newConn, int* d_counts,
                               CudaVec3d* tgtPos, CudaVec3d* tgtVel, CudaVec3d* tgtRest, int traceSplit,
                               int connPrefilled)
{
    if (nPairs < 1 || numTriangles <= 0) return -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    // ---- STALE-ERROR DISCRIMINATOR ----
    const cudaError_t preErr = cudaGetLastError();   // read AND clear
    // ---- STAGE-13 LAUNCH-ARGUMENT DUMP ----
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
                                  tgtPos, tgtVel, tgtRest, connPrefilled);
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
}
// Single block: the local crack is <= ~16 steps so the subdivision decisions are a
// tiny serial computation; the block's threads cooperate on the final scatter.
__global__ void topoSplitKernel(const CrackStepGPU* steps, int nForward, int nBackward,
                                int stepsHalfStride,
                                const int* oldConn, int numTriangles, int numVertices,
                                int seedVertex, int dupFirst, int dupLast,
                                CudaVec3d* tgtPos, CudaVec3d* tgtRest, CudaVec3d* tgtVel,
                                int* newConn, int* d_counts,
                                   int connTriCapacity, int vertexCapacity, int diag)
{
    constexpr int MAXSTEPS = 24;                        // local crack is <= 16; guard @ 24
    constexpr int MAXNEW   = 2 + 3 * (MAXSTEPS - 1);    // POINT::EDGE:2 + EDGE::EDGE:3 each
    __shared__ int       s_e0[MAXSTEPS];
    __shared__ int       s_e1[MAXSTEPS];
    __shared__ double     s_b[MAXSTEPS];
    __shared__ CudaVec3d s_np[MAXSTEPS];      // new crossing-point positions (current)
    __shared__ CudaVec3d s_npRest[MAXSTEPS];  // ... and their rest positions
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
        s_b[j]  = fmin(0.8, fmax(0.2, st->barycoef));
    }
    __syncthreads();
    for (int j = tid; j < nSteps; j += blockDim.x)
    {
        const double b = s_b[j];
        const CudaVec3d A = tgtPos[s_e0[j]];
        const CudaVec3d B = tgtPos[s_e1[j]];
        CudaVec3d p; p.x = A.x*(1.0-b) + B.x*b; p.y = A.y*(1.0-b) + B.y*b; p.z = A.z*(1.0-b) + B.z*b;
        s_np[j] = p;
        if (tgtRest)
        {
            const CudaVec3d R0 = tgtRest[s_e0[j]];
            const CudaVec3d R1 = tgtRest[s_e1[j]];
            CudaVec3d r; r.x = R0.x*(1.0-b) + R1.x*b; r.y = R0.y*(1.0-b) + R1.y*b; r.z = R0.z*(1.0-b) + R1.z*b;
            s_npRest[j] = r;
        }
    }
    __syncthreads();

    // ---- phase A (serial on thread 0; <= 16 segments -> tiny): subdivide ----
    if (tid == 0)
    {
        // positions of any id (old vertex: mstate; new point: the shared staging;
        // dup: its source point - exact copy)
        auto posOf = [&](int v) -> double3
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
        // 1e-3 drops it) + the incise's one-side duplication, parallelised as a
        // per-triangle centroid side test against the segment's crack edge.
        auto emitTri = [&](int a, int b, int c, int crackA, int crackB)
        {
            if (s_nNew >= MAXNEW) { s_fail = 1; return; }
            const double3 pa = posOf(a), pb = posOf(b), pc = posOf(c);
            const double3 cr = topo_cross(topo_sub(pb, pa), topo_sub(pc, pa));
            if (topo_dot(cr, cr) < 1e-3) return;   // sliver: dropped (CPU removes it)
            if (crackA >= 0 && nDup > 0)
            {
                const double3 qa = posOf(crackA);
                const double3 dir = topo_sub(posOf(crackB), qa);
                const double3 ctr = make_double3((pa.x+pb.x+pc.x)/3.0, (pa.y+pb.y+pc.y)/3.0, (pa.z+pb.z+pc.z)/3.0);
                const double side = topo_dot(topo_cross(dir, topo_sub(ctr, qa)), cr);   // vs the tri normal
                if (side < 0.0)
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

        // The path is a chain of nSteps crossed edges (one per walk step).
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
            if (stA.barycoef < 0.0 || stB.barycoef < 0.0) continue;  // (b) terminal record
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
            const int otherB = (corner == a2) ? a3 : a2;   // edge_{s+1}'s other endpoint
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
            const double3 q1 = posOf(vo1);
            const double3 q2 = posOf(v2);
            const double3 q3 = posOf(v3);
            const double3 q4 = posOf(vo4);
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
        CudaVec3d z; z.x = 0.0; z.y = 0.0; z.z = 0.0;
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
                             CudaVec3d* tgtPos, CudaVec3d* tgtRest, CudaVec3d* tgtVel,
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

__global__ void crackSplitKernel(const SplitPathElemGPU* path, int L,
                                 const int* oldConn, int numTriangles, int numVertices,
                                 const int* vtxTriOff, const int* vtxTri,
                                 const CudaVec3d* pos, const CudaVec3d* vel, const CudaVec3d* rest,
                                 int* outConn, int connTriCapacity,
                                 int* newEdges, int maxNewEdges,
                                 CudaVec3d* outPos, CudaVec3d* outVel, CudaVec3d* outRest,
                                 int vertexCapacity, int* d_counts,
                                 int* isoCnt,
                                 SplitFinalScratchGPU* scratch, bool officialSwapRemoval)
{
    const int stid = threadIdx.x;
    __shared__ int s_fail2;   // the parallel FINAL's own validation vote
    // [SUGGESTION-3] null-scratch guard: degenerate-arg callers (the OPT-27
    // init warmup) may launch without a staging buffer - leave d_counts
    // untouched and exit before any staging write.
    if (!scratch) return;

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
    int* newEdgePts = scratch->newEdgePts;   // new_edge_points[i] (all lanes read it)
    // Two passes. (a) thread 0 replays the serial id assignment and the gate
    // order, so the new ids and the first-error code are byte-identical to the
    // reference; it touches no positions. (b) the lanes interpolate the new
    // points in parallel - every element reads only original vertices, so the
    // per-element work is independent. The former single-lane loop stalled on
    // the position/velocity loads (~0.7 ms on the 0.7K-step 80K tears).
    if (stid == 0)
    {
        s_fail2 = 0;
        int counts[4] = { numTriangles, 0, 0, 0 };
        if (L < 2 || L > SPL_PATH_MAX_ELEMS) counts[3] = -1;
        int nCreated = 0;
        for (int i = 0; i < L && counts[3] == 0; ++i)
        {
            const SplitPathElemGPU& el = path[i];
            if (el.type == 0)                  // POINT (L3247-3253)
            {
                if (!elemVertexOk(el)) { counts[3] = -11; break; }
                newEdgePts[i] = el.v0;
            }
            else if (el.type == 1)             // EDGE (L3300-3314)
            {
                if (!elemVertexOk(el)) { counts[3] = -1; break; }
                const int id = numVertices + nCreated++;
                if (id >= vertexCapacity) { counts[3] = -12; break; }
                newEdgePts[i] = id;
            }
            else if (el.type == 2)             // TRIANGLE (L3316-3334)
            {
                if (!elemVertexOk(el)) { counts[3] = -13; break; }
                const int id = numVertices + nCreated++;
                if (id >= vertexCapacity) { counts[3] = -14; break; }
                newEdgePts[i] = id;
            }
            else { counts[3] = -15; break; }
        }
        scratch->nCreated = nCreated;
        scratch->counts3 = counts[3];
    }
    __syncthreads();

    // (b) the created points' coordinates, velocity and rest position.
    if (scratch->counts3 == 0)
    {
        for (int i = stid; i < L; i += blockDim.x)
        {
            const SplitPathElemGPU& el = path[i];
            if (el.type == 0) continue;
            const int id = newEdgePts[i];
            if (id < numVertices || id >= vertexCapacity) continue;
            if (el.type == 1)                  // EDGE initPointAdded (EdgeSetGeometryAlgorithms.inl L730)
            {
                const int e0 = el.v0, e1 = el.v1;
                const double b = el.b0;
                // curCoord = c0 + (c1-c0) * localCoords[0]
                const CudaVec3d c0 = pos[e0], c1 = pos[e1];
                const CudaVec3d d = CudaVec3d::make(pinSub(c1.x, c0.x), pinSub(c1.y, c0.y), pinSub(c1.z, c0.z));
                outPos[id] = CudaVec3d::make(pinAdd(c0.x, pinMul(d.x, b)),
                                             pinAdd(c0.y, pinMul(d.y, b)),
                                             pinAdd(c0.z, pinMul(d.z, b)));
                if (g_triTrace)
                    printf("[edge-split] id=%d e=(%d,%d) b=%.17g\n"
                           "             c0=(%.17g,%.17g,%.17g)\n"
                           "             c1=(%.17g,%.17g,%.17g)\n"
                           "             out=(%.17g,%.17g,%.17g)\n",
                           id, e0, e1, b, c0.x, c0.y, c0.z, c1.x, c1.y, c1.z,
                           outPos[id].x, outPos[id].y, outPos[id].z);
                if (rest) outRest[id] = CudaVec3d::make(
                    pinAdd(rest[e0].x, pinMul(pinSub(rest[e1].x, rest[e0].x), b)),
                    pinAdd(rest[e0].y, pinMul(pinSub(rest[e1].y, rest[e0].y), b)),
                    pinAdd(rest[e0].z, pinMul(pinSub(rest[e1].z, rest[e0].z), b)));
                // velocity: interpolate([e0,e1], [1-b, b]) - ascending accumulation
                const CudaVec3d v0 = vel[e0], v1 = vel[e1];
                const double wb = pinSub(1.0, b);
                CudaVec3d v = CudaVec3d::make(pinMul(v0.x, wb), pinMul(v0.y, wb), pinMul(v0.z, wb));
                outVel[id] = CudaVec3d::make(pinAdd(v.x, pinMul(v1.x, b)),
                                             pinAdd(v.y, pinMul(v1.y, b)),
                                             pinAdd(v.z, pinMul(v1.z, b)));
            }
            else                               // TRIANGLE initPointAdded (L2554)
            {
                const int t = el.v0;
                const int t0 = oldConn[3*t], t1 = oldConn[3*t+1], t2 = oldConn[3*t+2];
                const double b1 = el.b1, b2 = el.b2;
                // localCoords = (b1, b2, 0): p0 + p0p1*lc0 + p0p2*lc1 + n*lc2
                const CudaVec3d p0 = pos[t0], p1 = pos[t1], p2 = pos[t2];
                const CudaVec3d d1 = CudaVec3d::make(pinSub(p1.x, p0.x), pinSub(p1.y, p0.y), pinSub(p1.z, p0.z));
                const CudaVec3d d2 = CudaVec3d::make(pinSub(p2.x, p0.x), pinSub(p2.y, p0.y), pinSub(p2.z, p0.z));
                CudaVec3d p = CudaVec3d::make(pinAdd(p0.x, pinMul(d1.x, b1)),
                                              pinAdd(p0.y, pinMul(d1.y, b1)),
                                              pinAdd(p0.z, pinMul(d1.z, b1)));
                outPos[id] = CudaVec3d::make(pinAdd(p.x, pinMul(d2.x, b2)),
                                             pinAdd(p.y, pinMul(d2.y, b2)),
                                             pinAdd(p.z, pinMul(d2.z, b2)));
                if (g_triTrace)
                    printf("[tri-split] t=%d c=(%d,%d,%d) b=(%.17g,%.17g,%.17g)\n"
                           "            p0=(%.17g,%.17g,%.17g)\n"
                           "            p1=(%.17g,%.17g,%.17g)\n"
                           "            p2=(%.17g,%.17g,%.17g)\n"
                           "            out=(%.17g,%.17g,%.17g)\n",
                           t, t0, t1, t2, el.b0, b1, b2,
                           p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z,
                           outPos[id].x, outPos[id].y, outPos[id].z);
                if (rest) outRest[id] = CudaVec3d::make(
                    pinAdd(pinAdd(rest[t0].x, pinMul(pinSub(rest[t1].x, rest[t0].x), b1)), pinMul(pinSub(rest[t2].x, rest[t0].x), b2)),
                    pinAdd(pinAdd(rest[t0].y, pinMul(pinSub(rest[t1].y, rest[t0].y), b1)), pinMul(pinSub(rest[t2].y, rest[t0].y), b2)),
                    pinAdd(pinAdd(rest[t0].z, pinMul(pinSub(rest[t1].z, rest[t0].z), b1)), pinMul(pinSub(rest[t2].z, rest[t0].z), b2)));
                // velocity: interpolate([t0,t1,t2], [a0,b1,b2]) - ascending accumulation.
                const CudaVec3d v0 = vel[t0], v1 = vel[t1], v2 = vel[t2];
                const double a0 = pinSub(pinSub(1.0, b1), b2);
                CudaVec3d v = CudaVec3d::make(pinMul(v0.x, a0), pinMul(v0.y, a0), pinMul(v0.z, a0));
                v = CudaVec3d::make(pinAdd(v.x, pinMul(v1.x, b1)), pinAdd(v.y, pinMul(v1.y, b1)), pinAdd(v.z, pinMul(v1.z, b1)));
                outVel[id] = CudaVec3d::make(pinAdd(v.x, pinMul(v2.x, b2)),
                                             pinAdd(v.y, pinMul(v2.y, b2)),
                                             pinAdd(v.z, pinMul(v2.z, b2)));
            }
        }
    }
    __syncthreads();

    // ---- STEP 2 in parallel: one lane per path pair ----
    // The pair cases are independent: each reads only the pre-split list, the
    // point ids created by STEP 1, and the new points' positions. A lane writes
    // its (at most 4) pieces into a fixed per-pair slot; a block scan then
    // compacts the slots into the creation-order staging the FINAL consumes.
    // This removes the former single-lane pointer chase (~12 us per pair on
    // the 80K long-path tears).
    const int step1Err = scratch->counts3;
    int* pCnt = scratch->work;
    int* pRem = scratch->work + SPL_PATH_MAX_ELEMS;
    int* pSt  = scratch->work + 2 * SPL_PATH_MAX_ELEMS;
    int* pTri = scratch->work + 3 * SPL_PATH_MAX_ELEMS;
    // Contiguous pair ranges keep the compaction in strict pair (creation)
    // order: a strided assignment would interleave each lane's pairs.
    const int nPairs    = L - 1;
    const int pairChunk = (nPairs + (int)blockDim.x - 1) / (int)blockDim.x;
    const int pairBegin = stid * pairChunk;
    const int pairEnd   = (pairBegin + pairChunk < nPairs) ? pairBegin + pairChunk : nPairs;
    for (int i = pairBegin; i < pairEnd; ++i)
    {
        pCnt[i] = 0; pRem[i] = -1; pSt[i] = 0;
        if (step1Err != 0) continue;
        const SplitPathElemGPU& A = path[i];
        const SplitPathElemGPU& B = path[i + 1];
        const int p1 = scratch->newEdgePts[i];
        const int p2 = scratch->newEdgePts[i + 1];
        const int typeA = A.type, typeB = B.type;
        int* out = pTri + 12 * i;
        int cnt = 0;
        int rem = -1;
        if (!elemVertexOk(A) || !elemVertexOk(B))
        {
            pSt[i] = -22; continue;
        }

        if (typeA == 0 && typeB == 0)          // P::P (L3358-3380)
        {
            // the edge (P1,P2) must exist: some triangle contains both
            if (!triHasEdge(triAroundEdge(A.v0, B.v0), A.v0, B.v0))
                pSt[i] = -23;                // "the edge between these points has not been found"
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
            if (vit < 0) { pSt[i] = -24; continue; }   // L3412-3418
            out[3*cnt+0] = tri[vit]; out[3*cnt+1] = p2; out[3*cnt+2] = tri[(vit+2)%3]; ++cnt;
            out[3*cnt+0] = tri[vit]; out[3*cnt+1] = tri[(vit+1)%3]; out[3*cnt+2] = p2; ++cnt;
            rem = triId;
        }
        else if (typeA == 0 && typeB == 2)     // P::T (L3430-3453)
        {
            const int tid = B.v0;
            const int s0 = oldConn[3*tid], s1 = oldConn[3*tid+1], s2 = oldConn[3*tid+2];
            out[3*cnt+0] = s0; out[3*cnt+1] = s1; out[3*cnt+2] = p2; ++cnt;
            out[3*cnt+0] = s1; out[3*cnt+1] = s2; out[3*cnt+2] = p2; ++cnt;
            out[3*cnt+0] = s2; out[3*cnt+1] = s0; out[3*cnt+2] = p2; ++cnt;
            rem = tid;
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
            if (vit < 0) { pSt[i] = -25; continue; }   // L3502-3507
            out[3*cnt+0] = B.v0; out[3*cnt+1] = p1; out[3*cnt+2] = tri[(vit+2)%3]; ++cnt;
            out[3*cnt+0] = B.v0; out[3*cnt+1] = tri[(vit+1)%3]; out[3*cnt+2] = p1; ++cnt;
            rem = triId;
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
            if (triId < 0) { pSt[i] = -1000 - i; continue; }
            const int tri[3] = { oldConn[3*triId], oldConn[3*triId+1], oldConn[3*triId+2] };
            // common corner + incision direction (L3552-3573)
            const int cornerInEdge1 = (A.v0 == B.v0 || A.v0 == B.v1) ? 0 : 1;
            const int corner = (cornerInEdge1 == 0) ? A.v0 : A.v1;
            const int vit = vtxInTri(triId, corner);
            if (vit < 0) { pSt[i] = -27; continue; }   // cannot happen: the shell triangle contains edge A
            const CudaVec3d pos1 = outPos[p1], pos2 = outPos[p2];
            int vo[5]; CudaVec3d po[4];        // vertexOrder = corner, pA, tri+1, tri+2, pB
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
            out[3*cnt+0] = vo[0]; out[3*cnt+1] = vo[1]; out[3*cnt+2] = vo[4]; ++cnt;
            if (topo_quadIsDelaunay(po[0], po[1], po[2], po[3]))
            {
                out[3*cnt+0] = vo[1]; out[3*cnt+1] = vo[2]; out[3*cnt+2] = vo[4]; ++cnt;
                out[3*cnt+0] = vo[2]; out[3*cnt+1] = vo[3]; out[3*cnt+2] = vo[4]; ++cnt;
            }
            else
            {
                out[3*cnt+0] = vo[1]; out[3*cnt+1] = vo[2]; out[3*cnt+2] = vo[3]; ++cnt;
                out[3*cnt+0] = vo[4]; out[3*cnt+1] = vo[1]; out[3*cnt+2] = vo[3]; ++cnt;
            }
            rem = triId;
        }
        else if (typeA == 1 && typeB == 2)     // E::T (L3600-3641)
        {
            const int tid = B.v0;
            const int tri[3] = { oldConn[3*tid], oldConn[3*tid+1], oldConn[3*tid+2] };
            // The official's edgeInTriangle indexes the container's
            int sEntry = -1;
            for (int s = 0; s < 3; ++s)
                if ((tri[s] == A.v0 && tri[(s+1)%3] == A.v1) ||
                    (tri[s] == A.v1 && tri[(s+1)%3] == A.v0)) { sEntry = s; break; }
            if (sEntry < 0) { pSt[i] = -28; continue; }   // L3609-3614
            const int eit = (sEntry + 2) % 3;
            out[3*cnt+0] = p2; out[3*cnt+1] = tri[eit];       out[3*cnt+2] = tri[(eit+1)%3]; ++cnt;
            out[3*cnt+0] = p2; out[3*cnt+1] = tri[(eit+2)%3]; out[3*cnt+2] = tri[eit];       ++cnt;
            out[3*cnt+0] = p2; out[3*cnt+1] = tri[(eit+1)%3]; out[3*cnt+2] = p1;             ++cnt;
            out[3*cnt+0] = p2; out[3*cnt+1] = p1;             out[3*cnt+2] = tri[(eit+2)%3]; ++cnt;
            rem = tid;
        }
        else if (typeA == 2 && typeB == 0)     // T::P (L3658-3678)
        {
            const int tid = A.v0;
            const int s0 = oldConn[3*tid], s1 = oldConn[3*tid+1], s2 = oldConn[3*tid+2];
            out[3*cnt+0] = p1; out[3*cnt+1] = s0; out[3*cnt+2] = s1; ++cnt;
            out[3*cnt+0] = p1; out[3*cnt+1] = s1; out[3*cnt+2] = s2; ++cnt;
            out[3*cnt+0] = p1; out[3*cnt+1] = s2; out[3*cnt+2] = s0; ++cnt;
            rem = tid;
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
            if (sEntry < 0) { pSt[i] = -29; continue; }   // L3687-3692
            const int eit = (sEntry + 2) % 3;
            out[3*cnt+0] = p1; out[3*cnt+1] = tri[eit];       out[3*cnt+2] = tri[(eit+1)%3]; ++cnt;
            out[3*cnt+0] = p1; out[3*cnt+1] = tri[(eit+2)%3]; out[3*cnt+2] = tri[eit];       ++cnt;
            out[3*cnt+0] = p1; out[3*cnt+1] = tri[(eit+1)%3]; out[3*cnt+2] = p2;             ++cnt;
            out[3*cnt+0] = p1; out[3*cnt+1] = p2;             out[3*cnt+2] = tri[(eit+2)%3]; ++cnt;
            rem = tid;
        }
        else                                   // T::T (L3719-3728) / invalid
        {
            pSt[i] = -30; continue;
        }

        if (pSt[i] == 0) { pCnt[i] = cnt; pRem[i] = rem; }
    }
    __syncthreads();

    // Block scan over the per-pair piece/removal counts (two-level, stable).
    __shared__ int s_tri[256];
    __shared__ int s_rem[256];
    int triLocal = 0, remLocal = 0;
    for (int i = pairBegin; i < pairEnd; ++i)
    { triLocal += pCnt[i]; if (pRem[i] >= 0) ++remLocal; }
    s_tri[stid] = triLocal;
    s_rem[stid] = remLocal;
    __syncthreads();
    for (int off = 1; off < (int)blockDim.x; off <<= 1)
    {
        const int t = (stid >= off) ? s_tri[stid - off] : 0;
        const int r = (stid >= off) ? s_rem[stid - off] : 0;
        __syncthreads();
        s_tri[stid] += t;
        s_rem[stid] += r;
        __syncthreads();
    }
    const int triBase = (stid > 0) ? s_tri[stid - 1] : 0;
    const int remBase = (stid > 0) ? s_rem[stid - 1] : 0;
    const int totalTri = s_tri[blockDim.x - 1];
    const int totalRem = s_rem[blockDim.x - 1];

    // Compact the fixed slots into the creation-order staging (destinations are
    // disjoint and always at or below the source slots).
    int triOff = triBase, remOff = remBase;
    for (int i = pairBegin; i < pairEnd; ++i)
    {
        const int cnt = pCnt[i];
        if (cnt > 0)
        {
            const int* src = pTri + 12 * i;
            for (int c = 0; c < cnt; ++c)
            {
                scratch->newTris[3*(triOff+c)+0] = src[3*c+0];
                scratch->newTris[3*(triOff+c)+1] = src[3*c+1];
                scratch->newTris[3*(triOff+c)+2] = src[3*c+2];
            }
            scratch->replFirst[remOff] = triOff;
            scratch->removed[remOff] = pRem[i];
            ++remOff;
        }
        triOff += cnt;
    }
    __syncthreads();


    if (stid == 0)
    {
        int firstErr = step1Err;
        if (firstErr == 0)
            for (int i = 0; i + 1 < L; ++i)
                if (pSt[i] != 0) { firstErr = pSt[i]; break; }
        if (firstErr == 0
            && (totalTri < 0 || totalTri > SPL_MAX_NEW_TRIS
                || totalRem < 0 || totalRem > SPL_PATH_MAX_ELEMS))
            firstErr = -21;

        scratch->counts3 = firstErr;
        if (firstErr == 0)
        {
            scratch->nNew = totalTri;
            scratch->nRemoved = totalRem;
            scratch->L = L;
        }
        else
        {
            scratch->nNew = 0;
            scratch->nRemoved = 0;
            scratch->L = 0;
        }
    }
    __syncthreads();

    // SOFA sorts the removal list descending before swap-removal; the FINAL
    // lookup and the isolated-point pass both consume that order. The reference
    // insertion sort was O(nRemoved^2) on a single lane (13M cycles on the
    // 0.7K-step 80K tears). Stable rank sort in shared memory instead: rank =
    // #{strictly greater} + #{equal with a smaller original index}.
    if (officialSwapRemoval && scratch->counts3 == 0 && scratch->nRemoved > 1)
    {
        __shared__ int s_rv[SPL_PATH_MAX_ELEMS];
        __shared__ int s_ro[SPL_PATH_MAX_ELEMS];
        const int nr = scratch->nRemoved;
        for (int q = stid; q < nr; q += blockDim.x) s_rv[q] = scratch->removed[q];
        __syncthreads();
        for (int q = stid; q < nr; q += blockDim.x)
        {
            const int value = s_rv[q];
            int rank = 0;
            for (int q2 = 0; q2 < nr; ++q2)
            {
                const int v2 = s_rv[q2];
                if (v2 > value || (v2 == value && q2 < q)) ++rank;
            }
            s_ro[rank] = value;
        }
        __syncthreads();
        for (int q = stid; q < nr; q += blockDim.x) scratch->removed[q] = s_ro[q];
    }
    __syncthreads();

    if (scratch->counts3 == 0)
    {
        const int nNew     = scratch->nNew;
        const int nRemoved = scratch->nRemoved;
        const int Ls       = scratch->L;

        // OFFICIAL removeTrianglesProcess pre-pass, parallel: the isolated-point
        // reference count is the old fan size plus one per corner of every
        // created triangle. The former thread-0 loop walked all numVertices
        // (80K at the 80K scene) on a single lane - a fixed per-split cost.
        const int nVtxOldP = numVertices + scratch->nCreated;
        if (isoCnt != nullptr && nVtxOldP > 0)
        {
            for (int v = stid; v < nVtxOldP; v += blockDim.x)
                isoCnt[v] = (v < numVertices) ? (vtxTriOff[v + 1] - vtxTriOff[v]) : 0;
            __syncthreads();
            for (int k = stid; k < 3 * nNew; k += blockDim.x)
            {
                const int v = scratch->newTris[k];
                if (v >= 0 && v < nVtxOldP) atomicAdd(&isoCnt[v], 1);
            }
            __syncthreads();
        }

        if (officialSwapRemoval)
        {
            // The launcher already copied the pre-split rows into outConn, so
            // only the removed slots and the appended pieces need writing.
            // scratch->removed is sorted DESCENDING; the serial rule keeps the
            // LAST equal element of a duplicate run. Scatter each slot's swap
            // source (nNew-1-q) directly instead of binary-searching the list
            // for every output slot.
            for (int q = stid; q < nRemoved; q += blockDim.x)
            {
                if (q + 1 < nRemoved && scratch->removed[q + 1] == scratch->removed[q])
                    continue;   // not the last equal: the serial loop would overwrite it
                const int slot = scratch->removed[q];
                const int src = nNew - 1 - q;
                if (src < 0 || src >= nNew || slot < 0 || slot >= numTriangles)
                { atomicMin(&s_fail2, -1); continue; }
                outConn[3*slot+0] = scratch->newTris[3*src+0];
                outConn[3*slot+1] = scratch->newTris[3*src+1];
                outConn[3*slot+2] = scratch->newTris[3*src+2];
            }
            // The appended pieces: created triangles [0, nNew-nRemoved) land at
            // numTriangles+k (the removed slots consume the last nRemoved).
            for (int k = stid; k < nNew - nRemoved; k += blockDim.x)
            {
                outConn[3*(numTriangles+k)+0] = scratch->newTris[3*k+0];
                outConn[3*(numTriangles+k)+1] = scratch->newTris[3*k+1];
                outConn[3*(numTriangles+k)+2] = scratch->newTris[3*k+2];
            }
        }
        else
        {
        // (1) in-place rows: every removed slot is replaced IN PLACE by the
        // FIRST piece of its own pair (replFirst[q]) - distinct rows (a
        // last-writer-wins filter reproduces the serial loop's semantics even
        // if a slot ever appeared twice). Same validations as the serial code.
        for (int q = stid; q < nRemoved; q += blockDim.x)
        {
            const int slot = scratch->removed[q];
            if (slot < 0 || slot >= numTriangles || scratch->replFirst[q] >= nNew)
            { atomicMin(&s_fail2, -1); continue; }
            bool last = true;   // serial = the LAST write to a slot survives
            for (int q2 = q + 1; q2 < nRemoved; ++q2)
                if (scratch->removed[q2] == slot) { last = false; break; }
            if (!last) continue;
            const int src = scratch->replFirst[q];
            outConn[3*slot+0] = scratch->newTris[3*src+0];
            outConn[3*slot+1] = scratch->newTris[3*src+1];
            outConn[3*slot+2] = scratch->newTris[3*src+2];
        }

        // (2) appended rows: k not a replFirst value appends at slot
        // numTriangles + (k - #{q : replFirst[q] < k}) - the serial nAppended
        // counter closed-form (replFirst is strictly increasing -> binary
        // search). Slots >= numTriangles: disjoint from the in-place rows.
        for (int k = stid; k < nNew; k += blockDim.x)
        {
            bool inPlace = false;
            for (int q = 0; q < nRemoved; ++q)
                if (scratch->replFirst[q] == k) { inPlace = true; break; }
            if (inPlace) continue;
            int lo = 0, hi = nRemoved;
            while (lo < hi)
            {
                const int mid = (lo + hi) >> 1;
                if (scratch->replFirst[mid] < k) lo = mid + 1; else hi = mid;
            }
            const int slot = numTriangles + k - lo;
            outConn[3*slot+0] = scratch->newTris[3*k+0];
            outConn[3*slot+1] = scratch->newTris[3*k+1];
            outConn[3*slot+2] = scratch->newTris[3*k+2];
        }
        }

        // (3) new_edges: the consecutive new_edge_points pairs (L4029-4039),
        // published directly in the stage-13 chain input format: [0] = nPairs,
        // then (v0, v1, flag=0) per pair (the header is written by thread 0
        // below, after the vote). The engine rewrites the header / offsets for
        // the rmFirst/rmLast erasures.
        for (int i = stid; i + 1 < Ls; i += blockDim.x)
        {
            if (1 + 3*(i+1) > maxNewEdges) { atomicMin(&s_fail2, -1); continue; }
            newEdges[1 + 3*i + 0] = scratch->newEdgePts[i];
            newEdges[1 + 3*i + 1] = scratch->newEdgePts[i+1];
            newEdges[1 + 3*i + 2] = 0;
        }
    }
    __syncthreads();

    // THE PUBLISH (thread 0): counts[0..2] land only on a clean verdict, exactly
    // like the serial FINAL (on any failure d_counts reports {numTriangles,0,0,-1}).
    if (stid == 0)
    {
        const bool okFinal = (scratch->counts3 == 0 && s_fail2 == 0);
        if (okFinal)
        {
            newEdges[0] = scratch->L - 1;   // nPairs (Ls >= 2 whenever counts3 == 0)
            d_counts[0] = numTriangles + scratch->nNew - scratch->nRemoved;
            d_counts[1] = scratch->nCreated;
            d_counts[2] = scratch->L - 1;
            d_counts[3] = 0;

            // ---- OFFICIAL removeTrianglesProcess(removeIsolatedPoints=true) ----
            const int nRemovedF = scratch->nRemoved;
            const int nNewF     = scratch->nNew;
            const int numVerticesOld = numVertices + scratch->nCreated;
            int nPtsRemoved = 0;
            if (isoCnt != nullptr && numVerticesOld > 0)
            {
                // isoCnt was seeded in parallel before this publish block.
                for (int q = 0; q < nRemovedF; ++q)
                {
                    const int slot = scratch->removed[q];
                    int prev = -1;
                    if (officialSwapRemoval)
                    {
                        // The swap-removal list is sorted descending, so equal
                        // slots are adjacent: the previous equal is q-1.
                        if (q > 0 && scratch->removed[q - 1] == slot) prev = q - 1;
                    }
                    else
                    {
                        for (int qq = q - 1; qq >= 0; --qq)
                            if (scratch->removed[qq] == slot) { prev = qq; break; }
                    }
                    const int* R = (prev >= 0)
                        ? &scratch->newTris[3 * (nNewF - 1 - prev)]
                        : &oldConn[3 * slot];
                    for (int j = 0; j < 3; ++j)
                    {
                        const int v = R[j];
                        if (v < 0 || v >= numVerticesOld) continue;
                        if (isoCnt[v] == 1) scratch->removedPts[nPtsRemoved++] = v;
                        isoCnt[v] -= 1;
                    }
                }
                // removePointsWarning: descending (duplicates would be kept too)
                for (int i = 1; i < nPtsRemoved; ++i)
                {
                    const int value = scratch->removedPts[i];
                    int j = i;
                    while (j > 0 && scratch->removedPts[j - 1] < value)
                    { scratch->removedPts[j] = scratch->removedPts[j - 1]; --j; }
                    scratch->removedPts[j] = value;
                }
                // MechanicalObject POINTSREMOVED: v[last] = v[removed[i]]; --last;
                // (the truncating resize is the engine's mo->resize(newNb12)).
                int last = numVerticesOld - 1;
                for (int i = 0; i < nPtsRemoved; ++i)
                {
                    const int src = scratch->removedPts[i];
                    if (src >= 0 && src < numVerticesOld && last >= 0 && last != src)
                    {
                        outPos[last] = outPos[src];
                        if (outVel)  outVel[last]  = outVel[src];
                        if (outRest) outRest[last] = outRest[src];
                    }
                    --last;
                }
            }
            d_counts[4] = nPtsRemoved;
            scratch->nPtsRemoved = nPtsRemoved;   // [FAN REPLAY] the device rebuild reads this
        }
        else
        {
            d_counts[0] = numTriangles;
            d_counts[1] = 0;
            d_counts[2] = 0;
            d_counts[3] = (scratch->counts3 != 0) ? scratch->counts3 : -32;
            d_counts[4] = 0;
        }
    }
}

// ---- THE ADJACENCY REBUILD after stage 12 --------------------------------------
__global__ void adjSurvivorCountKernel(const int* newConn, int numTrianglesOld,
                                       int numTrianglesNew,
                                       int numVerticesOld, int numVerticesNew,
                                       const int* offA, const int* triA,
                                       int* appCnt, int* surv)
{
    // P0 + P1 fused: zero the per-vertex scratch, then count survivors - an old fan entry survives iff the
    // NEW triangle at that slot still has v as a corner (untouched slots are identical there).
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < numVerticesNew;
         v += gridDim.x * blockDim.x)
    {
        int s = 0;
        if (v < numVerticesOld)
            for (int k = offA[v]; k < offA[v + 1]; ++k)
            {
                const int t = triA[k];
                if (t < 0 || t >= numTrianglesOld || t >= numTrianglesNew) continue;
                const int c0 = newConn[3*t], c1 = newConn[3*t+1], c2 = newConn[3*t+2];
                if (c0 == v || c1 == v || c2 == v) ++s;
            }
        appCnt[v] = 0;
        surv[v] = s;
    }
}

// K2 (P2): the non-survivor corner counts.
__global__ void adjAppendCountKernel(const int* newConn, const int* oldConn,
                                     int numTrianglesOld,
                                     int numTrianglesNew, int numVerticesOld,
                                     int numVerticesNew, int* appCnt)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTrianglesNew;
         t += gridDim.x * blockDim.x)
    {
        const int o0 = (t < numTrianglesOld) ? oldConn[3*t+0] : -1;
        const int o1 = (t < numTrianglesOld) ? oldConn[3*t+1] : -1;
        const int o2 = (t < numTrianglesOld) ? oldConn[3*t+2] : -1;
        for (int c = 0; c < 3; ++c)
        {
            const int v = newConn[3*t + c];
            if (v >= 0 && v < numVerticesNew)
            {
                if (o0 == v || o1 == v || o2 == v) continue;   // P1 survivor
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

// K4 (P4): the exclusive prefix sum - KEPT SERIAL <<<1,1>>>.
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

// [OPT-P2d] the K4 parallel scan: three kernels, byte-identical output (the exclusive prefix sum of
// ints is unique - same argument the serial kernel's comment makes).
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
        const float d2 = __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)),
                                   __fmul_rn(dz, dz));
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
__global__ void adjAppendCompactKernel(const int* newConn, const int* oldConn,
                                       int numTrianglesOld,
                                       int numTrianglesNew, int numVerticesOld,
                                       int numVerticesNew, int* listV,
                                       int* listT, int capQ, int* qCount)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTrianglesNew;
         t += gridDim.x * blockDim.x)
    {
        const int o0 = (t < numTrianglesOld) ? oldConn[3*t+0] : -1;
        const int o1 = (t < numTrianglesOld) ? oldConn[3*t+1] : -1;
        const int o2 = (t < numTrianglesOld) ? oldConn[3*t+2] : -1;
        for (int c = 0; c < 3; ++c)
        {
            const int v = newConn[3*t + c];
            if (v < 0 || v >= numVerticesNew) continue;
            if (o0 == v || o1 == v || o2 == v) continue;   // P6's survivor region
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
__global__ void adjAppendFillKernel(const int* newConn, const int* oldConn,
                                    int numTrianglesOld,
                                    int numTrianglesNew, int numVerticesOld,
                                    int numVerticesNew, int* cur, int* triB)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int t = 0; t < numTrianglesNew; ++t)
    {
        const int o0 = (t < numTrianglesOld) ? oldConn[3*t+0] : -1;
        const int o1 = (t < numTrianglesOld) ? oldConn[3*t+1] : -1;
        const int o2 = (t < numTrianglesOld) ? oldConn[3*t+2] : -1;
        for (int c = 0; c < 3; ++c)
        {
            const int v = newConn[3*t + c];
            if (v < 0 || v >= numVerticesNew) continue;
            if (o0 == v || o1 == v || o2 == v) continue;   // P6's survivor region
            triB[cur[v]++] = t;
        }
    }
}

// [OFFICIAL VERTEX-SHELL REPLAY] the blocks above rebuild a COUNTING-SORT fan (survivors ascending ++
// appended ascending).
__device__ __forceinline__ bool adjReplayEntry(int e, const int* removed,
                                               int nRemoved, int lastBase,
                                               int& out)
{
    for (int q = 0; q < nRemoved; ++q)
    {
        if (e == removed[q]) return false;                    // erase(idx_q)
        const int last = lastBase - q;
        if (e == last && removed[q] < last) e = removed[q];   // replace(last -> idx_q)
    }
    out = e;
    return true;
}

// the point-removal source slot of a surviving vertex (see the block comment)
__device__ __forceinline__ int adjReplaySource(int v,
                                               const SplitFinalScratchGPU* st,
                                               int totalPts)
{
    int s = v;
    for (int i = 0; i < st->nPtsRemoved; ++i)
        if (st->removedPts[i] == v) s = totalPts - 1 - i;
    return s;
}

// K6' (replay): final fan LENGTHS (the scan below turns them into offsets).
__global__ void adjReplayLengthKernel(const int* offA, const int* triA,
                                      int numTrianglesOld, int numVerticesOld,
                                      int numVerticesNew,
                                      const SplitFinalScratchGPU* st,
                                      int* lenOut)
{
    const int nNew     = st->nNew;
    const int nRemoved = st->nRemoved;
    const int lastBase = numTrianglesOld + nNew - 1;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < numVerticesNew;
         v += gridDim.x * blockDim.x)
    {
        const int s = adjReplaySource(v, st, numVerticesOld + st->nCreated);
        int cnt = 0, mapped;
        if (s >= 0 && s < numVerticesOld)
            for (int k = offA[s]; k < offA[s + 1]; ++k)
            {
                const int t = triA[k];
                if (t < 0 || t >= numTrianglesOld) continue;
                if (adjReplayEntry(t, st->removed, nRemoved, lastBase, mapped)) ++cnt;
            }
        for (int t = 0; t < nNew; ++t)
            for (int c = 0; c < 3; ++c)
                if (st->newTris[3 * t + c] == s
                    && adjReplayEntry(numTrianglesOld + t, st->removed, nRemoved,
                                      lastBase, mapped))
                    ++cnt;
        lenOut[v] = cnt;
    }
}

// K7' (replay): the final fan entries, in the official order.
__global__ void adjReplayFillKernel(const int* offA, const int* triA,
                                    int numTrianglesOld, int numVerticesOld,
                                    int numVerticesNew,
                                    const SplitFinalScratchGPU* st,
                                    const int* off, int* triB)
{
    const int nNew     = st->nNew;
    const int nRemoved = st->nRemoved;
    const int lastBase = numTrianglesOld + nNew - 1;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < numVerticesNew;
         v += gridDim.x * blockDim.x)
    {
        const int s = adjReplaySource(v, st, numVerticesOld + st->nCreated);
        int r = off[v], mapped;
        if (s >= 0 && s < numVerticesOld)
            for (int k = offA[s]; k < offA[s + 1]; ++k)
            {
                const int t = triA[k];
                if (t < 0 || t >= numTrianglesOld) continue;
                if (adjReplayEntry(t, st->removed, nRemoved, lastBase, mapped))
                    triB[r++] = mapped;
            }
        for (int t = 0; t < nNew; ++t)
            for (int c = 0; c < 3; ++c)
                if (st->newTris[3 * t + c] == s
                    && adjReplayEntry(numTrianglesOld + t, st->removed, nRemoved,
                                      lastBase, mapped))
                    triB[r++] = mapped;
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

// K9 (P9): neighbour rows - full rebuild, uploadDeviceAdjacency's exact rule// (across the (sorted) edge, the first OTHER triangle in ascending order -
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

// [NBR-CHECK] diagnostic: recompute every neighbour entry with K9's exact rule
// and report the entries that disagree (stale rows). out[0] = hit count, then
// up to outCap records of (t, e, stored, expected). Never writes production
// state.
__global__ void nbrCheckKernel(const int* conn, int numTris, int numVerts,
                               const int* off, const int* tri, const int* nbr,
                               int* out, int outCap)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < numTris;
         t += gridDim.x * blockDim.x)
        for (int e = 0; e < 3; ++e)
        {
            const int a = conn[3*t + e], b = conn[3*t + (e+1)%3];
            int nb = -1;
            if (a >= 0 && a < numVerts)
                for (int k = off[a]; k < off[a + 1]; ++k)
                {
                    const int tt = tri[k];
                    if (tt == t) continue;
                    const int c0 = conn[3*tt], c1 = conn[3*tt+1], c2 = conn[3*tt+2];
                    if ((c0 == a || c1 == a || c2 == a) && (c0 == b || c1 == b || c2 == b))
                    { nb = tt; break; }
                }
            if (nbr[3*t + e] != nb)
            {
                const int slot = atomicAdd(&out[0], 1);
                if (slot < outCap)
                {
                    out[1 + 4*slot] = t;
                    out[2 + 4*slot] = e;
                    out[3 + 4*slot] = nbr[3*t + e];
                    out[4 + 4*slot] = nb;
                }
            }
        }
}

int launchNbrCheckKernel(const int* conn, int numTris, int numVerts,
                         const int* off, const int* tri, const int* nbr,
                         int* out, int outCap)
{
    if (numTris <= 0) return 0;
    const int kBlock = 256;
    int grid = (numTris + kBlock - 1) / kBlock;
    if (grid > 1024) grid = 1024;
    nbrCheckKernel<<<grid, kBlock>>>(conn, numTris, numVerts, off, tri, nbr, out, outCap);
    return 1;
}

// ---- LAUNCHERS -----------------------------------------------------------------
double launchCrackSplitKernel(const SplitPathElemGPU* path, int L,
                              const int* oldConn, int numTriangles, int numVertices,
                              const int* vtxTriOff, const int* vtxTri,
                              const CudaVec3d* pos, const CudaVec3d* vel, const CudaVec3d* rest,
                              int* outConn, int connTriCapacity,
                              int* newEdges, int maxNewEdges,
                              CudaVec3d* outPos, CudaVec3d* outVel, CudaVec3d* outRest,
                              int vertexCapacity, int* d_counts,
                              SplitFinalScratchGPU* splitScratch,
                              int* isoCntScratch)
{
    // [SUGGESTION-3] callers that predate the scratch param (the OPT-27 init
    // warmup, the differential self-tests) pass no staging buffer: fall back
    // to a lazily-allocated static one so the kernel's staging write can
    // never dereference null. Production always passes the TearingBuffers one.
    static SplitFinalScratchGPU* fallback = nullptr;
    if (!splitScratch)
    {
        if (!fallback)
        {
            if (cudaMalloc(&fallback, sizeof(SplitFinalScratchGPU)) != cudaSuccess || !fallback)
                return -1.0;
            cudaMemset(fallback, 0, sizeof(SplitFinalScratchGPU));
        }
        splitScratch = fallback;
    }
    cudaGetLastError();   // read-and-clear: attribute any fault to THIS launch
    const auto t0 = std::chrono::steady_clock::now();
    static const bool triTraceEnv = (getenv("SOFA_TEARING_TRI_TRACE") != nullptr);
    static bool triTraceSet = false;
    if (triTraceEnv && !triTraceSet)
    {
        int v = 1;
        cudaMemcpyToSymbol(g_triTrace, &v, sizeof(int));
        triTraceSet = true;
    }
    // OPT: the kernel's former opening pass (a single-thread copy of the whole pre-split connectivity into
    // outConn) runs here instead as one device-to-device memcpy.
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
    // [SUGGESTION-3] 256 threads: thread 0 runs the unchanged sequential STEP 1
    // + STEP 2 (the certified case table); the block then applies the FINAL
    // topology writes in parallel (see SplitFinalScratchGPU).
    crackSplitKernel<<<1, 256>>>(path, L, oldConn, numTriangles, numVertices,
                                 vtxTriOff, vtxTri, pos, vel, rest,
                                 outConn, connTriCapacity, newEdges, maxNewEdges,
                                 outPos, outVel, outRest, vertexCapacity, d_counts,
                                 isoCntScratch,
                                 splitScratch, std::getenv("SOFA_LEGACY_MARCH") == nullptr);
    mycudaDebugError("crackSplitKernel");
    if (kProbe) cudaEventRecord(evE);
    // OPT-P7a: no sync here.
    const cudaError_t splitErr = cudaGetLastError();
    if (kProbe)
    {
        cudaDeviceSynchronize();
        float kMs = -1., qMs = -1.;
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

// [OFF-SHELL REPLAY] copy the staged add/remove lists of a SUCCESSFUL split back
// to the host (see the declaration in CudaTearingKernels.h).
void readSplitFinalScratchForReplay(const SplitFinalScratchGPU* dev,
                                    int* nNew, int* nRemoved,
                                    int* newTris, int* removed,
                                    int* removedPts, int* nPtsRemoved)
{
    if (!nNew || !nRemoved || !nPtsRemoved) return;
    if (!dev) { *nNew = 0; *nRemoved = 0; *nPtsRemoved = 0; return; }
    cudaMemcpy(nNew,        &dev->nNew,        sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(nRemoved,    &dev->nRemoved,    sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(nPtsRemoved, &dev->nPtsRemoved, sizeof(int), cudaMemcpyDeviceToHost);
    if (newTris)    cudaMemcpy(newTris,    dev->newTris,    3 * SPL_MAX_NEW_TRIS   * sizeof(int), cudaMemcpyDeviceToHost);
    if (removed)    cudaMemcpy(removed,    dev->removed,    SPL_PATH_MAX_ELEMS     * sizeof(int), cudaMemcpyDeviceToHost);
    if (removedPts) cudaMemcpy(removedPts, dev->removedPts, 3 * SPL_PATH_MAX_ELEMS * sizeof(int), cudaMemcpyDeviceToHost);
}

double launchRebuildAdjacencyKernel(const int* newConn, const int* oldConn,
                                    int numTrianglesOld, int numTrianglesNew,
                                    int numVerticesOld, int numVerticesNew,
                                    int* nbr, int* vtxTriOff, int* vtxTri,
                                    int* scratch, int fanTriCapacity,
                                    const SplitFinalScratchGPU* splitStaging)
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

    // [OFFICIAL VERTEX-SHELL REPLAY] path selection.
    int stHdr[5] = {0, 0, 0, 0, -1};   // nNew, nRemoved, L, nCreated, counts3
    if (splitStaging)
        cudaMemcpy(stHdr, splitStaging, sizeof(stHdr), cudaMemcpyDeviceToHost);
    const int stNNew     = stHdr[0];
    const int stNRemoved = stHdr[1];
    const int stNCreated = stHdr[3];
    const int stVerdict  = stHdr[4];
    int stNPts = 0;
    if (splitStaging && stVerdict == 0)
        cudaMemcpy(&stNPts, &splitStaging->nPtsRemoved, sizeof(int),
                   cudaMemcpyDeviceToHost);
    const bool officialReplay =
        splitStaging != nullptr
        && stVerdict == 0
        && stNNew >= 0 && stNNew <= SPL_MAX_NEW_TRIS
        && stNRemoved >= 0 && stNRemoved <= SPL_PATH_MAX_ELEMS
        && stNPts >= 0
        && stNPts <= 3 * SPL_PATH_MAX_ELEMS
        && stNCreated >= 0
        && numTrianglesOld + stNNew - stNRemoved == numTrianglesNew
        && numVerticesOld + stNCreated - stNPts == numVerticesNew;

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
    if (!officialReplay)
    {
    adjSurvivorCountKernel<<<vGrid, kBlock>>>(newConn, numTrianglesOld,
                                              numTrianglesNew,
                                              numVerticesOld, numVerticesNew,
                                              vtxTriOff, vtxTri, appCnt, surv);
    }
    if (kprobe) { cudaEventCreate(&ev[1]); cudaEventRecord(ev[1]); }
    if (!officialReplay)
    {
    adjAppendCountKernel<<<tGrid, kBlock>>>(newConn, oldConn, numTrianglesOld,
                                            numTrianglesNew, numVerticesOld,
                                            numVerticesNew, appCnt);
    }
    if (kprobe) { cudaEventCreate(&ev[2]); cudaEventRecord(ev[2]); }
    if (officialReplay)
    {
        adjReplayLengthKernel<<<vGrid, kBlock>>>(vtxTriOff, vtxTri,
                                                 numTrianglesOld, numVerticesOld,
                                                 numVerticesNew, splitStaging,
                                                 offB);
    }
    else
    {
    adjFanLengthKernel<<<vGrid, kBlock>>>(numVerticesNew, appCnt, surv, offB);
    }
    if (kprobe) { cudaEventCreate(&ev[3]); cudaEventRecord(ev[3]); }
    // K4 zeroes the K7 append-list counter as well (the serial kernel did both
    // in one <<<1,1>>> launch; the parallel path's offset kernel takes over
    // that job).
    int* qCount = triB + 3LL * numTrianglesNew;   // fan slack; never read by K8/K9
    // [OPT-P2d] K4 parallel scan (0.73 ms serial -> ~0.1 parallel at 80K, 3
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
    // [FAN REPLAY] diagnostic (SOFA_TEARING_ADJ_REPLAY_TRACE=1): the staged
    // lists the official replay consumed and the total fan entries the scan
    // produced. Zero cost when the env is absent.
    if (officialReplay && getenv("SOFA_TEARING_ADJ_REPLAY_TRACE") != nullptr)
    {
        cudaDeviceSynchronize();
        int tot = -1;
        const cudaError_t e0 = cudaMemcpy(&tot, offB + numVerticesNew, sizeof(int),
                                          cudaMemcpyDeviceToHost);
        int rem[8] = {0};
        const int nShow = (stNRemoved < 8) ? stNRemoved : 8;
        cudaMemcpy(rem, splitStaging->removed, (size_t)nShow * sizeof(int),
                   cudaMemcpyDeviceToHost);
        printf("[fan-replay] nOldT=%d nNewT=%d nOldV=%d nNewV=%d nNew=%d nRem=%d nPts=%d "
               "nCreated=%d total=%d cap=%d err=%d removed[0..%d)=%d %d %d %d\n",
               numTrianglesOld, numTrianglesNew, numVerticesOld, numVerticesNew,
               stNNew, stNRemoved, stNPts,
               stNCreated, tot, fanTriCapacity, (int)e0,
               nShow, rem[0], rem[1], rem[2], rem[3]);
        fflush(stdout);
    }
    if (officialReplay)
    {
        adjReplayFillKernel<<<vGrid, kBlock>>>(vtxTriOff, vtxTri,
                                               numTrianglesOld, numVerticesOld,
                                               numVerticesNew, splitStaging,
                                               offB, triB);
    }
    else
    {
    adjCursorKernel<<<vGrid, kBlock>>>(numVerticesNew, offB, cur);
    }
    if (kprobe) { cudaEventCreate(&ev[5]); cudaEventRecord(ev[5]); }
    if (!officialReplay)
    {
    adjSurvivorFillKernel<<<vGrid, kBlock>>>(newConn, numTrianglesOld,
                                             numVerticesOld, numVerticesNew,
                                             vtxTriOff, vtxTri, cur, triB);
    }
    if (kprobe) { cudaEventCreate(&ev[6]); cudaEventRecord(ev[6]); }
    // K7: the append fill.
    const long long qBound = 3LL * SPL_MAX_NEW_TRIS + 6LL * SPL_PATH_MAX_ELEMS;
    const bool listPath =
        (numVerticesNew >= qBound) &&
        (fanTriCapacity >= 3LL * numTrianglesNew + 1);
    if (!officialReplay)
    {
    if (listPath)
    {
        adjAppendCompactKernel<<<tGrid, kBlock>>>(
            newConn, oldConn, numTrianglesOld, numTrianglesNew, numVerticesOld,
            numVerticesNew, appCnt /*dead after K3: listV*/, surv /*dead after K3: listT*/,
            numVerticesNew, qCount);
        adjAppendScatterKernel<<<vGrid, kBlock>>>(appCnt, surv, qCount, cur,
                                                  triB);
    }
    else
    {
        adjAppendFillKernel<<<1, 1>>>(newConn, oldConn, numTrianglesOld,
                                      numTrianglesNew, numVerticesOld,
                                      numVerticesNew, cur, triB);
    }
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
        float ms = 0.;
        double tot = 0.;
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

// [OFFICIAL T/X-JUNCTION] TearingAlgorithms.inl L352-506, on device.
__global__ void junctionStageKernel(const int* oldConn, int numTrianglesOld,
                                    int numVerticesOld,
                                    const int* fanIds, int fanN,
                                    const CudaVec3d* pos,
                                    const CudaVec3d* principalDir,
                                    int indexA, int seedTri,
                                    int* outConn, SplitFinalScratchGPU* st,
                                    int* out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // the staged connectivity starts as the old one (X rows are overwritten)
    const int n3 = 3 * numTrianglesOld;
    for (int i = 0; i < n3; ++i) outConn[i] = oldConn[i];

    out[0] = 0;   // kind: 0 = no junction / fan <= 1
    out[1] = 0;   // nSide2
    if (indexA < 0 || indexA >= numVerticesOld) return;
    if (seedTri < 0 || seedTri >= numTrianglesOld) return;
    if (fanN <= 1) return;   // their `getTrianglesAroundVertex(indexA).size() > 1`

    const int* trow = oldConn + 3 * (size_t)seedTri;
    int k0 = (trow[0] == indexA) ? 0 : 1;
    k0 = (trow[k0] == indexA) ? k0 : 2;

    const CudaVec3d nrm = principalDir[seedTri];
    const CudaVec3d pa0 = pos[trow[k0]];
    const CudaVec3d pa1 = pos[trow[(3 + (k0 + 1)) % 3]];
    const double vax = pa1.x - pa0.x, vay = pa1.y - pa0.y, vaz = pa1.z - pa0.z;
    const double da = vax * nrm.x + vay * nrm.y + vaz * nrm.z;

    int nSide2 = 0;
    int side2[JUNC_MAX_CANDS];
    for (int k = 0; k < fanN; ++k)
    {
        const int tri = fanIds[k];
        if (tri == seedTri || tri < 0 || tri >= numTrianglesOld) continue;
        const int* row = oldConn + 3 * (size_t)tri;
        int ki = (row[0] == indexA) ? 0 : 1;
        ki = (row[ki] == indexA) ? ki : 2;
        const CudaVec3d pb0 = pos[row[ki]];
        const CudaVec3d pb1 = pos[row[(3 + (ki + 1)) % 3]];
        const double vbx = pb1.x - pb0.x, vby = pb1.y - pb0.y, vbz = pb1.z - pb0.z;
        const double db = vbx * nrm.x + vby * nrm.y + vbz * nrm.z;
        if (da * db > 0.0) continue;   // side1 (same side as the seed triangle)
        if (nSide2 >= JUNC_MAX_CANDS) return;   // cannot represent: refuse (no-op)
        side2[nSide2++] = tri;
    }
    out[1] = nSide2;
    for (int j = 0; j < nSide2; ++j) out[2 + j] = side2[j];

    if (nSide2 == 0) { out[0] = 2; return; }   // T-junction: record only
    out[0] = 1;                                // X-junction

    const int newPoint = numVerticesOld;
    const int newTri0  = numTrianglesOld;

    // d_splitScratch: the official add-then-remove list, in the exact form the
    // adjacency-replay kernels consume (see adjReplayEntry).
    st->nNew = nSide2;
    st->nRemoved = nSide2;
    st->L = 0;
    st->nCreated = 1;
    st->counts3 = 0;      // replay verdict
    st->nPtsRemoved = 0;

    // the added triangles: each side2 row with indexA -> newPoint, creation
    // order = the fan/side2 order (their triangles2Add loop order).
    for (int j = 0; j < nSide2; ++j)
    {
        const int* row = oldConn + 3 * (size_t)side2[j];
        st->newTris[3*j + 0] = (row[0] == indexA) ? newPoint : row[0];
        st->newTris[3*j + 1] = (row[1] == indexA) ? newPoint : row[1];
        st->newTris[3*j + 2] = (row[2] == indexA) ? newPoint : row[2];
    }

    // the container's addThenRemove(swap): the removal list is sorted
    // DESCENDING and the j-th smallest removed slot receives the j-th created
    // triangle T[j] (confirmed against the official f163 slot trace). Removal
    // order is by the removeTrianglesWarning sort.
    int sorted[JUNC_MAX_CANDS];
    for (int j = 0; j < nSide2; ++j) sorted[j] = side2[j];
    for (int i = 1; i < nSide2; ++i)
    {
        const int v = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > v) { sorted[j + 1] = sorted[j]; --j; }
        sorted[j + 1] = v;
    }
    for (int j = 0; j < nSide2; ++j)
        st->removed[j] = sorted[nSide2 - 1 - j];   // descending: q=0 is largest
    for (int j = 0; j < nSide2; ++j)
    {
        int* dst = outConn + 3 * (size_t)sorted[j];
        dst[0] = st->newTris[3*j + 0];
        dst[1] = st->newTris[3*j + 1];
        dst[2] = st->newTris[3*j + 2];
    }
    (void)newTri0;
}

int launchJunctionStageKernel(const int* oldConn, int numTrianglesOld,
                              int numVerticesOld,
                              const int* fanIds, int fanN,
                              const CudaVec3d* pos, const CudaVec3d* principalDir,
                              int indexA, int seedTri,
                              int* outConn, SplitFinalScratchGPU* scratch,
                              int* out)
{
    if (!oldConn || !fanIds || !pos || !principalDir
        || !outConn || !scratch || !out)
        return 0;
    if (numTrianglesOld <= 0 || numVerticesOld <= 0) return 0;
    if (indexA < 0 || indexA >= numVerticesOld) return 0;
    if (seedTri < 0 || seedTri >= numTrianglesOld) return 0;
    if (fanN <= 0) return 0;
    cudaGetLastError();   // read-and-clear: attribute any fault to THIS launch
    junctionStageKernel<<<1, 1>>>(oldConn, numTrianglesOld, numVerticesOld,
                                  fanIds, fanN, pos, principalDir,
                                  indexA, seedTri, outConn, scratch, out);
    return 1;
}

// ---- STAGE 6 ON DEVICE: the crossed-edge chain --------------------------------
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
void warmupTearingKernels()
{
    const bool allocTrace = (getenv("SOFA_TEARING_ALLOC_TRACE") != nullptr);
    auto wprobe = [allocTrace](const char* tag)
    {
        if (!allocTrace) return;
        size_t fr = 0, to = 0; cudaMemGetInfo(&fr, &to);
        fprintf(stderr, "[alloc-mem] warmup %s free=%.0 MB\n", tag, fr / (1024.0 * 1024.0));
    };
    wprobe("ENTER");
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
    wprobe("after crackSplit");

    // --- the 9 adjacency sub-kernels: 1 old/new triangle, 1 old/new vertex ---
    // launcher scratch layout with numVerticesNew = 1:
    //   appCnt=[0] surv=[1] cur=[2] offB=[3..4] triB=[5..7] qCount=[8]
    {
        int* newConn   = arena + 16;   // 3 ints, zeroed
        int* oldConn   = arena + 72;   // 3 ints, zeroed (same all-zero row)
        int* nbr       = arena + 24;   // 3 ints, zeroed
        int* vtxTriOff = arena + 32;   // 2 ints, zeroed (both 0: empty fans)
        int* vtxTri    = arena + 40;   // empty
        int* scratch   = arena + 48;   // needs 4*1 + 1 + 3*1 + 1 = 9 ints
        launchRebuildAdjacencyKernel(newConn, oldConn, 1, 1, 1, 1,
                                     nbr, vtxTriOff, vtxTri, scratch, 3);
    }
    wprobe("after adj sub-kernels");

    // --- crackInciseKernel, nPairs = 0, numTriangles = 0 ---
    crackInciseKernel<<<1, 256>>>(arena, 0, arena, 0, 1,
                                  arena, arena + 32, arena + 40,
                                  arena + 24, arena + 60, 0,
                                  nullptr, nullptr, nullptr, 0);
    wprobe("after crackIncise");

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

// STAGE AUDIT summary CHEAP, called EVERY audited frame from the engine
void runTearingStageAuditSummary(TearingBuffers& buffers,
                                 long frameNo, long trisNow, long vertsNow, long edgesNow,
                                 bool force)
{
    // TIME-BASED cadence: ONE cumulative log every INTERVAL seconds (SOFA_TEARING_STAGE_AUDIT_INTERVAL,
    // default 10).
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
    struct Fmt2 { char b[16]; const char* s; Fmt2(double v) { snprintf(b, 16, "%.4", v); s = b; } };
    if (heavyRan)
    {
        char candLabel[64];
        const auto& p0 = tearing_cpu_stageprofiler::stage(0);
        const auto& p1 = tearing_cpu_stageprofiler::stage(1);
        const auto& p2 = tearing_cpu_stageprofiler::stage(2);
        if (officialRan)
        {
            // THE COMPARISON: plugin code vs plugin code - the official CPU
            const double invTheirF = 1.0 / (double)(p0.calls > 0 ? p0.calls : 1);
            printf("  %-38s %10s %10s\n", "DETECTION (ms per det-frame)", "CPU plugin", "ours GPU");
            printf("  %-38s %10.4 %10.4\n", "1. stress update",
                   p0.totalMs * invTheirF, buffers.auditGpuK1 * invF);
            printf("  %-38s %10.4 %10.4\n", "2. threshold + argmax",
                   p1.totalMs * invTheirF, buffers.auditGpuK2 * invF);
            if (buffers.auditK2P1Ms > 0.0 || buffers.auditK2P2Ms > 0.0)
                printf("     host enqueue: pass1(filter) %8.4 | pass2(argmax+zero) %8.4  (the row above is the GPU event time)\n",
                       buffers.auditK2P1Ms * invF, buffers.auditK2P2Ms * invF);
            // 3. theirs = their seed+direction block (per candidate frame);
            //    ours = the K3 scores (every frame) + the host pick (per
            //    candidate) - both amortized per detection frame.
            printf("  %-38s %10.4 %10.4\n", "3. seed selection + direction",
                   p2.totalMs * invTheirF,
                   (buffers.auditGpuK3 + buffers.auditPickMs) * invF);
            if (buffers.auditCand == 0)
                printf("     (no candidates over threshold on either side - no seed/pick ran)\n");
        }
        else
        {
            printf("  %-38s %10s %10s %8s\n", "DETECTION (avg ms/frame)", "CPU(host)", "GPU", "speedup");
            printf("  %-38s %10.4 %10.4 %7.1fx\n", "1. stress update",
                   buffers.auditCpuK1 * invF, buffers.auditGpuK1 * invF,
                   (buffers.auditGpuK1 > 0.0) ? buffers.auditCpuK1 / buffers.auditGpuK1 : 0.0);
            printf("  %-38s %10.4 %10.4 %7.1fx\n", "2. threshold + argmax",
                   buffers.auditCpuK2 * invF, buffers.auditGpuK2 * invF,
                   (buffers.auditGpuK2 > 0.0) ? buffers.auditCpuK2 / buffers.auditGpuK2 : 0.0);
            if (buffers.auditK2P1Ms > 0.0 || buffers.auditK2P2Ms > 0.0)
                printf("     host enqueue: pass1(filter) %8.4 | pass2(argmax+zero) %8.4  (the row above is the GPU event time)\n",
                       buffers.auditK2P1Ms * invF, buffers.auditK2P2Ms * invF);
            if (buffers.auditCand > 0)
            {
                snprintf(candLabel, 64, "3. seed selection + dir (%ld cand)", buffers.auditCand);
                printf("  %-38s %10.4 %10.4 %7.1fx\n", candLabel,
                       buffers.auditCpuK3 * invF, buffers.auditGpuK3 * invF,
                       (buffers.auditGpuK3 > 0.0) ? buffers.auditCpuK3 / buffers.auditGpuK3 : 0.0);
            }
            else
                printf("  3. seed selection + dir (no candidates over threshold - no pick ran)\n");
        }
    }
    else
        printf(" (stage verification disabled by SOFA_TEARING_STAGE_AUDIT_CALL=0)\n");

    // ---- FRACTURE STAGES ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ individual rows, CPU plugin vs GPU where both exist ----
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
            printf("  %-38s %10.4 %10.4\n", "4. crack endpoints",
                   p3.calls > 0 ? p3.totalMs / (double)p3.calls : 0.0,
                   buffers.auditEndN > 0 ? buffers.auditEndMs / (double)buffers.auditEndN : 0.0);
            // 5. march: theirs = the 2 computeSegmentMeshIntersection legs
            //    (incl. their per-fracture adjacency prep); ours = the 1-thread
            //    crack-walk kernel. OUR value is PER WALK INVOCATION (the walk
            //    runs once per candidate frame; a tear's walk count is
            //    auditWalkTears) - the wall total below sums ALL its walks.
            char marchLabel[96];
            snprintf(marchLabel, 96, "5. crack march: CPU per tear / GPU per walk (%ld walks)", buffers.auditWalkTears);
            printf("  %-38s %10.4 %10.4\n", marchLabel,
                   p4.calls > 0 ? p4.totalMs / (double)p4.calls : 0.0,
                   ourWalk ? buffers.auditWalkLaunchMs * invWalk : 0.0);
            if (buffers.auditWalkGpuExecMs > 0 && ourWalk)
                printf("     kernel exec %8.4 | launch+sync tax %8.4  (both per walk)\n",
                       buffers.auditWalkGpuExecMs * invWalk, buffers.auditWalkOverheadMs * invWalk);
            printf("     tear total (all %ld walks): %8.4\n",
                   buffers.auditWalkTears, buffers.auditWalkLaunchMs);
            // 6. path adaptation: theirs = the crossed-edge chain + barycentric
            //    parameters; ours = the chain build from the walk.
            printf("  %-38s %10.4 %10.4\n", "6. path adaptation (chain)",
                   p5.calls > 0 ? p5.totalMs / (double)p5.calls : 0.0,
                   ourChain ? buffers.auditChainMs / (double)buffers.auditChainN : 0.0);
            // 7. incise: the SAME SOFA API on both sides; both sides' FEM+
            //    visual rebuild rides inside SOFA's topology dispatch (theirs
            //    inside their incise call, ours explicit right after ours) -
            //    both are inside the wall totals below.
            printf("  %-38s %10.4 %10.4\n", "7. incise (SOFA)",
                   p7.calls > 0 ? p7.totalMs / (double)p7.calls : 0.0,
                   ourCut ? buffers.auditInciseMs * invCut : 0.0);
            printf("   (the FEM+visual rebuild runs inside SOFA's topology dispatch on\n");
            printf("    BOTH sides - theirs inside their incise call, ours explicit after\n");
            printf("    ours; both are included in the wall totals below)\n");
            // WALL SCOPE: theirs = their whole replication bracket (their stages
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
            printf("   fracture wall totals (ms/tear): CPU plugin %.3 | ours %.3\n",
                   T.officialStages49Ms * invOffT, ourWall);
            printf("     ours = endpoints x%ld %.4 + walks(all) %.4 + split wall %.4\n",
                   buffers.auditEndN, (buffers.auditEndN > 0 ? buffers.auditEndMs : 0.0),
                   (ourWalk ? buffers.auditWalkLaunchMs : 0.0), splitWall);
            printf("       split wall = chain %.4 + incise %.4 + FEM reinit %.4 + visual %.4 + tracker %.4 + glue %.4\n",
                   (ourChain ? buffers.auditChainMs / (double)buffers.auditChainN : 0.0),
                   ourCut ? buffers.auditInciseMs * invCut : 0.0,
                   ourCut ? buffers.auditFemReinitMs * invCut : 0.0,
                   ourCut ? buffers.auditVisualMs * invCut : 0.0,
                   ourCut ? buffers.auditTrackerMs * invCut : 0.0,
                   ourGlue);
            printf("   unbracketed glue (wall minus rows): CPU %.3 | ours %.3\n",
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
                printf(" (kernel %.4 + tax %.4)",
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
                printf("   cumulative totals (ms): march %.1 | chain %.1 | incise %.1 | reinit %.1 | visual %.1\n",
                       buffers.auditWalkLaunchMs, buffers.auditChainMs, buffers.auditInciseMs,
                       buffers.auditFemReinitMs, buffers.auditVisualMs);
        }
    }
    else
    {
        printf(" FRACTURE (no tears yet ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã¯Â¿Â½ the stress has not crossed the threshold)\n");
    }

    // ---- VERIFY + STAGE-OUTPUT EQUALITY ----
    printf("--------------------------------------------------------------------------------\n");
    if (heavyRan)
    {
        printf(" VERIFY: K1 worstRel=%.2e dot>=%.4 | K2 match %ld/%ld | K3 maxRel=%.1e\n",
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
            printf(" STATE  (after tear): crack-opening mean |diff| <= %.4 over %ld reports (dt 1/10/50/200/1000)\n",
                   buffers.auditOpenMaxDiff, buffers.auditOpenN);
        // KERNEL-LAUNCH SEGREGATION: the exec costs are the event ms in the
        // DETECTION rows; these are the CPU-side submit/wait costs.
        printf(" GPU transport (avg ms/frame): enqueue K1 %.6 + K2 %.6 + K3 %.6 | D2H sync %.4\n",
               buffers.auditK1EnqMs * invF, buffers.auditK2EnqMs * invF,
               buffers.auditK3EnqMs * invF, buffers.auditD2HSyncMs * invF);
        printf(" audit self-cost %.4 ms/frame (runs inside addForce; AUDIT_CALL=0 measures the production pipeline, AUDIT_EVERY=N samples it)\n",
               buffers.auditSelfMs * invF);
    }

    // ---- FRAME BUDGET ----
    printf("--------------------------------------------------------------------------------\n");
    const double invBF = 1.0 / (double)(buffers.auditBudgetFrames > 0 ? buffers.auditBudgetFrames : 1);
    printf(" FRAME BUDGET (avg ms/frame, %ld complete anchored periods; incl. post-tear frames)\n", buffers.auditBudgetFrames);
    printf("   frame total %8.3 = pre-addForce %8.3 + addForce %8.3 [detect %8.3]\n",
           buffers.auditFrameTotal * invBF, buffers.auditPreAddForce * invBF,
           buffers.auditAddForceWall * invBF, buffers.auditDetectWall * invBF);
    printf("                       + solve+others %8.3 + AnimateEnd %8.3 [split %8.3]\n",
           buffers.auditSolveOthers * invBF, buffers.auditAnimEndWall * invBF,
           buffers.auditAnimEndSplit * invBF);
    printf("   ([detect] = host-side wall time around the WHOLE phase-1 call: the async\n");
    printf("    kernel launches + the ASYNC (pinned) D2H seed readback + the host pick+direction\n");
    printf("    code. Averaged over the %ld DETECTION frames: %.4 ms/det-frame.\n",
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
// consumer is the engine's CudaVec3d instantiation - the Vec3d engine keeps
// the host scan).
template int launchCoasterScan<CudaVec3d>(const CudaVec3d*, const CudaVec3d*, int, int*, int*, int);

} // namespace cuda
} // namespace gpu
} // namespace sofa

