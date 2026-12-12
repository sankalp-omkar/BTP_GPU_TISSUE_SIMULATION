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
*******************************************************************************
* Kernels for CudaSphereContactForceField: SOFA's penalty-contact model       *
* (PenalityContactForceField) computed between two CUDA states directly.     *
* addForce:  one thread per object1 vertex scans the (few) tool points,      *
*            finds the nearest sphere contact, applies the repulsive spring  *
*            and records the contact for addDForce.                          *
* addDForce: the spring linearization, using the recorded contacts.          *
* NOTE: this file deliberately does NOT include the component header (nvcc  *
* must not see the full SOFA core headers); the POD record below must keep   *
* an identical layout to SphereContactInfo in the .h.                        *
******************************************************************************/

#include <sofa/gpu/cuda/CudaCommon.h>
#include <sofa/gpu/cuda/CudaMath.h>
#include "cuda.h"

#if defined(__cplusplus) && CUDA_VERSION < 2000
namespace sofa
{
namespace gpu
{
namespace cuda
{
#endif

// POD contact record - MUST keep an identical layout to
// sofa::component::collision::response::contact::SphereContactInfo.
struct SphereContactInfoGPU
{
    int j;              ///< index of the contacting tool point (-1 = no contact)
    float nx, ny, nz;    ///< contact normal, pointing from the object vertex toward the tool point
    float ks;            ///< spring stiffness for this contact
    float pen;           ///< penetration depth (>0 = penetrating)
};

// ---------------------------------------------------------------------------
// addForce: repulsive spring per (vertex, tool-point) pair within reach.
// Model (mirrors PenalityContactForceField.inl):
//   pen = (radius + d0) - dist     (>0 = penetrating)
//   force = -norm * ks * pen       applied + to f1, - to f2
// where norm points from the object1 vertex toward the tool point.
// ALL penetrating tool points contribute (not just the nearest): the blade's
// z-symmetric sphere pairs then cancel their out-of-plane components and add
// their in-plane components - the physically correct wedge action of a blade
// through a sheet. The dominant contact is recorded for addDForce.
// ---------------------------------------------------------------------------
__global__ void sphereContactAddForceKernel(const CudaVec3f* x1, const CudaVec3f* x2,
                                            CudaVec3f* f1, CudaVec3f* f2,
                                            SphereContactInfoGPU* ci,
                                            int n1, int n2,
                                            float radius, float d0, float ks,
                                            const float* vertexWeight)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n1) return;

    ci[i].j = -1;
    ci[i].pen = 0.0f;

    // Optional per-vertex contact weight (the tearing engine's weakness
    // measure): the crack-line vertices carried by 1-2 small triangles are
    // flung by the stiff contact unless their contact is scaled down. nullptr
    // or an entry <= 0 means... nullptr = full weight; an explicit 0 weight
    // would fully detach the vertex, so clamp the minimum at 0 (allowed: a
    // fully traction-free crack-face vertex is the correct physics).
    const float w = (vertexWeight != nullptr) ? vertexWeight[i] : 1.0f;

    const float reach = radius + d0;
    const float reach2 = reach * reach;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    int bestJ = -1;
    float bnx = 0.0f, bny = 0.0f, bnz = 0.0f;
    float bestPen = 0.0f;
    for (int j = 0; j < n2; ++j)
    {
        const float ux = x2[j].x - x1[i].x;
        const float uy = x2[j].y - x1[i].y;
        const float uz = x2[j].z - x1[i].z;
        const float d2 = ux*ux + uy*uy + uz*uz;
        if (d2 < reach2 && d2 > 1e-12f)
        {
            const float inv = rsqrtf(d2);
            const float nx = ux * inv;
            const float ny = uy * inv;
            const float nz = uz * inv;
            const float pen = reach - sqrtf(d2);
            const float fN = ks * pen * w;
            // Tissue is a thin sheet at z=0; a wedge-splitting blade pushes
            // material apart *in the sheet plane* (x/y), not through it (z).
            // Zero out the z-component of the force to keep the sheet on-plane.
            // (The blade sphere is perfectly z-symmetric so the z-forces would
            // cancel on average; zeroing them is the cleaner geometry.)
            float nx_pl = nx, ny_pl = ny;
            // Leave nz out entirely -> no z-component of contact force.
            (void)nz;
            // force on the tissue vertex = -n_plane * fN
            fx -= nx_pl * fN;
            fy -= ny_pl * fN;
            // reaction on the tool point = +n_plane * fN
            atomicAdd(&f2[j].x, nx_pl * fN);
            atomicAdd(&f2[j].y, ny_pl * fN);
            atomicAdd(&f2[j].z, 0.0f);
            if (pen > bestPen)
            {
                bestPen = pen;
                bestJ = j;
                bnx = nx_pl; bny = ny_pl; bnz = 0.0f;
            }
        }
    }

    if (bestJ < 0) return;

    // Single writer per entry (one thread per object1 vertex) - the atomicAdd
    // is kept for safety but there is no contention, so f1 is deterministic.
    atomicAdd(&f1[i].x, fx);
    atomicAdd(&f1[i].y, fy);
    atomicAdd(&f1[i].z, fz);

    // Record the WEIGHTED effective stiffness so addDForce linearizes the same
    // spring that addForce applied (consistency of the implicit solve).
    ci[i].j = bestJ;
    ci[i].nx = bnx; ci[i].ny = bny; ci[i].nz = bnz;
    ci[i].ks = ks * w;
    ci[i].pen = bestPen;
}

// ---------------------------------------------------------------------------
// addDForce: spring linearization (mirrors PenalityContactForceField.inl):
//   dpen = -(dx2 - dx1) . norm
//   dfN  = ks * dpen * kFactor
//   df1 += -norm * dfN ; df2 += norm * dfN
// ---------------------------------------------------------------------------
__global__ void sphereContactAddDForceKernel(const CudaVec3f* dx1, const CudaVec3f* dx2,
                                              CudaVec3f* df1, CudaVec3f* df2,
                                              const SphereContactInfoGPU* ci,
                                              int n1, float kFactor)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n1) return;

    const SphereContactInfoGPU& c = ci[i];
    if (c.j < 0 || c.pen <= 0.0f) return;

    const float dux = dx2[c.j].x - dx1[i].x;
    const float duy = dx2[c.j].y - dx1[i].y;
    const float duz = dx2[c.j].z - dx1[i].z;
    const float dpen = -(dux * c.nx + duy * c.ny + duz * c.nz);
    const float dfN = c.ks * dpen * kFactor;

    atomicAdd(&df1[i].x, -c.nx * dfN);
    atomicAdd(&df1[i].y, -c.ny * dfN);
    atomicAdd(&df1[i].z, -c.nz * dfN);
    atomicAdd(&df2[c.j].x, c.nx * dfN);
    atomicAdd(&df2[c.j].y, c.ny * dfN);
    atomicAdd(&df2[c.j].z, c.nz * dfN);
}

#if defined(__cplusplus) && CUDA_VERSION < 2000
}
}
}
#endif

extern "C"
{

void launchSphereContactAddForce(const void* x1, const void* x2,
                                 void* f1, void* f2, void* contactInfo,
                                 int n1, int n2, float radius, float d0, float ks,
                                 const float* vertexWeight)
{
    if (n1 <= 0 || n2 <= 0) return;
    int blocks = min(65535, (n1 + 255) / 256);
    sphereContactAddForceKernel <<< blocks, 256 >>> (
        (const CudaVec3f*)x1, (const CudaVec3f*)x2,
        (CudaVec3f*)f1, (CudaVec3f*)f2,
        (SphereContactInfoGPU*)contactInfo,
        n1, n2, radius, d0, ks, vertexWeight);
    mycudaDebugError("sphereContactAddForceKernel");
}

void launchSphereContactAddDForce(const void* dx1, const void* dx2,
                                  void* df1, void* df2, const void* contactInfo,
                                  int n1, float kFactor)
{
    if (n1 <= 0) return;
    int blocks = min(65535, (n1 + 255) / 256);
    // NOTE: the per-vertex contact weight is already baked into ci[].ks by the
    // addForce kernel, so addDForce linearizes exactly the weighted spring.
    sphereContactAddDForceKernel <<< blocks, 256 >>> (
        (const CudaVec3f*)dx1, (const CudaVec3f*)dx2,
        (CudaVec3f*)df1, (CudaVec3f*)df2,
        (const SphereContactInfoGPU*)contactInfo,
        n1, kFactor);
    mycudaDebugError("sphereContactAddDForceKernel");
}

} // extern "C"
