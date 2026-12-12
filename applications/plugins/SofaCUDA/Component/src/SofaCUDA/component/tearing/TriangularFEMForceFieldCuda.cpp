/******************************************************************************
 *                 SOFA, Simulation Open-Framework Architecture                *
 *                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
 *                                                                             *
 * GNU Lesser General Public License - see the header of CudaTearingEngine.cpp *
 ******************************************************************************/

// THE OFFICIAL TriangularFEMForceField FORCE LAW ON THE CUDA STATE.
//
// WHY THIS EXISTS: the comparison scene (tearing_one_tear_each.scn) needs the
// GPU sheet's MECHANICS to run the SAME force law as the official (CPU) sheet.
// The two FEM implementations are structurally different and MEASURED to
// disagree: for the same material, mesh and load the optim FEM sags the sheet
// 1.5-1.65x more globally (sheet centre -0.0308 vs -0.0208, bottom edge -0.0492
// vs -0.0299 at dt=200) and relaxes the post-cut neighborhood 2-4x more, so the
// two tears open by different amounts no matter how the tear thresholds are
// tuned (the thresholds only synchronize the tear FRAME). This TU instantiates
// the OFFICIAL TriangularFEMForceField for CudaVec3fTypes and registers it, so
// the GPU twin can run the official force law (Vec3Types stays owned by the
// FEM Elastic plugin; only the CUDA instantiation is added here).
//
// The scene pairs it with the optim FEM kept ONLY as the CudaTearingEngine's
// stress DETECTOR: the optim's youngModulus is set tiny (its own force
// contribution becomes negligible) and the engine's ruptureStress is scaled to
// the detector's stress scale. The engine's GPU detection pipeline (K1-K5,
// crack walk, split/incise) is untouched.

#include <sofa/component/solidmechanics/fem/elastic/TriangularFEMForceField.h>
#include <sofa/component/solidmechanics/fem/elastic/TriangularFEMForceField.inl>
#include <SofaCUDA/component/config.h>
// TriangleFEMUtils' method bodies live in its own .inl (compiled only for
// Vec3Types inside the FEM Elastic library) - include it here so the
// CudaVec3fTypes instantiation has its definitions too.
#include <sofa/component/solidmechanics/fem/elastic/TriangleFEMUtils.inl>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/core/ObjectFactory.h>

namespace sofa::component::solidmechanics::fem::elastic
{

template class TriangleFEMUtils<sofa::gpu::cuda::CudaVec3fTypes>;
template class TriangularFEMForceField<sofa::gpu::cuda::CudaVec3fTypes>;

static int TriangularFEMForceFieldCuda3fClass = core::RegisterObject(
    "TriangularFEMForceField on the CUDA state - the official CPU force law for CudaVec3f sheets (the comparison scene's GPU twin mechanics)")
    .add< TriangularFEMForceField<sofa::gpu::cuda::CudaVec3fTypes> >();

#ifdef SOFA_GPU_CUDA_DOUBLE
// The updated Akshit engine and its certified scenes use CudaVec3d. Keep the
// same official triangular force law available for that state when CUDA double
// precision is enabled; the existing CudaVec3f registration remains unchanged.
template class TriangleFEMUtils<sofa::gpu::cuda::CudaVec3dTypes>;
template class SOFACUDA_COMPONENT_API TriangularFEMForceField<sofa::gpu::cuda::CudaVec3dTypes>;

static int TriangularFEMForceFieldCuda3dClass = core::RegisterObject(
    "TriangularFEMForceField on the CUDA double state - the official CPU force law for CudaVec3d sheets")
    .add< TriangularFEMForceField<sofa::gpu::cuda::CudaVec3dTypes> >();
#endif

} // namespace sofa::component::solidmechanics::fem::elastic
