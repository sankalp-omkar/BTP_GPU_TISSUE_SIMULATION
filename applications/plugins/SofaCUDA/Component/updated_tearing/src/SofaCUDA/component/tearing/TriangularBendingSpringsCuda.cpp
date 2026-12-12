/******************************************************************************
 *                 SOFA, Simulation Open-Framework Architecture                *
 *                                                                             *
 * GNU Lesser General Public License - see the header of CudaTearingEngine.cpp *
 ******************************************************************************/

// THE OFFICIAL TriangularBendingSprings FORCE LAW ON THE CUDA STATE.
//
// WHY THIS EXISTS: the upstream InfinyTech3D tissue scenes
// (upstream_infinytech3d/TearingEngine/SquareTissue_*.scn) bind
// TriangularBendingSprings stiffness=300 alongside the triangular FEM - the
// spring's force is part of those scenes' mechanics (and therefore of the
// stress field the official engine thresholds on). Without a CUDA
// instantiation the GPU twin cannot bind the same spring, its dynamics differ,
// and the tears land on different frames. This TU registers
// TriangularBendingSprings for the Cuda* states exactly the way
// TriangularFEMForceFieldCuda.cpp does for the FEM: same class, same force law,
// only the instantiation is added here (Vec*Types stays owned by the Spring
// component plugin).

#include <sofa/component/solidmechanics/spring/TriangularBendingSprings.h>
#include <sofa/component/solidmechanics/spring/TriangularBendingSprings.inl>
#include <SofaCUDA/component/config.h>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/core/ObjectFactory.h>

namespace sofa::component::solidmechanics::spring
{

template class SOFACUDA_COMPONENT_API TriangularBendingSprings<sofa::gpu::cuda::CudaVec3fTypes>;

#ifdef SOFA_GPU_CUDA_DOUBLE
template class SOFACUDA_COMPONENT_API TriangularBendingSprings<sofa::gpu::cuda::CudaVec3dTypes>;
#endif

static int TriangularBendingSpringsCuda3fClass = core::RegisterObject(
    "TriangularBendingSprings on the CUDA state - the official CPU spring law for CudaVec3f sheets (the upstream tissue scenes' GPU twin mechanics)")
    .add< TriangularBendingSprings<sofa::gpu::cuda::CudaVec3fTypes> >();

#ifdef SOFA_GPU_CUDA_DOUBLE
static int TriangularBendingSpringsCuda3dClass = core::RegisterObject(
    "TriangularBendingSprings on the CUDA double state - the official CPU spring law for CudaVec3d sheets (dtype-matched comparison scenes)")
    .add< TriangularBendingSprings<sofa::gpu::cuda::CudaVec3dTypes> >();
#endif

} // namespace sofa::component::solidmechanics::spring
