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

#include <SofaCUDA/component/solidmechanics/fem/elastic/CudaTriangularFEMForceFieldOptim.h>
#include <SofaCUDA/component/tearing/CudaTearingKernels.h>

#include <sofa/component/solidmechanics/fem/elastic/TriangularFEMForceFieldOptim.inl>

#if defined(SOFA_CUDA_FEM_FORCE_DEBUG_DUMP)
#include <filesystem>
#include <fstream>
#include <cstdio>
#endif

namespace sofa::gpu::cuda
{

extern "C"
{
    void TriangularFEMForceFieldOptimCuda3f_addForce(unsigned int size, void* f, const void* x,
                                                     const void* v, void* triangleState,
                                                     const void* triangleInfo,
                                                     unsigned int nbTriangles,
                                                     const void* gpuTriangleInfo, float gamma,
                                                     float mu);

    void TriangularFEMForceFieldOptimCuda3f_updateStress(unsigned int size, const void* x,
                                                         const void* v, void* triangleState,
                                                         const void* triangleInfo,
                                                         unsigned int nbTriangles,
                                                         const void* gpuTriangleInfo, float gamma,
                                                         float mu);

    void TriangularFEMForceFieldOptimCuda3f_addDForce(unsigned int size, void* f, const void* dx,
                                                      float kFactor, const void* triangleState,
                                                      const void* triangleInfo,
                                                      unsigned int nbTriangles,
                                                      const void* gpuTriangleInfo, float gamma,
                                                      float mu);  //, const void* dfdx);

#ifdef SOFA_GPU_CUDA_DOUBLE
    void TriangularFEMForceFieldOptimCuda3d_addForce(unsigned int size, void* f, const void* x,
                                                     const void* v, void* triangleState,
                                                     const void* triangleInfo,
                                                     unsigned int nbTriangles,
                                                     const void* gpuTriangleInfo, double gamma,
                                                     double mu);

    void TriangularFEMForceFieldOptimCuda3d_updateStress(unsigned int size, const void* x,
                                                         const void* v, void* triangleState,
                                                         const void* triangleInfo,
                                                         unsigned int nbTriangles,
                                                         const void* gpuTriangleInfo, double gamma,
                                                         double mu);

    void TriangularFEMForceFieldOptimCuda3d_addDForce(unsigned int size, void* f, const void* dx,
                                                      double kFactor, const void* triangleState,
                                                      const void* triangleInfo,
                                                      unsigned int nbTriangles,
                                                      const void* gpuTriangleInfo, double gamma,
                                                      double mu);  //, const void* dfdx);
#endif                                                             // SOFA_GPU_CUDA_DOUBLE
}

}  // namespace sofa::gpu::cuda

namespace sofa::component::solidmechanics::fem::elastic
{

using namespace gpu::cuda;

template <>
void TriangularFEMForceFieldOptim<gpu::cuda::CudaVec3fTypes>::addForce(
    const core::MechanicalParams* /*mparams*/, DataVecDeriv& d_f, const DataVecCoord& d_x,
    const DataVecDeriv& d_v)
{
    VecDeriv& f = *d_f.beginEdit();
    const VecCoord& x = d_x.getValue();
    const VecDeriv& v = d_v.getValue();

    VecTriangleState& triState = *d_triangleState.beginEdit();
    const VecTriangleInfo& triInfo = d_triangleInfo.getValue();
    const unsigned int nbTriangles = this->l_topology->getNbTriangles();
    const InternalData::VecGPUTriangleInfo& gpuTriangleInfo = data.gpuTriangleInfo;

    // this assumes that the elasticity parameters are constant in the material
    const auto& [mu, gamma] =
        computeMuGamma(this->getYoungModulusInElement(0), this->getPoissonRatioInElement(0));

    f.resize(x.size());

    TriangularFEMForceFieldOptimCuda3f_addForce(
        x.size(), f.deviceWrite(), x.deviceRead(), v.deviceRead(), triState.deviceWrite(),
        triInfo.deviceRead(), nbTriangles, gpuTriangleInfo.deviceRead(), gamma, mu);

    // Publish the FEM's device stress state for the tearing engine. The engine
    // reads this pointer directly on the GPU; calling getValue() from its
    // AnimateEnd callback can trigger SOFA's data dependency graph reentrantly.
    sofa::gpu::cuda::SetFEMTriangleStateDevicePtr(triState.deviceRead());

#if defined(SOFA_CUDA_FEM_FORCE_DEBUG_DUMP)
    // Optional debug dump. hostRead() synchronizes/copies the full force vector;
    // leave this disabled in the integrated GPU pipeline.
    {
        namespace fs = std::filesystem;
        const std::string dir = "debug/cuda";
        fs::create_directories(dir);
        char buf[512];
        std::snprintf(buf, sizeof(buf), "%s/step_%06d.txt", dir.c_str(), m_debugStep++);
        const auto* host_f = f.hostRead();   // GPU->CPU sync
        std::ofstream out(buf);
        out << std::scientific;
        for (int i = 0; i < static_cast<int>(x.size()); ++i)
            out << host_f[i][0] << " " << host_f[i][1] << " " << host_f[i][2] << "\n";
    }
#endif

    d_triangleState.endEdit();
    d_f.endEdit();
}

template <>
void TriangularFEMForceFieldOptim<gpu::cuda::CudaVec3fTypes>::computeStressAtState(
    const DataVecCoord& d_x, const DataVecDeriv& /*d_v*/)
{
    const VecCoord& x = d_x.getValue();
    VecTriangleState& triState = *d_triangleState.beginEdit();
    const VecTriangleInfo& triInfo = d_triangleInfo.getValue();
    const unsigned int nbTriangles = this->l_topology->getNbTriangles();
    const InternalData::VecGPUTriangleInfo& gpuTriangleInfo = data.gpuTriangleInfo;
    const auto& [mu, gamma] =
        computeMuGamma(this->getYoungModulusInElement(0), this->getPoissonRatioInElement(0));

    TriangularFEMForceFieldOptimCuda3f_updateStress(
        static_cast<unsigned int>(x.size()), x.deviceRead(), nullptr, triState.deviceWrite(),
        triInfo.deviceRead(), nbTriangles, gpuTriangleInfo.deviceRead(), gamma, mu);
    sofa::gpu::cuda::SetFEMTriangleStateDevicePtr(triState.deviceRead());
    d_triangleState.endEdit();
}

template <>
void TriangularFEMForceFieldOptim<gpu::cuda::CudaVec3fTypes>::addDForce(
    const core::MechanicalParams* mparams, DataVecDeriv& d_df, const DataVecDeriv& d_dx)
{
    VecDeriv& df = *d_df.beginEdit();
    const VecDeriv& dx = d_dx.getValue();
    const Real kFactor = (Real)sofa::core::mechanicalparams::kFactorIncludingRayleighDamping(
        mparams, this->rayleighStiffness.getValue());

    const VecTriangleState& triState = d_triangleState.getValue();
    const VecTriangleInfo& triInfo = d_triangleInfo.getValue();
    const unsigned int nbTriangles = this->l_topology->getNbTriangles();
    const InternalData::VecGPUTriangleInfo& gpuTriangleInfo = data.gpuTriangleInfo;

    // this assumes that the elasticity parameters are constant in the material
    const auto& [mu, gamma] =
        computeMuGamma(this->getYoungModulusInElement(0), this->getPoissonRatioInElement(0));

    df.resize(dx.size());

    TriangularFEMForceFieldOptimCuda3f_addDForce(
        dx.size(), df.deviceWrite(), dx.deviceRead(), kFactor, triState.deviceRead(),
        triInfo.deviceRead(), nbTriangles, gpuTriangleInfo.deviceRead(), gamma, mu);

    d_df.endEdit();
}

#ifdef SOFA_GPU_CUDA_DOUBLE

template <>
void TriangularFEMForceFieldOptim<gpu::cuda::CudaVec3dTypes>::addForce(
    const core::MechanicalParams* /*mparams*/, DataVecDeriv& d_f, const DataVecCoord& d_x,
    const DataVecDeriv& d_v)
{
    VecDeriv& f = *d_f.beginEdit();
    const VecCoord& x = d_x.getValue();
    const VecDeriv& v = d_v.getValue();

    VecTriangleState& triState = *d_triangleState.beginEdit();
    const VecTriangleInfo& triInfo = d_triangleInfo.getValue();
    const unsigned int nbTriangles = this->l_topology->getNbTriangles();
    const InternalData::VecGPUTriangleInfo& gpuTriangleInfo = data.gpuTriangleInfo;

    // this assumes that the elasticity parameters are constant in the material
    const auto& [mu, gamma] =
        computeMuGamma(this->getYoungModulusInElement(0), this->getPoissonRatioInElement(0));

    f.resize(x.size());

    TriangularFEMForceFieldOptimCuda3d_addForce(
        x.size(), f.deviceWrite(), x.deviceRead(), v.deviceRead(), triState.deviceWrite(),
        triInfo.deviceRead(), nbTriangles, gpuTriangleInfo.deviceRead(), gamma, mu);

    // Publish the actual double-precision stress state to the shared registry
    // consumed by SofaCUDA.UpdatedTearing. That plugin converts this state on
    // device for its stress detector; no FEM stress readback is needed here.
    sofa::gpu::cuda::SetFEMTriangleStateDeviceDoublePtr(triState.deviceRead());

#if defined(SOFA_CUDA_FEM_FORCE_DEBUG_DUMP)
    // Optional debug dump. hostRead() synchronizes/copies the full force vector;
    // leave this disabled in the integrated GPU pipeline.
    {
        namespace fs = std::filesystem;
        const std::string dir = "debug/cuda";
        fs::create_directories(dir);
        char buf[512];
        std::snprintf(buf, sizeof(buf), "%s/step_%06d.txt", dir.c_str(), m_debugStep++);
        const auto* host_f = f.hostRead();   // GPU->CPU sync
        std::ofstream out(buf);
        out << std::scientific;
        for (int i = 0; i < static_cast<int>(x.size()); ++i)
            out << host_f[i][0] << " " << host_f[i][1] << " " << host_f[i][2] << "\n";
    }
#endif

    d_triangleState.endEdit();
    d_f.endEdit();
}

template <>
void TriangularFEMForceFieldOptim<gpu::cuda::CudaVec3dTypes>::computeStressAtState(
    const DataVecCoord& d_x, const DataVecDeriv& /*d_v*/)
{
    const VecCoord& x = d_x.getValue();
    VecTriangleState& triState = *d_triangleState.beginEdit();
    const VecTriangleInfo& triInfo = d_triangleInfo.getValue();
    const unsigned int nbTriangles = this->l_topology->getNbTriangles();
    const InternalData::VecGPUTriangleInfo& gpuTriangleInfo = data.gpuTriangleInfo;
    const auto& [mu, gamma] =
        computeMuGamma(this->getYoungModulusInElement(0), this->getPoissonRatioInElement(0));

    TriangularFEMForceFieldOptimCuda3d_updateStress(
        static_cast<unsigned int>(x.size()), x.deviceRead(), nullptr, triState.deviceWrite(),
        triInfo.deviceRead(), nbTriangles, gpuTriangleInfo.deviceRead(), gamma, mu);
    sofa::gpu::cuda::SetFEMTriangleStateDeviceDoublePtr(triState.deviceRead());
    d_triangleState.endEdit();
}

template <>
void TriangularFEMForceFieldOptim<gpu::cuda::CudaVec3dTypes>::addDForce(
    const core::MechanicalParams* mparams, DataVecDeriv& d_df, const DataVecDeriv& d_dx)
{
    VecDeriv& df = *d_df.beginEdit();
    const VecDeriv& dx = d_dx.getValue();
    const Real kFactor = (Real)sofa::core::mechanicalparams::kFactorIncludingRayleighDamping(
        mparams, this->rayleighStiffness.getValue());

    const VecTriangleState& triState = d_triangleState.getValue();
    const VecTriangleInfo& triInfo = d_triangleInfo.getValue();
    const unsigned int nbTriangles = this->l_topology->getNbTriangles();
    const InternalData::VecGPUTriangleInfo& gpuTriangleInfo = data.gpuTriangleInfo;

    // this assumes that the elasticity parameters are constant in the material
    const auto& [mu, gamma] =
        computeMuGamma(this->getYoungModulusInElement(0), this->getPoissonRatioInElement(0));

    df.resize(dx.size());

    TriangularFEMForceFieldOptimCuda3d_addDForce(
        dx.size(), df.deviceWrite(), dx.deviceRead(), kFactor, triState.deviceRead(),
        triInfo.deviceRead(), nbTriangles, gpuTriangleInfo.deviceRead(), gamma, mu);

    d_df.endEdit();
}

#endif  // SOFA_GPU_CUDA_DOUBLE

}  // namespace sofa::component::solidmechanics::fem::elastic
