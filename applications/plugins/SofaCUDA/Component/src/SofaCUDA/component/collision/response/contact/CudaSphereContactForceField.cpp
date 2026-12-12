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
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or      *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License *
* for more details.                                                            *
*******************************************************************************/

#include <SofaCUDA/component/collision/response/contact/CudaSphereContactForceField.h>

#include <sofa/core/ObjectFactory.h>
#include <sofa/core/MechanicalParams.h>   // [Linux port] case-sensitive filesystem
#include <sofa/gpu/cuda/mycuda.h>

namespace sofa::component::collision::response::contact
{

using namespace sofa::gpu::cuda;

int CudaSphereContactForceFieldClass = core::RegisterObject(
        "Penalty-contact response between a deformable CUDA state and a sphere-swept CUDA tool "
        "(the PenalityContactForceField model: repulsive springs from geometric penetration, "
        "computed on the GPU).")
        .add< CudaSphereContactForceField >()
        ;

CudaSphereContactForceField::CudaSphereContactForceField()
    : Inherit()
    , radius(initData(&radius, (Real)0.5f, "radius", "sphere radius swept around each of object2's points (the tool's geometry)"))
    , contactDistance(initData(&contactDistance, (Real)0.3f, "contactDistance", "free separation distance kept between the swept spheres and object1"))
    , contactStiffness(initData(&contactStiffness, (Real)1000.0f, "contactStiffness", "spring stiffness of the penalty contact"))
    , rayleighStiffness(initData(&rayleighStiffness, (Real)0.0f, "rayleighStiffness", "Rayleigh stiffness contribution of this interaction"))
{
}

void CudaSphereContactForceField::init()
{
    Inherit::init();
    if (!this->mstate1 || !this->mstate2)
        msg_error() << "CudaSphereContactForceField requires both object1 and object2 states.";
}

void CudaSphereContactForceField::addForce(const core::MechanicalParams* /*mparams*/,
                                           DataVecDeriv& data_f1, DataVecDeriv& data_f2,
                                           const DataVecCoord& data_x1, const DataVecCoord& data_x2,
                                           const DataVecDeriv& /*data_v1*/, const DataVecDeriv& /*data_v2*/)
{
    VecDeriv& f1 = *data_f1.beginEdit();
    VecDeriv& f2 = *data_f2.beginEdit();
    const VecCoord& x1 = data_x1.getValue();
    const VecCoord& x2 = data_x2.getValue();

    const int n1 = static_cast<int>(x1.size());
    const int n2 = static_cast<int>(x2.size());
    f1.resize(n1);
    f2.resize(n2);
    if (n1 <= 0 || n2 <= 0)
    {
        data_f1.endEdit();
        data_f2.endEdit();
        return;
    }

    m_contactInfo.resize(static_cast<std::size_t>(n1));

    launchSphereContactAddForce(x1.deviceRead(), x2.deviceRead(),
                                f1.deviceWrite(), f2.deviceWrite(),
                                m_contactInfo.deviceWrite(),
                                n1, n2,
                                (float)radius.getValue(),
                                (float)contactDistance.getValue(),
                                (float)contactStiffness.getValue(),
                                m_vertexWeight);

    data_f1.endEdit();
    data_f2.endEdit();
}

void CudaSphereContactForceField::addDForce(const core::MechanicalParams* mparams,
                                            DataVecDeriv& data_df1, DataVecDeriv& data_df2,
                                            const DataVecDeriv& data_dx1, const DataVecDeriv& data_dx2)
{
    VecDeriv& df1 = *data_df1.beginEdit();
    VecDeriv& df2 = *data_df2.beginEdit();
    const VecDeriv& dx1 = data_dx1.getValue();
    const VecDeriv& dx2 = data_dx2.getValue();

    const int n1 = static_cast<int>(dx1.size());
    df1.resize(n1);
    df2.resize(static_cast<int>(dx2.size()));
    if (n1 <= 0 || m_contactInfo.empty())
    {
        data_df1.endEdit();
        data_df2.endEdit();
        return;
    }

    const Real kFactor = static_cast<Real>(
        core::mechanicalparams::kFactorIncludingRayleighDamping(mparams, rayleighStiffness.getValue()));

    launchSphereContactAddDForce(dx1.deviceRead(), dx2.deviceRead(),
                                 df1.deviceWrite(), df2.deviceWrite(),
                                 m_contactInfo.deviceRead(),
                                 n1, (float)kFactor);

    data_df1.endEdit();
    data_df2.endEdit();
}

} // namespace sofa::component::collision::response::contact
