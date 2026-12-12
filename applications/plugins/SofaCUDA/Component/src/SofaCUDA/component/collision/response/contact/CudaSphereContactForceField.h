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
* for more details.                                            *
*                                                                             *
* You should have received a copy of the GNU Lesser General Public License  *
* along with this program; if not, see<http://www.gnu.org/licenses/>.          *
*******************************************************************************
* CudaSphereContactForceField: penalty-contact response between a deformable  *
* CUDA state and a sphere-swept CUDA tool state. This is the SAME model as    *
* SOFA's PenalityContactForceField (repulsive springs from geometric         *
* penetration), implemented directly between the two states on the GPU:      *
* SOFA 24.12's built-in CUDA contact-response path (BarycentricPenalityContact*
* -> CudaContactMapper -> PenalityContactForceField<CudaVec3fTypes>) heap-   *
* corrupts when exercised (see TEARING_IMPLEMENTATION_LOG.md), so the        *
* penalty model is computed here without the broken mapper indirection.      *
******************************************************************************/
#pragma once

#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/core/behavior/PairInteractionForceField.h>
#include <SofaCUDA/component/config.h>

namespace sofa::component::collision::response::contact
{

using sofa::gpu::cuda::CudaVec3fTypes;

/// Per-vertex contact record produced by addForce and consumed by addDForce.
/// Mirrors PenalityContactForceField::Contact (m2, norm, ks, pen).
struct SphereContactInfo
{
    int j;              ///< index of the contacting tool point (-1 = no contact)
    float nx, ny, nz;    ///< contact normal, pointing from the object vertex toward the tool point
    float ks;            ///< spring stiffness for this contact
    float pen;           ///< penetration depth (>0 = penetrating)
};

class SOFACUDA_COMPONENT_API CudaSphereContactForceField : public core::behavior::PairInteractionForceField<CudaVec3fTypes>
{
public:
    SOFA_CLASS(CudaSphereContactForceField, core::behavior::PairInteractionForceField<sofa::gpu::cuda::CudaVec3fTypes>);

    typedef core::behavior::PairInteractionForceField<CudaVec3fTypes> Inherit;
    typedef CudaVec3fTypes DataTypes;
    typedef typename DataTypes::VecCoord VecCoord;
    typedef typename DataTypes::VecDeriv VecDeriv;
    typedef typename DataTypes::Coord Coord;
    typedef typename DataTypes::Deriv Deriv;
    typedef typename DataTypes::Real Real;
    typedef core::objectmodel::Data<VecCoord> DataVecCoord;
    typedef core::objectmodel::Data<VecDeriv> DataVecDeriv;

    /// Sphere radius swept around each of object2's points (the tool's geometry).
    Data<Real> radius;
    /// Free separation distance kept between the swept spheres and object1 (d0).
    Data<Real> contactDistance;
    /// Spring stiffness (ks) of the penalty contact.
    Data<Real> contactStiffness;
    /// Rayleigh stiffness contribution of this interaction.
    Data<Real> rayleighStiffness;

    CudaSphereContactForceField();

    void init() override;

    /// Optional per-vertex contact weight for object1 (the tissue), indexed by
    /// the object1 vertex index; nullptr = full weight (1.0) everywhere. The
    /// tearing engine sets this to a weakness measure (the vertex's share of
    /// total rest-triangle area): the crack-line vertices created by a split
    /// are carried by only 1-2 small triangles, so the stiff blade contact
    /// overwhelms their local cluster and FLINGS them (the black garbage
    /// spikes). Scaling the contact by the weakness makes the crack faces
    /// effectively traction-free (their correct physical condition) while the
    /// healthy vertices keep the full wedge action. The pointer must be
    /// re-set whenever the engine reallocates its device buffers.
    void setVertexContactWeight(const float* w) { m_vertexWeight = w; }

    void addForce(const core::MechanicalParams* mparams,
                  DataVecDeriv& data_f1, DataVecDeriv& data_f2,
                  const DataVecCoord& data_x1, const DataVecCoord& data_x2,
                  const DataVecDeriv& data_v1, const DataVecDeriv& data_v2) override;

    void addDForce(const core::MechanicalParams* mparams,
                   DataVecDeriv& data_df1, DataVecDeriv& data_df2,
                   const DataVecDeriv& data_dx1, const DataVecDeriv& data_dx2) override;

    SReal getPotentialEnergy(const core::MechanicalParams*, const DataVecCoord&, const DataVecCoord&) const override
    {
        return 0.0;
    }

protected:
    /// Device-side contact records (one per object1 vertex), produced by the
    /// addForce kernel and read by the addDForce kernel.
    sofa::gpu::cuda::CudaVector<SphereContactInfo> m_contactInfo;

    /// Optional per-vertex contact weight (see setVertexContactWeight).
    const float* m_vertexWeight = nullptr;
};

// Host-side launcher declarations. Implemented in CudaSphereContactForceField.cu
// (which deliberately does NOT include this header - nvcc must not see the full
// core headers; the .cu redefines the POD record with an identical layout).
extern "C" void launchSphereContactAddForce(const void* x1, const void* x2,
                                             void* f1, void* f2, void* contactInfo,
                                             int n1, int n2, float radius, float d0, float ks,
                                             const float* vertexWeight);

extern "C" void launchSphereContactAddDForce(const void* dx1, const void* dx2,
                                             void* df1, void* df2, const void* contactInfo,
                                             int n1, float kFactor);

} // namespace sofa::component::collision::response::contact
