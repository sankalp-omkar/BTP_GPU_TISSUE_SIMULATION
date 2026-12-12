/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* GNU Lesser General Public License - see the header of CudaTearingEngine.cpp *
*******************************************************************************
* CpuSphereContactForceField: the CPU (double-precision) TWIN of              *
* CudaSphereContactForceField. The EXACT same penalty-contact law (the same   *
* formula as the CUDA kernel, which itself mirrors PenalityContactForceField  *
* .inl), implemented between two CPU states so the CPU/GPU comparison scenes  *
* can run the same tool interaction on both sheets:                           *
*   addForce : per object1 vertex, every object2 (tool) point within         *
*              reach = radius + contactDistance contributes a repulsive      *
*              spring  fN = ks * pen * w,  pen = reach - dist,  w = the       *
*              optional per-vertex contact weight (the tearing weakness       *
*              measure). The force is planar (x/y only): the sheet is a thin  *
*              z=0 slab and the blade sphere is z-symmetric, so the z contact *
*              components are dropped - identical to the CUDA kernel.        *
*   addDForce: the same springs linearized (dpen = -(dx2-dx1).n,              *
*              dfN = ks * dpen * kFactor), kFactor including Rayleigh.       *
* The CPU version is sequential and double-precision: deterministic by        *
* construction (no atomics, fixed accumulation order).                        *
******************************************************************************/
#pragma once

#include <sofa/defaulttype/VecTypes.h>
#include <sofa/core/behavior/PairInteractionForceField.h>
#include <vector>

namespace sofa::component::collision::response::contact
{

template <class TDataTypes>
class CpuSphereContactForceField : public core::behavior::PairInteractionForceField<TDataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(CpuSphereContactForceField, TDataTypes),
               SOFA_TEMPLATE(core::behavior::PairInteractionForceField, TDataTypes));

    typedef core::behavior::PairInteractionForceField<TDataTypes> Inherit;
    typedef TDataTypes DataTypes;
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

    CpuSphereContactForceField()
        : radius(initData(&radius, (Real)0.5, "radius", "Sphere radius swept around each of object2's points (the tool's geometry)"))
        , contactDistance(initData(&contactDistance, (Real)0.3, "contactDistance", "Free separation distance kept between the swept spheres and object1 (d0)"))
        , contactStiffness(initData(&contactStiffness, (Real)50000.0, "contactStiffness", "Spring stiffness (ks) of the penalty contact"))
        , rayleighStiffness(initData(&rayleighStiffness, (Real)0.0, "rayleighStiffness", "Rayleigh stiffness contribution of this interaction"))
    {
    }

    /// Optional per-vertex contact weight for object1 (the tissue), indexed by
    /// the object1 vertex index; nullptr = full weight (1.0) everywhere. The
    /// comparison wrapper sets this to the SAME weakness measure the GPU
    /// tearing engine hands its CudaSphereContactForceField (the vertex's
    /// share of total rest-triangle area, clamped to 1): crack-line vertices
    /// carried by 1-2 small triangles must not be flung by the stiff blade
    /// contact. The pointed-to vector is owned by the caller and may be
    /// updated between steps (re-read at every addForce).
    void setVertexContactWeight(const std::vector<Real>* w) { m_vertexWeight = w; }

    void init() override
    {
        Inherit::init();
    }

    void addForce(const core::MechanicalParams* /*mparams*/,
                  DataVecDeriv& data_f1, DataVecDeriv& data_f2,
                  const DataVecCoord& data_x1, const DataVecCoord& data_x2,
                  const DataVecDeriv& /*data_v1*/, const DataVecDeriv& /*data_v2*/) override;

    void addDForce(const core::MechanicalParams* mparams,
                   DataVecDeriv& data_df1, DataVecDeriv& data_df2,
                   const DataVecDeriv& data_dx1, const DataVecDeriv& data_dx2) override;

    SReal getPotentialEnergy(const core::MechanicalParams*, const DataVecCoord&, const DataVecCoord&) const override
    {
        return 0.0;
    }

protected:
    /// Per-vertex contact record produced by addForce and consumed by
    /// addDForce. Mirrors PenalityContactForceField::Contact (m2, norm, ks, pen).
    struct Contact
    {
        int j = -1;         ///< index of the contacting tool point (-1 = no contact)
        Real nx = 0, ny = 0, nz = 0; ///< contact normal, vertex -> tool point (z kept 0)
        Real ks = 0;        ///< spring stiffness for this contact (weighted)
        Real pen = 0;       ///< penetration depth (>0 = penetrating)
    };
    std::vector<Contact> m_contact;

    /// Optional per-vertex contact weight (see setVertexContactWeight).
    const std::vector<Real>* m_vertexWeight = nullptr;
};

#if !defined(SOFACUDA_CPU_SPHERE_CONTACT_FORCE_FIELD_CPP)
extern template class CpuSphereContactForceField<defaulttype::Vec3Types>;
#endif

} // namespace sofa::component::collision::response::contact
