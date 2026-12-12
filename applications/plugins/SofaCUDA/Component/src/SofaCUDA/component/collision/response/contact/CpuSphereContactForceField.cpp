/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* GNU Lesser General Public License - see the header of CudaTearingEngine.cpp *
*******************************************************************************
* CpuSphereContactForceField: implementation. The formulas are the EXACT port *
* of CudaSphereContactForceField's kernels (which mirror SOFA's               *
* PenalityContactForceField.inl) at double precision and in a fixed           *
* sequential order - the CPU twin the comparison scenes need.                 *
******************************************************************************/
#define SOFACUDA_CPU_SPHERE_CONTACT_FORCE_FIELD_CPP
#include "CpuSphereContactForceField.h"

#include <cstdlib>
#include <sofa/core/ObjectFactory.h>
#include <cmath>

namespace sofa::component::collision::response::contact
{

template <class TDataTypes>
void CpuSphereContactForceField<TDataTypes>::addForce(
    const core::MechanicalParams* /*mparams*/,
    DataVecDeriv& data_f1, DataVecDeriv& data_f2,
    const DataVecCoord& data_x1, const DataVecCoord& data_x2,
    const DataVecDeriv& /*data_v1*/, const DataVecDeriv& /*data_v2*/)
{
    const VecCoord& x1 = data_x1.getValue();
    const VecCoord& x2 = data_x2.getValue();
    VecDeriv& f1 = *data_f1.beginEdit();
    VecDeriv& f2 = *data_f2.beginEdit();

    const int n1 = static_cast<int>(x1.size());
    const int n2 = static_cast<int>(x2.size());

    // calibration diagnostic (throttled + deep-debug gated): is this contact
    // actually touching? The O(n1*n2) scan is diagnostic-only - it must not
    // run (nor print) in production timing runs.
    {
        static int callCount = 0;
        static const char* ccEnv = getenv("SOFA_TEARING_VERBOSE");
        if (ccEnv && ccEnv[0] && (callCount++ % 60) == 0)
        {
            int pairs = 0; Real minD2 = 1e30;
            for (int i = 0; i < n1; ++i)
                for (int j = 0; j < n2; ++j)
                {
                    const Real ux = x2[j][0] - x1[i][0];
                    const Real uy = x2[j][1] - x1[i][1];
                    const Real uz = x2[j][2] - x1[i][2];
                    const Real d2 = ux * ux + uy * uy + uz * uz;
                    if (d2 < minD2) minD2 = d2;
                    {
                        const Real rch = radius.getValue() + contactDistance.getValue();
                        if (d2 < rch * rch) ++pairs;
                    }
                }
            printf("[cpu-contact] call=%d n1=%d n2=%d minDist=%.4f reach=%.4f pairsInReach=%d\n",
                   callCount - 1, n1, n2, (double)((minD2 < 1e29) ? std::sqrt((double)minD2) : -1.0),
                   (double)(radius.getValue() + contactDistance.getValue()), pairs);
            fflush(stdout);
        }
    }

    if (n1 <= 0 || n2 <= 0)
    {
        m_contact.clear();
        data_f1.endEdit();
        data_f2.endEdit();
        return;
    }

    // One record per object1 vertex (addForce's output, addDForce's input).
    m_contact.assign(static_cast<std::size_t>(n1), Contact());

    const Real reach = radius.getValue() + contactDistance.getValue();
    const Real reach2 = reach * reach;
    const Real ks = contactStiffness.getValue();

    for (int i = 0; i < n1; ++i)
    {
        // Optional per-vertex contact weight (the tearing weakness measure):
        // nullptr or out of range = full weight, identical to the CUDA kernel.
        const Real w = (m_vertexWeight != nullptr && i < static_cast<int>(m_vertexWeight->size()))
                           ? (*m_vertexWeight)[static_cast<std::size_t>(i)]
                           : (Real)1;

        Real fx = 0, fy = 0;
        int bestJ = -1;
        Real bnx = 0, bny = 0, bestPen = 0;

        for (int j = 0; j < n2; ++j)
        {
            const Real ux = x2[j][0] - x1[i][0];
            const Real uy = x2[j][1] - x1[i][1];
            const Real uz = x2[j][2] - x1[i][2];
            const Real d2 = ux * ux + uy * uy + uz * uz;
            if (d2 < reach2 && d2 > (Real)1e-24)
            {
                const Real inv = (Real)(1.0 / std::sqrt((double)d2));
                const Real nx = ux * inv;
                const Real ny = uy * inv;
                // (nz computed but unused: the sheet is a thin z=0 slab and the
                //  blade sphere is z-symmetric - the z contact components are
                //  dropped, exactly like the CUDA kernel.)
                const Real pen = reach - (Real)std::sqrt((double)d2);
                const Real fN = ks * pen * w;
                // force on the tissue vertex = -n_plane * fN
                fx -= nx * fN;
                fy -= ny * fN;
                // reaction on the tool point = +n_plane * fN
                f2[j][0] += nx * fN;
                f2[j][1] += ny * fN;
                if (pen > bestPen)
                {
                    bestPen = pen;
                    bestJ = j;
                    bnx = nx;
                    bny = ny;
                }
            }
        }

        if (bestJ >= 0)
        {
            f1[i][0] += fx;
            f1[i][1] += fy;
            Contact& c = m_contact[static_cast<std::size_t>(i)];
            c.j = bestJ;
            c.nx = bnx;
            c.ny = bny;
            c.nz = 0;
            // The WEIGHTED effective stiffness so addDForce linearizes the same
            // spring addForce applied (consistency of the implicit solve).
            c.ks = ks * w;
            c.pen = bestPen;
        }
    }

    data_f1.endEdit();
    data_f2.endEdit();
}

template <class TDataTypes>
void CpuSphereContactForceField<TDataTypes>::addDForce(
    const core::MechanicalParams* mparams,
    DataVecDeriv& data_df1, DataVecDeriv& data_df2,
    const DataVecDeriv& data_dx1, const DataVecDeriv& data_dx2)
{
    VecDeriv& df1 = *data_df1.beginEdit();
    VecDeriv& df2 = *data_df2.beginEdit();
    const VecDeriv& dx1 = data_dx1.getValue();
    const VecDeriv& dx2 = data_dx2.getValue();

    const Real kFactor = static_cast<Real>(
        core::mechanicalparams::kFactorIncludingRayleighDamping(mparams, rayleighStiffness.getValue()));

    const int n1 = static_cast<int>(dx1.size());
    const int n2 = static_cast<int>(dx2.size());
    if (n1 <= 0 || n2 <= 0)
    {
        data_df1.endEdit();
        data_df2.endEdit();
        return;
    }

    for (std::size_t i = 0; i < m_contact.size(); ++i)
    {
        const Contact& c = m_contact[i];
        if (c.j < 0 || c.pen <= (Real)0)
            continue;
        if (c.j >= n2 || static_cast<int>(i) >= n1)
            continue;

        const Real dux = dx2[c.j][0] - dx1[i][0];
        const Real duy = dx2[c.j][1] - dx1[i][1];
        const Real duz = dx2[c.j][2] - dx1[i][2];
        const Real dpen = -(dux * c.nx + duy * c.ny + duz * c.nz);
        const Real dfN = c.ks * dpen * kFactor;

        df1[i][0] += -c.nx * dfN;
        df1[i][1] += -c.ny * dfN;
        df1[i][2] += -c.nz * dfN;
        df2[c.j][0] += c.nx * dfN;
        df2[c.j][1] += c.ny * dfN;
        df2[c.j][2] += c.nz * dfN;
    }

    data_df1.endEdit();
    data_df2.endEdit();
}

// Explicit instantiation + registration (the CUDA twin lives in the same
// namespace; the comparison scenes instantiate this one for Vec3Types only).
template class CpuSphereContactForceField<defaulttype::Vec3Types>;

int CpuSphereContactForceFieldClass = core::RegisterObject(
    "CPU (double-precision) twin of CudaSphereContactForceField: the same penalty-contact law between a tissue state and a sphere-swept tool state, for the CPU/GPU comparison scenes")
    .add< CpuSphereContactForceField<defaulttype::Vec3Types> >();

} // namespace sofa::component::collision::response::contact
