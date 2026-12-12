/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* GNU Lesser General Public License - see the header of CudaTearingEngine.cpp *
*******************************************************************************
* BladeDriver: implementation. The trajectory math is the verbatim port of    *
* CudaTearingEngine::driveBlade's three-phase prescription, evaluated in      *
* double and applied to BOTH blades so the tools cannot drift apart.          *
******************************************************************************/
#include "BladeDriver.h"

#include <sofa/core/objectmodel/BaseContext.h>
#include <sofa/simulation/AnimateBeginEvent.h>
#include <sofa/simulation/AnimateEndEvent.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/core/ObjectFactory.h>

#include <cmath>

namespace sofa::component::tearing
{

using defaulttype::Vec3Types;
using gpu::cuda::CudaVec3fTypes;
#ifdef SOFA_GPU_CUDA_DOUBLE
using gpu::cuda::CudaVec3dTypes;
#endif
using statecontainer::MechanicalObject;

void BladeDriver::init()
{
    Inherit1::init();
    findBlades();
}

void BladeDriver::findBlades()
{
    if (m_searched)
        return;
    m_searched = true;

    sofa::core::objectmodel::BaseContext* root = this->getContext()->getRootContext();

    // An EMPTY name means "no blade on this side" - single-knife scenes set only
    // the side they use (the CudaVec3f 'right' slot hosts the CUDA blades).
    const std::string wantL = bladeLeftName.getValue();
    std::vector<MechanicalObject<Vec3Types>*> listL;
    if (!wantL.empty())
    {
        root->getObjects(&listL, sofa::core::objectmodel::BaseContext::SearchDown);
        for (auto* s : listL)
        {
            if (s && s->getName() == wantL) { m_left = s; break; }
        }
    }

    const std::string wantR = bladeRightName.getValue();
    std::vector<MechanicalObject<CudaVec3fTypes>*> listR;
    if (!wantR.empty())
    {
        root->getObjects(&listR, sofa::core::objectmodel::BaseContext::SearchDown);
        for (auto* s : listR)
        {
            if (s && s->getName() == wantR) { m_right = s; break; }
        }
#ifdef SOFA_GPU_CUDA_DOUBLE
        // dtype-matched A/B scenes: the right blade may be CudaVec3d
        if (!m_right)
        {
            std::vector<MechanicalObject<CudaVec3dTypes>*> listRD;
            root->getObjects(&listRD, sofa::core::objectmodel::BaseContext::SearchDown);
            for (auto* s : listRD)
            {
                if (s && s->getName() == wantR) { m_rightD = s; break; }
            }
        }
#endif
    }

    // Warn only when a REQUESTED (non-empty) name was not found - an empty name
    // is the documented single-knife configuration, not a missing blade.
    const bool missingL = (!wantL.empty() && !m_left);
    const bool missingR = (!wantR.empty() && !m_right
#ifdef SOFA_GPU_CUDA_DOUBLE
        && !m_rightD
#endif
    );
    if ((missingL || missingR) && !m_warned)
    {
        m_warned = true;
        msg_warning() << "BladeDriver: missing blade DOF"
                      << (missingL ? (" '" + wantL + "' (Vec3d)") : "")
                      << (missingR ? (" '" + wantR + "' (CudaVec3f)") : "")
                      << "; the missing knife won't move";
    }

    // Capture the blade rest poses (the loader positions) and the rest tip y
    // (the LOWEST vertex of either blade - both are the same blade.obj mesh).
    m_restTipY = 1e9;
    if (m_left)
    {
        const auto& x = (static_cast<MechanicalObject<Vec3Types>*>(m_left))
                            ->read(core::vec_id::read_access::position)->getValue();
        m_restL.assign(x.begin(), x.end());
        for (const auto& p : m_restL)
            if (p[1] < m_restTipY) m_restTipY = p[1];
    }
    if (m_right)
    {
        const auto& x = (static_cast<MechanicalObject<CudaVec3fTypes>*>(m_right))
                            ->read(core::vec_id::read_access::position)->getValue();
        m_restR.assign(x.begin(), x.end());
        for (const auto& p : m_restR)
            if ((double)p[1] < m_restTipY) m_restTipY = (double)p[1];
    }
#ifdef SOFA_GPU_CUDA_DOUBLE
    if (m_rightD)
    {
        const auto& x = (static_cast<MechanicalObject<CudaVec3dTypes>*>(m_rightD))
                            ->read(core::vec_id::read_access::position)->getValue();
        m_restRD.assign(x.begin(), x.end());
        for (const auto& p : m_restRD)
            if (p[1] < m_restTipY) m_restTipY = p[1];
    }
#endif
}

void BladeDriver::handleEvent(sofa::core::objectmodel::Event* event)
{
    if (sofa::simulation::AnimateBeginEvent::checkEventType(event))
        drive(this->getContext()->getTime());

    // WEDGE FIX (moved here from the old CudaTearingEngine blade block when tool
    // driving left that engine): if a solver integrates a blade mstate, it writes
    // the device copy and stales the host copy; the render's hostRead() would then
    // issue a blocking D2H cudaMemcpy INTERLEAVED WITH THE GL context - the rare,
    // non-deterministic WDDM whole-app wedge. Touching the host copy here (the
    // animation side, after the solve) forces the one D2H per frame onto the
    // animation side, so the draw's hostRead() is a NO-OP.
    if (sofa::simulation::AnimateEndEvent::checkEventType(event))
    {
        if (m_left)
        {
            const auto& xh = (static_cast<MechanicalObject<Vec3Types>*>(m_left))
                                 ->read(core::vec_id::read_access::position)->getValue();
            if (!xh.empty())
            {
                const volatile double touch = xh[0][0];
                (void)touch;   // force copyToHost() (one D2H per frame, animation side)
            }
        }
        if (m_right)
        {
            const auto& xh = (static_cast<MechanicalObject<CudaVec3fTypes>*>(m_right))
                                 ->read(core::vec_id::read_access::position)->getValue();
            if (xh.size() > 0)
            {
                const volatile float touch = xh[0][0];
                (void)touch;   // force copyToHost() (one D2H per frame, animation side)
            }
        }
#ifdef SOFA_GPU_CUDA_DOUBLE
        if (m_rightD)
        {
            const auto& xh = (static_cast<MechanicalObject<CudaVec3dTypes>*>(m_rightD))
                                 ->read(core::vec_id::read_access::position)->getValue();
            if (xh.size() > 0)
            {
                const volatile double touch = xh[0][0];
                (void)touch;
            }
        }
#endif
    }
}

void BladeDriver::drive(double time)
{
    if (!m_searched)
        findBlades();
    if (!m_left && !m_right
#ifdef SOFA_GPU_CUDA_DOUBLE
        && !m_rightD
#endif
    )
        return;

    // ---- the CudaTearingEngine::driveBlade trajectory, verbatim ----
    const double startY = knifeStartY.getValue();
    const double stopY  = knifeStopY.getValue();
    const double liftY  = knifeLiftY.getValue();
    const double speed  = knifeSpeed.getValue();
    const double hold   = knifeHoldTime.getValue();

    const double tStop = (speed > 1e-9) ? (startY - stopY) / speed : 0.0;
    double tipY;
    if (time < tStop)
        tipY = startY - speed * time;                        // phase 1: descend
    else if (time < tStop + hold)
        tipY = stopY;                                        // phase 2: hold
    else if (liftY < 9e8)
    {
        tipY = stopY + speed * (time - tStop - hold);        // phase 3: lift
        if (tipY >= liftY - 1e-3)
            tipY = liftY;                                    // clamp: rest at the lift height
    }
    else
        tipY = stopY;                                        // lift disabled: park at the stop plane

    const double dy = tipY - m_restTipY;

    if (m_left)
    {
        auto* mo = static_cast<MechanicalObject<Vec3Types>*>(m_left);
        auto* posData = mo->write(core::vec_id::write_access::position);
        auto& pos = *posData->beginEdit();
        const type::Vec3 off = bladeLeftOffset.getValue();
        for (std::size_t i = 0; i < pos.size(); ++i)
        {
            pos[i][0] = m_restL[i][0] + off[0];
            pos[i][1] = m_restL[i][1] + off[1] + dy;
            pos[i][2] = m_restL[i][2] + off[2];
        }
        posData->endEdit();
    }
    if (m_right)
    {
        auto* mo = static_cast<MechanicalObject<CudaVec3fTypes>*>(m_right);
        auto* posDataR = mo->write(core::vec_id::write_access::position);
        auto& pos = *posDataR->beginEdit();
        const type::Vec3 off = bladeRightOffset.getValue();
        for (std::size_t i = 0; i < pos.size(); ++i)
        {
            pos[i][0] = m_restR[i][0] + off[0];
            pos[i][1] = m_restR[i][1] + off[1] + dy;
            pos[i][2] = m_restR[i][2] + off[2];
        }
        posDataR->endEdit();
    }
#ifdef SOFA_GPU_CUDA_DOUBLE
    if (m_rightD)
    {
        auto* mo = static_cast<MechanicalObject<CudaVec3dTypes>*>(m_rightD);
        auto* posDataRD = mo->write(core::vec_id::write_access::position);
        auto& pos = *posDataRD->beginEdit();
        const type::Vec3 off = bladeRightOffset.getValue();
        for (std::size_t i = 0; i < pos.size(); ++i)
        {
            pos[i][0] = m_restRD[i][0] + off[0];
            pos[i][1] = m_restRD[i][1] + off[1] + dy;
            pos[i][2] = m_restRD[i][2] + off[2];
        }
        posDataRD->endEdit();
    }
#endif
}

int BladeDriverClass = core::RegisterObject(
    "Drives the two knife blades of the CPU/GPU comparison scenes along ONE shared trajectory (the CudaTearingEngine's three-phase knife prescription), so both tools are identical in time")
    .add< BladeDriver >();

} // namespace sofa::component::tearing
