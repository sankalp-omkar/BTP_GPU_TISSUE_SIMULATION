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
#include <SofaCUDA/component/config.h>

#include <sofa/core/objectmodel/BaseContext.h>
#include <sofa/simulation/AnimateBeginEvent.h>
#include <sofa/simulation/AnimateEndEvent.h>
#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/core/ObjectFactory.h>

#include <cmath>
#include <cstdio>

namespace sofa::component::tearing
{

using defaulttype::Vec3Types;
using gpu::cuda::CudaVec3fTypes;
using statecontainer::MechanicalObject;

void BladeDriver::init()
{
    Inherit1::init();
    findBlades();
    if (logTrajectory.getValue())
    {
        std::printf("[BladeDriver trajectory] initialized axis=%s restMinZ=%.6f restTipY=%.6f vertices=%zu\n",
                    (approachAxis.getValue() == "z" || approachAxis.getValue() == "Z") ? "z" : "y",
                    m_restMinZ, m_restTipY, m_restR.size());
        std::fflush(stdout);
    }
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
    }

    if (((!wantL.empty() && !m_left) || (!wantR.empty() && !m_right)) && !m_warned)
    {
        m_warned = true;
        msg_warning() << "BladeDriver: missing blade DOF"
                      << (!wantL.empty() && !m_left ? (" '" + wantL + "' (Vec3d)") : "")
                      << (!wantR.empty() && !m_right ? (" '" + wantR + "' (CudaVec3f)") : "")
                      << "; the missing knife won't move";
    }

    // Capture the blade rest poses (the loader positions) and the rest tip y
    // (the LOWEST vertex of either blade - both are the same blade.obj mesh).
    m_restTipY = 1e9;
    m_restMinZ = 1e9;
    if (m_left)
    {
        const auto& x = (static_cast<MechanicalObject<Vec3Types>*>(m_left))
                            ->read(core::vec_id::read_access::position)->getValue();
        m_restL.assign(x.begin(), x.end());
        for (const auto& p : m_restL)
        {
            if (p[1] < m_restTipY) m_restTipY = p[1];
            if (p[2] < m_restMinZ) m_restMinZ = p[2];
        }
    }
    if (m_right)
    {
        const auto& x = (static_cast<MechanicalObject<CudaVec3fTypes>*>(m_right))
                            ->read(core::vec_id::read_access::position)->getValue();
        m_restR.assign(x.begin(), x.end());
        for (const auto& p : m_restR)
        {
            if ((double)p[1] < m_restTipY) m_restTipY = (double)p[1];
            if ((double)p[2] < m_restMinZ) m_restMinZ = (double)p[2];
        }
    }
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
    }
}

void BladeDriver::drive(double time)
{
    if (!m_searched)
        findBlades();
    if (!m_left && !m_right)
        return;

    // Preserve the legacy Y trajectory by default; Z selects a real approach
    // through the normal of an XY sheet.
    const bool useZ = approachAxis.getValue() == "z" || approachAxis.getValue() == "Z";
    const int axis = useZ ? 2 : 1;
    const double start = useZ ? knifeStartZ.getValue() : knifeStartY.getValue();
    const double stop  = useZ ? knifeStopZ.getValue() : knifeStopY.getValue();
    const double lift  = useZ ? knifeLiftZ.getValue() : knifeLiftY.getValue();
    const double restAxis = useZ ? m_restMinZ : m_restTipY;
    const double speed  = knifeSpeed.getValue();
    const double hold   = knifeHoldTime.getValue();

    const double direction = (start >= stop) ? 1.0 : -1.0;
    const double tStop = (speed > 1e-9) ? std::abs(start - stop) / speed : 0.0;
    double coordinate;
    if (time < tStop)
        coordinate = start - direction * speed * time;       // phase 1: approach
    else if (time < tStop + hold)
        coordinate = stop;                                   // phase 2: hold
    else if (lift < 9e8)
    {
        coordinate = stop + direction * speed * (time - tStop - hold);
        if ((direction > 0.0 && coordinate >= lift - 1e-3) ||
            (direction < 0.0 && coordinate <= lift + 1e-3))
            coordinate = lift;
    }
    else
        coordinate = stop;                                   // lift disabled: park at the stop plane

    const double dAxis = coordinate - restAxis;
    if (logTrajectory.getValue() && time - m_lastTrajectoryLogTime >= 0.5)
    {
        m_lastTrajectoryLogTime = time;
        std::printf("[BladeDriver trajectory] t=%.3f axis=%s target-min-coordinate=%.6f translation=%.6f\n",
                    time, useZ ? "z" : "y", coordinate, dAxis);
        std::fflush(stdout);
    }
    const double sweepStart = horizontalSweepStartTime.getValue();
    const double sweepAmplitude = horizontalSweepAmplitude.getValue();
    const double sweepPeriod = horizontalSweepPeriod.getValue();
    double dx = 0.0;
    if (sweepAmplitude > 0.0 && sweepPeriod > 1e-9 && time >= sweepStart)
    {
        // A sinusoid has continuous position and velocity at the turnarounds.
        // Derive it from simulation time (rather than accumulating per-step
        // motion) so the trajectory does not drift over long interactive runs.
        constexpr double twoPi = 6.283185307179586476925286766559;
        dx = sweepAmplitude * std::sin(twoPi * (time - sweepStart) / sweepPeriod);
    }

    if (m_left)
    {
        auto* mo = static_cast<MechanicalObject<Vec3Types>*>(m_left);
        auto* posData = mo->write(core::vec_id::write_access::position);
        auto& pos = *posData->beginEdit();
        const type::Vec3 off = bladeLeftOffset.getValue();
        for (std::size_t i = 0; i < pos.size(); ++i)
        {
            pos[i][0] = m_restL[i][0] + off[0] + dx;
            pos[i][1] = m_restL[i][1] + off[1] + (axis == 1 ? dAxis : 0.0);
            pos[i][2] = m_restL[i][2] + off[2] + (axis == 2 ? dAxis : 0.0);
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
            pos[i][0] = static_cast<float>(m_restR[i][0] + off[0] + dx);
            pos[i][1] = static_cast<float>(m_restR[i][1] + off[1] + (axis == 1 ? dAxis : 0.0));
            pos[i][2] = static_cast<float>(m_restR[i][2] + off[2] + (axis == 2 ? dAxis : 0.0));
        }
        posDataR->endEdit();
    }
}

int BladeDriverClass = core::RegisterObject(
    "Drives the two knife blades of the CPU/GPU comparison scenes along ONE shared trajectory (the CudaTearingEngine's three-phase knife prescription), so both tools are identical in time")
    .add< BladeDriver >();

} // namespace sofa::component::tearing
