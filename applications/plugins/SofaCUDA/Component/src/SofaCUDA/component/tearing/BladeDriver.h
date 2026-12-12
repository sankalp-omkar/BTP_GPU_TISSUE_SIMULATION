/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* GNU Lesser General Public License - see the header of CudaTearingEngine.cpp *
*******************************************************************************
* BladeDriver: drives the TWO knife blades of the CPU/GPU comparison scenes   *
* (a Vec3d blade on the official-engine sheet, a CudaVec3f blade on the GPU-  *
* twin sheet) along ONE shared trajectory, computed once per step and applied *
* to both - so the two tools are bit-identical in time. The trajectory is the *
* same three-phase prescription as CudaTearingEngine::driveBlade (descend     *
* from knifeStartY at knifeSpeed until knifeStopY, optional hold, optional    *
* lift), evaluated at AnimateBeginEvent exactly like the engine does.         *
* The blade meshes rest around the origin (blade.obj: tip at y=8); the per-   *
* blade offset Data translates each onto its sheet's centre.                  *
******************************************************************************/
#pragma once

#include <sofa/core/objectmodel/BaseObject.h>
#include <sofa/type/Vec.h>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <string>
#include <vector>

namespace sofa::component::statecontainer
{
template <class T> class MechanicalObject;
}

namespace sofa::component::tearing
{

class BladeDriver : public sofa::core::objectmodel::BaseObject
{
public:
    SOFA_CLASS(BladeDriver, sofa::core::objectmodel::BaseObject);

    /// y of the blade TIP at t=0 (blade.obj's tip rests at y=8)
    Data<double> knifeStartY;
    /// downward speed of the blade tip (units/s)
    Data<double> knifeSpeed;
    /// stop driving the blade below this tip y (park there; no lift when liftY >= 1e9)
    Data<double> knifeStopY;
    /// seconds to HOLD the blade at knifeStopY before lifting
    Data<double> knifeHoldTime;
    /// tip y the blade returns to after reaching knifeStopY (>= 1e9 = stay down)
    Data<double> knifeLiftY;

    /// Approach axis: "y" preserves the legacy in-plane stroke, "z" approaches
    /// through the normal of an XY tissue sheet.
    Data<std::string> approachAxis;
    /// Minimum blade Z coordinate at start, stop, and optional lift for Z approach.
    Data<double> knifeStartZ;
    Data<double> knifeStopZ;
    Data<double> knifeLiftZ;
    Data<bool> logTrajectory;

    /// Simulation time at which the optional horizontal X sweep begins (seconds).
    /// A value >= 1e9 disables the sweep.
    Data<double> horizontalSweepStartTime;
    /// Horizontal sweep half-range about the blade's original X position (scene units).
    Data<double> horizontalSweepAmplitude;
    /// Full period of one back-and-forth horizontal sweep (seconds).
    Data<double> horizontalSweepPeriod;

    /// name of the LEFT (official, Vec3d) blade MechanicalObject, searched root-down
    Data<std::string> bladeLeftName;
    /// name of the RIGHT (GPU twin, CudaVec3f) blade MechanicalObject, searched root-down
    Data<std::string> bladeRightName;
    /// constant translation added to the LEFT blade's rest pose (its sheet centre)
    Data<sofa::type::Vec3> bladeLeftOffset;
    /// constant translation added to the RIGHT blade's rest pose (its sheet centre)
    Data<sofa::type::Vec3> bladeRightOffset;

    BladeDriver()
        : knifeStartY(initData(&knifeStartY, 8.0, "knifeStartY", "y of the blade tip at t=0 (blade.obj's tip rests at y=8)"))
        , knifeSpeed(initData(&knifeSpeed, 2.5, "knifeSpeed", "downward speed of the blade tip (units/s)"))
        , knifeStopY(initData(&knifeStopY, 0.0, "knifeStopY", "stop driving the blade below this tip y"))
        , knifeHoldTime(initData(&knifeHoldTime, 0.0, "knifeHoldTime", "seconds to hold the blade at knifeStopY before lifting"))
        , knifeLiftY(initData(&knifeLiftY, 1e9, "knifeLiftY", "tip y the blade returns to after reaching knifeStopY (>=1e9 = stay down)"))
        , approachAxis(initData(&approachAxis, std::string("y"), "approachAxis", "blade approach axis: y (legacy in-plane) or z (normal to an XY sheet)"))
        , knifeStartZ(initData(&knifeStartZ, 1.5, "knifeStartZ", "minimum blade z at t=0 for approachAxis=z"))
        , knifeStopZ(initData(&knifeStopZ, -0.5, "knifeStopZ", "minimum blade z at end of approachAxis=z stroke"))
        , knifeLiftZ(initData(&knifeLiftZ, 1e9, "knifeLiftZ", "minimum blade z after hold; >=1e9 keeps blade at stop"))
        , logTrajectory(initData(&logTrajectory, false, "logTrajectory", "log actual driven axis coordinate every 0.5 simulated seconds"))
        , horizontalSweepStartTime(initData(&horizontalSweepStartTime, 1e9, "horizontalSweepStartTime", "simulation time in seconds when optional horizontal X sweep starts; >= 1e9 disables it"))
        , horizontalSweepAmplitude(initData(&horizontalSweepAmplitude, 0.0, "horizontalSweepAmplitude", "half-range of optional horizontal X sweep about the blade rest position"))
        , horizontalSweepPeriod(initData(&horizontalSweepPeriod, 1.0, "horizontalSweepPeriod", "duration in seconds of one complete back-and-forth X sweep"))
        , bladeLeftName(initData(&bladeLeftName, std::string("bladeLeft"), "bladeLeftName", "name of the LEFT (Vec3d) blade MechanicalObject"))
        , bladeRightName(initData(&bladeRightName, std::string("bladeRight"), "bladeRightName", "name of the RIGHT (CudaVec3f) blade MechanicalObject"))
        , bladeLeftOffset(initData(&bladeLeftOffset, sofa::type::Vec3(0, 0, 0), "bladeLeftOffset", "constant translation added to the LEFT blade's rest pose"))
        , bladeRightOffset(initData(&bladeRightOffset, sofa::type::Vec3(0, 0, 0), "bladeRightOffset", "constant translation added to the RIGHT blade's rest pose"))
    {
    }

    void init() override;
    void handleEvent(sofa::core::objectmodel::Event* event) override;

protected:
    void drive(double time);
    void findBlades();

    void* m_left = nullptr;   ///< MechanicalObject<defaulttype::Vec3Types> (typed in the .cpp)
    void* m_right = nullptr;  ///< MechanicalObject<CudaVec3fTypes> (typed in the .cpp)
    bool m_searched = false;
    bool m_warned = false;

    std::vector<sofa::type::Vec3> m_restL, m_restR;
    double m_restTipY = 1e9;
    double m_restMinZ = 1e9;
    double m_lastTrajectoryLogTime = -1e9;
};

} // namespace sofa::component::tearing
