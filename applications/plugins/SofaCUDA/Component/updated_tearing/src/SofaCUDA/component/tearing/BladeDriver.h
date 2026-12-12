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
#ifdef SOFA_GPU_CUDA_DOUBLE
    void* m_rightD = nullptr; ///< MechanicalObject<CudaVec3dTypes> (dtype-matched A/B scenes)
#endif
    bool m_searched = false;
    bool m_warned = false;

    std::vector<sofa::type::Vec3> m_restL, m_restR, m_restRD;
    double m_restTipY = 1e9;
};

} // namespace sofa::component::tearing
