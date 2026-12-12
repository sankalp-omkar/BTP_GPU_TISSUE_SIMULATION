#include <SofaGpuCollision/config.h>

#include <sofa/core/ObjectFactory.h>
#include <sofa/helper/system/PluginManager.h>
#include <sofa/helper/logging/Messaging.h>

namespace SofaGpuCollision
{
void registerGpuCollisionBroadPhase(sofa::core::ObjectFactory* factory);
void registerGpuCollisionNarrowPhase(sofa::core::ObjectFactory* factory);
void registerGpuCollisionPipeline(sofa::core::ObjectFactory* factory);
void registerGpuPipelineBenchmarkController(sofa::core::ObjectFactory* factory);
void registerCudaContactPenaltyForceField(sofa::core::ObjectFactory* factory);
}

extern "C"
{

SOFA_GPU_COLLISION_API void initExternalModule()
{
    sofa::helper::system::PluginManager::getInstance().registerPlugin("SofaGpuCollision");
}

SOFA_GPU_COLLISION_API void registerObjects(sofa::core::ObjectFactory* factory)
{
    SofaGpuCollision::registerGpuCollisionBroadPhase(factory);
    SofaGpuCollision::registerGpuCollisionNarrowPhase(factory);
    SofaGpuCollision::registerGpuCollisionPipeline(factory);
    SofaGpuCollision::registerGpuPipelineBenchmarkController(factory);
    SofaGpuCollision::registerCudaContactPenaltyForceField(factory);
}

SOFA_GPU_COLLISION_API const char* getModuleName()
{
    return "SofaGpuCollision";
}

SOFA_GPU_COLLISION_API const char* getModuleVersion()
{
    return "0.1.0";
}

SOFA_GPU_COLLISION_API const char* getModuleLicense()
{
    return "LGPL-2.1-or-later";
}

SOFA_GPU_COLLISION_API const char* getModuleDescription()
{
    return "GPU collision detection with selectable CUDA penalty or Lagrangian constraint contact response for SOFA.";
}

SOFA_GPU_COLLISION_API const char* getModuleComponentList()
{
    return "GpuCollisionBroadPhase,GpuCollisionNarrowPhase,GpuCollisionPipeline,CudaContactPenaltyForceField,GpuContactConstraintSolver,GpuTissueSolver,GpuRigidMapping,GpuResidencyChecker";
}

} // extern "C"
