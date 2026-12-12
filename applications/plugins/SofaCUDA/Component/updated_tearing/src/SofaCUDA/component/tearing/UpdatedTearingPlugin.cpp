#include <sofa/config.h>
#include <sofa/core/ObjectFactory.h>
#include <sofa/helper/system/PluginManager.h>
#include "init.h"

extern "C"
{
SOFA_EXPORT_DYNAMIC_LIBRARY void initExternalModule()
{
    sofa::helper::system::PluginManager::getInstance().registerPlugin("SofaCUDA.UpdatedTearing");
}

SOFA_EXPORT_DYNAMIC_LIBRARY void registerObjects(sofa::core::ObjectFactory* factory)
{
    sofa::component::solidmechanics::fem::elastic::registerCudaTearingEngineUpdated(factory);
}

SOFA_EXPORT_DYNAMIC_LIBRARY const char* getModuleName()
{
    return "SofaCUDA.UpdatedTearing";
}

SOFA_EXPORT_DYNAMIC_LIBRARY const char* getModuleVersion()
{
    return "0.1.0";
}

SOFA_EXPORT_DYNAMIC_LIBRARY const char* getModuleLicense()
{
    return "LGPL-2.1-or-later";
}

SOFA_EXPORT_DYNAMIC_LIBRARY const char* getModuleDescription()
{
    return "Akshit's updated GPU tearing engine, isolated for CudaVec3d scenes.";
}

SOFA_EXPORT_DYNAMIC_LIBRARY const char* getModuleComponentList()
{
    return "CudaTearingEngineUpdated";
}
}
