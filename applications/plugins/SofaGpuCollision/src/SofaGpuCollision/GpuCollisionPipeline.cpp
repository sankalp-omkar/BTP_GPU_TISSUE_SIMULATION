#include <SofaGpuCollision/GpuCollisionPipeline.h>

#include <sofa/core/ObjectFactory.h>
#include <sofa/core/CollisionModel.h>
#include <sofa/core/collision/ContactManager.h>
#include <sofa/core/collision/BroadPhaseDetection.h>
#include <sofa/core/collision/Intersection.h>
#include <sofa/core/collision/NarrowPhaseDetection.h>
#include <sofa/component/collision/detection/algorithm/SubCollisionPipeline.h>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/simulation/Node.h>

#include <SofaCUDA/component/config.h>
#include <SofaCUDA/component/collision/geometry/CudaTriangleModel.h>

namespace SofaGpuCollision
{

using SubPipelineBase = sofa::component::collision::detection::algorithm::SubCollisionPipeline;

class GpuSubCollisionPipeline final : public SubPipelineBase
{
public:
    SOFA_CLASS(GpuSubCollisionPipeline, SubPipelineBase);

    sofa::core::objectmodel::Data<bool> d_skipGpuBoundingTrees;

    GpuSubCollisionPipeline()
        : d_skipGpuBoundingTrees(initData(&d_skipGpuBoundingTrees, true, "skipGpuBoundingTrees",
            "Build GPU triangle bounding trees once to avoid per-step GPU-to-CPU position copies."))
    {
    }

    void computeCollisionDetection() override;
    void computeCollisionReset() override;
    // Contact response is applied by CUDA interaction force fields during the
    // mechanical force pass. The generic ContactManager path consumes CPU
    // DetectionOutput data and would force contact readback here.
    void computeCollisionResponse() override {}

protected:
    void doInit() override;
};

void registerGpuCollisionPipeline(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(sofa::core::ObjectRegistrationData(
        "Composite collision pipeline that avoids rebuilding GPU triangle bounding trees each frame.")
        .add<GpuCollisionPipeline>());
}

GpuCollisionPipeline::GpuCollisionPipeline()
    : d_skipGpuBoundingTrees(initData(&d_skipGpuBoundingTrees, true, "skipGpuBoundingTrees",
        "Build a GPU triangle model's bounding tree only once (no per-frame GPU-to-CPU copy of its positions)."))
{
}

void GpuCollisionPipeline::init()
{
    auto* context = getContext();
    if (context == nullptr)
    {
        msg_error() << "GpuCollisionPipeline requires a scene context.";
        d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }

    auto subPipeline = sofa::core::objectmodel::New<GpuSubCollisionPipeline>();
    subPipeline->setName("GpuSubCollisionPipeline");
    subPipeline->d_depth.setParent(&d_depth);
    subPipeline->d_skipGpuBoundingTrees.setParent(&d_skipGpuBoundingTrees);

    sofa::type::vector<sofa::core::CollisionModel::SPtr> collisionModels;
    context->get<sofa::core::CollisionModel, sofa::type::vector<sofa::core::CollisionModel::SPtr>>(
        &collisionModels, sofa::core::objectmodel::BaseContext::SearchDown);
    for (const auto& collisionModel : collisionModels)
    {
        subPipeline->l_collisionModels.add(collisionModel.get());
    }

    sofa::core::collision::Intersection* intersectionMethod = nullptr;
    context->get(intersectionMethod, sofa::core::objectmodel::BaseContext::SearchDown);
    subPipeline->l_intersectionMethod.set(intersectionMethod);

    sofa::core::collision::BroadPhaseDetection* broadPhaseDetection = nullptr;
    context->get(broadPhaseDetection, sofa::core::objectmodel::BaseContext::SearchDown);
    subPipeline->l_broadPhaseDetection.set(broadPhaseDetection);

    sofa::core::collision::NarrowPhaseDetection* narrowPhaseDetection = nullptr;
    context->get(narrowPhaseDetection, sofa::core::objectmodel::BaseContext::SearchDown);
    subPipeline->l_narrowPhaseDetection.set(narrowPhaseDetection);

    msg_info() << "Initializing GPU collision pipeline with " << collisionModels.size()
               << " collision models, broad phase=" << (broadPhaseDetection != nullptr)
               << ", narrow phase=" << (narrowPhaseDetection != nullptr)
               << ", intersection=" << (intersectionMethod != nullptr);

    // This integration path keeps response on the CUDA force pass.
    subPipeline->init();
    l_subCollisionPipelines.add(subPipeline.get());
    addSlave(subPipeline.get());
    sofa::component::collision::detection::algorithm::CompositeCollisionPipeline::init();
    msg_info("SofaGpuCollision") << "GPU collision pipeline initialized with " << collisionModels.size()
                                 << " collision models; broad phase=" << (broadPhaseDetection != nullptr)
                                 << ", narrow phase=" << (narrowPhaseDetection != nullptr)
                                 << ", intersection=" << (intersectionMethod != nullptr);
}

void GpuSubCollisionPipeline::doInit()
{
    const bool valid = l_collisionModels.size() != 0 && l_intersectionMethod &&
        l_broadPhaseDetection && l_narrowPhaseDetection;
    d_componentState.setValue(valid
        ? sofa::core::objectmodel::ComponentState::Valid
        : sofa::core::objectmodel::ComponentState::Invalid);
    if (!valid)
    {
        msg_error() << "GpuSubCollisionPipeline requires collision models, an intersection method, "
                       "a broad phase, and a narrow phase.";
    }
}

void GpuSubCollisionPipeline::computeCollisionDetection()
{
    if (!isComponentStateValid())
    {
        return;
    }

    SCOPED_TIMER_VARNAME(docollisiontimer, "GpuSubCollisionPipeline.doCollisionDetection");
    sofa::type::vector<sofa::core::CollisionModel*> vectBoundingVolume;
    {
        SCOPED_TIMER_VARNAME(bboxtimer, "GpuSubCollisionPipeline.ComputeBoundingTree");
        const bool continuous = l_intersectionMethod->useContinuous();
        const auto continuousIntersectionType = l_intersectionMethod->continuousIntersectionType();
        const SReal dt = getContext()->getDt();
        const int usedDepth = (l_broadPhaseDetection->needsDeepBoundingTree() ||
                               l_narrowPhaseDetection->needsDeepBoundingTree())
                                  ? static_cast<int>(d_depth.getValue()) : 0;
        for (auto* model : l_collisionModels)
        {
            if (!model->isActive()) continue;
            const bool gpuModel = dynamic_cast<sofa::gpu::cuda::CudaTriangleCollisionModel*>(model) != nullptr;
            const bool treeBuilt = model->getPrevious() != nullptr;
            if (!(d_skipGpuBoundingTrees.getValue() && gpuModel && treeBuilt))
            {
                if (continuous) model->computeContinuousBoundingTree(dt, continuousIntersectionType, usedDepth);
                else model->computeBoundingTree(usedDepth);
            }
            vectBoundingVolume.push_back(model->getFirst());
        }
    }
    {
        SCOPED_TIMER_VARNAME(broadphase, "GpuSubCollisionPipeline.BroadPhase");
        l_intersectionMethod->beginBroadPhase();
        l_broadPhaseDetection->beginBroadPhase();
        l_broadPhaseDetection->addCollisionModels(vectBoundingVolume);
        l_broadPhaseDetection->endBroadPhase();
        l_intersectionMethod->endBroadPhase();
    }
    {
        SCOPED_TIMER_VARNAME(narrowphase, "GpuSubCollisionPipeline.NarrowPhase");
        l_intersectionMethod->beginNarrowPhase();
        l_narrowPhaseDetection->beginNarrowPhase();
        const auto& pairs = l_broadPhaseDetection->getCollisionModelPairs();
        l_narrowPhaseDetection->addCollisionPairs(pairs);
        l_narrowPhaseDetection->endNarrowPhase();
        l_intersectionMethod->endNarrowPhase();
    }
}

void GpuSubCollisionPipeline::computeCollisionReset()
{
    if (!isComponentStateValid())
    {
        return;
    }

    // Propagate the linked intersection method to the algorithms, as SOFA's
    // SubCollisionPipeline does, while leaving response creation for a later step.
    l_broadPhaseDetection->setIntersectionMethod(l_intersectionMethod.get());
    l_narrowPhaseDetection->setIntersectionMethod(l_intersectionMethod.get());
}

} // namespace SofaGpuCollision
