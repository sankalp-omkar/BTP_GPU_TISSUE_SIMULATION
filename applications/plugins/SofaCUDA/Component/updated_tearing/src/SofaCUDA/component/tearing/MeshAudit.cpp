#include <sofa/core/ObjectFactory.h>
#include <sofa/core/objectmodel/BaseObject.h>
#include <sofa/core/objectmodel/BaseContext.h>
#include <sofa/core/behavior/MechanicalState.h>
#include <sofa/core/topology/BaseMeshTopology.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/simulation/UpdateMappingEndEvent.h>
#include <fstream>
#include <cstdint>
#include <stdexcept>

namespace sofa::component::tearing
{
// Opt-in observer, added only to audit scenes. Runs after AnimateEnd commits
// and mapping updates. Writes its own file, outside stdout suppression.
class MeshAudit : public core::objectmodel::BaseObject
{
public:
    SOFA_CLASS(MeshAudit, core::objectmodel::BaseObject);
    Data<std::string> prefix;
    Data<int> pauseAtFrame;
    Data<bool> writeRest;
    MeshAudit() : prefix(initData(&prefix, std::string(), "prefix", "Output filename prefix (existing directory)"))
        , pauseAtFrame(initData(&pauseAtFrame, -1, "pauseAtFrame", "Audit only: pause the root after this mapped frame; negative disables"))
        , writeRest(initData(&writeRest, false, "writeRest", "Audit only: write rest coordinates alongside frame dumps"))
    { f_listening.setValue(true); }
    void bwdInit() override { capture(); }
    void handleEvent(core::objectmodel::Event* event) override
    {
        if (simulation::UpdateMappingEndEvent::checkEventType(event))
        {
            ++frame;
            capture();
            if (pauseAtFrame.getValue() >= 0 && frame == static_cast<uint64_t>(pauseAtFrame.getValue()))
                getContext()->getRootContext()->setAnimate(false);
        }
    }
private:
    uint64_t frame = 0;
    template<class Types> bool write(core::behavior::BaseMechanicalState* base)
    {
        auto* state = dynamic_cast<core::behavior::MechanicalState<Types>*>(base);
        if (!state) return false;
        auto* topo = getContext()->getMeshTopology();
        if (!topo) throw std::runtime_error("MeshAudit: missing topology");
        const auto& x = state->read(core::vec_id::read_access::position)->getValue();
        const auto& v = state->read(core::vec_id::read_access::velocity)->getValue();
        const auto& t = topo->getTriangles();
        std::ofstream out(prefix.getValue() + "-" + std::to_string(frame) + ".bin", std::ios::binary);
        if (!out) throw std::runtime_error("MeshAudit: output open failed");
        auto scalar = [&](const auto& value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        out.write("MSHAUD01", 8);
        scalar(frame);
        const double time = getContext()->getTime(); scalar(time);
        const uint64_t nv = x.size(), nt = t.size(); scalar(nv); scalar(nt);
        for (uint64_t i = 0; i < nv; ++i)
            for (int k = 0; k < 3; ++k) { const double value = x[i][k]; scalar(value); }
        for (uint64_t i = 0; i < nv; ++i)
            for (int k = 0; k < 3; ++k) { const double value = v[i][k]; scalar(value); }
        for (const auto& triangle : t)
            for (int k = 0; k < 3; ++k) { const uint32_t value = triangle[k]; scalar(value); }
        out.close();
        if (!out) throw std::runtime_error("MeshAudit: output write failed");
        if (writeRest.getValue())
        {
            const auto& rest = state->read(core::vec_id::read_access::restPosition)->getValue();
            std::ofstream restOut(prefix.getValue() + "-rest-" + std::to_string(frame) + ".bin", std::ios::binary);
            if (!restOut) throw std::runtime_error("MeshAudit: rest output open failed");
            for (size_t i = 0; i < rest.size(); ++i)
                for (int k = 0; k < 3; ++k) { const double value = rest[i][k]; restOut.write(reinterpret_cast<const char*>(&value), sizeof(value)); }
            restOut.close();
            if (!restOut) throw std::runtime_error("MeshAudit: rest output write failed");
        }
        return true;
    }
    void capture()
    {
        if (prefix.getValue().empty()) return;
        auto* state = getContext()->getMechanicalState();
        if (!write<defaulttype::Vec3dTypes>(state) && !write<defaulttype::Vec3fTypes>(state)
            && !write<gpu::cuda::CudaVec3fTypes>(state)
#ifdef SOFA_GPU_CUDA_DOUBLE
            && !write<gpu::cuda::CudaVec3dTypes>(state)
#endif
        )
            throw std::runtime_error("MeshAudit: unsupported mechanical state");
    }
};
int MeshAuditClass = core::RegisterObject("Frame-exact mechanical state/topology audit observer").add<MeshAudit>();
}
