#include <SofaGpuCollision/GpuRigidMapping.h>

#include <SofaGpuCollision/GpuCollisionBackend.h>

#include <sofa/core/ObjectFactory.h>
#include <sofa/core/Mapping.inl>
#include <sofa/helper/logging/Messaging.h>

namespace SofaGpuCollision
{

int GpuRigidMappingClass = sofa::core::RegisterObject(
    "A rigid body's surface on the GPU (Rigid3d -> CudaVec3f), with a correct force/torque mapping "
    "(SofaCUDA's RigidMapping<Rigid3d,CudaVec3f> maps surface forces to a wrong torque in SOFA v25.12).")
    .add<GpuRigidMapping>();

GpuRigidMapping::GpuRigidMapping()
    : d_index(initData(&d_index, 0u, "index", "Index of the rigid DOF of the input state."))
{
}

void GpuRigidMapping::reportFailure(const std::string& what, const std::string& diagnostic)
{
    if (m_warned) return;
    m_warned = true;
    msg_error() << what << " failed: " << diagnostic << " (further failures are not reported).";
}

void GpuRigidMapping::init()
{
    // The child's initial positions are the points in the body's own frame.
    const auto* child = this->toModel.get();
    if (child == nullptr || this->fromModel.get() == nullptr)
    {
        msg_error() << "GpuRigidMapping needs a Rigid3d input and a CudaVec3f output state.";
        return;
    }
    const auto& positions = child->read(sofa::core::vec_id::read_access::position)->getValue();
    m_points.resize(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) m_points[i] = positions[i];
    m_rotated.resize(positions.size());
    m_ready = true;
    Inherit1::init();
}

void GpuRigidMapping::apply(const sofa::core::MechanicalParams*, OutDataVecCoord& dOut, const InDataVecCoord& dIn)
{
    if (!m_ready) return;
    const auto& in = dIn.getValue();
    const auto& pose = in[d_index.getValue()];
    double rotation[9];
    {
        sofa::type::Mat<3, 3, double> r;
        pose.writeRotationMatrix(r);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) rotation[3 * i + j] = r[i][j];
    }
    const double translation[3] = { pose.getCenter()[0], pose.getCenter()[1], pose.getCenter()[2] };
    auto& out = *dOut.beginEdit();
    if (out.size() != m_points.size()) out.resize(m_points.size());
    // Tool collision surfaces are small (typically tens of vertices). Keep
    // their rigid transform on the host to avoid a CUDA launch failure seen
    // with the CUDA-13.4/MSVC build. Collision detection still reads the
    // resulting CudaVec3f positions directly on the GPU; the host-to-device
    // update here is only the tiny kinematic tool surface.
    for (std::size_t i = 0; i < m_points.size(); ++i)
    {
        const auto& p = m_points[i];
        const double qx = rotation[0] * p[0] + rotation[1] * p[1] + rotation[2] * p[2];
        const double qy = rotation[3] * p[0] + rotation[4] * p[1] + rotation[5] * p[2];
        const double qz = rotation[6] * p[0] + rotation[7] * p[1] + rotation[8] * p[2];
        m_rotated[i][0] = static_cast<float>(qx);
        m_rotated[i][1] = static_cast<float>(qy);
        m_rotated[i][2] = static_cast<float>(qz);
        out[i][0] = static_cast<float>(qx + translation[0]);
        out[i][1] = static_cast<float>(qy + translation[1]);
        out[i][2] = static_cast<float>(qz + translation[2]);
    }
    dOut.endEdit();
}

void GpuRigidMapping::applyJ(const sofa::core::MechanicalParams*, OutDataVecDeriv& dOut, const InDataVecDeriv& dIn)
{
    if (!m_ready) return;
    const auto& in = dIn.getValue();
    const auto& d = in[d_index.getValue()];

    // This kinematic tool has only a few dozen points. Compute its velocity
    // map on the host for the same reason as apply(): the CUDA applyJ kernel
    // fails on the current Windows/CUDA build. The large FEM/contact work
    // remains on the GPU.
    const auto& linearVelocity = d.getVCenter();
    const auto& angularVelocity = d.getVOrientation();
    const auto& rotated = m_rotated;
    auto& out = *dOut.beginEdit();
    if (out.size() != m_points.size()) out.resize(m_points.size());
    for (std::size_t i = 0; i < m_points.size(); ++i)
    {
        const auto& r = rotated[i];
        out[i][0] = static_cast<float>(linearVelocity[0] + angularVelocity[1] * r[2] - angularVelocity[2] * r[1]);
        out[i][1] = static_cast<float>(linearVelocity[1] + angularVelocity[2] * r[0] - angularVelocity[0] * r[2]);
        out[i][2] = static_cast<float>(linearVelocity[2] + angularVelocity[0] * r[1] - angularVelocity[1] * r[0]);
    }
    dOut.endEdit();
}

void GpuRigidMapping::applyJT(const sofa::core::MechanicalParams*, InDataVecDeriv& dOut, const OutDataVecDeriv& dIn)
{
    if (!m_ready) return;
    const auto& in = dIn.getValue();
    if (in.size() < m_points.size()) return;

    // As for positions/velocities, this is a tiny kinematic surface. Accumulate
    // its force and torque using the host views so no mapper CUDA operation can
    // poison the collision stream. GPU contact response itself still computes
    // the contact impulses and the tissue correction on the GPU.
    sofa::type::Vec3d forceSum(0.0, 0.0, 0.0);
    sofa::type::Vec3d torqueSum(0.0, 0.0, 0.0);
    const auto& rotated = m_rotated;
    for (std::size_t i = 0; i < m_points.size(); ++i)
    {
        const auto& f = in[i];
        const auto& r = rotated[i];
        const sofa::type::Vec3d force(f[0], f[1], f[2]);
        const sofa::type::Vec3d position(r[0], r[1], r[2]);
        forceSum += force;
        torqueSum += sofa::type::cross(position, force);
    }
    auto& out = *dOut.beginEdit();
    auto& d = out[d_index.getValue()];
    for (int c = 0; c < 3; ++c)
    {
        d.getVCenter()[c] += forceSum[c];
        d.getVOrientation()[c] += torqueSum[c];
    }
    dOut.endEdit();
}

void GpuRigidMapping::applyJT(const sofa::core::ConstraintParams*, InDataMatrixDeriv& dOut, const OutDataMatrixDeriv& dIn)
{
    // Constraint rows (SOFA's CPU constraint solvers), as RigidMapping maps them:
    // each row's entries u_i on the points become [sum u_i ; sum r_i x u_i] on the
    // body. The rows are few and sparse, so this runs on the CPU; the rotated
    // points are read back only when there are rows. (GpuContactConstraintSolver
    // builds the body's rows itself and does not call this.)
    if (!m_ready) return;
    const auto& in = dIn.getValue();
    if (in.begin() == in.end()) return;
    const auto& rotated = m_rotated;   // const access: one download of R p
    auto& out = *dOut.beginEdit();
    for (auto rowIt = in.begin(); rowIt != in.end(); ++rowIt)
    {
        In::Deriv::Pos v;
        In::Deriv::Rot omega;
        bool any = false;
        for (auto colIt = rowIt.begin(); colIt != rowIt.end(); ++colIt)
        {
            const auto i = static_cast<std::size_t>(colIt.index());
            if (i >= rotated.size()) continue;
            const auto& f = colIt.val();
            const sofa::type::Vec3d force(f[0], f[1], f[2]);
            const sofa::type::Vec3d r(rotated[i][0], rotated[i][1], rotated[i][2]);
            v += force;
            omega += sofa::type::cross(r, force);
            any = true;
        }
        if (any)
        {
            auto o = out.writeLine(rowIt.index());
            o.addCol(d_index.getValue(), In::Deriv(v, omega));
        }
    }
    dOut.endEdit();
}

} // namespace SofaGpuCollision
