cmake_minimum_required(VERSION 3.22)
project(SofaGpuCollision VERSION 0.1.0 LANGUAGES CXX CUDA)

option(SOFAGPUCOLLISION_ENABLE_CUDA "Build the CUDA collision backend." ON)
if(NOT SOFAGPUCOLLISION_ENABLE_CUDA)
    message(FATAL_ERROR "SofaGpuCollision is integrated here with its CUDA backend; enable SOFAGPUCOLLISION_ENABLE_CUDA.")
endif()

find_package(Sofa.Config REQUIRED)
find_package(CUDAToolkit REQUIRED)
sofa_find_package(Sofa.Component.Collision.Detection.Algorithm REQUIRED)
sofa_find_package(Sofa.Component.Collision.Detection.Intersection REQUIRED)
sofa_find_package(Sofa.Component.Collision.Geometry REQUIRED)
sofa_find_package(Sofa.Component.StateContainer REQUIRED)
sofa_find_package(Sofa.Component.Topology.Container.Dynamic REQUIRED)
sofa_find_package(Sofa.Simulation.Core REQUIRED)
sofa_find_package(Sofa.Component.Constraint.Lagrangian.Solver REQUIRED)
sofa_find_package(Sofa.Component.Constraint.Lagrangian.Model REQUIRED)
sofa_find_package(Sofa.Component.Constraint.Lagrangian.Correction REQUIRED)
sofa_find_package(Sofa.Component.Mass REQUIRED)
sofa_find_package(Sofa.GL REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
sofa_find_package(SofaCUDA.Core REQUIRED)
sofa_find_package(SofaCUDA.Component REQUIRED)

set(SOFAGPUCOLLISION_SOURCE_DIR src/SofaGpuCollision)

set(HEADER_FILES
    ${SOFAGPUCOLLISION_SOURCE_DIR}/config.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionBackend.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionBroadPhase.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionNarrowPhase.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionPipeline.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuPipelineProfiling.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuPipelineBenchmarkController.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/CudaContactPenaltyForceField.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuContactConstraintSolver.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuTissueSolver.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuRigidMapping.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuResidencyChecker.h
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuKinematicRigidController.h
)

set(SOURCE_FILES
    ${SOFAGPUCOLLISION_SOURCE_DIR}/init.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionBroadPhase.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionNarrowPhase.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionPipeline.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuPipelineProfiling.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuPipelineBenchmarkController.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/CudaContactPenaltyForceField.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuContactConstraintSolver.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuTissueSolver.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuRigidMapping.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuResidencyChecker.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/GpuKinematicRigidController.cpp
    ${SOFAGPUCOLLISION_SOURCE_DIR}/cuda/GpuCollisionBackend.cu
)

add_library(${PROJECT_NAME} SHARED ${HEADER_FILES} ${SOURCE_FILES})
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17 cuda_std_17)
target_compile_definitions(${PROJECT_NAME}
    PRIVATE
        SOFA_BUILD_SOFAGPUCOLLISION
        SOFAGPUCOLLISION_WITH_CUDA=1
)
target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME}
    PUBLIC
        Sofa.Core
        Sofa.Component.Collision.Detection.Algorithm
        Sofa.Component.Collision.Detection.Intersection
        Sofa.Component.Collision.Geometry
        Sofa.Component.StateContainer
        Sofa.Component.Topology.Container.Dynamic
        Sofa.Simulation.Core
        Sofa.Component.Constraint.Lagrangian.Solver
        Sofa.Component.Constraint.Lagrangian.Model
        Sofa.Component.Constraint.Lagrangian.Correction
        Sofa.Component.Mass
        Sofa.GL
        Eigen3::Eigen
        SofaCUDA.Core
        SofaCUDA.Component
        CUDA::cudart
        CUDA::cublas
        CUDA::cusolver
)

# Standalone correctness/performance checks for the constraint backend. This
# compares the GPU solver against SOFA's Block Gauss-Seidel implementation on
# the same contact matrices and checks the GPU compliance calculation against
# a double-precision Eigen reference. Keep it separate from runSofa so it does
# not affect normal plugin loading or scene behavior.
add_executable(SofaGpuCollisionConstraintChecks
    src/tools/ConstraintChecks.cpp
)
target_compile_features(SofaGpuCollisionConstraintChecks PRIVATE cxx_std_17)
target_include_directories(SofaGpuCollisionConstraintChecks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(SofaGpuCollisionConstraintChecks PRIVATE
    ${PROJECT_NAME}
    Sofa.Component.Constraint.Lagrangian.Solver
    Sofa.Component.Constraint.Lagrangian.Model
    Eigen3::Eigen
)

sofa_create_package_with_targets(
    PACKAGE_NAME ${PROJECT_NAME}
    PACKAGE_VERSION ${PROJECT_VERSION}
    TARGETS ${PROJECT_NAME} AUTO_SET_TARGET_PROPERTIES
    INCLUDE_SOURCE_DIR "src"
    INCLUDE_INSTALL_DIR ${PROJECT_NAME}
    RELOCATABLE "plugins"
)
