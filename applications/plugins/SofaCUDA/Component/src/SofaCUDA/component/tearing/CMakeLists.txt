# CMakeLists.txt for GPU Tearing component

# The OFFICIAL InfinyTech3D Tearing plugin source (verbatim v25.12 copy under
# official/Tearing/) - compiled in as THE CPU BASELINE. Only the registration
# wrapper + the two documented 24.12 shims differ from the official source.
sofa_create_component(CudaTearingEngine
    SRCS
        init.cpp
        CudaTearingEngine.cpp
        CudaTearingKernels.cu
        official/OfficialTearingRegistration.cpp
    HDRS
        CudaTearingEngine.h
        CudaTearingKernels.h
        official/Tearing24Compat.h
        official/Tearing/config.h
        official/Tearing/TearingAlgorithms.h
        official/Tearing/TearingAlgorithms.inl
        official/Tearing/BaseTearingEngine.h
        official/Tearing/BaseTearingEngine.inl
        official/Tearing/TearingEngine.h
        official/Tearing/TearingEngine.inl
    DEFINES
        SOFA_COMPONENT_TEARING_EXPORTS
    INCLUDE_DIRECTORIES
        ${CMAKE_CURRENT_LIST_DIR}/official
    LIBRARIES
        ${SOFA_FRAMEWORK_LIBRARIES}
        ${SOFA_COMPONENT_SOLIDMECHANICS_LIBRARIES}
        ${SOFA_GPU_CUDA_LIBRARIES}
        ${CUDA_LIBRARIES}
)
