cmake_minimum_required(VERSION 3.22)

sofa_add_external(directory SofaGLFW GIT_REF release-v26.06 GIT_REPOSITORY https://www.github.com/sofa-framework/SofaGLFW.git)

# SOFA 26.06 removed this optional camera helper from SofaGLFWBaseGUI, while
# SofaGLFW's release branch still calls it. Our scene supplies an
# InteractiveCamera, so remove the obsolete fallback call from SofaImGui.
set(_sofaimgui_engine "${CMAKE_BINARY_DIR}/external_directories/fetched/SofaGLFW/SofaImGui/src/SofaImGui/ImGuiGUIEngine.cpp")
if(EXISTS "${_sofaimgui_engine}")
    file(READ "${_sofaimgui_engine}" _sofaimgui_engine_contents)
    string(REPLACE "baseGUI->addCameraIfRequired();" "" _sofaimgui_engine_contents "${_sofaimgui_engine_contents}")
    file(WRITE "${_sofaimgui_engine}" "${_sofaimgui_engine_contents}")
endif()

sofa_add_external(plugin Sofa.Qt GIT_REF master GIT_REPOSITORY https://www.github.com/sofa-framework/Sofa.Qt.git)
