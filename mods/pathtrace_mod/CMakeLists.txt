cmake_minimum_required(VERSION 3.25)
project(pathtrace_mod CXX)

if (NOT WIN32)
    return()
endif ()

add_mod(pathtrace_mod
    FEATURES game webgpu fmt
    SOURCES  src/mod.cpp src/scene.cpp src/dev.cpp src/gx_texture.cpp src/renderer.cpp
             src/particles.cpp src/translucents.cpp src/dlss.cpp src/materials.cpp src/fur.cpp src/lawn.cpp
             src/air.cpp src/clouds.cpp src/windows.cpp src/round.cpp
    MOD_JSON mod.json
    RES_DIR  res
)
target_compile_definitions(pathtrace_mod PRIVATE WGPU_SHARED_LIBRARY NOMINMAX)
target_link_libraries(pathtrace_mod PRIVATE d3d12 dxguid windowscodecs ole32 xxHash::xxhash)

# NVIDIA's DLSS SDK is optional: https://github.com/NVIDIA/DLSS. Using it means accepting its
# licence, and its files must stay out of this repository.
set(PATHTRACE_DLSS_SDK "${CMAKE_SOURCE_DIR}/build/dlss-sdk" CACHE PATH
    "Folder of the NVIDIA DLSS SDK, for Ray Reconstruction")
set(_ngx_lib "${PATHTRACE_DLSS_SDK}/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib")
if (MSVC AND EXISTS "${_ngx_lib}")
    message(STATUS "pathtrace_mod: with DLSS from ${PATHTRACE_DLSS_SDK}")
    target_compile_definitions(pathtrace_mod PRIVATE PATHTRACE_DLSS
        "PATHTRACE_DLSS_DIR=L\"${PATHTRACE_DLSS_SDK}/lib/Windows_x86_64/rel\"")
    target_include_directories(pathtrace_mod PRIVATE "${PATHTRACE_DLSS_SDK}/include")
    target_link_libraries(pathtrace_mod PRIVATE "${_ngx_lib}")
endif ()
