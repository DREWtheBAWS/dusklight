cmake_minimum_required(VERSION 3.25)
project(pathtrace_mod CXX)

if (NOT WIN32)
    return()
endif ()

add_mod(pathtrace_mod
    FEATURES game webgpu fmt
    SOURCES  src/mod.cpp src/scene.cpp src/dev.cpp src/gx_texture.cpp src/renderer.cpp
             src/particles.cpp src/translucents.cpp
    MOD_JSON mod.json
    RES_DIR  res
)
target_compile_definitions(pathtrace_mod PRIVATE WGPU_SHARED_LIBRARY NOMINMAX)
target_link_libraries(pathtrace_mod PRIVATE d3d12 dxguid)
