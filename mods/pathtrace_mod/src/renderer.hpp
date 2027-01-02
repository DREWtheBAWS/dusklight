#pragma once

#include "frame.hpp"

#include <functional>
#include <memory>
#include <string>
#include <webgpu/webgpu.h>

namespace pt {

struct RendererStats {
    float skinMs = 0;
    float buildMs = 0;
    float traceMs = 0;
    float denoiseMs = 0;
    float temporalMs = 0;
    float atrousMs[5] = {};
    float resolveMs = 0;
    float reflectMs = 0;
    uint32_t triangles = 0;
    uint32_t blasBuilds = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

using ShaderLoader = std::function<bool(const std::string& name, std::string& out)>;
using LogFn = std::function<void(bool error, const std::string& message)>;

// Owns every D3D12 object. After init, all calls come from the render worker except shutdown,
// which runs once the worker is idle.
class Renderer {
public:
    Renderer();
    ~Renderer();

    bool init(void* d3d12Device, void* d3d12Queue, WGPUDevice device, ShaderLoader loader,
        LogFn log, std::string& error);
    void shutdown();
    // Any thread. Whether frames may ask for DLSS.
    [[nodiscard]] bool has_dlss() const;

    // Any thread. The next frame recompiles the shaders, keeping the old ones on failure.
    void request_shader_reload();

    // Copies the raster results into textures D3D12 can read.
    bool encode_inputs(WGPUCommandEncoder encoder, WGPUTexture color, WGPUTexture depth,
        WGPUTexture normal, WGPUTextureFormat colorFormat, uint32_t width, uint32_t height);
    // Records and submits the ray tracing work for a frame.
    void render(FrameData& frame);
    // The lit image, valid once encode_inputs has succeeded.
    [[nodiscard]] WGPUTextureView output() const;
    // Water reflections, alpha = how much of them to show.
    [[nodiscard]] WGPUTextureView reflection() const;

    // All of the sky's clouds, see clouds.hlsli.
    [[nodiscard]] WGPUTextureView clouds() const;

    struct ProbeResult {
        uint64_t key;
        // How things there look, next to their own color, and how much of that the shadows left.
        float color[4];
    };
    // Any thread. Light at the probes of a few frames ago; empty when there is nothing new.
    std::vector<ProbeResult> take_probes();

    [[nodiscard]] RendererStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};

}  // namespace pt
