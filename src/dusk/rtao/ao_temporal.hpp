#pragma once
#include "geometry_collector.hpp"
#include <webgpu/webgpu.h>
#include <cstdint>

namespace dusk::rtao {

// Temporal accumulation for the RT passes (one instance for AO, one for shadow).
//
// Reprojects each pixel into the previous frame via depth + camera matrices and
// blends the current noisy value with the accumulated history, multiplying the
// effective rays/pixel over time.  History is rejected on disocclusion
// (out-of-bounds reprojection or prev-depth mismatch) and clamped to the 3×3
// neighborhood of the current frame to suppress ghosting from moving objects
// (no motion vectors exist for skinned geometry).
//
// Output rgba16float: r = accumulated mean, g = second moment (for variance in
// the denoiser: var = g − r²), b = history length in frames.
// Keeps its own r32float prev-depth ping-pong, written by the shader itself.
class AoTemporalPass {
public:
    ~AoTemporalPass();

    // Accumulate noisyView (reads .r) into the history guided by depthTex + cam.
    // Returns the accumulated view for this frame, or nullptr when the pass
    // could not run (caller should fall back to noisyView).
    // depthEps:  relative prev-depth mismatch tolerance for history rejection (~0.02)
    // alphaMin:  lower bound on the blend factor (0.1 ⇒ history caps at ~9 frames)
    WGPUTextureView execute(WGPUDevice device, WGPUCommandEncoder encoder,
                            WGPUTextureView noisyView, WGPUTexture depthTex,
                            const GeometryCollector::CameraData& cam,
                            float depthEps, float alphaMin);

private:
    void ensure_pipeline(WGPUDevice device);
    void rebuild_textures(WGPUDevice device, uint32_t w, uint32_t h);
    void rebuild_depth_view(WGPUTexture depthTex);
    void rebuild_bind_groups(WGPUDevice device, WGPUTextureView noisyView);

    WGPUComputePipeline m_pipeline = nullptr;
    WGPUBindGroupLayout m_bgl      = nullptr;
    WGPUBuffer          m_ubo      = nullptr;

    // History + prev-depth ping-pong: parity p reads [p] and writes [1-p].
    WGPUTexture     m_hist[2]          = {};
    WGPUTextureView m_histView[2]      = {};
    WGPUTexture     m_prevDepth[2]     = {};
    WGPUTextureView m_prevDepthView[2] = {};
    // Stable-identity output copy: downstream bind groups reference this view
    // so the ping-pong doesn't force per-frame bind-group rebuilds there.
    WGPUTexture     m_out     = nullptr;
    WGPUTextureView m_outView = nullptr;

    WGPUTexture     m_lastDepthTex = nullptr;
    WGPUTextureView m_depthView    = nullptr;
    WGPUTextureView m_lastNoisyView = nullptr;

    WGPUBindGroup m_bindGroups[2] = {};

    // Previous frame's world→clip (row-major P×V), for reprojection.
    float m_prevViewProj[16] = {};
    bool  m_prevValid        = false;

    uint32_t m_parity       = 0;
    bool     m_resetPending = true;  // first frame after (re)create: ignore history
    uint32_t m_width  = 0;
    uint32_t m_height = 0;
};

} // namespace dusk::rtao
