#include "ao_temporal.hpp"
#include "rt_camera_math.hpp"
#include <aurora/post_render.h>
#include <cstring>

namespace dusk::rtao {

// Reprojection uses the same GX NDC conventions as the AO/shadow shaders
// (see rt_camera_math.hpp): depth loaded as -raw ∈ [-1,0] (near=-1, far=0),
// matrices uploaded row-major into the column-major slot so `v * M` is
// row-vector math.
static const char kShader[] = R"(
@group(0) @binding(0) var t_noisy    : texture_2d<f32>;
@group(0) @binding(1) var t_hist     : texture_2d<f32>;
@group(0) @binding(2) var t_hist_out : texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var t_depth    : texture_depth_2d;
@group(0) @binding(4) var t_prev_depth     : texture_2d<f32>;
@group(0) @binding(5) var t_prev_depth_out : texture_storage_2d<r32float, write>;
// Stable-identity copy of the history output: downstream passes (denoise,
// composite) bind this view, so their bind groups survive the ping-pong.
@group(0) @binding(7) var t_out : texture_storage_2d<rgba16float, write>;

struct Params {
    prev_view_proj : mat4x4<f32>,  // offset 0    world→clip of the previous frame
    inv_proj       : mat4x4<f32>,  // offset 64   inv(P), NDC → view space
    vtw_r0         : vec4<f32>,    // offset 128  view→world 3×4 rows
    vtw_r1         : vec4<f32>,    // offset 144
    vtw_r2         : vec4<f32>,    // offset 160
    depth_eps      : f32,          // offset 176  relative prev-depth mismatch tolerance
    alpha_min      : f32,          // offset 180  lower bound on blend factor
    reset          : u32,          // offset 184  1 = drop all history this frame
    _pad           : u32,          // offset 188
}
@group(0) @binding(6) var<uniform> u : Params;

fn load_depth(c: vec2<i32>) -> f32 { return -textureLoad(t_depth, c, 0); }

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let coord = vec2<i32>(gid.xy);
    let dims  = vec2<i32>(textureDimensions(t_noisy));
    if (coord.x >= dims.x || coord.y >= dims.y) { return; }

    let d = load_depth(coord);
    // Record this frame's depth for next frame's reprojection test.
    textureStore(t_prev_depth_out, coord, vec4<f32>(d, 0.0, 0.0, 0.0));

    let x = textureLoad(t_noisy, coord, 0).r;

    // Fresh-sample defaults; overwritten below when history survives rejection.
    var mean = x;
    var m2   = x * x;
    var n    = 1.0;

    if (u.reset == 0u) {
        // Reproject: depth → view pos → world pos → previous clip → previous pixel.
        let ndc_x = (f32(coord.x) + 0.5) / f32(dims.x) *  2.0 - 1.0;
        let ndc_y = (f32(coord.y) + 0.5) / f32(dims.y) * -2.0 + 1.0;
        let view_h = vec4<f32>(ndc_x, ndc_y, d, 1.0) * u.inv_proj;
        if (abs(view_h.w) > 1e-6) {
            let view  = view_h.xyz / view_h.w;
            let vh    = vec4<f32>(view, 1.0);
            let world = vec3<f32>(dot(u.vtw_r0, vh), dot(u.vtw_r1, vh), dot(u.vtw_r2, vh));
            let clip  = vec4<f32>(world, 1.0) * u.prev_view_proj;
            if (clip.w > 1e-6) {
                let pndc = clip.xyz / clip.w;
                let px = i32(round((pndc.x + 1.0) * 0.5 * f32(dims.x) - 0.5));
                let py = i32(round((1.0 - pndc.y) * 0.5 * f32(dims.y) - 0.5));
                if (px >= 0 && py >= 0 && px < dims.x && py < dims.y) {
                    // Disocclusion test: the depth the previous frame stored at the
                    // reprojected pixel must match the depth we expect the current
                    // surface to have had there.  GX NDC z is nonlinear; use a
                    // relative tolerance with an absolute floor for the far range.
                    let d_stored = textureLoad(t_prev_depth, vec2<i32>(px, py), 0).r;
                    let scale = max(max(abs(d_stored), abs(pndc.z)), 0.05);
                    if (abs(d_stored - pndc.z) <= u.depth_eps * scale) {
                        // 3×3 neighborhood clamp: history outside the current
                        // frame's local value range is ghosting — pull it in.
                        var lo = x;
                        var hi = x;
                        for (var dy = -1; dy <= 1; dy++) {
                            for (var dx = -1; dx <= 1; dx++) {
                                let q = coord + vec2<i32>(dx, dy);
                                if (any(q < vec2<i32>(0)) || any(q >= dims)) { continue; }
                                let s = textureLoad(t_noisy, q, 0).r;
                                lo = min(lo, s);
                                hi = max(hi, s);
                            }
                        }
                        let h     = textureLoad(t_hist, vec2<i32>(px, py), 0);
                        let hmean = clamp(h.r, lo, hi);
                        let a     = max(1.0 / (h.b + 1.0), u.alpha_min);
                        mean = mix(hmean, x, a);
                        m2   = mix(max(h.g, hmean * hmean), x * x, a);
                        n    = min(h.b + 1.0, 64.0);
                    }
                }
            }
        }
    }

    let result = vec4<f32>(mean, m2, n, 1.0);
    textureStore(t_hist_out, coord, result);
    textureStore(t_out, coord, result);
}
)";

struct alignas(16) TemporalParams {
    float    prevViewProj[16];
    float    invProj[16];
    float    vtw[12];
    float    depthEps;
    float    alphaMin;
    uint32_t reset;
    uint32_t _pad;
};
static_assert(sizeof(TemporalParams) == 192);

AoTemporalPass::~AoTemporalPass() {
    for (int i = 0; i < 2; ++i) {
        if (m_bindGroups[i])    wgpuBindGroupRelease(m_bindGroups[i]);
        if (m_histView[i])      wgpuTextureViewRelease(m_histView[i]);
        if (m_hist[i])          wgpuTextureRelease(m_hist[i]);
        if (m_prevDepthView[i]) wgpuTextureViewRelease(m_prevDepthView[i]);
        if (m_prevDepth[i])     wgpuTextureRelease(m_prevDepth[i]);
    }
    if (m_outView)   wgpuTextureViewRelease(m_outView);
    if (m_out)       wgpuTextureRelease(m_out);
    if (m_depthView) wgpuTextureViewRelease(m_depthView);
    if (m_ubo)       wgpuBufferRelease(m_ubo);
    if (m_bgl)       wgpuBindGroupLayoutRelease(m_bgl);
    if (m_pipeline)  wgpuComputePipelineRelease(m_pipeline);
}

void AoTemporalPass::ensure_pipeline(WGPUDevice device) {
    if (m_pipeline) return;

    WGPUShaderSourceWGSL wgslSrc{};
    wgslSrc.chain.sType = WGPUSType_ShaderSourceWGSL;
    wgslSrc.code        = {kShader, WGPU_STRLEN};
    WGPUShaderModuleDescriptor smDesc{};
    smDesc.nextInChain  = &wgslSrc.chain;
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(device, &smDesc);

    WGPUBindGroupLayoutEntry entries[8] = {};

    // 0: noisy input
    entries[0].binding               = 0;
    entries[0].visibility            = WGPUShaderStage_Compute;
    entries[0].texture.sampleType    = WGPUTextureSampleType_UnfilterableFloat;
    entries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
    // 1: history read
    entries[1].binding               = 1;
    entries[1].visibility            = WGPUShaderStage_Compute;
    entries[1].texture.sampleType    = WGPUTextureSampleType_UnfilterableFloat;
    entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
    // 2: history write
    entries[2].binding                      = 2;
    entries[2].visibility                   = WGPUShaderStage_Compute;
    entries[2].storageTexture.access        = WGPUStorageTextureAccess_WriteOnly;
    entries[2].storageTexture.format        = WGPUTextureFormat_RGBA16Float;
    entries[2].storageTexture.viewDimension = WGPUTextureViewDimension_2D;
    // 3: current depth
    entries[3].binding               = 3;
    entries[3].visibility            = WGPUShaderStage_Compute;
    entries[3].texture.sampleType    = WGPUTextureSampleType_Depth;
    entries[3].texture.viewDimension = WGPUTextureViewDimension_2D;
    // 4: prev depth read
    entries[4].binding               = 4;
    entries[4].visibility            = WGPUShaderStage_Compute;
    entries[4].texture.sampleType    = WGPUTextureSampleType_UnfilterableFloat;
    entries[4].texture.viewDimension = WGPUTextureViewDimension_2D;
    // 5: prev depth write
    entries[5].binding                      = 5;
    entries[5].visibility                   = WGPUShaderStage_Compute;
    entries[5].storageTexture.access        = WGPUStorageTextureAccess_WriteOnly;
    entries[5].storageTexture.format        = WGPUTextureFormat_R32Float;
    entries[5].storageTexture.viewDimension = WGPUTextureViewDimension_2D;
    // 6: params UBO
    entries[6].binding               = 6;
    entries[6].visibility            = WGPUShaderStage_Compute;
    entries[6].buffer.type           = WGPUBufferBindingType_Uniform;
    entries[6].buffer.minBindingSize = sizeof(TemporalParams);
    // 7: stable output copy
    entries[7].binding                      = 7;
    entries[7].visibility                   = WGPUShaderStage_Compute;
    entries[7].storageTexture.access        = WGPUStorageTextureAccess_WriteOnly;
    entries[7].storageTexture.format        = WGPUTextureFormat_RGBA16Float;
    entries[7].storageTexture.viewDimension = WGPUTextureViewDimension_2D;

    WGPUBindGroupLayoutDescriptor bglDesc{};
    bglDesc.entryCount = 8;
    bglDesc.entries    = entries;
    m_bgl = wgpuDeviceCreateBindGroupLayout(device, &bglDesc);

    WGPUPipelineLayoutDescriptor plDesc{};
    plDesc.bindGroupLayoutCount = 1;
    plDesc.bindGroupLayouts     = &m_bgl;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device, &plDesc);

    WGPUComputePipelineDescriptor pDesc{};
    pDesc.layout             = pl;
    pDesc.compute.module     = sm;
    pDesc.compute.entryPoint = {"cs_main", WGPU_STRLEN};
    m_pipeline = wgpuDeviceCreateComputePipeline(device, &pDesc);

    wgpuPipelineLayoutRelease(pl);
    wgpuShaderModuleRelease(sm);

    WGPUBufferDescriptor bd{};
    bd.size  = sizeof(TemporalParams);
    bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    m_ubo = wgpuDeviceCreateBuffer(device, &bd);
}

void AoTemporalPass::rebuild_textures(WGPUDevice device, uint32_t w, uint32_t h) {
    for (int i = 0; i < 2; ++i) {
        if (m_histView[i])      { wgpuTextureViewRelease(m_histView[i]);      m_histView[i]      = nullptr; }
        if (m_hist[i])          { wgpuTextureRelease(m_hist[i]);              m_hist[i]          = nullptr; }
        if (m_prevDepthView[i]) { wgpuTextureViewRelease(m_prevDepthView[i]); m_prevDepthView[i] = nullptr; }
        if (m_prevDepth[i])     { wgpuTextureRelease(m_prevDepth[i]);         m_prevDepth[i]     = nullptr; }
    }
    if (m_outView) { wgpuTextureViewRelease(m_outView); m_outView = nullptr; }
    if (m_out)     { wgpuTextureRelease(m_out);         m_out     = nullptr; }

    WGPUTextureDescriptor td{};
    td.usage         = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
    td.dimension     = WGPUTextureDimension_2D;
    td.size          = {w, h, 1};
    td.mipLevelCount = 1;
    td.sampleCount   = 1;

    td.format = WGPUTextureFormat_RGBA16Float;
    for (int i = 0; i < 2; ++i) {
        m_hist[i]     = wgpuDeviceCreateTexture(device, &td);
        m_histView[i] = wgpuTextureCreateView(m_hist[i], nullptr);
    }
    m_out     = wgpuDeviceCreateTexture(device, &td);
    m_outView = wgpuTextureCreateView(m_out, nullptr);
    td.format = WGPUTextureFormat_R32Float;
    for (int i = 0; i < 2; ++i) {
        m_prevDepth[i]     = wgpuDeviceCreateTexture(device, &td);
        m_prevDepthView[i] = wgpuTextureCreateView(m_prevDepth[i], nullptr);
    }

    m_width        = w;
    m_height       = h;
    m_resetPending = true;  // freshly created textures hold garbage history
}

void AoTemporalPass::rebuild_depth_view(WGPUTexture depthTex) {
    if (m_depthView) { wgpuTextureViewRelease(m_depthView); m_depthView = nullptr; }

    WGPUTextureViewDescriptor dvd{};
    dvd.format          = wgpuTextureGetFormat(depthTex);
    dvd.dimension       = WGPUTextureViewDimension_2D;
    dvd.baseMipLevel    = 0;
    dvd.mipLevelCount   = 1;
    dvd.baseArrayLayer  = 0;
    dvd.arrayLayerCount = 1;
    dvd.aspect          = WGPUTextureAspect_DepthOnly;
    m_depthView    = wgpuTextureCreateView(depthTex, &dvd);
    m_lastDepthTex = depthTex;
}

void AoTemporalPass::rebuild_bind_groups(WGPUDevice device, WGPUTextureView noisyView) {
    for (int i = 0; i < 2; ++i) {
        if (m_bindGroups[i]) { wgpuBindGroupRelease(m_bindGroups[i]); m_bindGroups[i] = nullptr; }
    }

    // Parity p reads hist[p]/prevDepth[p] and writes hist[1-p]/prevDepth[1-p].
    for (int p = 0; p < 2; ++p) {
        WGPUBindGroupEntry e[8] = {};
        e[0].binding = 0; e[0].textureView = noisyView;
        e[1].binding = 1; e[1].textureView = m_histView[p];
        e[2].binding = 2; e[2].textureView = m_histView[1 - p];
        e[3].binding = 3; e[3].textureView = m_depthView;
        e[4].binding = 4; e[4].textureView = m_prevDepthView[p];
        e[5].binding = 5; e[5].textureView = m_prevDepthView[1 - p];
        e[6].binding = 6; e[6].buffer      = m_ubo; e[6].size = sizeof(TemporalParams);
        e[7].binding = 7; e[7].textureView = m_outView;

        WGPUBindGroupDescriptor bgDesc{};
        bgDesc.layout     = m_bgl;
        bgDesc.entryCount = 8;
        bgDesc.entries    = e;
        m_bindGroups[p] = wgpuDeviceCreateBindGroup(device, &bgDesc);
    }

    m_lastNoisyView = noisyView;
}

WGPUTextureView AoTemporalPass::execute(WGPUDevice device, WGPUCommandEncoder encoder,
                                        WGPUTextureView noisyView, WGPUTexture depthTex,
                                        const GeometryCollector::CameraData& cam,
                                        float depthEps, float alphaMin) {
    if (!noisyView || !depthTex || !cam.valid) return nullptr;

    const uint32_t w = wgpuTextureGetWidth(depthTex);
    const uint32_t h = wgpuTextureGetHeight(depthTex);
    if (w == 0 || h == 0) return nullptr;

    ensure_pipeline(device);
    if (!m_pipeline) return nullptr;

    if (w != m_width || h != m_height)
        rebuild_textures(device, w, h);
    if (depthTex != m_lastDepthTex)
        rebuild_depth_view(depthTex);
    if (noisyView != m_lastNoisyView || !m_bindGroups[0])
        rebuild_bind_groups(device, noisyView);

    TemporalParams p{};
    if (!compute_inv_proj(cam, p.invProj))       return nullptr;
    if (!compute_view_to_world(cam, p.vtw))      return nullptr;
    float curViewProj[16];
    compute_view_proj(cam, curViewProj);
    // First frame (or after reset): reproject with the current matrices — zero
    // motion, history dropped via the reset flag anyway.
    std::memcpy(p.prevViewProj, m_prevValid ? m_prevViewProj : curViewProj,
                sizeof(p.prevViewProj));
    p.depthEps = depthEps;
    p.alphaMin = alphaMin;
    p.reset    = (m_resetPending || !m_prevValid) ? 1u : 0u;
    wgpuQueueWriteBuffer(aurora_get_queue(), m_ubo, 0, &p, sizeof(p));

    std::memcpy(m_prevViewProj, curViewProj, sizeof(m_prevViewProj));
    m_prevValid    = true;
    m_resetPending = false;

    const uint32_t gx = (w + 7) / 8;
    const uint32_t gy = (h + 7) / 8;
    const uint32_t parity = m_parity;
    m_parity ^= 1u;

    WGPUComputePassDescriptor passDesc{};
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, &passDesc);
    wgpuComputePassEncoderSetPipeline(pass, m_pipeline);
    wgpuComputePassEncoderSetBindGroup(pass, 0, m_bindGroups[parity], 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, gx, gy, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);

    return m_outView;
}

} // namespace dusk::rtao
