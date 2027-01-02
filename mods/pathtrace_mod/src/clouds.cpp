#include "clouds.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>

#include <webgpu/webgpu.h>

#include "air.hpp"
#include "d/actor/d_a_player.h"
#include "d/d_com_inf_game.h"
#include "d/d_kankyo.h"
#include "mods/service.hpp"
#include "renderer.hpp"

namespace pt {
namespace {

constexpr float kHigh = 11500.0f;  // their feet over the player's, on arrival

std::string g_stage;
float g_base = 0.0f;
float g_lastTime = -1.0f;
float g_lastHour = -1.0f;
std::array<double, 2> g_drift{};
bool g_shown = false;

std::mutex g_mutex;
std::string g_source;
bool g_newSource = false;
WGPURenderPipeline g_pipeline = nullptr;
WGPUBindGroupLayout g_layout = nullptr;
uint64_t g_key = 0;

// As in clouds.wgsl.
struct GpuSky {
    float worldFromProj[16];
    float eye[4];
};

struct Payload {
    GfxRange sky;
};

using Rgb = std::array<float, 3>;

Rgb linear(const float shown[3]) {
    return {std::pow(shown[0], 2.2f), std::pow(shown[1], 2.2f), std::pow(shown[2], 2.2f)};
}

Rgb linear(const GXColorS10& c) {
    const float shown[3]{std::clamp(c.r / 255.0f, 0.0f, 1.0f), std::clamp(c.g / 255.0f, 0.0f, 1.0f),
        std::clamp(c.b / 255.0f, 0.0f, 1.0f)};
    return linear(shown);
}

float luminance(const Rgb& c) {
    return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

void release_pipeline() {
    if (g_pipeline != nullptr) {
        wgpuRenderPipelineRelease(g_pipeline);
        wgpuBindGroupLayoutRelease(g_layout);
        g_pipeline = nullptr;
        g_layout = nullptr;
    }
}

bool ensure_pipeline(WGPUDevice device, const GfxRenderTargetLayout& layout) {
    std::lock_guard lock{g_mutex};
    if (g_pipeline != nullptr && g_key == layout.key && !g_newSource) {
        return true;
    }
    release_pipeline();
    g_newSource = false;
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = {g_source.data(), g_source.size()};
    WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    moduleDesc.nextInChain = &wgsl.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(device, &moduleDesc);
    if (module == nullptr) {
        return false;
    }
    WGPUBlendState blend = WGPU_BLEND_STATE_INIT;
    blend.color = {
        WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha, WGPUBlendFactor_OneMinusSrcAlpha};
    blend.alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_Zero, WGPUBlendFactor_One};
    WGPUColorTargetState targets[GFX_MAX_COLOR_ATTACHMENTS];
    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = module;
    fragment.entryPoint = {"fs_main", WGPU_STRLEN};
    fragment.targetCount =
        gfx_init_color_target_states(&layout, targets, &blend, WGPUColorWriteMask_All);
    fragment.targets = targets;
    WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
    depth.format = layout.depth_stencil_format;
    depth.depthWriteEnabled = WGPUOptionalBool_False;
    depth.depthCompare = WGPUCompareFunction_Always;
    WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    desc.label = {"Clouds", WGPU_STRLEN};
    desc.vertex.module = module;
    desc.vertex.entryPoint = {"vs_main", WGPU_STRLEN};
    desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    desc.depthStencil = &depth;
    desc.multisample.count = layout.sample_count;
    desc.fragment = &fragment;
    g_pipeline = wgpuDeviceCreateRenderPipeline(device, &desc);
    wgpuShaderModuleRelease(module);
    if (g_pipeline == nullptr) {
        return false;
    }
    g_layout = wgpuRenderPipelineGetBindGroupLayout(g_pipeline, 0);
    g_key = layout.key;
    return true;
}

}  // namespace

void fill_clouds(FrameData& frame) {
    FrameConstants& c = frame.constants;
    const float step = std::clamp(c.time - std::exchange(g_lastTime, c.time), 0.0f, 0.1f);
    const auto* player = static_cast<const daPy_py_c*>(dComIfGp_getPlayer(0));
    const char* stage = dComIfGp_getStartStageName();
    g_shown = c.clouds > 0.0f && player != nullptr && stage != nullptr && !g_env_light.hide_vrbox;
    if (!g_shown) {
        c.clouds = 0.0f;
        g_stage.clear();
        return;
    }
    const float hour = dComIfGs_getTime();
    if (g_stage != stage || std::abs(hour - g_lastHour) > 4.0f) {
        frame.freshClouds = true;
        if (g_stage != stage) {
            g_base = player->current.pos.y + kHigh;
        }
        g_stage = stage;
    }
    g_lastHour = hour;
    c.cloudBase = g_base;
    // The game has its grey days, and rain.
    const float grey = std::max(0.6f * std::clamp(g_env_light.mVrkumoStrength, 0.0f, 1.0f),
        0.85f * std::clamp(static_cast<float>(g_env_light.raincnt) / 200.0f, 0.0f, 1.0f));
    c.clouds += (1.0f - c.clouds) * grey;
    // Faster than real ones, so their shadows can be seen to move.
    g_drift[0] -= step * (160.0 + 14.0 * c.mistWind[0]);
    g_drift[1] -= step * (70.0 + 14.0 * c.mistWind[1]);
    c.cloudDrift[0] = static_cast<float>(g_drift[0]);
    c.cloudDrift[1] = static_cast<float>(g_drift[1]);

    // The game's own colors for its clouds say how bright they are at this hour, the sun which color its light has.
    const Rgb top = linear(g_env_light.vrbox_kumo_top_col);
    const Rgb foot = linear(g_env_light.vrbox_kumo_bottom_col);
    const Rgb sun{c.sunColor[0], c.sunColor[1], c.sunColor[2]};
    const float level = std::max(luminance(sun), 1e-4f);
    const Rgb up = linear(c.skyShown);
    const Rgb side = linear(c.horizonShown);
    for (int i = 0; i < 3; ++i) {
        const float hue = sun[i] / level;
        c.cloudSun[i] = 1.5f * luminance(top) * (0.45f * hue + 0.55f) * (0.5f + 0.5f * top[i] / std::max(luminance(top), 1e-4f));
        c.cloudAround[i] = 0.35f * up[i] + 0.3f * side[i] + 0.25f * foot[i];
    }
    const float around = luminance({c.cloudAround[0], c.cloudAround[1], c.cloudAround[2]});
    constexpr float kBlue[3]{0.72f, 0.88f, 1.5f};
    for (int i = 0; i < 3; ++i) {
        c.cloudAround[i] += (0.8f * around * kBlue[i] - c.cloudAround[i]) * 0.7f * c.dusk;
    }
    // Their rims catch the moon.
    constexpr float kMoon[3]{0.10f, 0.14f, 0.21f};
    constexpr float kDark[3]{0.010f, 0.016f, 0.032f};
    for (int i = 0; i < 3; ++i) {
        c.cloudSun[i] += (kMoon[i] - c.cloudSun[i]) * 0.8f * c.night;
        c.cloudAround[i] += (kDark[i] - c.cloudAround[i]) * 0.8f * c.night;
    }
    // From what the screen shows to light.
    const float shown = luminance(up) + luminance(side);
    const float light = luminance({c.skyColor[0], c.skyColor[1], c.skyColor[2]}) +
                        luminance({c.horizonColor[0], c.horizonColor[1], c.horizonColor[2]});
    c.cloudLight = shown > 1e-4f ? light / shown : 0.0f;
}

bool has_clouds() {
    return g_shown;
}

void push_clouds(
    const FrameData& frame, const GfxService* gfx, ModContext* ctx, GfxDrawTypeHandle type) {
    if (!g_shown) {
        return;
    }
    GpuSky sky{};
    std::memcpy(sky.worldFromProj, frame.constants.worldFromProj, sizeof(sky.worldFromProj));
    std::memcpy(sky.eye, frame.constants.eye, sizeof(frame.constants.eye));
    Payload payload{};
    if (gfx->push_uniform(ctx, &sky, sizeof(sky), &payload.sky) == MOD_OK) {
        gfx->push_draw(ctx, type, &payload, sizeof(payload));
    }
}

void draw_clouds(ModContext*, const GfxDrawContext* ctx, const void* data, size_t, void* user) {
    Payload payload;
    std::memcpy(&payload, data, sizeof(payload));
    WGPUTextureView view = static_cast<Renderer*>(user)->clouds();
    if (view == nullptr || !ensure_pipeline(ctx->device, ctx->layout)) {
        return;
    }
    WGPUBindGroupEntry entries[2]{WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
    entries[0].binding = 0;
    entries[0].buffer = ctx->uniform_buffer;
    entries[0].offset = payload.sky.offset;
    entries[0].size = sizeof(GpuSky);
    entries[1].binding = 1;
    entries[1].textureView = view;
    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.layout = g_layout;
    desc.entryCount = 2;
    desc.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(ctx->device, &desc);
    if (group == nullptr) {
        return;
    }
    wgpuRenderPassEncoderSetPipeline(ctx->pass, g_pipeline);
    wgpuRenderPassEncoderSetBindGroup(ctx->pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(ctx->pass, 3, 1, 0, 0);
    wgpuBindGroupRelease(group);
}

void set_cloud_shader(const std::string& source) {
    std::lock_guard lock{g_mutex};
    g_source = source;
    g_newSource = true;
}

void release_clouds() {
    std::lock_guard lock{g_mutex};
    release_pipeline();
    g_key = 0;
}

}  // namespace pt
