// Path traced lighting.
//
// The game still draws its opaque scene, but unlit: the color buffer becomes surface color. The
// same draw lists are turned into a ray tracing scene, and the lighting is path traced on the GPU
// through native D3D12 on the renderer's own device, denoised, multiplied back over the surface
// color and written into the frame before the translucent passes.
//
//   game thread    scene.cpp     draw lists -> FrameData
//   render worker  renderer.cpp  FrameData  -> lit image

#include "global.h"

#include "JSystem/J3DGraphAnimator/J3DModel.h"
#include "JSystem/J3DGraphBase/J3DDrawBuffer.h"
#include "JSystem/J3DGraphLoader/J3DModelLoader.h"
#include "JSystem/J3DU/J3DUClipper.h"
#include "JSystem/JParticle/JPABaseShape.h"
#include "JSystem/JParticle/JPAResource.h"
#include "d/actor/d_a_alink.h"
#include "d/d_camera.h"
#include "d/d_com_inf_game.h"
#include "d/d_kankyo.h"
#include "d/d_kankyo_wether.h"
#include "m_Do/m_Do_graphic.h"
#include "mods/service.hpp"
#include "mods/svc/camera.h"
#include "mods/svc/config.h"
#include "mods/svc/gfx.h"
#include "mods/svc/hook.h"
#include "mods/svc/hook.hpp"
#include "mods/svc/host.h"
#include "mods/svc/interp.h"
#include "mods/svc/log.h"
#include "mods/svc/resource.h"
#include "mods/svc/ui.h"

#include "air.hpp"
#include "clouds.hpp"
#include "windows.hpp"
#include "dev.hpp"
#include "fur.hpp"
#include "lawn.hpp"
#include "materials.hpp"
#include "particles.hpp"
#include "renderer.hpp"
#include "round.hpp"
#include "scene.hpp"
#include "translucents.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <dolphin/pad.h>
#include <filesystem>
#include <fmt/format.h>
#include <mutex>
#include <optional>
#include <webgpu/webgpu.h>

// Missing from d_kankyo.h.
void dKy_GXInitLightSpot(J3DLightInfo* light_p, f32 cutoff, u8 spot_type);

DEFINE_MOD();
IMPORT_SERVICE(LogService, svc_log);
IMPORT_SERVICE(ConfigService, svc_config);
IMPORT_SERVICE(ResourceService, svc_resource);
IMPORT_SERVICE(UiService, svc_ui);
IMPORT_SERVICE(GfxService, svc_gfx);
IMPORT_SERVICE(CameraService, svc_camera);
IMPORT_SERVICE(HookService, svc_hook);
IMPORT_SERVICE(InterpService, svc_interp);
IMPORT_SERVICE(HostService, svc_host);

namespace {

// Turning off the game's own shadows and its frustum culling: things behind the camera still block
// and bounce light.
DEFINE_HOOK(&dDlst_shadowControl_c::imageDraw, GameShadowImageDraw);
DEFINE_HOOK(&dDlst_shadowControl_c::draw, GameShadowDraw);
DEFINE_HOOK(&J3DDrawBuffer::entryImm, DrawBufferEntryImm);
DEFINE_HOOK(&dKankyo_vrkumo_Packet::draw, GameCloudDraw);
DEFINE_HOOK(&PADRead, PadRead);
DEFINE_HOOK(&dCamera_c::Run, CameraRun);
DEFINE_HOOK(&daAlink_c::create, LinkCreate);
DEFINE_HOOK(&mDoGph_gInf_c::bloom_c::draw, GlowDraw);
DEFINE_HOOK(&JPAResource::draw, ParticleDraw);
DEFINE_HOOK(&JPABaseShape::setGX, ParticleSetup);
DEFINE_HOOK(&J3DMatPacket::draw, MaterialDraw);
DEFINE_HOOK(&J3DModel::entry, ModelEntry);
DEFINE_HOOK(&J3DShape::drawFast, ShapeDraw);
DEFINE_HOOK(&J3DModelLoaderDataBase::load, ModelLoad);
DEFINE_HOOK(&J3DModelLoaderDataBase::loadBinaryDisplayList, ModelLoadLists);
DEFINE_HOOK(&J3DModel::setDeformData, ModelDeform);
DEFINE_HOOK(static_cast<int (J3DUClipper::*)(f32 const (*)[4], Vec, f32) const>(&J3DUClipper::clip),
    ClipperSphereClip);
DEFINE_HOOK(
    static_cast<int (J3DUClipper::*)(f32 const (*)[4], Vec*, Vec*) const>(&J3DUClipper::clip),
    ClipperBoxClip);

struct Option {
    const char* name;
    ConfigVarHandle var = 0;
};

struct Options {
    Option enabled{"effectEnabled"};
    Option quality{"quality"};
    Option bounces{"bounces"};
    Option samples{"samples"};
    Option denoise{"denoise"};
    Option dlss{"dlss"};
    Option sun{"sun"};
    Option sky{"sky"};
    Option look{"look"};
    Option realism{"realism"};
    Option exposure{"exposure"};
    Option autoExposure{"autoExposure"};
    Option reflections{"reflections"};
    Option materials{"materials"};
    Option fur{"fur"};
    Option grass{"grass"};
    Option clouds{"realClouds"};
    Option shafts{"shafts"};
    Option fog{"fog"};
    Option groundFog{"groundFog"};
    Option motes{"motes"};
    Option relief{"relief"};
    Option windowLight{"windowLight"};
    Option roundShapes{"roundShapes"};
    Option particles{"particles"};
    Option reuse{"reuse"};
    Option debugView{"debugView"};
};

struct Quality {
    uint32_t bounces;
    uint32_t samples;
    uint32_t bounceStride;  // see FrameData
    uint32_t filterPasses;
    uint32_t lightScale;
};

constexpr const char* kQualityNames[] = {"Low", "Medium", "High", "Ultra", "Custom"};
constexpr Quality kQualities[] = {
    {1, 1, 1, 4, 2}, {2, 2, 1, 4, 2}, {3, 1, 0, 5, 1}, {4, 1, 1, 5, 1}};
constexpr const char* kDlssNames[] = {"Off", "On", "On, at full resolution"};
constexpr int64_t kQualityHigh = 2;
constexpr const char* kLookNames[] = {"Original", "Semi-realistic"};
constexpr int64_t kQualityCustom = std::size(kQualities);

struct TracePayload {
    uint64_t frame;
    WGPUTexture color;
    WGPUTexture depth;
    WGPUTexture normal;
    WGPUTextureFormat colorFormat;
    uint32_t width;
    uint32_t height;
};
static_assert(sizeof(TracePayload) <= GFX_INLINE_DRAW_PAYLOAD_SIZE);

Options g_options;
pt::Renderer g_renderer;
bool g_ready = false;
bool g_unlit = false;
bool g_normalsAvailable = false;

GfxDeviceInfo g_deviceInfo = GFX_DEVICE_INFO_INIT;
GfxComputeTypeHandle g_traceType = 0;
GfxDrawTypeHandle g_compositeType = 0;
GfxDrawTypeHandle g_reflectionType = 0;
GfxDrawTypeHandle g_furType = 0;
GfxDrawTypeHandle g_lawnType = 0;
GfxDrawTypeHandle g_cloudType = 0;
GfxStageHookHandle g_sceneBeginHook = 0;
GfxStageHookHandle g_afterOpaqueHook = 0;
GfxStageHookHandle g_afterRefractionHook = 0;
UiWindowHandle g_controlsWindow = 0;

std::string g_compositeSource;

// Draws one of the renderer's images over the scene.
struct Composite {
    bool blend;
    WGPURenderPipeline pipeline = nullptr;
    WGPUBindGroupLayout layout = nullptr;
    uint64_t key = 0;

    void release() {
        if (pipeline != nullptr) {
            wgpuRenderPipelineRelease(pipeline);
            wgpuBindGroupLayoutRelease(layout);
            pipeline = nullptr;
            layout = nullptr;
        }
    }
};
Composite g_litComposite{false};
Composite g_reflectionComposite{true};

std::mutex g_pendingMutex;
std::deque<std::unique_ptr<pt::FrameData>> g_pending;
std::unique_ptr<pt::FrameData> g_building;
uint64_t g_frameId = 0;
CameraInfo g_previousCamera = CAMERA_INFO_INIT;
bool g_havePreviousCamera = false;
bool g_drawReflection = false;
pt::SceneStats g_stats;

bool get_bool(const Option& option, bool fallback) {
    bool value = fallback;
    if (option.var == 0 || svc_config->get_bool(mod_ctx, option.var, &value) != MOD_OK) {
        value = fallback;
    }
    long long number = value ? 1 : 0;
    pt::dev::override_option(option.name, number);
    return number != 0;
}

int64_t get_int(const Option& option, int64_t fallback, int64_t low, int64_t high) {
    int64_t value = fallback;
    if (option.var == 0 || svc_config->get_int(mod_ctx, option.var, &value) != MOD_OK) {
        value = fallback;
    }
    long long number = value;
    pt::dev::override_option(option.name, number);
    return std::clamp<int64_t>(number, low, high);
}

bool active() {
    return g_ready && g_normalsAvailable && get_bool(g_options.enabled, true);
}

bool load_text(const std::string& name, std::string& out) {
    if (pt::dev::load_shader(name, out)) {
        return true;
    }
    ResourceBuffer buffer = RESOURCE_BUFFER_INIT;
    if (svc_resource->load(mod_ctx, name.c_str(), &buffer) != MOD_OK) {
        return false;
    }
    out.assign(static_cast<const char*>(buffer.data), buffer.size);
    svc_resource->free(mod_ctx, &buffer);
    return true;
}

void load_materials() {
    std::string text;
    std::string error;
    if (load_text("materials.txt", text)) {
        pt::load_material_rules(text, error);
    } else {
        error = "materials.txt is missing";
    }
    if (load_text("air.txt", text)) {
        pt::load_air_rules(text, error);
    }
    if (load_text("windows.txt", text)) {
        pt::load_window_rules(text, error);
    }
    if (load_text("fur.txt", text)) {
        pt::load_fur_rules(text, error);
        pt::forget_fur();
    }
    if (load_text("fur.wgsl", text)) {
        pt::set_fur_shader(text);
    }
    if (load_text("grass.txt", text)) {
        pt::load_grass_rules(text, error);
    }
    if (load_text("lawn.wgsl", text)) {
        pt::set_lawn_shader(text);
    }
    if (load_text("clouds.wgsl", text)) {
        pt::set_cloud_shader(text);
    }
    if (!error.empty()) {
        svc_log->error(mod_ctx, error.c_str());
    }
}

// ---- lighting inputs ---------------------------------------------------------------------------

struct Color {
    float r, g, b;
};

Color to_linear(const GXColorS10& c, float scale) {
    const auto channel = [&](int v) {
        return std::pow(std::clamp(static_cast<float>(v) / 255.0f, 0.0f, 4.0f), 2.2f) * scale;
    };
    return {channel(c.r), channel(c.g), channel(c.b)};
}

Color shown(const GXColorS10& c) {
    const auto channel = [](int v) {
        return std::clamp(static_cast<float>(v) / 255.0f, 0.0f, 1.0f);
    };
    return {channel(c.r), channel(c.g), channel(c.b)};
}

void store(float out[3], const Color& c) {
    out[0] = c.r;
    out[1] = c.g;
    out[2] = c.b;
}

float wrap_daytime(float daytime) {
    if (!std::isfinite(daytime)) {
        return 180.0f;
    }
    const float wrapped = std::fmod(daytime, 360.0f);
    return wrapped < 0.0f ? wrapped + 360.0f : wrapped;
}

// The game never aims shadows lower than this (see dDlst_shadowReal_c): near the horizon every hill
// would shadow the whole world.
constexpr float kShadowHeight = 0.8f;

// Lifts a unit direction to at least the given height and keeps its heading.
void raise(const cXyz& d, float height, float out[3]) {
    const float flat = std::sqrt(d.x * d.x + d.z * d.z);
    const bool low = d.y < height;
    const float up = !low ? d.y : flat > 1e-4f ? height : 1.0f;
    const float scale = low && flat > 1e-4f ? std::sqrt(1.0f - height * height) / flat : 1.0f;
    out[0] = d.x * scale;
    out[1] = up;
    out[2] = d.z * scale;
}

// Same path as dScnKy_env_light_c::setSunpos, as a direction towards the light.
void sun_direction(float daytime, float shade[3], float shadow[3]) {
    daytime = wrap_daytime(daytime);
    float angle;
    if (daytime >= 90.0f && daytime <= 270.0f) {
        angle = (daytime - 90.0f) / 180.0f * 150.0f + 105.0f;
    } else {
        const float late = daytime < 90.0f ? daytime + 360.0f : daytime;
        angle = (late - 270.0f) / 180.0f * 210.0f + 255.0f;
        if (angle > 360.0f) {
            angle -= 360.0f;
        }
    }
    const float radians = angle * 3.14159265f / 180.0f;
    const float x = std::sin(radians) * 80000.0f;
    const float y = -std::cos(radians) * 80000.0f;
    const float z = std::cos(radians) * -48000.0f;
    const float length = std::sqrt(x * x + y * y + z * z);
    const cXyz d(x / length, y / length, z / length);
    // Never quite at the horizon, or the ground gets no light at all.
    raise(d, 0.08f, shade);
    raise(d, kShadowHeight, shadow);
}

// The game computes texture * 4 * (ambient + lights) on gamma-encoded values. This gives the linear
// light level that has the same effect.
Color game_light(int r, int g, int b, float scale) {
    const auto channel = [&](int v) {
        return std::pow(std::clamp(static_cast<float>(v), 0.0f, 255.0f) * 4.0f / 255.0f, 2.2f) *
               scale;
    };
    return {channel(r), channel(g), channel(b)};
}

float luminance(const Color& c) {
    return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
}

// Flames are a mild orange on screen, mixed with the ambient before the display curve. As separate
// linear light the same color turns deep orange, and without any blue pale floors turn yellow.
// Keeps the brightness and eases the hue.
Color flame_light(const GXColorS10& c) {
    const Color light = game_light(c.r, c.g, c.b, 0.5f);
    constexpr float kHue = 1.4f / 2.2f;
    const Color eased{std::pow(light.r, kHue), std::pow(light.g, kHue), std::pow(light.b, kHue)};
    const float scale = luminance(light) / std::max(luminance(eased), 1e-6f);
    constexpr float kWhite = 0.15f;
    const auto channel = [&](float v) {
        return v * scale * (1.0f - kWhite) + luminance(light) * kWhite;
    };
    return {channel(eased.r), channel(eased.g), channel(eased.b)};
}

// At sunset the game's sun is saturated orange, which is far brighter as linear light than its noon
// white. Holds back the excess and keeps the hue.
Color soften_sun(Color c) {
    constexpr float kKnee = 4.0f;
    constexpr float kExcess = 0.15f;
    const float peak = std::max({c.r, c.g, c.b});
    if (peak <= kKnee) {
        return c;
    }
    const float scale = (kKnee + (peak - kKnee) * kExcess) / peak;
    return {c.r * scale, c.g * scale, c.b * scale};
}

// See add_placed_light.
constexpr float kIndoorFillShadow = 350.0f;
constexpr float kOutdoorFillShadow = 5000.0f;
constexpr float kCameraLightShadow = 150.0f;  // for all lamps in twilight

void add_light(pt::FrameData& frame, const cXyz& pos, const Color& color, float halfDistance,
    float shadowRange) {
    if (luminance(color) < 1e-3f || !(halfDistance > 1.0f)) {
        return;
    }
    pt::Light light{};
    light.pos[0] = pos.x;
    light.pos[1] = pos.y;
    light.pos[2] = pos.z;
    light.halfDistance = halfDistance;
    store(light.color, color);
    light.shadowRange = shadowRange;
    light.cone[0] = 1.0f;
    frame.lights.push_back(light);
}

// Lights described the way the game hands them to GX. Many are invisible fill lights outside the
// walls or under the floor, so unless they are up in the open they only cast short shadows. Works
// on DUNGEON_LIGHT and BOSS_LIGHT, which share these members.
template <typename T>
void add_placed_light(pt::FrameData& frame, const T& light, const cXyz& pos, float scale) {
    // Distance at which GX halves the light, from GXInitLightDistAttn with brightness 0.99999.
    // Switched off lights have a reference distance of almost zero.
    float halfDistance = light.mRefDistance;
    switch (light.mDistAttenuation) {
    case GX_DA_STEEP:
        halfDistance *= 316.0f;
        break;
    case GX_DA_MEDIUM:
        halfDistance *= 447.0f;
        break;
    default:
        halfDistance *= 100000.0f;
        break;
    }
    const size_t before = frame.lights.size();
    add_light(frame, pos, game_light(light.mColor.r, light.mColor.g, light.mColor.b, scale),
        halfDistance,
        dKy_Outdoor_check() && pos.y > frame.constants.eye[1] ? kOutdoorFillShadow :
                                                                kIndoorFillShadow);
    if (frame.lights.size() > before) {
        // Same convention as dKy_lightdir_set.
        const float x = light.mAngleX * 3.14159265f / 180.0f;
        const float y = light.mAngleY * 3.14159265f / 180.0f;
        pt::Light& spot = frame.lights.back();
        spot.dir[0] = std::cos(x) * std::cos(y);
        spot.dir[1] = std::sin(x);
        spot.dir[2] = std::cos(x) * std::sin(y);
        J3DLightInfo info{};
        dKy_GXInitLightSpot(&info, light.mCutoffAngle, light.mAngleAttenuation);
        spot.cone[0] = info.mCosAtten.x;
        spot.cone[1] = info.mCosAtten.y;
        spot.cone[2] = info.mCosAtten.z;
    }
}

// The lamps the room's designers placed, from the given slot on.
void add_room_lights(
    pt::FrameData& frame, const dScnKy_env_light_c& env, float scale, int first = 0) {
    const int room = dComIfGp_roomControl_getStayNo();
    auto* data = room >= 0 ? dComIfGp_roomControl_getStatusRoomDt(room) : nullptr;
    if (data == nullptr || data->getLightVecInfo() == nullptr) {
        return;
    }
    const int count = std::min<int>(data->getLightVecInfoNum(), 6);
    for (int i = first; i < count; ++i) {
        add_placed_light(frame, env.dungeonlight[i], env.dungeonlight[i].mPosition, scale);
    }
}

// Twilight areas have no sun, only ambient and lights so far off that nothing casts a visible
// shadow. Part of the ambient moves into a soft light from where the game places Link's shadow
// light.
void add_twilight_key(pt::FrameData& frame, const Color& ambient, const Color& actorAmbient) {
    const fopAc_ac_c* player = dComIfGp_getPlayer(0);
    if (player == nullptr || !dKy_darkworld_check()) {
        return;
    }
    cXyz d = player->tevStr.mLightPosWorld - player->current.pos;
    const float length = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    // Indoors a lamp close by already casts the shadow.
    const bool outdoors = dKy_Outdoor_check();
    if (!(length > (outdoors ? 1.0f : 2000.0f))) {
        return;
    }
    d = d / length;
    pt::FrameConstants& c = frame.constants;
    // The light can be below the ground.
    raise(d, kShadowHeight, c.sunDir);
    raise(d, kShadowHeight, c.sunShadeDir);
    c.sunAngle = 0.05f;
    // The game never lets walls block this light. Most twilight areas are canyons, and the sewers
    // count as outdoors. Objects cast longer shadows, see OBJECT_SHADOW.
    c.sunRange = kIndoorFillShadow;
    // Outdoors flat ambient arrives twice, as the ambient term and as sky, so each gets less. Open
    // ground ends up a little brighter than in the game, and corners darker.
    const float kKeep = outdoors ? 0.33f : 0.5f;
    const float kKey = outdoors ? 0.93f : 1.43f;
    store(c.ambient, {ambient.r * kKeep, ambient.g * kKeep, ambient.b * kKeep});
    // Characters have to stay readable with their back to the key light.
    const float kActor = outdoors ? 1.5f : 0.5f;
    store(c.actorAmbient,
        {actorAmbient.r * kActor, actorAmbient.g * kActor, actorAmbient.b * kActor});
    store(c.skyColor, {ambient.r * kKeep, ambient.g * kKeep, ambient.b * kKeep});
    store(c.horizonColor, {ambient.r * kKeep, ambient.g * kKeep, ambient.b * kKeep});
    store(c.sunColor, {ambient.r * kKey, ambient.g * kKey, ambient.b * kKey});
    // One shadow per object, like in the game: where shadows of differently colored lamps part,
    // each would take on the color of the other lamp. None of these has a visible source.
    for (pt::Light& light : frame.lights) {
        light.sunShadow = 1.0f;
        light.shadowRange = kCameraLightShadow;
    }
}

// Takes back what makes the traced light follow the game rather than physics, by the Realism
// setting.
// The band of painted clouds around the horizon, while there are real ones. Only compared, never followed.
std::array<const J3DMaterial*, 2> g_paintedClouds{};

void find_painted_clouds() {
    g_paintedClouds = {};
    auto* model = pt::has_clouds() ? static_cast<J3DModelData*>(dComIfG_getStageRes("vrbox_kumo.bmd")) : nullptr;
    for (uint16_t i = 0; model != nullptr && i < std::min<size_t>(model->getMaterialNum(), g_paintedClouds.size()); ++i) {
        g_paintedClouds[i] = model->getMaterialNodePointer(i);
    }
}

void apply_realism(pt::FrameData& frame) {
    pt::FrameConstants& c = frame.constants;
    // The look needs deep shadows, but characters have to stand out in them.
    const bool look = get_int(g_options.look, 1, 0, 1) != 0;
    c.look = look ? 1.0f : 0.0f;
    const float wanted = static_cast<float>(get_int(g_options.realism, 0, 0, 100)) / 100.0f;
    const float amount = std::max(wanted, look ? 0.5f : 0.0f);
    const float actorAmount = std::max(wanted, look ? 0.3f : 0.0f);
    c.realism = amount;
    if (amount <= 0.0f) {
        return;
    }
    const auto mix = [&](float from, float to) { return from + (to - from) * amount; };
    // Shadows as long as the sun is low, but never so long that whole valleys have no sun.
    float length = 0.0f;
    const float low = look && pt::open_air() ? std::max(amount, 0.9f) : amount;
    for (int i = 0; i < 3; ++i) {
        c.sunDir[i] += (c.sunShadeDir[i] - c.sunDir[i]) * low;
        length += c.sunDir[i] * c.sunDir[i];
    }
    for (float& v : c.sunDir) {
        v /= std::sqrt(std::max(length, 1e-6f));
    }
    if (low > amount) {
        raise({c.sunDir[0], c.sunDir[1], c.sunDir[2]}, 0.4f, c.sunDir);
    }
    // Light from nowhere. Some has to stay, or rooms without lamps are black.
    // Under the open sky more of it is real: light that bounced more often than the rays do.
    // By the clock: the moon over Hyrule Field is as bright as a weak sun.
    const float hour = dComIfGs_getTime() / 15.0f;
    const float night = std::clamp(std::max(hour - 18.9f, 5.6f - hour) / 0.6f, 0.0f, 1.0f);
    const bool daylight = pt::open_air() && !dKy_darkworld_check() && night < 0.5f &&
                          luminance({c.sunColor[0], c.sunColor[1], c.sunColor[2]}) > 0.5f;
    // The deeper the shade next to the sun or the lamps, the more shape everything has.
    const float shade = look ? pt::air_shade() : 0.0f;
    const float kAmbient = daylight ? 0.45f / (1.0f + 1.2f * shade) : 0.3f / (1.0f + 0.5f * shade);
    const float kActor = daylight ? 0.7f : pt::open_air() ? 1.1f : 0.6f;
    if (look && pt::open_air() && !dKy_darkworld_check()) {
        for (int i = 0; i < 3; ++i) {
            c.sunColor[i] *= (1.0f + 0.3f * std::min(shade, 1.0f)) * pt::air_sun();
            c.skyColor[i] /= 1.0f + 0.8f * shade;
            c.horizonColor[i] /= 1.0f + 0.8f * shade;
        }
        if (daylight) {
            // The game's sun is a little pink at noon, which its green ambient makes up for. Without that much of it the
            // sun has to be warm by itself. A red evening stays one.
            const float high = std::max({c.sunColor[0], c.sunColor[1], c.sunColor[2]});
            const float low = std::min({c.sunColor[0], c.sunColor[1], c.sunColor[2]});
            const float pale = std::clamp((low / std::max(high, 1e-4f) - 0.25f) / 0.35f, 0.0f, 1.0f);
            const float level = luminance({c.sunColor[0], c.sunColor[1], c.sunColor[2]});
            constexpr float kWarm[3]{1.12f, 1.0f, 0.74f};
            // Low, it is gold more than red, and what it doesn't reach takes the blue of the sky overhead.
            constexpr float kGold[3]{1.42f, 0.93f, 0.38f};
            c.dusk = std::clamp((0.72f - c.sunShadeDir[1]) / 0.40f, 0.0f, 1.0f);
            for (int i = 0; i < 3; ++i) {
                c.sunColor[i] += (level * kWarm[i] - c.sunColor[i]) * 0.75f * pale;
                c.sunColor[i] += (level * kGold[i] - c.sunColor[i]) * 0.5f * (1.0f - pale);
            }
            // Shade shows the color of things, not that of the sky: leaves and walls around have lit it too.
            for (float* color : {c.skyColor, c.horizonColor}) {
                const float level = luminance({color[0], color[1], color[2]});
                for (int i = 0; i < 3; ++i) {
                    color[i] += (level - color[i]) * 0.55f;
                }
            }
            constexpr float kBlue[3]{0.62f, 0.90f, 1.62f};
            for (float* color : {c.skyColor, c.horizonColor, c.ambient, c.actorAmbient}) {
                const float level = luminance({color[0], color[1], color[2]});
                for (int i = 0; i < 3; ++i) {
                    color[i] += (level * kBlue[i] - color[i]) * 0.75f * c.dusk;
                }
            }
        }
    }
    if (look && pt::open_air() && !dKy_darkworld_check()) {
        // Moonlight is blue to the eye, whatever it falls on. Lamps stand out against it.
        c.night = night;
        constexpr float kMoon[3]{0.55f, 0.95f, 1.75f};
        for (float* color : {c.sunColor, c.skyColor, c.horizonColor, c.ambient, c.actorAmbient}) {
            const float level = luminance({color[0], color[1], color[2]});
            const float much = color == c.actorAmbient ? 0.4f : 0.75f;
            for (int i = 0; i < 3; ++i) {
                color[i] += (level * kMoon[i] - color[i]) * much * c.night;
            }
        }
        c.lift *= 1.0f - 0.4f * c.night;
    }
    for (int i = 0; i < 3; ++i) {
        // Against the light characters are dark, but not black.
        c.actorAmbient[i] += (c.ambient[i] * kActor - c.actorAmbient[i]) * actorAmount;
        c.ambient[i] *= mix(1.0f, kAmbient);
    }
    if (look && !dKy_darkworld_check()) {
        // Dark rooms stay dark, but what stands in them can be made out.
        const float least = 0.03f * pt::air_fill();
        const float level = luminance({c.ambient[0], c.ambient[1], c.ambient[2]});
        if (level < least) {
            constexpr float kCool[3]{0.92f, 1.0f, 1.16f};
            for (int i = 0; i < 3; ++i) {
                const float more = (least - level) * kCool[i];
                c.ambient[i] += more;
                c.actorAmbient[i] += more;
            }
        }
    }
    // Real lamps light everything around them. The invisible ones stay close to what the artists wanted.
    const float before = c.roomLight;
    c.roomLight = mix(c.roomLight, 1.0f);
    c.roomFill = before < c.roomLight ? (before + 0.25f * (c.roomLight - before)) / c.roomLight : 1.0f;
    // Characters keep more of these than the room does: they are what the lights are for.
    const float hidden = look ? pt::air_hidden() : 1.0f;
    c.roomFill *= std::sqrt(hidden);
    for (pt::Light& light : frame.lights) {
        // Lamps without a visible source cast short shadows.
        const bool seen = light.shadowRange >= 1e5f;
        float scale = seen ? 1.5f + 0.5f * shade : (0.5f - 0.15f * std::min(shade, 1.0f)) * std::sqrt(hidden);
        if (seen && look) {
            // Fires lead: they reach further, and are never still.
            const float own = light.pos[0] * 0.013f + light.pos[2] * 0.017f;
            const float flicker = 0.055f * std::sin(c.time * 11.3f + own) + 0.045f * std::sin(c.time * 23.7f + 2.1f * own) +
                                  0.05f * std::sin(c.time * 4.9f + 3.7f * own);
            scale *= 1.9f * pt::air_lamps() * (1.0f + flicker);
            light.halfDistance *= 1.45f;
        }
        for (float& v : light.color) {
            v *= mix(1.0f, scale);
        }
    }
}

// The dev file can make it wet without waiting for rain.
void override_wetness(pt::FrameConstants& c) {
    long long percent = -1;
    pt::dev::override_option("wetness", percent);
    if (percent >= 0) {
        c.wetness = static_cast<float>(percent) / 100.0f;
    }
}

void fill_lighting(pt::FrameData& frame) {
    pt::FrameConstants& c = frame.constants;
    dScnKy_env_light_c* env = dKy_getEnvlight();
    if (env == nullptr) {
        return;
    }
    const float sunScale = static_cast<float>(get_int(g_options.sun, 100, 0, 400)) / 100.0f;
    const float skyScale = static_cast<float>(get_int(g_options.sky, 100, 0, 400)) / 100.0f;

    const GXColorS10& roomAmb = env->bg_amb_col[0];
    const GXColorS10& actorAmb = env->actor_amb_col;
    const Color ambient = game_light(roomAmb.r, roomAmb.g, roomAmb.b, skyScale);
    const Color actorAmbient = game_light(actorAmb.r, actorAmb.g, actorAmb.b, skyScale);
    store(c.ambient, ambient);
    store(c.actorAmbient, actorAmbient);
    c.roomLight = std::pow(std::max(env->bg_light_influence, 0.0f), 2.2f);
    c.roomFill = 1.0f;
    c.sunAngle = 0.012f;
    c.sunRange = 3e6f;
    c.sunDir[1] = 1.0f;
    c.sunShadeDir[1] = 1.0f;

    if (dKy_SunMoon_Light_Check() == TRUE) {
        // Outdoors the first two room light colors follow the time of day as sun and moon.
        const float daytime = dComIfGs_getTime();
        const GXColor& sunColor = env->dungeonlight[0].mColor;
        const GXColor& moonColor = env->dungeonlight[1].mColor;
        const Color sun = game_light(sunColor.r, sunColor.g, sunColor.b, sunScale);
        const Color moon = game_light(moonColor.r, moonColor.g, moonColor.b, sunScale);
        const bool day = luminance(sun) >= luminance(moon);
        sun_direction(day ? daytime : daytime + 180.0f, c.sunShadeDir, c.sunDir);
        const Color key = soften_sun(day ? sun : moon);
        store(c.sunColor, key);
        if (!dKy_darkworld_check() && dKy_Outdoor_check()) {
            c.wetness = std::clamp(static_cast<float>(env->raincnt) / 120.0f, 0.0f, 1.0f);
        }
        c.sunBeams = !dKy_darkworld_check() && luminance(key) > 0.0f;
        // The game's sun shines through everything, so tunnels have next to no ambient of their
        // own. This stands in for the bounces that would carry daylight in, which also wash out
        // the red of a sunset.
        constexpr float kFill = 0.08f;
        constexpr float kHue = 0.4f;
        const float grey = luminance(key) * (1.0f - kHue);
        const Color fill{(key.r * kHue + grey) * kFill, (key.g * kHue + grey) * kFill,
            (key.b * kHue + grey) * kFill};
        store(c.ambient, {ambient.r + fill.r, ambient.g + fill.g, ambient.b + fill.b});
        store(c.actorAmbient,
            {actorAmbient.r + fill.r, actorAmbient.g + fill.g, actorAmbient.b + fill.b});
        store(c.skyColor, to_linear(env->vrbox_sky_col, skyScale));
        store(c.horizonColor, to_linear(env->vrbox_kasumi_outer_col, skyScale));
        // Sun and moon take the first two slots. The rest are a far off glow that also lights
        // caves.
        const size_t before = frame.lights.size();
        add_room_lights(frame, *env, sunScale, 2);
        for (size_t i = before; i < frame.lights.size(); ++i) {
            frame.lights[i].shadowRange = kIndoorFillShadow;
        }
    } else {
        // Rays that leave a room through a gap see its ambient color.
        store(c.skyColor, ambient);
        store(c.horizonColor, ambient);
        add_room_lights(frame, *env, sunScale);
        add_twilight_key(frame, ambient, actorAmbient);
    }
    // Lights registered by actors for this frame: bosses, lanterns, and the ones that follow the
    // camera in twilight.
    for (int i = 0; i < 6; ++i) {
        const BOSS_LIGHT& light = env->field_0x0c18[i];
        if (light.field_0x26 == 1) {
            const size_t before = frame.lights.size();
            add_placed_light(frame, light, light.mPos, sunScale);
            // These alpha values mark the light that hangs above the camera in twilight. Roofs
            // would always block it. It has no visible source and is often the brightest, so
            // objects cast its shadow along with that of the key light: straight down it would
            // fill that one up.
            if (frame.lights.size() > before && (light.mColor.a == 253 || light.mColor.a == 254)) {
                const bool key = dKy_darkworld_check() &&
                                 luminance({c.sunColor[0], c.sunColor[1], c.sunColor[2]}) > 0.0f;
                frame.lights.back().shadowRange = kCameraLightShadow;
                frame.lights.back().sunShadow = key ? 1.0f : 0.0f;
            }
        }
    }

    const auto add_influence = [&](const LIGHT_INFLUENCE* light) {
        // Zero power marks a light that is off; huge ones are placeholders.
        if (light != nullptr && light->mPow > 1.0f && light->mPow < 50000.0f) {
            add_light(
                frame, light->mPosition, flame_light(light->mColor), light->mPow * 0.5f, 1e6f);
        }
    };
    for (const LIGHT_INFLUENCE* light : env->pointlight) {
        add_influence(light);
    }
    for (const LIGHT_INFLUENCE* light : env->efplight) {
        add_influence(light);
    }
    // Only lamps with a source in the room glow, see shafts.hlsl.
    if (c.sunBeams != 0 || std::ranges::any_of(frame.lights,
                               [](const pt::Light& light) { return light.shadowRange >= 1e5f; }))
    {
        c.shafts = static_cast<float>(get_int(g_options.shafts, 100, 0, 400)) / 100.0f;
    }

    c.fog = static_cast<float>(get_int(g_options.fog, 100, 0, 400)) / 100.0f;
    if (dKy_darkworld_check()) {
        c.fog *= 0.3f;  // has a glow of its own
    } else if (dKy_Outdoor_check()) {
        // Mornings, evenings and rain are misty.
        const float time = dComIfGs_getTime();  // 15 per hour
        const auto near_hour = [&](float hour) {
            const float away = (time / 15.0f - hour) / 1.8f;
            return std::exp(-away * away);
        };
        c.fog *= 1.0f + 0.6f * near_hour(6.5f) + 0.5f * near_hour(18.5f) + 0.8f * c.wetness;
    }

    c.fogColor[0] = std::clamp(env->fog_col.r / 255.0f, 0.0f, 1.0f);
    c.fogColor[1] = std::clamp(env->fog_col.g / 255.0f, 0.0f, 1.0f);
    c.fogColor[2] = std::clamp(env->fog_col.b / 255.0f, 0.0f, 1.0f);
    // What reflections show where they miss everything.
    if (dKy_Outdoor_check()) {
        store(c.skyShown, shown(env->vrbox_sky_col));
        store(c.horizonShown, shown(env->vrbox_kasumi_outer_col));
    } else {
        std::memcpy(c.skyShown, c.fogColor, sizeof(c.skyShown));
        std::memcpy(c.horizonShown, c.fogColor, sizeof(c.horizonShown));
    }
    c.fogStart = env->mFogNear;
    c.fogEnd = env->mFogFar;
}

void fill_camera(pt::FrameData& frame, const CameraInfo& camera) {
    pt::FrameConstants& c = frame.constants;
    std::memcpy(c.worldFromProj, camera.world_from_proj, sizeof(c.worldFromProj));
    std::memcpy(c.projFromWorld, camera.proj_from_world, sizeof(c.projFromWorld));
    std::memcpy(c.worldFromView, camera.world_from_view, sizeof(c.worldFromView));
    std::memcpy(c.eye, camera.eye, sizeof(c.eye));
    c.nearPlane = camera.near_plane;
    if (g_havePreviousCamera) {
        std::memcpy(
            c.prevProjFromWorld, g_previousCamera.proj_from_world, sizeof(c.prevProjFromWorld));
        std::memcpy(c.prevEye, g_previousCamera.eye, sizeof(c.prevEye));
        c.historyValid = 1;
    }
    g_previousCamera = camera;
    g_havePreviousCamera = true;
}

// ---- render worker -----------------------------------------------------------------------------

void on_trace_encode(
    ModContext*, const GfxComputeContext* ctx, const void* payload, size_t, void*) {
    TracePayload data;
    std::memcpy(&data, payload, sizeof(data));
    g_renderer.encode_inputs(ctx->encoder, data.color, data.depth, data.normal, data.colorFormat,
        data.width, data.height);
}

void on_trace_native(ModContext*, const void* payload, size_t, void*) {
    TracePayload data;
    std::memcpy(&data, payload, sizeof(data));
    std::unique_ptr<pt::FrameData> frame;
    {
        std::lock_guard lock{g_pendingMutex};
        std::vector<std::unique_ptr<pt::FrameData>> skipped;
        while (!g_pending.empty() && g_pending.front()->id <= data.frame) {
            if (frame != nullptr) {
                skipped.push_back(std::move(frame));
            }
            frame = std::move(g_pending.front());
            g_pending.pop_front();
        }
        // Dropped frames may carry the only copy of a mesh or texture.
        for (const auto& old : skipped) {
            const auto take = [](auto& to, auto& from) {
                to.insert(to.begin(), std::make_move_iterator(from.begin()),
                    std::make_move_iterator(from.end()));
            };
            take(frame->meshes, old->meshes);
            take(frame->textures, old->textures);
            take(frame->removedMeshes, old->removedMeshes);
            take(frame->removedTextures, old->removedTextures);
        }
    }
    if (frame != nullptr) {
        g_renderer.render(*frame);
    }
}

bool ensure_composite_pipeline(Composite& composite, const GfxRenderTargetLayout& layout) {
    if (composite.pipeline != nullptr && composite.key == layout.key) {
        return true;
    }
    composite.release();
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = {g_compositeSource.data(), g_compositeSource.size()};
    WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    moduleDesc.nextInChain = &wgsl.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(g_deviceInfo.device, &moduleDesc);
    if (module == nullptr) {
        return false;
    }
    WGPUColorTargetState targets[GFX_MAX_COLOR_ATTACHMENTS];
    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = module;
    WGPUBlendState blend = WGPU_BLEND_STATE_INIT;
    blend.color = {
        WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha, WGPUBlendFactor_OneMinusSrcAlpha};
    blend.alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_Zero, WGPUBlendFactor_One};
    fragment.entryPoint = {composite.blend ? "fs_blend" : "fs_main", WGPU_STRLEN};
    fragment.targetCount = gfx_init_color_target_states(
        &layout, targets, composite.blend ? &blend : nullptr, WGPUColorWriteMask_All);
    fragment.targets = targets;
    WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
    depth.format = layout.depth_stencil_format;
    depth.depthWriteEnabled = WGPUOptionalBool_False;
    depth.depthCompare = WGPUCompareFunction_Always;
    WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    desc.label = {"Path tracing composite", WGPU_STRLEN};
    desc.vertex.module = module;
    desc.vertex.entryPoint = {"vs_main", WGPU_STRLEN};
    desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    desc.depthStencil = &depth;
    desc.multisample.count = layout.sample_count;
    desc.fragment = &fragment;
    composite.pipeline = wgpuDeviceCreateRenderPipeline(g_deviceInfo.device, &desc);
    wgpuShaderModuleRelease(module);
    if (composite.pipeline == nullptr) {
        return false;
    }
    composite.layout = wgpuRenderPipelineGetBindGroupLayout(composite.pipeline, 0);
    composite.key = layout.key;
    return true;
}

void on_composite(ModContext*, const GfxDrawContext* ctx, const void*, size_t, void* userData) {
    Composite& composite = *static_cast<Composite*>(userData);
    WGPUTextureView view = composite.blend ? g_renderer.reflection() : g_renderer.output();
    if (view == nullptr || !ensure_composite_pipeline(composite, ctx->layout)) {
        return;
    }
    WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
    entry.binding = 0;
    entry.textureView = view;
    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.layout = composite.layout;
    desc.entryCount = 1;
    desc.entries = &entry;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(ctx->device, &desc);
    if (group == nullptr) {
        return;
    }
    wgpuRenderPassEncoderSetPipeline(ctx->pass, composite.pipeline);
    wgpuRenderPassEncoderSetBindGroup(ctx->pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(ctx->pass, 3, 1, 0, 0);
    wgpuBindGroupRelease(group);
}

// ---- game thread -------------------------------------------------------------------------------

// Where the mod may keep files, empty when there is no such place.
std::filesystem::path data_folder() {
    const char* folder = nullptr;
    if (svc_host->data_dir(mod_ctx, &folder) != MOD_OK || folder == nullptr) {
        return {};
    }
    return reinterpret_cast<const char8_t*>(folder);
}

void log_stats() {
    const pt::RendererStats gpu = g_renderer.stats();
    if (pt::dev::enabled() && g_building != nullptr) {
        const pt::FrameConstants& c = g_building->constants;
        long long dump = 0;
        pt::dev::override_option("dump", dump);
        if (dump != 0) {
            pt::describe_particles(
                [](const std::string& line) { svc_log->info(mod_ctx, line.c_str()); });
            pt::describe_translucents(
                [](const std::string& line) { svc_log->info(mod_ctx, line.c_str()); });
            long long textures = 0;
            pt::dev::override_option("dumpTextures", textures);
            const std::filesystem::path folder =
                textures != 0 ? data_folder() / "textures" : std::filesystem::path{};
            pt::dump_scene(c.eye, folder,
                [](const std::string& line) { svc_log->info(mod_ctx, line.c_str()); });
        }
        svc_log->info(
            mod_ctx, fmt::format("sun {:.2f},{:.2f},{:.2f} sky {:.2f},{:.2f},{:.2f} ambient "
                                 "{:.2f},{:.2f},{:.2f} eye {:.0f},{:.0f},{:.0f} room {:.2f},{:.2f}",
                         c.sunColor[0], c.sunColor[1], c.sunColor[2], c.skyColor[0], c.skyColor[1],
                         c.skyColor[2], c.ambient[0], c.ambient[1], c.ambient[2], c.eye[0],
                         c.eye[1], c.eye[2], c.roomLight, c.roomFill)
                         .c_str());
        if (const fopAc_ac_c* player = dComIfGp_getPlayer(0)) {
            const cXyz d = player->tevStr.mLightPosWorld - player->current.pos;
            svc_log->info(mod_ctx,
                fmt::format(
                    "player shadow light at {:.0f},{:.0f},{:.0f} from the player, traced from "
                    "{:.2f},{:.2f},{:.2f}",
                    d.x, d.y, d.z, c.sunDir[0], c.sunDir[1], c.sunDir[2])
                    .c_str());
        }
        for (const pt::Light& light : g_building->lights) {
            svc_log->info(mod_ctx,
                fmt::format("  light {:.0f},{:.0f},{:.0f} color {:.2f},{:.2f},{:.2f} half {:.0f} "
                            "shadow {:.0f} cone {:.2f},{:.2f},{:.2f}",
                    light.pos[0], light.pos[1], light.pos[2], light.color[0], light.color[1],
                    light.color[2], light.halfDistance, light.shadowRange, light.cone[0],
                    light.cone[1], light.cone[2])
                    .c_str());
            if (light.halfWidth > 0.0f) {
                svc_log->info(mod_ctx,
                    fmt::format("  window {:.0f}x{:.0f} towards {:.2f},{:.2f},{:.2f}", 2.0f * light.halfWidth,
                        2.0f * light.halfHeight, light.dir[0], light.dir[1], light.dir[2])
                        .c_str());
            }
        }
    }
    svc_log->info(mod_ctx,
        fmt::format(
            "scene: {} models ({} skinned), {} plants, {} shapes, {} tris, {} lights, {} painted "
            "layers | skipped: {} billboard, {} cpu-skinned, {} other; {} morphed, {} unreadable "
            "lists | cache: {} "
            "meshes, {} textures | fur: {} strands, {} blades",
            g_stats.models, g_stats.skinned, g_stats.plants, g_stats.shapes, g_stats.triangles,
            g_building != nullptr ? g_building->lights.size() : 0, g_stats.decals,
            g_stats.skippedBillboards, g_stats.skippedCpuSkinned, g_stats.skippedOther,
            g_stats.morphed, g_stats.unreadableLists, g_stats.meshesCached, g_stats.texturesCached,
            g_stats.strands, g_stats.blades)
            .c_str());
    svc_log->info(mod_ctx,
        fmt::format("gpu: skin {:.2f} ms, build {:.2f} ms ({} structures), trace {:.2f} ms, "
                    "denoise {:.2f} ms at {}x{}",
            gpu.skinMs, gpu.buildMs, gpu.blasBuilds, gpu.traceMs, gpu.denoiseMs, gpu.width,
            gpu.height)
            .c_str());
    svc_log->info(
        mod_ctx, fmt::format("denoise: temporal {:.2f}, filter {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}, "
                             "resolve {:.2f}, reflect {:.2f}",
                     gpu.temporalMs, gpu.atrousMs[0], gpu.atrousMs[1], gpu.atrousMs[2],
                     gpu.atrousMs[3], gpu.atrousMs[4], gpu.resolveMs, gpu.reflectMs)
                     .c_str());
    if (const pt::RoundStats round = pt::take_round_stats(); round.trianglesBefore != 0) {
        svc_log->info(mod_ctx, fmt::format("rounded {} models: {} triangles became {}", round.models,
                                   round.trianglesBefore, round.trianglesAfter)
                                   .c_str());
    }
}

// Average time between frames, with the effect on or off.
void log_pace() {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point start = Clock::now();
    static int frames = 0;
    ++frames;
    const float seconds = std::chrono::duration<float>(Clock::now() - start).count();
    if (seconds >= 2.0f) {
        svc_log->info(mod_ctx, fmt::format("pace: {:.2f} ms per frame, effect {}",
                                   seconds * 1000.0f / frames, active() ? "on" : "off")
                                   .c_str());
        start = Clock::now();
        frames = 0;
    }
}

void on_scene_begin(ModContext*, const GfxStageContext* stage, void*) {
    g_building.reset();
    g_drawReflection = false;
    pt::forget_ground_layers();
    if (pt::dev::enabled()) {
        log_pace();
    }
    if (pt::dev::poll()) {
        g_renderer.request_shader_reload();
        load_materials();
    }
    if (!active() || stage == nullptr || stage->game_view == nullptr) {
        g_havePreviousCamera = false;
        return;
    }
    CameraInfo camera = CAMERA_INFO_INIT;
    if (svc_camera->get_camera(mod_ctx, stage->game_view, &camera) != MOD_OK) {
        g_havePreviousCamera = false;
        return;
    }

    auto frame = std::make_unique<pt::FrameData>();
    frame->id = ++g_frameId;
    pt::FrameConstants& c = frame->constants;
    c.frame = static_cast<uint32_t>(g_frameId);
    static const auto start = std::chrono::steady_clock::now();
    c.time = std::fmod(
        std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count(), 3600.0f);
    const int64_t quality = get_int(g_options.quality, kQualityHigh, 0, kQualityCustom);
    if (quality == kQualityCustom) {
        c.bounces = static_cast<uint32_t>(get_int(g_options.bounces, 2, 0, 8));
        c.samples = static_cast<uint32_t>(get_int(g_options.samples, 1, 1, 64));
    } else {
        const Quality& preset = kQualities[quality];
        c.bounces = preset.bounces;
        c.samples = preset.samples;
        frame->bounceStride = preset.bounceStride;
        frame->filterPasses = preset.filterPasses;
        frame->lightScale = preset.lightScale;
    }
    c.denoise = get_bool(g_options.denoise, true) ? 1 : 0;
    const int64_t dlss = get_int(g_options.dlss, 1, 0, 2);
    if (dlss != 0 && c.denoise != 0 && g_renderer.has_dlss()) {
        long long mode = pt::DlssLight;
        pt::dev::override_option("dlssMode", mode);
        frame->dlss = static_cast<uint32_t>(mode);
        frame->lightScale = dlss == 1 ? 2 : 1;
        frame->bounceStride = 1;  // it can't use pixels left out
    }
    c.exposure = static_cast<float>(get_int(g_options.exposure, 100, 10, 1000)) / 100.0f;
    c.autoExposure = !get_bool(g_options.autoExposure, true) ? 0 : (dKy_darkworld_check() ? 2 : 1);
    c.debugView = static_cast<uint32_t>(get_int(g_options.debugView, 0, 0, 13));
    fill_camera(*frame, camera);
    fill_lighting(*frame);
    pt::fill_air(c, static_cast<float>(get_int(g_options.groundFog, 100, 0, 300)) / 100.0f,
        static_cast<float>(get_int(g_options.motes, 100, 0, 300)) / 100.0f);
    c.gloss = get_bool(g_options.reflections, true) ? 1 : 0;
    c.relief = get_bool(g_options.materials, true) ?
                   static_cast<float>(get_int(g_options.relief, 100, 0, 300)) / 50.0f :
                   0.0f;
    c.reuse = get_bool(g_options.reuse, true) ? 1 : 0;
    apply_realism(*frame);
    override_wetness(c);
    if (!get_bool(g_options.clouds, true)) {
        c.clouds = 0.0f;
    }
    pt::fill_clouds(*frame);
    find_painted_clouds();
    pt::push_clouds(*frame, svc_gfx, mod_ctx, g_cloudType);
    // For measuring: how good is the light when nothing is remembered?
    long long history = 1;
    pt::dev::override_option("history", history);
    c.historyValid = history != 0 ? c.historyValid : 0;
    g_stats = {};
    pt::use_materials(get_bool(g_options.materials, true));
    pt::use_fur(get_bool(g_options.fur, true));
    pt::use_lawn(pt::begin_lawn(static_cast<float>(get_int(g_options.grass, 100, 0, 100)) / 100.0f));
    pt::capture_scene(*frame, g_stats);
    auto daylight = pt::air_window_light();
    for (float& v : daylight) {
        v *= static_cast<float>(get_int(g_options.windowLight, 100, 0, 300)) / 100.0f;
    }
    pt::finish_windows(*frame, daylight);
    frame->hasWater = frame->hasWater && get_bool(g_options.reflections, true);
    c.hasWater = frame->hasWater ? 1 : 0;
    if (get_bool(g_options.particles, true)) {
        pt::take_particle_probes(frame->probes);
        for (const auto& probe : g_renderer.take_probes()) {
            pt::light_particles(probe.key, {probe.color[0], probe.color[1], probe.color[2]});
            pt::light_translucent(probe.key, probe.color);
        }
        pt::capture_translucents(*frame);
    } else {
        pt::clear_translucents();
    }
    g_building = std::move(frame);

    // From here to the end of the opaque passes the game draws surface color only.
    g_unlit = svc_gfx->set_unlit(mod_ctx, true) == MOD_OK;
}

void on_scene_after_opaque(ModContext*, const GfxStageContext*, void*) {
    if (g_unlit) {
        pt::draw_ground_layers();
        if (g_building != nullptr && g_normalsAvailable) {
            g_stats.strands = pt::push_fur(*g_building, svc_gfx, mod_ctx, g_furType);
            g_stats.blades = pt::push_lawn(*g_building, svc_gfx, mod_ctx, g_lawnType);
        }
        svc_gfx->set_unlit(mod_ctx, false);
        g_unlit = false;
    }
    if (!g_ready || !get_bool(g_options.enabled, true)) {
        return;
    }

    GfxResolveDesc desc = GFX_RESOLVE_DESC_INIT;
    desc.color = true;
    desc.depth = true;
    desc.normal = true;
    GfxResolvedTargets resolved = GFX_RESOLVED_TARGETS_INIT;
    const bool ok = svc_gfx->resolve_pass(mod_ctx, &desc, &resolved) == MOD_OK;
    // The first request turns the normal buffer on for the next frame.
    g_normalsAvailable = ok && resolved.colorTexture != nullptr &&
                         resolved.depthTexture != nullptr && resolved.normalTexture != nullptr;
    if (!g_normalsAvailable || g_building == nullptr) {
        g_building.reset();
        return;
    }

    pt::capture_hand_drawn(*g_building, g_stats);
    if (g_frameId == 30 || g_frameId % (pt::dev::enabled() ? 120 : 1800) == 0) {
        log_stats();
    }
    const bool hasWater = g_building->hasWater;
    const TracePayload payload{g_building->id, resolved.colorTexture, resolved.depthTexture,
        resolved.normalTexture, resolved.color_format, resolved.width, resolved.height};
    {
        std::lock_guard lock{g_pendingMutex};
        g_pending.push_back(std::move(g_building));
    }
    if (svc_gfx->push_compute(mod_ctx, g_traceType, &payload, sizeof(payload)) == MOD_OK) {
        svc_gfx->push_draw(mod_ctx, g_compositeType, nullptr, 0);
        g_drawReflection = hasWater;
    }
}

void on_scene_after_refraction(ModContext*, const GfxStageContext*, void*) {
    if (std::exchange(g_drawReflection, false)) {
        svc_gfx->push_draw(mod_ctx, g_reflectionType, nullptr, 0);
    }
}

HookAction on_game_shadow_pre(ModContext*, void*, void*, void*) {
    return active() ? HOOK_SKIP_ORIGINAL : HOOK_CONTINUE;
}

HookAction on_game_clouds_pre(ModContext*, void*, void*, void*) {
    return active() && pt::has_clouds() ? HOOK_SKIP_ORIGINAL : HOOK_CONTINUE;
}

void on_entry_imm_post(ModContext*, void* args, void*, void*) {
    if (active()) {
        pt::record_hand_drawn(mods::arg<J3DPacket*>(args, 1));
    }
}

void on_model_entry_post(ModContext*, void* args, void*, void*) {
    if (active()) {
        pt::model_entered(mods::arg<J3DModel*>(args, 0));
    }
}

HookAction on_particle_draw_pre(ModContext*, void* args, void*, void*) {
    if (active() && get_bool(g_options.particles, true)) {
        pt::begin_particles(mods::arg<JPAResource*>(args, 0), mods::arg<JPABaseEmitter*>(args, 2));
    }
    return HOOK_CONTINUE;
}

// The first thing a draw does, once the colors for this moment are known.
HookAction on_particle_setup_pre(ModContext*, void*, void*, void*) {
    pt::tint_particles();
    return HOOK_CONTINUE;
}

void on_particle_draw_post(ModContext*, void*, void*, void*) {
    pt::end_particles();
}

HookAction on_material_draw_pre(ModContext*, void* args, void*, void*) {
    auto* packet = mods::arg<J3DMatPacket*>(args, 0);
    if (pt::is_layer_drawn(packet) || pt::is_painted_haze(packet)) {
        return HOOK_SKIP_ORIGINAL;
    }
    if (packet->getMaterial() != nullptr && std::ranges::find(g_paintedClouds, packet->getMaterial()) != g_paintedClouds.end() && active()) {
        return HOOK_SKIP_ORIGINAL;
    }
    if (!g_unlit && active()) {
        pt::begin_translucent(packet);
    }
    return HOOK_CONTINUE;
}

// Inside that draw, once the material and the shape have set their own light.
HookAction on_shape_draw_pre(ModContext*, void*, void*, void*) {
    pt::tint_translucent();
    return HOOK_CONTINUE;
}

void on_material_draw_post(ModContext*, void*, void*, void*) {
    pt::end_translucent();
}

// The game lays a blurred copy of everything over the picture, which turns contrast into haze. With
// the semi-realistic look only bright things glow. Twilight lives from the haze and keeps it.
std::optional<mDoGph_gInf_c::bloom_c> g_glow;

HookAction on_glow_pre(ModContext*, void* args, void*, void*) {
    auto* glow = mods::arg<mDoGph_gInf_c::bloom_c*>(args, 0);
    if (active() && get_int(g_options.look, 1, 0, 1) != 0 && !dKy_darkworld_check()) {
        g_glow = *glow;
        glow->mPoint = static_cast<u8>(std::max<int>(glow->mPoint, 175));
        glow->mBlendColor.r = static_cast<u8>(glow->mBlendColor.r * 3 / 4);
        glow->mBlendColor.g = static_cast<u8>(glow->mBlendColor.g * 3 / 4);
        glow->mBlendColor.b = static_cast<u8>(glow->mBlendColor.b * 3 / 4);
        glow->mMonoColor.a = static_cast<u8>(glow->mMonoColor.a / 2);
    }
    return HOOK_CONTINUE;
}

void on_glow_post(ModContext*, void* args, void*, void*) {
    if (g_glow) {
        *mods::arg<mDoGph_gInf_c::bloom_c*>(args, 0) = *g_glow;
        g_glow.reset();
    }
}

void on_pad_read_post(ModContext*, void* args, void*, void*) {
    pt::dev::override_pad(mods::arg<PADStatus*>(args, 0));
}

void on_camera_run_post(ModContext*, void* args, void*, void*) {
    pt::dev::override_camera(mods::arg<dCamera_c*>(args, 0));
}

void on_model_load_post(ModContext*, void*, void* retval, void*) {
    if (retval != nullptr && get_bool(g_options.roundShapes, true)) {
        pt::round_model(*static_cast<J3DModelData**>(retval));
    }
}

// Faces in cutscenes move corner by corner.
HookAction on_model_deform_pre(ModContext*, void* args, void*, void*) {
    if (auto* model = mods::arg<J3DModel*>(args, 0);
        model != nullptr && mods::arg<J3DDeformData*>(args, 1) != nullptr)
    {
        pt::restore_model(model->getModelData());
    }
    return HOOK_CONTINUE;
}

HookAction on_link_create_pre(ModContext*, void*, void*, void*) {
    pt::dev::override_clothes();
    return HOOK_CONTINUE;
}

HookAction on_frustum_clip_pre(ModContext*, void*, void* retval, void*) {
    if (!active()) {
        return HOOK_CONTINUE;
    }
    if (retval != nullptr) {
        *static_cast<int*>(retval) = 0;
    }
    return HOOK_SKIP_ORIGINAL;
}

// ---- options -----------------------------------------------------------------------------------

void add_toggle(UiElementHandle pane, const char* label, const Option& option, const char* help) {
    UiControlDesc control = UI_CONTROL_DESC_INIT;
    control.kind = UI_CONTROL_TOGGLE;
    control.label = label;
    control.help_rml = help;
    control.binding = UI_BINDING_CONFIG_VAR;
    control.config_var = option.var;
    svc_ui->pane_add_control(mod_ctx, pane, &control, nullptr);
}

void add_number(UiElementHandle pane, const char* label, const Option& option, int64_t low,
    int64_t high, int64_t step, const char* suffix, const char* help) {
    UiControlDesc control = UI_CONTROL_DESC_INIT;
    control.kind = UI_CONTROL_NUMBER;
    control.label = label;
    control.help_rml = help;
    control.binding = UI_BINDING_CONFIG_VAR;
    control.config_var = option.var;
    control.min = low;
    control.max = high;
    control.step = step;
    control.suffix = suffix;
    svc_ui->pane_add_control(mod_ctx, pane, &control, nullptr);
}

template <size_t N>
void add_select(UiElementHandle pane, const char* label, const Option& option,
    const char* const (&names)[N], const char* help) {
    UiControlDesc control = UI_CONTROL_DESC_INIT;
    control.kind = UI_CONTROL_SELECT;
    control.label = label;
    control.help_rml = help;
    control.binding = UI_BINDING_CONFIG_VAR;
    control.config_var = option.var;
    control.options = names;
    control.option_count = N;
    svc_ui->pane_add_control(mod_ctx, pane, &control, nullptr);
}

ModResult build_controls_tab(
    ModContext*, UiWindowHandle, UiElementHandle left, UiElementHandle, void*, ModError*) {
    svc_ui->pane_add_section(mod_ctx, left, "Path Traced Lighting");
    add_toggle(
        left, "Enabled", g_options.enabled, "Switches between traced and original lighting.");
    add_select(left, "Quality", g_options.quality, kQualityNames,
        "Low and Medium calculate light at half the resolution, for slower graphics cards and "
        "large "
        "screens. Custom uses the bounces and samples below.");
    add_number(left, "Bounces", g_options.bounces, 0, 8, 1, nullptr,
        "With Custom quality: how many times light bounces between surfaces. 0 leaves direct light "
        "only.");
    add_number(left, "Samples", g_options.samples, 1, 16, 1, nullptr,
        "With Custom quality: light paths per pixel.");
    add_toggle(left, "Denoise", g_options.denoise, "Filters the noise out of the traced light.");
    if (g_renderer.has_dlss()) {
        add_select(left, "NVIDIA DLSS", g_options.dlss, kDlssNames,
            "Cleans up the light with DLSS Ray Reconstruction. On: traces at half the resolution and "
            "scales the light up. Full resolution is much slower.");
    }
    add_number(left, "Sun", g_options.sun, 0, 400, 10, "%", "Sun and moon brightness.");
    add_number(left, "Sky", g_options.sky, 0, 400, 10, "%", "Sky and room ambient brightness.");
    add_select(left, "Look", g_options.look, kLookNames,
        "Semi-realistic: deeper shadows, light from where it is seen to come from, cool darks against "
        "warm brights, and glow around bright things only. Original keeps the soft mood of the game.");
    add_number(left, "Realism", g_options.realism, 0, 100, 10, "%",
        "0 keeps the mood of the original: readable characters, soft light without a source, "
        "shadows "
        "that never get too long. 100 lets light behave as it would: long shadows at dusk, dark "
        "corners, strong flames.");
    add_number(left, "Exposure", g_options.exposure, 10, 1000, 10, "%", "Overall brightness.");
    add_toggle(left, "Eye Adaptation", g_options.autoExposure,
        "Brightens dark places and dims bright ones a little.");

    add_number(left, "Light Shafts", g_options.shafts, 0, 400, 10, "%",
        "Beams of sun and moon in the air, and a glow around lamps.");
    add_number(left, "Fog", g_options.fog, 0, 400, 10, "%",
        "Air that shows the light in it: sunbeams between leaves, halos around lamps, mist low over "
        "the ground. Thicker in the morning, in the evening and in rain.");
    add_number(left, "Depth of Stone", g_options.relief, 0, 300, 10, "%",
        "How deep joints and carvings of walls and floors are. Needs redrawn textures.");
    add_toggle(left, "Rounder Shapes", g_options.roundShapes,
        "Pots, pillars, arches and rocks lose their corners. Shows once an area loads.");
    add_number(left, "Window Light", g_options.windowLight, 0, 300, 10, "%",
        "Daylight that falls into rooms through windows. res/windows.txt says which, how bright and from "
        "which side, res/air.txt how much there is in an area.");
    add_number(left, "Dust and Embers", g_options.motes, 0, 300, 10, "%",
        "Small things adrift in the air. res/air.txt says what there is in which area.");
    add_number(left, "Ground Fog", g_options.groundFog, 0, 300, 10, "%",
        "Low fog in woods, dungeons and other damp places, which gets out of the way of whoever "
        "walks through it.");
    add_toggle(left, "Reuse Light Samples", g_options.reuse,
        "Pixels remember which lamps reached them and pick those more often. Less noise where "
        "walls block some of the lamps.");
    add_toggle(left, "Lit Particles and Glass", g_options.particles,
        "Smoke, dust, splashes, foam and glass take on the light around them.");
    add_toggle(left, "Detailed Materials", g_options.materials,
        "Gives surfaces relief, roughness and reflections worked out from their textures. Off: "
        "only metal and polished stone reflect.");
    add_toggle(left, "Fur", g_options.fur, "Grows fur on the creatures that have it.");
    add_toggle(left, "Volumetric Clouds", g_options.clouds,
        "Clouds with a shape, that throw shadows on the land and color its light. How many there are is set "
        "per area in air.txt. Off: the painted ones of the game.");
    add_number(left, "Grass", g_options.grass, 0, 100, 10, "%",
        "Blades of grass on green ground. Where they grow, and how, is set per area in grass.txt.");
    add_toggle(left, "Reflections and Water", g_options.reflections,
        "Traces reflections on water, metal, polished stone and wet ground, and lets light ripple "
        "under water.");

    static const char* kViews[] = {"Off", "Surface color", "Normals", "Direct light",
        "Indirect light", "Traced scene", "Traced scene error", "Noisy light"};
    add_select(left, "Debug View", g_options.debugView, kViews,
        "Traced scene error compares ray hits with the drawn image: green matches, red is off, "
        "blue "
        "is missing from the traced scene.");
    return MOD_OK;
}

void on_controls_closed(ModContext*, UiWindowHandle, void*) {
    g_controlsWindow = 0;
}

void on_open_controls(ModContext*, void*) {
    if (g_controlsWindow != 0) {
        return;
    }
    UiTabDesc tab = UI_TAB_DESC_INIT;
    tab.title = "Controls";
    tab.build = build_controls_tab;
    UiWindowDesc desc = UI_WINDOW_DESC_INIT;
    desc.tabs = &tab;
    desc.tab_count = 1;
    desc.on_closed = on_controls_closed;
    svc_ui->window_push(mod_ctx, &desc, &g_controlsWindow);
}

ModResult build_panel(ModContext*, UiElementHandle panel, void*, ModError*) {
    add_toggle(panel, "Enabled", g_options.enabled, nullptr);
    UiControlDesc control = UI_CONTROL_DESC_INIT;
    control.kind = UI_CONTROL_BUTTON;
    control.label = "Open Controls";
    control.on_pressed = on_open_controls;
    svc_ui->pane_add_control(mod_ctx, panel, &control, nullptr);
    return MOD_OK;
}

bool register_bool(Option& option, bool value) {
    ConfigVarDesc desc = CONFIG_VAR_DESC_INIT;
    desc.name = option.name;
    desc.type = CONFIG_VAR_BOOL;
    desc.default_bool = value;
    return svc_config->register_var(mod_ctx, &desc, &option.var) == MOD_OK;
}

bool register_int(Option& option, int64_t value) {
    ConfigVarDesc desc = CONFIG_VAR_DESC_INIT;
    desc.name = option.name;
    desc.type = CONFIG_VAR_INT;
    desc.default_int = value;
    return svc_config->register_var(mod_ctx, &desc, &option.var) == MOD_OK;
}

}  // namespace

extern "C" {

MOD_EXPORT ModResult mod_initialize(ModError* error) {
    if (!register_bool(g_options.enabled, true) || !register_int(g_options.quality, kQualityHigh) ||
        !register_int(g_options.bounces, 2) || !register_int(g_options.samples, 1) ||
        !register_bool(g_options.denoise, true) || !register_int(g_options.dlss, 1) ||
        !register_int(g_options.sun, 100) || !register_int(g_options.sky, 100) ||
        !register_int(g_options.realism, 0) || !register_int(g_options.look, 1) || !register_int(g_options.exposure, 100) ||
        !register_bool(g_options.autoExposure, true) ||
        !register_bool(g_options.reflections, true) ||
        !register_bool(g_options.materials, true) || !register_bool(g_options.fur, true) || !register_int(g_options.grass, 100) ||
        !register_bool(g_options.clouds, true) || !register_int(g_options.shafts, 100) || !register_int(g_options.fog, 100) ||
        !register_int(g_options.groundFog, 100) || !register_int(g_options.motes, 100) ||
        !register_int(g_options.relief, 100) ||
        !register_int(g_options.windowLight, 100) ||
        !register_bool(g_options.roundShapes, true) ||
        !register_bool(g_options.particles, true) || !register_bool(g_options.reuse, true) ||
        !register_int(g_options.debugView, 0))
    {
        return mods::set_error(error, MOD_ERROR, "failed to register options");
    }
    if (!load_text("composite.wgsl", g_compositeSource)) {
        return mods::set_error(error, MOD_ERROR, "failed to load the composite shader");
    }

    GfxNativeDevice native = GFX_NATIVE_DEVICE_INIT;
    if (svc_gfx->get_device_info(mod_ctx, &g_deviceInfo) != MOD_OK ||
        svc_gfx->get_native_device(mod_ctx, &native) != MOD_OK)
    {
        return mods::set_error(
            error, MOD_UNAVAILABLE, "path tracing needs the D3D12 graphics backend");
    }
    std::string message;
    const auto log = [](bool isError, const std::string& text) {
        isError ? svc_log->error(mod_ctx, text.c_str()) : svc_log->info(mod_ctx, text.c_str());
    };
    if (!g_renderer.init(
            native.d3d12_device, native.d3d12_queue, g_deviceInfo.device, load_text, log, message))
    {
        svc_log->error(mod_ctx, message.c_str());
        g_renderer.shutdown();
        return mods::set_error(error, MOD_UNAVAILABLE, message.c_str());
    }

    GfxComputeTypeDesc traceDesc = GFX_COMPUTE_TYPE_DESC_INIT;
    traceDesc.label = "Path tracing";
    traceDesc.callback = on_trace_encode;
    traceDesc.native = on_trace_native;
    GfxDrawTypeDesc drawDesc = GFX_DRAW_TYPE_DESC_INIT;
    drawDesc.label = "Path tracing composite";
    drawDesc.draw = on_composite;
    drawDesc.user_data = &g_litComposite;
    GfxDrawTypeDesc reflectionDesc = drawDesc;
    reflectionDesc.label = "Water reflections";
    reflectionDesc.user_data = &g_reflectionComposite;
    GfxDrawTypeDesc furDesc = GFX_DRAW_TYPE_DESC_INIT;
    furDesc.label = "Fur";
    furDesc.draw = pt::draw_fur;
    GfxDrawTypeDesc lawnDesc = GFX_DRAW_TYPE_DESC_INIT;
    lawnDesc.label = "Grass";
    lawnDesc.draw = pt::draw_lawn;
    GfxDrawTypeDesc cloudDesc = GFX_DRAW_TYPE_DESC_INIT;
    cloudDesc.label = "Clouds";
    cloudDesc.draw = pt::draw_clouds;
    cloudDesc.user_data = &g_renderer;
    GfxStageHookDesc beginDesc = GFX_STAGE_HOOK_DESC_INIT;
    beginDesc.callback = on_scene_begin;
    GfxStageHookDesc opaqueDesc = GFX_STAGE_HOOK_DESC_INIT;
    opaqueDesc.callback = on_scene_after_opaque;
    GfxStageHookDesc refractionDesc = GFX_STAGE_HOOK_DESC_INIT;
    refractionDesc.callback = on_scene_after_refraction;
    if (svc_gfx->register_compute_type(mod_ctx, &traceDesc, &g_traceType) != MOD_OK ||
        svc_gfx->register_draw_type(mod_ctx, &drawDesc, &g_compositeType) != MOD_OK ||
        svc_gfx->register_draw_type(mod_ctx, &reflectionDesc, &g_reflectionType) != MOD_OK ||
        svc_gfx->register_draw_type(mod_ctx, &furDesc, &g_furType) != MOD_OK ||
        svc_gfx->register_draw_type(mod_ctx, &lawnDesc, &g_lawnType) != MOD_OK ||
        svc_gfx->register_draw_type(mod_ctx, &cloudDesc, &g_cloudType) != MOD_OK ||
        svc_gfx->register_stage_hook(
            mod_ctx, GFX_STAGE_SCENE_BEGIN, &beginDesc, &g_sceneBeginHook) != MOD_OK ||
        svc_gfx->register_stage_hook(
            mod_ctx, GFX_STAGE_SCENE_AFTER_OPAQUE, &opaqueDesc, &g_afterOpaqueHook) != MOD_OK ||
        svc_gfx->register_stage_hook(mod_ctx, GFX_STAGE_SCENE_AFTER_REFRACTION, &refractionDesc,
            &g_afterRefractionHook) != MOD_OK)
    {
        return mods::set_error(error, MOD_ERROR, "failed to register render hooks");
    }
    if (mods::hook::add_pre<GameShadowImageDraw>(on_game_shadow_pre) != MOD_OK ||
        mods::hook::add_pre<GameShadowDraw>(on_game_shadow_pre) != MOD_OK ||
        mods::hook::add_pre<GameCloudDraw>(on_game_clouds_pre) != MOD_OK ||
        mods::hook::add_pre<GlowDraw>(on_glow_pre) != MOD_OK ||
        mods::hook::add_post<GlowDraw>(on_glow_post) != MOD_OK ||
        mods::hook::add_pre<ClipperSphereClip>(on_frustum_clip_pre) != MOD_OK ||
        mods::hook::add_pre<ClipperBoxClip>(on_frustum_clip_pre) != MOD_OK ||
        mods::hook::add_post<DrawBufferEntryImm>(on_entry_imm_post) != MOD_OK ||
        mods::hook::add_post<ModelEntry>(on_model_entry_post) != MOD_OK ||
        mods::hook::add_pre<ParticleDraw>(on_particle_draw_pre) != MOD_OK ||
        mods::hook::add_pre<ParticleSetup>(on_particle_setup_pre) != MOD_OK ||
        mods::hook::add_post<ParticleDraw>(on_particle_draw_post) != MOD_OK ||
        mods::hook::add_pre<MaterialDraw>(on_material_draw_pre) != MOD_OK ||
        mods::hook::add_pre<ShapeDraw>(on_shape_draw_pre) != MOD_OK ||
        mods::hook::add_post<ModelLoad>(on_model_load_post) != MOD_OK ||
        mods::hook::add_post<ModelLoadLists>(on_model_load_post) != MOD_OK ||
        mods::hook::add_pre<ModelDeform>(on_model_deform_pre) != MOD_OK ||
        mods::hook::add_post<MaterialDraw>(on_material_draw_post) != MOD_OK)
    {
        return mods::set_error(error, MOD_ERROR, "failed to hook the game renderer");
    }
    if (pt::dev::enabled()) {
        mods::hook::add_post<PadRead>(on_pad_read_post);
        mods::hook::add_post<CameraRun>(on_camera_run_post);
        mods::hook::add_pre<LinkCreate>(on_link_create_pre);
    }

    UiModsPanelDesc panelDesc = UI_MODS_PANEL_DESC_INIT;
    panelDesc.build = build_panel;
    svc_ui->register_mods_panel(mod_ctx, &panelDesc);

    load_materials();
    if (const std::filesystem::path folder = data_folder(); !folder.empty()) {
        const auto count = pt::open_material_files(folder / "materials");
        svc_log->info(mod_ctx, fmt::format("material files: {}", count).c_str());
    }

    g_ready = true;
    svc_log->info(mod_ctx, "path tracing ready");
    return MOD_OK;
}

MOD_EXPORT ModResult mod_update(ModError*) {
    return MOD_OK;
}

MOD_EXPORT ModResult mod_shutdown(ModError*) {
    g_ready = false;
    g_normalsAvailable = false;
    g_havePreviousCamera = false;
    if (g_unlit) {
        svc_gfx->set_unlit(mod_ctx, false);
        g_unlit = false;
    }
    g_building.reset();
    {
        std::lock_guard lock{g_pendingMutex};
        g_pending.clear();
    }
    pt::reset_scene();
    pt::close_material_files();
    pt::release_fur();
    pt::release_lawn();
    pt::release_clouds();
    g_renderer.shutdown();
    g_litComposite.release();
    g_reflectionComposite.release();
    g_options = {};
    g_traceType = 0;
    g_compositeType = g_reflectionType = g_furType = g_lawnType = g_cloudType = 0;
    g_sceneBeginHook = g_afterOpaqueHook = g_afterRefractionHook = 0;
    g_controlsWindow = 0;
    return MOD_OK;
}
}
