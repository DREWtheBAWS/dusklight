#include "translucents.hpp"

#include "global.h"

#include "scene.hpp"

#include "JSystem/J3DGraphAnimator/J3DModel.h"
#include "JSystem/J3DGraphAnimator/J3DModelData.h"
#include "JSystem/J3DGraphBase/J3DMaterial.h"
#include "JSystem/J3DGraphBase/J3DPacket.h"
#include "JSystem/J3DGraphBase/J3DShape.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fmt/format.h>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace pt {
namespace {

constexpr uint32_t kPointsPerShape = 4;  // the nearest of TranslucentShape::points
constexpr float kDarkest = 0.1f;
constexpr int kForgetAfter = 60;  // frames
constexpr float kSpeed = 0.15f;

struct PointLight {
    std::array<float, 4> color{};
    bool known = false;
    int unused = 0;
};

struct Lit {
    std::array<uint64_t, kPointsPerShape> keys{};
    std::array<float, kPointsPerShape> weights{};
    uint32_t count = 0;
    bool lamps = false;     // whether the game lights it, as opposed to only coloring it
    bool addStage = false;  // whether light has to be worked into the color first
    float neutral = 1.0f;
    std::string name;
};

struct ShapeKey {
    const J3DModel* model;
    const J3DShape* shape;
    bool operator==(const ShapeKey&) const = default;
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& key) const {
        return std::hash<const void*>{}(key.model) * 31 ^ std::hash<const void*>{}(key.shape);
    }
};

std::unordered_map<uint64_t, PointLight> g_points;
std::unordered_map<ShapeKey, Lit, ShapeKeyHash> g_lit;
std::unordered_set<ShapeKey, ShapeKeyHash> g_haze;
const Lit* g_current = nullptr;
J3DMaterial* g_material = nullptr;
int g_tints = 0;  // since the last log

// Painted shadows, window glow and patches of light are not things that light falls on.
bool is_painted_light(std::string_view name) {
    for (const std::string_view word : {"kage", "shadow", "hikari", "MA13"}) {
        if (name.find(word) != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

// Foam and falling water.
bool is_foam(std::string_view name) {
    return name.find("MA03") != std::string_view::npos;
}

bool takes_light(const TranslucentShape& drawn) {
    J3DPEBlock* pe = drawn.material->getPEBlock();
    J3DBlend* blend = pe != nullptr ? pe->getBlend() : nullptr;
    const J3DColorChan* chan = drawn.material->getColorChan(0);
    if (chan == nullptr) {
        return false;
    }
    // What adds to the picture is light itself, except foam.
    if (blend != nullptr && blend->getBlendMode() == GX_BM_BLEND &&
        blend->getDstFactor() != GX_BL_INVSRCALPHA && !is_foam(drawn.name))
    {
        return false;
    }
    // Creatures without light of the game's are meant to glow.
    return (chan->getEnable() != 0 || drawn.room) && !is_painted_light(drawn.name) &&
           (drawn.usesLight || is_foam(drawn.name));
}

// Writes the bits in the mask to one of the blending registers. GX keeps copies of these and writes
// them whole, but models set them behind its back, so its copies are out of date.
void write_register(u32 id, u32 mask, u32 value) {
    GXCmd1u8(GX_LOAD_BP_REG);
    GXCmd1u32(0xFE000000 | mask);
    GXCmd1u8(GX_LOAD_BP_REG);
    GXCmd1u32(id << 24 | (value & mask));
}

// Adds a step to the material at the end that multiplies the finished color by the light.
void add_light_stage(J3DMaterial& material) {
    constexpr u32 kAll = 0xFFFFFF;
    const u32 stage = material.getTevBlock()->getTevStageNum();
    const u32 channels = material.getColorBlock()->getColorChanNum();
    const J3DGXColor* color = material.getMatColor(0);
    if (stage == 0 || stage >= GX_MAX_TEVSTAGE || color == nullptr || channels == 0) {
        return;
    }
    GXSetChanMatColor(GX_COLOR0, GXColor{255, 255, 255, color->a});
    // Two stages share an order: no texture, first light channel.
    write_register(0x28 + stage / 2, stage % 2 == 0 ? 0xFFF : 0xFFF000, 0);
    write_register(0x10 + stage, kAll, 0);  // no indirect texture
    write_register(0xC0 + stage * 2, kAll,
        GX_CC_ZERO << 12 | GX_CC_CPREV << 8 | GX_CC_RASC << 4 | GX_CC_ZERO | 1 << 19);
    write_register(0xC1 + stage * 2, kAll,
        GX_CA_ZERO << 13 | GX_CA_ZERO << 10 | GX_CA_ZERO << 7 | GX_CA_APREV << 4 | 1 << 19);
    // The number of stages, minus one. Aurora reads the other counts again along with it, and those
    // of texture coordinates and light channels may have been set elsewhere.
    write_register(0x00, 15 << 10 | 7 << 4 | 15,
        stage << 10 | channels << 4 | material.getTexGenBlock()->getTexGenNum());
}

}  // namespace

void capture_translucents(FrameData& frame) {
    g_lit.clear();
    g_haze.clear();
    std::erase_if(g_points, [](auto& entry) { return ++entry.second.unused > kForgetAfter; });
    const float* eye = frame.constants.eye;
    for_each_translucent(frame, [&](const TranslucentShape& drawn) {
        if (frame.constants.look > 0.0f && drawn.name.find("MoyaStop") != std::string::npos) {
            g_haze.insert({drawn.model, drawn.shape});
            return;
        }
        if (!takes_light(drawn)) {
            return;
        }
        struct Near {
            float distance;
            uint32_t index;
        };
        std::array<Near, kSamplePoints> nearest{};
        for (uint32_t i = 0; i < kSamplePoints; ++i) {
            float sum = 0.0f;
            for (int axis = 0; axis < 3; ++axis) {
                const float d = drawn.points[i][axis] - eye[axis];
                sum += d * d;
            }
            nearest[i] = {std::sqrt(sum), i};
        }
        std::sort(nearest.begin(), nearest.end(),
            [](const Near& a, const Near& b) { return a.distance < b.distance; });

        Lit lit;
        const J3DColorChan* chan = drawn.material->getColorChan(0);
        lit.lamps = drawn.usesLight && chan->getEnable() != 0;
        lit.addStage = !drawn.usesLight;
        lit.neutral = drawn.neutral;
        lit.name = drawn.name;
        const uint64_t base = reinterpret_cast<uintptr_t>(drawn.model) * 0x9e3779b97f4a7c15ull ^
                              reinterpret_cast<uintptr_t>(drawn.shape) * 0xc2b2ae3d27d4eb4full;
        for (uint32_t i = 0; i < kPointsPerShape && frame.probes.size() < kMaxProbes; ++i) {
            const uint64_t key = (base + nearest[i].index) | 1ull << 63;
            lit.keys[lit.count] = key;
            lit.weights[lit.count] = 1.0f / (nearest[i].distance + 200.0f);
            ++lit.count;
            g_points[key].unused = 0;
            const auto& p = drawn.points[nearest[i].index];
            frame.probes.push_back({key, {p[0], p[1], p[2]}});
        }
        if (lit.count != 0) {
            g_lit[{drawn.model, drawn.shape}] = lit;
        }
    });
}

void light_translucent(uint64_t key, const float (&color)[4]) {
    const auto it = g_points.find(key);
    if (it == g_points.end()) {
        return;
    }
    PointLight& point = it->second;
    for (int i = 0; i < 4; ++i) {
        const float target = std::clamp(color[i], kDarkest, 1.0f);
        point.color[i] = point.known ? point.color[i] + (target - point.color[i]) * kSpeed : target;
    }
    point.known = true;
}

bool is_painted_haze(const J3DMatPacket* packet) {
    const J3DShapePacket* shape = packet != nullptr && !g_haze.empty() ? packet->getShapePacket() : nullptr;
    return shape != nullptr && g_haze.contains({shape->getModel(), shape->getShape()});
}

void begin_translucent(J3DMatPacket* packet) {
    g_current = nullptr;
    const J3DShapePacket* shape = packet != nullptr ? packet->getShapePacket() : nullptr;
    if (shape == nullptr || g_lit.empty()) {
        return;
    }
    if (const auto it = g_lit.find({shape->getModel(), shape->getShape()}); it != g_lit.end()) {
        g_current = &it->second;
        g_material = packet->getMaterial();
    }
}

void tint_translucent() {
    if (g_current == nullptr) {
        return;
    }
    const Lit& lit = *g_current;
    std::array<float, 4> sum{};
    float weights = 0.0f;
    for (uint32_t i = 0; i < lit.count; ++i) {
        const auto it = g_points.find(lit.keys[i]);
        if (it == g_points.end() || !it->second.known) {
            continue;
        }
        for (int c = 0; c < 4; ++c) {
            sum[c] += it->second.color[c] * lit.weights[i];
        }
        weights += lit.weights[i];
    }
    if (weights <= 0.0f) {
        return;
    }
    // Colors the game does not light already follow the time of day. They only get the shadows.
    const auto level = [&](int c) {
        const float light = sum[lit.lamps ? c : 3] / weights * (lit.lamps ? lit.neutral : 1.0f);
        return static_cast<u8>(std::lround(std::clamp(light, 0.0f, 1.0f) * 255.0f));
    };
    ++g_tints;
    const auto source = lit.addStage ?
                            GX_SRC_REG :
                            static_cast<GXColorSrc>(g_material->getColorChan(0)->getMatSrc());
    GXSetChanCtrl(GX_COLOR0, GX_TRUE, GX_SRC_REG, source, GX_LIGHT_NULL, GX_DF_NONE, GX_AF_NONE);
    if (lit.addStage) {
        add_light_stage(*g_material);
    }
    GXSetChanAmbColor(GX_COLOR0, GXColor{level(0), level(1), level(2), 255});
}

void end_translucent() {
    g_current = nullptr;
}

void describe_translucents(const std::function<void(const std::string&)>& print) {
    for (const auto& [key, lit] : g_lit) {
        const auto it = g_points.find(lit.keys[0]);
        const std::array<float, 4> c =
            it != g_points.end() ? it->second.color : std::array<float, 4>{};
        print(fmt::format("see-through {} lamps {} neutral {:.2f} light {:.2f},{:.2f},{:.2f} "
                          "left {:.2f}",
            lit.name, lit.lamps, lit.neutral, c[0], c[1], c[2], c[3]));
    }
    print(fmt::format(
        "see-through: {} shapes, {} points, {} tints", g_lit.size(), g_points.size(), g_tints));
    g_tints = 0;
}

void clear_translucents() {
    g_current = nullptr;
    g_lit.clear();
    g_haze.clear();
}

}  // namespace pt
