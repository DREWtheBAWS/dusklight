#include "particles.hpp"

#include "global.h"

#include <dolphin/mtx.h>
#include "helpers/endian.h"

#include "JSystem/JParticle/JPABaseShape.h"
#include "JSystem/JParticle/JPAEmitter.h"
#include "JSystem/JParticle/JPAParticle.h"
#include "JSystem/JParticle/JPAResource.h"

#include <algorithm>
#include <array>
#include <fmt/format.h>
#include <unordered_map>

namespace pt {
namespace {

// Groups after this one are drawn flat on the screen: menus, item effects, fades.
constexpr u8 kLastWorldGroup = 11;
// Bends the picture behind it; its colors are not for looking at.
constexpr u8 kDistortionGroup = 3;
constexpr float kGameBrightest = 200.0f;  // its tint for dust in daylight
constexpr float kDarkest = 0.12f;
constexpr int kForgetAfter = 30;  // frames

struct Emitter {
    std::array<float, 3> color{1.0f, 1.0f, 1.0f};
    bool known = false;
    int unused = 0;
    std::string about;
};

std::unordered_map<uint64_t, Emitter> g_emitters;
std::vector<Probe> g_probes;

// The emitter being drawn.
JPABaseEmitter* g_current = nullptr;
GXColor g_prm;
GXColor g_env;

bool takes_light(JPAResource* resource, const JPABaseEmitter* emitter) {
    JPABaseShape* shape = resource != nullptr ? resource->getBsp() : nullptr;
    return shape != nullptr && emitter->getGroupID() <= kLastWorldGroup &&
           emitter->getGroupID() != kDistortionGroup && shape->getBlendMode() == GX_BM_BLEND &&
           shape->getBlendDst() == GX_BL_INVSRCALPHA;
}

uint64_t key_of(const JPABaseEmitter* emitter) {
    return reinterpret_cast<uintptr_t>(emitter);
}

// The game darkens some dust by its own idea of the light here. That part is replaced, its hue
// stays.
void scale(GXColor& color, const std::array<float, 3>& by) {
    const u8 brightest = std::max({color.r, color.g, color.b, u8{1}});
    const float full = brightest == 255 ? 1.0f : kGameBrightest / static_cast<float>(brightest);
    color.r = static_cast<u8>(static_cast<float>(color.r) * full * by[0]);
    color.g = static_cast<u8>(static_cast<float>(color.g) * full * by[1]);
    color.b = static_cast<u8>(static_cast<float>(color.b) * full * by[2]);
}

}  // namespace

void begin_particles(JPAResource* resource, JPABaseEmitter* emitter) {
    g_current = nullptr;
    if (emitter == nullptr || emitter->getParticleNumber() == 0 || !takes_light(resource, emitter))
    {
        return;
    }
    g_current = emitter;
    g_prm = emitter->mGlobalPrmClr;
    g_env = emitter->mGlobalEnvClr;

    if (Emitter& known = g_emitters[key_of(emitter)]; known.about.empty()) {
        known.about = fmt::format("id {:x} group {} prm {},{},{} global {},{},{} type {}",
            resource->getUsrIdx(), emitter->getGroupID(), emitter->mPrmClr.r, emitter->mPrmClr.g,
            emitter->mPrmClr.b, g_prm.r, g_prm.g, g_prm.b, resource->getBsp()->getType());
    }

    // The middle of the first few particles; the emitter itself may have moved on.
    JGeometry::TVec3<f32> sum;
    sum.zero();
    int count = 0;
    for (auto* particles : {&emitter->mAlivePtclBase, &emitter->mAlivePtclChld}) {
        for (auto* node = particles->getFirst(); node != particles->getEnd() && count < 16;
            node = node->getNext())
        {
            JGeometry::TVec3<f32> pos;
            node->getObject()->getGlobalPosition(&pos);
            sum += pos;
            ++count;
        }
    }
    if (count == 0 || g_probes.size() >= kMaxParticleProbes) {
        return;
    }
    // Dust starts on the ground or in it.
    const float part = 1.0f / static_cast<float>(count);
    g_probes.push_back({key_of(emitter), {sum.x * part, sum.y * part + 15.0f, sum.z * part}});
}

void tint_particles() {
    if (g_current == nullptr) {
        return;
    }
    const auto it = g_emitters.find(key_of(g_current));
    if (it != g_emitters.end() && it->second.known) {
        scale(g_current->mGlobalPrmClr, it->second.color);
        scale(g_current->mGlobalEnvClr, it->second.color);
    }
}

void end_particles() {
    if (g_current != nullptr) {
        g_current->mGlobalPrmClr = g_prm;
        g_current->mGlobalEnvClr = g_env;
        g_current = nullptr;
    }
}

void take_particle_probes(std::vector<Probe>& out) {
    out.swap(g_probes);
    g_probes.clear();
    for (const Probe& probe : out) {
        g_emitters[probe.key].unused = 0;
    }
    std::erase_if(g_emitters, [](auto& entry) { return ++entry.second.unused > kForgetAfter; });
}

void describe_particles(const std::function<void(const std::string&)>& print) {
    for (const auto& [key, emitter] : g_emitters) {
        print(fmt::format("particles {} light {:.2f},{:.2f},{:.2f}", emitter.about,
            emitter.color[0], emitter.color[1], emitter.color[2]));
    }
}

void light_particles(uint64_t key, const float (&color)[3]) {
    const auto it = g_emitters.find(key);
    if (it == g_emitters.end()) {
        return;
    }
    Emitter& emitter = it->second;
    for (int i = 0; i < 3; ++i) {
        const float target = std::clamp(color[i], kDarkest, 1.0f);
        emitter.color[i] =
            emitter.known ? emitter.color[i] + (target - emitter.color[i]) * 0.15f : target;
    }
    emitter.known = true;
}

}  // namespace pt
