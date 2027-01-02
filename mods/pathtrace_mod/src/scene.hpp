#pragma once

#include "frame.hpp"

#include <array>
#include <filesystem>
#include <cstdint>
#include <functional>
#include <string>

class J3DMatPacket;
class J3DMaterial;
class J3DModel;
class J3DPacket;
class J3DShape;

namespace pt {

struct SceneStats {
    uint32_t models = 0;
    uint32_t skinned = 0;
    uint32_t shapes = 0;
    uint32_t triangles = 0;
    uint32_t plants = 0;
    uint32_t skippedBillboards = 0;
    uint32_t decals = 0;
    uint32_t skippedCpuSkinned = 0;
    uint32_t skippedOther = 0;
    uint32_t morphed = 0;
    uint32_t unreadableLists = 0;
    uint32_t meshesCached = 0;
    uint32_t texturesCached = 0;
    uint32_t strands = 0;
    uint32_t blades = 0;
};

// Whether surfaces get relief and reflections worked out from their textures. Without, only what is
// known to be metal or polished reflects.
void use_materials(bool on);
void use_fur(bool on);
// Whether the ground is handed to lawn.cpp.
void use_lawn(bool on);
// After the rules for it have changed.
void forget_fur();
// Each time a model enters the draw lists.
void model_entered(const J3DModel* model);

// Game thread only. Reads the opaque J3D draw lists that are about to be drawn and fills in
// geometry, matrices and any meshes/textures the renderer has not seen yet.
void capture_scene(FrameData& frame, SceneStats& stats);

// Adds the chains, cloth and ropes in those lists, once the game has drawn them.
void capture_hand_drawn(FrameData& frame, SceneStats& stats);

// Called in the game tick for every packet that enters a list, to interpolate the ones that need
// it.
void record_hand_drawn(J3DPacket* packet);

// A see-through shape, with some points a little above its surface.
constexpr uint32_t kSamplePoints = 8;
struct TranslucentShape {
    J3DModel* model;
    J3DShape* shape;
    J3DMaterial* material;
    std::string name;  // of the material
    bool room;
    bool usesLight;  // whether light has any part in the material's color
    float neutral;   // the light that leaves that color as it is
    std::array<std::array<float, 3>, kSamplePoints> points;
};
// Those about to be drawn, without the bodies of water, whose first layer shows what is behind
// them.
void for_each_translucent(
    FrameData& frame, const std::function<void(const TranslucentShape&)>& visit);

// Draws the see-through layers that lie on the ground, like moss and snow. Called at the end of the
// opaque passes, so they get traced light like what is below them.
void draw_ground_layers();
// Whether that has drawn a packet in this frame, so the game must not do it again.
bool is_layer_drawn(const J3DMatPacket* packet);
void forget_ground_layers();

// One line per shape of the last capture with the state that decides how it is drawn.
// Also saves the textures in the folder unless it is empty.
void dump_scene(const float eye[3], const std::filesystem::path& textureFolder,
    void (*print)(const std::string&));

// Forget everything; the next capture uploads from scratch.
void reset_scene();

}  // namespace pt
