#pragma once

#include "frame.hpp"

#include <cstdint>
#include <string>

class J3DPacket;

namespace pt {

struct SceneStats {
    uint32_t models = 0;
    uint32_t skinned = 0;
    uint32_t shapes = 0;
    uint32_t triangles = 0;
    uint32_t plants = 0;
    uint32_t skippedBillboards = 0;
    uint32_t skippedDecals = 0;
    uint32_t skippedCpuSkinned = 0;
    uint32_t skippedOther = 0;
    uint32_t morphed = 0;
    uint32_t unreadableLists = 0;
    uint32_t meshesCached = 0;
    uint32_t texturesCached = 0;
};

// Game thread only. Reads the opaque J3D draw lists that are about to be drawn and fills in
// geometry, matrices and any meshes/textures the renderer has not seen yet.
void capture_scene(FrameData& frame, SceneStats& stats);

// Adds the chains, cloth and ropes in those lists, once the game has drawn them.
void capture_hand_drawn(FrameData& frame, SceneStats& stats);

// Called in the game tick for every packet that enters a list, to interpolate the ones that need
// it.
void record_hand_drawn(J3DPacket* packet);

// One line per shape of the last capture with the state that decides how it is drawn.
void dump_scene(const float eye[3], void (*print)(const std::string&));

// Forget everything; the next capture uploads from scratch.
void reset_scene();

}  // namespace pt
