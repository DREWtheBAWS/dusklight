#pragma once

// Grass: blades that stand on the ground wherever its texture is green, in the color it has there. They are drawn
// along with the game's own models, so they get traced light like everything else. res/grass.txt says where they grow.

#include "frame.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <mods/svc/gfx.h>

namespace pt {

// Problems go into error, one per line.
void load_grass_rules(const std::string& text, std::string& error);

struct LawnImage {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t wrapS = 0;  // GXTexWrapMode
    uint32_t wrapT = 0;
    std::vector<uint8_t> rgba;
};

// One shape of a room, where it is in the world.
struct LawnGround {
    uint32_t mesh = 0;
    uint32_t shape = 0;
    Layer layer = Layer::Solid;
    bool bare = false;  // nothing grows here, but it covers what is below
    Geometry geometry{};
    std::shared_ptr<const LawnImage> image;
    std::shared_ptr<const LawnImage> fade;
    std::vector<Vertex> vertices;  // three for each triangle
};

// Game thread. Picks the rule for the area the player is in; amount is their setting, 1 = as the rules say.
// Tells whether anything grows there.
bool begin_lawn(float amount);
// Whether nothing grows on a texture or material, by its name.
bool lawn_leaves_out(const char* texture, const char* material);
bool lawn_knows(uint32_t mesh, uint32_t shape, Layer layer);
void add_lawn_ground(LawnGround ground);
void forget_lawn_mesh(uint32_t mesh);
void forget_lawn();
// In the opaque passes. Gives the number of blades.
uint32_t push_lawn(const FrameData& frame, const GfxService* gfx, ModContext* ctx, GfxDrawTypeHandle type);

// The draw type's callback, on the render worker.
void draw_lawn(ModContext*, const GfxDrawContext* ctx, const void* payload, size_t size, void*);
void set_lawn_shader(const std::string& source);
// Once the worker is idle.
void release_lawn();

}  // namespace pt
