#pragma once

// Fur on animated models: strands that grow out of the skin, drawn along with the game's own models
// so they get traced light like everything else. Which textures grow fur is in res/fur.txt.

#include "frame.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <mods/svc/gfx.h>

namespace pt {

struct FurStyle {
    float length = 5.0f;     // of a strand, in the game's units
    float width = 0.2f;      // at its root
    float density = 1.0f;    // strands per square unit of skin
    float lie = 0.6f;        // 0 stands straight up, 1 lies flat
    float droop = 0.2f;      // how far tips hang down, in lengths
    float tuft = 0.3f;       // how much neighbours lean together into tufts
    float tuftSize = 6.0f;   // and how wide those are
    float wild = 0.15f;      // how much strands go their own way
    float uneven = 0.4f;     // how much shorter the shortest are
    float dark = 0.35f;      // brightness at the root, where little light gets in
    float bright = 1.0f;     // of the whole fur, next to the skin's texture
    float outward = 0.0f;    // combed away from the middle of the model
    float comb[3]{0.0f, -0.5f, -1.0f};  // and along this direction of the model at rest
    // Hair: strands lie on the model and follow the lines that are painted on it, from root to tip as combed above.
    // Then tuft and wild are how far they stray sideways, in the game's units.
    float follow = 0.0f;
    float lift = 0.5f;   // how far the topmost ones are off the surface
    float loose = 1.0f;  // how far they go on past the end of a lock
    float early = 0.0f;  // how far some begin before the hairline
    float fill = 0.0f;   // above 0 they also go on over holes in the texture
    float paint = 0.0f;  // 1 keeps the painted light and shade, for braids
    float fine = 4.0f;   // over how many pixels the direction of the painted lines is averaged
    float red = 0.0f;      // only where the texture is this many times as red as green, to leave out skin
    float parting = 0.0f;  // not where it is darker than this next to what is around: partings between braids
    float size = 0.0f;   // how wide the texture is that the areas are given for, if it comes in several sizes
};

// Part of a texture, in its pixels, see FurStyle::size. Without any, fur grows everywhere.
struct FurArea {
    bool grows;
    float length = 1.0f;  // next to that of the style
    float below = 1.0f;   // only where the texture is darker than this, 0 to 1: hair with a light cord wound around it
    float wide = 0.0f;    // only on textures this many times as wide as high, 0 for any
    float share = 1.0f;   // how many of the strands grow
    bool whole = false;   // in the partings as well
    std::array<float, 2> way{};  // combed this way on the texture, instead of along the painted lines
    std::vector<std::array<float, 2>> outline;
};

struct FurRule {
    std::string pattern;
    FurStyle style;
    std::vector<FurArea> areas;
};

// Problems go into error, one per line.
void load_fur_rules(const std::string& text, std::string& error);
// Null when nothing grows there. Valid until the rules are loaded again.
const FurRule* find_fur(const char* texture, const char* material);

struct Fur;  // the strands of one shape

struct FurSource {
    std::span<const Vertex> vertices;
    std::span<const uint32_t> indices;  // of the shape
    std::span<const Matrix34> rest;     // by Vertex::mtx, the model at rest
    std::array<float, 3> middle;        // of the whole model at rest
    std::span<const uint8_t> rgba;      // the texture
    uint32_t width;
    uint32_t height;
    uint32_t wrapS;  // GXTexWrapMode
    uint32_t wrapT;
    std::array<float, 2> shift;  // of the texture on the model
    bool vertexColor;
    std::array<float, 3> color;  // the rest of the material does this to the texture
    std::vector<uint8_t> bare;   // pixels that the style leaves out, found by grow_fur: 1 skin, 2 partings
};
std::shared_ptr<Fur> grow_fur(const FurRule& rule, FurSource source);
uint32_t strand_count(const Fur& fur);

// The draw type's callback, on the render worker.
void draw_fur(ModContext*, const GfxDrawContext* ctx, const void* payload, size_t size, void*);
// Game thread, in the opaque passes. Gives the number of strands.
uint32_t push_fur(const FrameData& frame, const GfxService* gfx, ModContext* ctx,
    GfxDrawTypeHandle type);
void set_fur_shader(const std::string& source);
// Once the worker is idle.
void release_fur();

}  // namespace pt
