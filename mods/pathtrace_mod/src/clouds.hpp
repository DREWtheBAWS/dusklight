#pragma once

// Clouds over open land: real ones, which shade the land and light it, in place of the game's painted ones.

#include <string>

#include "frame.hpp"
#include "mods/svc/gfx.h"

namespace pt {

class Renderer;

// Game thread, once per frame after everything else about the light is known.
void fill_clouds(FrameData& frame);

// Whether the game's own clouds should stay away.
bool has_clouds();

// Draws them over the sky. Right after the sky and before the land.
void push_clouds(const FrameData& frame, const GfxService* gfx, ModContext* ctx, GfxDrawTypeHandle type);

// Render worker. user is the Renderer.
void draw_clouds(ModContext* ctx, const GfxDrawContext* draw, const void* payload, size_t size, void* user);

void set_cloud_shader(const std::string& source);
void release_clouds();

}  // namespace pt
