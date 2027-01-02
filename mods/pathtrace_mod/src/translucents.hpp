#pragma once

// Lights see-through models (foam, waterfalls, glass) with traced light. The game draws them after
// the traced picture is done, so like particles they get light from a few points on them, traced a
// few frames earlier. Game thread only.

#include "frame.hpp"

#include <functional>
#include <string>

class J3DMatPacket;

namespace pt {

// Finds the models about to be drawn and asks for light on them.
void capture_translucents(FrameData& frame);
void light_translucent(uint64_t key, const float (&color)[4]);

// Around the draw of one material, and before each of its shapes, once their own state is set.
void begin_translucent(J3DMatPacket* packet);
void tint_translucent();
void end_translucent();

// Sheets of painted haze that the game hangs before far land. They turn black at night, and there is real haze.
bool is_painted_haze(const J3DMatPacket* packet);

// For the log.
void describe_translucents(const std::function<void(const std::string&)>& print);

// Forgets which models are to be lit, so that the game draws them as it likes.
void clear_translucents();

}  // namespace pt
