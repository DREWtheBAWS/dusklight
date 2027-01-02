#pragma once

// The mood of the air in each area (res/air.txt), and what moves through fog on the ground.

#include <string>

#include "frame.hpp"

namespace pt {

// Replaces all rules. Adds a line to error for each that makes no sense.
void load_air_rules(const std::string& text, std::string& error);

// Game thread, once per frame after the lighting. groundFog is the player's setting, 1 = as the rules say.
void fill_air(FrameConstants& constants, float groundFog);

}  // namespace pt
