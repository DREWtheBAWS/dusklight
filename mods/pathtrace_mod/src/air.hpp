#pragma once

// The mood of the air in each area (res/air.txt), and what moves through fog on the ground.

#include <array>
#include <string>

#include "frame.hpp"

namespace pt {

// Replaces all rules. Adds a line to error for each that makes no sense.
void load_air_rules(const std::string& text, std::string& error);

// Game thread, once per frame after the lighting. groundFog and motes are the player's settings, 1 = as the rules say.
void fill_air(FrameConstants& constants, float groundFog, float motes);

// How much light the darkest corners keep, 1 = usual.
float air_fill();

// How deep shade is, and how strong the sun, 1 = usual.
float air_shade();
float air_sun();
// Under the open sky: the game counts Castle Town as indoors.
bool open_air();
// How strong the lights are that have no source in the room, 1 = usual.
float air_hidden();
// How strong the lamps and fires are that can be seen, 1 = usual.
float air_lamps();

// Color of the daylight that comes through windows, next to what windows.txt says.
std::array<float, 3> air_window_light();

}  // namespace pt
