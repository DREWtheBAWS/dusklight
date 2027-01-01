#pragma once

#include <string>

// Development remote control. Does nothing unless PT_DEV_FILE names a text file; then the file is
// polled and its lines applied whenever it changes:
//   <option> <value>              override an option for this run (debugView 6)
//   time <0-360>                  time of day in degrees, 180 = noon
//   stage <name> <point> <room> <layer>
//   stick <x> <y>, cstick <x> <y>  hold the control or camera stick (-127 to 127)
//   dump 1                        log every captured shape with its material state
//   reload                        recompile shaders
// PT_DEV_SHADERS names a folder that shaders are loaded from instead of the mod package.
namespace pt::dev {

[[nodiscard]] bool enabled();
// Game thread, once per frame. Returns true when the shaders should be recompiled.
bool poll();
// Replaces value when the file overrides the option.
void override_option(const char* name, long long& value);
// Applies held sticks to controller 1. status is a PADStatus.
void override_pad(void* status);
bool load_shader(const std::string& name, std::string& out);

}  // namespace pt::dev
