#pragma once

// Tints the game's smoke, dust and splashes with traced light. Flames and sparkles, which add their
// color to the picture, stay as they are. Game thread only.

#include "frame.hpp"

#include <functional>
#include <string>

class JPAResource;
class JPABaseEmitter;

namespace pt {

// Around and inside the draw of one emitter.
void begin_particles(JPAResource* resource, JPABaseEmitter* emitter);
void tint_particles();
void end_particles();

// Where light is wanted: the emitters drawn since the last call.
void take_particle_probes(std::vector<Probe>& out);
// For the log.
void describe_particles(const std::function<void(const std::string&)>& print);
void light_particles(uint64_t key, const float (&color)[3]);

}  // namespace pt
