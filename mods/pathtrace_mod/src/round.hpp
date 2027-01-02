#pragma once

// Rounds off models when they load: pots, pillars and arches with six or eight corners get more, along
// the curve that their normals describe. The game draws the result itself, so picture and rays agree.

#include <cstdint>

class J3DModelData;

namespace pt {

struct RoundStats {
    uint32_t models = 0;
    uint32_t trianglesBefore = 0;
    uint32_t trianglesAfter = 0;
};

// Call once a model has loaded, on any thread.
void round_model(J3DModelData* data);

// For models whose corners get moved one by one.
void restore_model(J3DModelData* data);

// Since the last call.
RoundStats take_round_stats();

}  // namespace pt
