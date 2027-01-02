#pragma once

// Daylight that falls into rooms through windows, as beams. Which textures are windows is told by res/windows.txt.

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "frame.hpp"

namespace pt {

// A flat part of a model that shows a window, in the space of the model.
struct Pane {
    std::array<float, 3> center{};
    std::array<float, 3> across{};  // unit length, like down
    std::array<float, 3> down{};
    std::array<float, 3> normal{};  // by the order of the corners: away from the side that GX calls front
    float halfWidth = 0.0f;
    float halfHeight = 0.0f;
    std::array<float, 2> uv{};  // in the middle, and how it changes per unit
    std::array<float, 2> uvAcross{};
    std::array<float, 2> uvDown{};
    uint32_t mtx = 0;
};

struct WindowRule {
    std::string stage;
    std::string texture;
    float bright = 1.0f;
    std::array<float, 3> tint{1.0f, 1.0f, 1.0f};
    float slant = 42.0f;  // degrees below the horizon
    float turn = 18.0f;   // degrees to the side
    float glass = 0.0f;   // how much light the parts let through that are no holes, in their color
    std::array<float, 4> pane{0.0f, 0.0f, 1.0f, 1.0f};  // the part of the texture that isn't wall
};

// Replaces all rules. Adds a line to error for each that makes no sense.
void load_window_rules(const std::string& text, std::string& error);
// Changes with every load.
uint32_t window_rules_version();
// Whether a texture is a window anywhere.
bool may_be_window(const char* texture);
// The rule for it in the current area, or none.
const WindowRule* window_rule(const char* texture);

std::vector<Pane> find_panes(std::span<const Vertex> vertices, std::span<const uint32_t> indices);

// Collects the windows of a frame.
void begin_windows();
// facing: 1 when the model shows the side the normal points to, -1 for the other one, 0 for both.
void add_window(const Pane& pane, const Matrix34& matrix, const WindowRule& rule, const Geometry& geometry,
    float facing, const float eye[3]);
// Adds the nearest ones to the lights. amount is for the whole area.
void finish_windows(FrameData& frame, const std::array<float, 3>& amount);

}  // namespace pt
