#include "windows.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <sstream>
#include <string_view>
#include <tuple>

#include <fmt/format.h>

#include "d/d_com_inf_game.h"
#include "materials.hpp"

namespace pt {
namespace {

using Vec = std::array<float, 3>;
using Vec2 = std::array<float, 2>;

constexpr size_t kMostWindows = 28;
constexpr float kReach = 9000.0f;       // windows farther away don't count
constexpr float kBrightness = 4.5f;     // about that of the sun
constexpr float kHalfDistance = 5000.0f;
constexpr float kSmallest = 12.0f;      // half the width of a window

std::vector<WindowRule> g_rules;
uint32_t g_version = 0;

struct Found {
    Light light;
    float distance;
};
std::vector<Found> g_found;

Vec operator-(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec operator+(const Vec& a, const Vec& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec operator*(const Vec& a, float s) { return {a[0] * s, a[1] * s, a[2] * s}; }
float dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec cross(const Vec& a, const Vec& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
float length(const Vec& a) { return std::sqrt(dot(a, a)); }
Vec normalize(const Vec& a) { return a * (1.0f / std::max(length(a), 1e-6f)); }

struct Triangle {
    Vec normal;
    float area;
    Vec across;
    Vec down;
    Vec2 uvAcross;
    Vec2 uvDown;
};

Triangle measure(const Vertex* const corners[3]) {
    const auto at = [&](int i) { return Vec{corners[i]->pos[0], corners[i]->pos[1], corners[i]->pos[2]}; };
    Triangle t{};
    const Vec e1 = at(1) - at(0);
    const Vec e2 = at(2) - at(0);
    const Vec n = cross(e1, e2);
    t.area = 0.5f * length(n);
    if (t.area < 1e-3f) {
        return t;
    }
    t.normal = normalize(n);
    // The same for both sides of a wall.
    const Vec up = std::abs(t.normal[1]) > 0.9f ? Vec{0.0f, 0.0f, 1.0f} : Vec{0.0f, 1.0f, 0.0f};
    t.down = normalize(up - t.normal * dot(up, t.normal)) * -1.0f;
    t.across = cross(t.normal, t.down);
    const float a1 = dot(e1, t.across), b1 = dot(e1, t.down);
    const float a2 = dot(e2, t.across), b2 = dot(e2, t.down);
    const float det = a1 * b2 - a2 * b1;
    for (int i = 0; i < 2; ++i) {
        const float u1 = corners[1]->uv[i] - corners[0]->uv[i];
        const float u2 = corners[2]->uv[i] - corners[0]->uv[i];
        t.uvAcross[i] = (u1 * b2 - u2 * b1) / det;
        t.uvDown[i] = (u2 * a1 - u1 * a2) / det;
    }
    return t;
}

bool continues(const Triangle& a, const Triangle& b) {
    const auto close = [](const Vec2& p, const Vec2& q, const Vec2& whole) {
        const float size = std::abs(whole[0]) + std::abs(whole[1]) + 1e-6f;
        return std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) < 0.15f * size;
    };
    return dot(a.normal, b.normal) > 0.995f && close(a.uvAcross, b.uvAcross, a.uvAcross) &&
           close(a.uvDown, b.uvDown, a.uvDown);
}

Vec moved(const Matrix34& m, const Vec& v, float w) {
    Vec out;
    for (int row = 0; row < 3; ++row) {
        out[row] = m.m[row][0] * v[0] + m.m[row][1] * v[1] + m.m[row][2] * v[2] + m.m[row][3] * w;
    }
    return out;
}

bool fits_stage(std::string_view pattern, std::string_view name) {
    return pattern.ends_with('*') ? name.starts_with(pattern.substr(0, pattern.size() - 1)) : pattern == name;
}

}  // namespace

void load_window_rules(const std::string& text, std::string& error) {
    g_rules.clear();
    ++g_version;
    std::istringstream lines{text};
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
        std::istringstream in{line.substr(0, line.find('#'))};
        WindowRule rule;
        if (!(in >> rule.stage)) {
            continue;
        }
        bool good = static_cast<bool>(in >> rule.texture);
        // As name_fits wants it.
        std::ranges::transform(rule.texture, rule.texture.begin(),
            [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; });
        std::string word;
        while (good && in >> word) {
            if (word == "bright") {
                good = static_cast<bool>(in >> rule.bright);
                rule.bright = std::clamp(rule.bright, 0.0f, 2000.0f) * 0.01f;
            } else if (word == "tint") {
                good = static_cast<bool>(in >> rule.tint[0] >> rule.tint[1] >> rule.tint[2]);
            } else if (word == "slant") {
                good = static_cast<bool>(in >> rule.slant);
                rule.slant = std::clamp(rule.slant, -80.0f, 85.0f);
            } else if (word == "turn") {
                good = static_cast<bool>(in >> rule.turn);
                rule.turn = std::clamp(rule.turn, -70.0f, 70.0f);
            } else if (word == "glass") {
                good = static_cast<bool>(in >> rule.glass);
                rule.glass = std::clamp(rule.glass, 0.0f, 1000.0f) * 0.01f;
            } else if (word == "pane") {
                good = static_cast<bool>(in >> rule.pane[0] >> rule.pane[1] >> rule.pane[2] >> rule.pane[3]);
            } else {
                good = false;
            }
        }
        if (good) {
            g_rules.push_back(rule);
        } else {
            error += fmt::format("windows.txt:{}: doesn't understand \"{}\"\n", number, word);
        }
    }
}

uint32_t window_rules_version() {
    return g_version;
}

bool may_be_window(const char* texture) {
    return texture != nullptr && std::ranges::any_of(g_rules, [&](const WindowRule& rule) {
        return name_fits(rule.texture.c_str(), texture);
    });
}

const WindowRule* window_rule(const char* texture) {
    const char* stage = dComIfGp_getStartStageName();
    if (stage == nullptr || texture == nullptr) {
        return nullptr;
    }
    const auto rule = std::ranges::find_if(g_rules, [&](const WindowRule& r) {
        return fits_stage(r.stage, stage) && name_fits(r.texture.c_str(), texture);
    });
    return rule != g_rules.end() && rule->bright > 0.0f ? &*rule : nullptr;
}

std::vector<Pane> find_panes(std::span<const Vertex> vertices, std::span<const uint32_t> indices) {
    const size_t count = indices.size() / 3;
    std::vector<Triangle> triangles(count);
    std::vector<size_t> group(count);
    std::iota(group.begin(), group.end(), size_t{0});
    const auto root = [&](size_t i) {
        while (group[i] != i) {
            i = group[i] = group[group[i]];
        }
        return i;
    };
    std::map<std::tuple<long, long, long>, std::vector<size_t>> touching;
    for (size_t i = 0; i < count; ++i) {
        const Vertex* corners[3];
        for (size_t k = 0; k < 3; ++k) {
            corners[k] = &vertices[indices[3 * i + k]];
        }
        triangles[i] = measure(corners);
        if (triangles[i].area < 1e-3f) {
            continue;
        }
        for (const Vertex* corner : corners) {
            auto& others = touching[{std::lround(corner->pos[0] * 4.0f), std::lround(corner->pos[1] * 4.0f),
                std::lround(corner->pos[2] * 4.0f)}];
            for (const size_t other : others) {
                if (continues(triangles[i], triangles[other])) {
                    group[root(i)] = root(other);
                }
            }
            others.push_back(i);
        }
    }

    std::vector<Pane> panes;
    for (size_t first = 0; first < count; ++first) {
        if (root(first) != first || triangles[first].area < 1e-3f) {
            continue;
        }
        const Triangle& t = triangles[first];
        const Vertex& origin = vertices[indices[3 * first]];
        const Vec at{origin.pos[0], origin.pos[1], origin.pos[2]};
        float least[2]{1e9f, 1e9f};
        float most[2]{-1e9f, -1e9f};
        for (size_t i = 0; i < 3 * count; ++i) {
            if (triangles[i / 3].area < 1e-3f || root(i / 3) != first) {
                continue;
            }
            const float* p = vertices[indices[i]].pos;
            const Vec d = Vec{p[0], p[1], p[2]} - at;
            const float along[2]{dot(d, t.across), dot(d, t.down)};
            for (int k = 0; k < 2; ++k) {
                least[k] = std::min(least[k], along[k]);
                most[k] = std::max(most[k], along[k]);
            }
        }
        Pane pane;
        pane.halfWidth = 0.5f * (most[0] - least[0]);
        pane.halfHeight = 0.5f * (most[1] - least[1]);
        const float a = 0.5f * (most[0] + least[0]);
        const float b = 0.5f * (most[1] + least[1]);
        pane.center = at + t.across * a + t.down * b;
        pane.across = t.across;
        pane.down = t.down;
        pane.normal = t.normal;
        pane.uvAcross = t.uvAcross;
        pane.uvDown = t.uvDown;
        for (int k = 0; k < 2; ++k) {
            pane.uv[k] = origin.uv[k] + t.uvAcross[k] * a + t.uvDown[k] * b;
        }
        pane.mtx = origin.mtx;
        panes.push_back(pane);
    }
    return panes;
}

void begin_windows() {
    g_found.clear();
}

void add_window(const Pane& pane, const Matrix34& matrix, const WindowRule& rule, const Geometry& geometry,
    float facing, const float eye[3]) {
    const Vec center = moved(matrix, pane.center, 1.0f);
    const Vec wide = moved(matrix, pane.across, 0.0f);
    const Vec high = moved(matrix, pane.down, 0.0f);
    const float width = length(wide);
    const float height = length(high);
    if (pane.halfWidth * width < kSmallest || pane.halfHeight * height < kSmallest || geometry.texture == 0) {
        return;
    }
    const Vec toEye = Vec{eye[0], eye[1], eye[2]} - center;
    Vec inward = normalize(moved(matrix, pane.normal, 0.0f));
    if (facing < 0.0f || (facing == 0.0f && dot(inward, toEye) < 0.0f)) {
        inward = inward * -1.0f;
    }
    if (inward[1] > 0.7f || length(toEye) > kReach) {
        return;  // in the floor, or too far
    }
    Vec dir;
    constexpr float kDegree = 3.14159265f / 180.0f;
    if (inward[1] < -0.7f) {
        dir = normalize(inward + Vec{0.25f, 0.0f, 0.18f});
    } else {
        const Vec flat = normalize({inward[0], 0.0f, inward[2]});
        const Vec side{flat[2], 0.0f, -flat[0]};
        const float turn = rule.turn * kDegree;
        const float slant = rule.slant * kDegree;
        dir = (flat * std::cos(turn) + side * std::sin(turn)) * std::cos(slant) +
              Vec{0.0f, -std::sin(slant), 0.0f};
    }

    Found found{};
    Light& light = found.light;
    std::ranges::copy(center, light.pos);
    std::ranges::copy(dir, light.dir);
    std::ranges::copy(wide * (1.0f / width), light.across);
    std::ranges::copy(high * (1.0f / height), light.down);
    light.halfWidth = pane.halfWidth * width;
    light.halfHeight = pane.halfHeight * height;
    light.halfDistance = kHalfDistance;
    light.shadowRange = 1e6f;
    light.cone[0] = 1.0f;
    for (int i = 0; i < 2; ++i) {
        light.uv[i] = pane.uv[i];
        light.uvAcross[i] = pane.uvAcross[i] / width;
        light.uvDown[i] = pane.uvDown[i] / height;
    }
    for (int i = 0; i < 3; ++i) {
        light.color[i] = kBrightness * rule.bright * rule.tint[i];
    }
    light.texture = geometry.texture;
    light.wrap = geometry.flags >> GeomWrapShiftS & 15;
    light.glass = rule.glass;
    std::ranges::copy(rule.pane, light.pane);
    // Counts from the middle of its beam.
    found.distance = length(toEye - dir * std::clamp(dot(toEye, dir), 0.0f, 1500.0f));
    // Models can show the same window twice, once for each side.
    const bool known = std::ranges::any_of(g_found, [&](const Found& other) {
        const Vec d = Vec{other.light.pos[0], other.light.pos[1], other.light.pos[2]} - center;
        return length(d) < 15.0f;
    });
    if (!known) {
        g_found.push_back(found);
    }
}

void finish_windows(FrameData& frame, const std::array<float, 3>& amount) {
    if (amount[0] + amount[1] + amount[2] <= 0.001f || g_found.empty()) {
        return;
    }
    std::ranges::sort(g_found, {}, &Found::distance);
    // The last ones fade, so none goes out at once.
    const float limit = g_found.size() > kMostWindows ? g_found[kMostWindows].distance : kReach;
    g_found.resize(std::min(g_found.size(), kMostWindows));
    for (Found& found : g_found) {
        const float shown = std::clamp((limit - found.distance) / (0.2f * limit), 0.0f, 1.0f);
        for (int i = 0; i < 3; ++i) {
            found.light.color[i] *= amount[i] * shown;
        }
        if (shown > 0.0f) {
            frame.lights.push_back(found.light);
        }
    }
}

}  // namespace pt
