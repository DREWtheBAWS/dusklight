#include "lawn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>

#include <fmt/format.h>

#include "d/d_com_inf_game.h"
#include "dev.hpp"
#include "materials.hpp"

namespace pt {
namespace {

// The land is cut into squares. Each has a place for this many blades in one large buffer.
constexpr float kTile = 300.0f;
constexpr uint32_t kBlades = 4096;
constexpr uint32_t kSlots = 560;
constexpr uint32_t kJobTiles = 24;  // made in one go
constexpr uint32_t kBladePoints = 8;
constexpr uint32_t kMovers = 16;

struct GrassStyle {
    float height = 20.0f;
    float width = 1.5f;
    float thick = 1.0f;
    float green = 1.0f;
    float wind = 1.0f;
    std::array<float, 3> tip{1.0f, 1.0f, 1.0f};
    float wild = 1.0f;
    float far = 3000.0f;
    // What the blades themselves depend on. The rest can change without growing them again.
    [[nodiscard]] auto grown() const { return std::tuple{height, width, thick, green}; }
};

struct GrassRule {
    std::string stage;
    int room = -1;
    GrassStyle style;
};

struct GpuBlade {
    float pos[3];
    uint32_t normal;
    uint32_t color;
    uint32_t size;
    uint32_t random;
    float rank;
};
static_assert(sizeof(GpuBlade) == 32);

struct GpuFrame {
    float projFromWorld[16];
    float viewFromWorld[3][4];
    float eye[3];
    float pixel;
    float time;
    float sway;
    float wild;
    float far;
    float tip[3];
    float movers;
    float mover[2 * kMovers][4];
};
static_assert(sizeof(GpuFrame) == 160 + 32 * kMovers);

using Cell = std::pair<int, int>;

struct Patch {
    LawnGround ground;
    std::map<Cell, std::vector<uint32_t>> cells;  // first vertices of the triangles that reach into it
};

struct Tile {
    uint32_t slot = ~0u;
    uint32_t count = 0;
    std::array<uint32_t, 17> upTo{};  // how many blades have a rank below i / 16
    float low = 0.0f;
    float high = 0.0f;
    bool dirty = true;
    bool growing = false;
};

struct Grown {
    Cell cell;
    std::vector<GpuBlade> blades;
};

struct Upload {
    uint32_t slot;
    std::vector<GpuBlade> blades;
};
struct Draw {
    uint32_t first;
    uint32_t count;
};
struct Order {
    uint64_t id;
    std::vector<Upload> uploads;
    std::vector<Draw> draws;
};
struct Payload {
    uint64_t order;
    GfxRange frame;
};

// Game thread only.
std::vector<GrassRule> g_rules;
std::vector<std::string> g_not;
GrassStyle g_style;
bool g_growing = false;  // anything here at all
std::string g_stage;
std::set<std::tuple<uint32_t, uint32_t, Layer>> g_known;
std::vector<std::shared_ptr<const Patch>> g_patches;
std::map<Cell, Tile> g_tiles;
std::vector<uint32_t> g_free;
std::future<std::vector<Grown>> g_job;
bool g_stale = false;  // what the job brings is no longer wanted
uint64_t g_nextOrder = 1;

std::mutex g_mutex;  // for what follows
std::string g_source;
bool g_newSource = false;
std::deque<Order> g_orders;

// Render worker only.
WGPURenderPipeline g_pipeline = nullptr;
WGPUBindGroupLayout g_layout = nullptr;
WGPUBuffer g_buffer = nullptr;
uint64_t g_key = 0;

bool fits(std::string_view pattern, std::string_view name) {
    if (pattern.ends_with('*')) {
        return name.starts_with(pattern.substr(0, pattern.size() - 1));
    }
    return pattern == name;
}

Cell cell_of(float x, float z) {
    return {static_cast<int>(std::floor(x / kTile)), static_cast<int>(std::floor(z / kTile))};
}

uint32_t hash(uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ v >> 16;
}

struct Random {
    uint32_t state;
    float next() {
        state = hash(state + 0x9e3779b9u);
        return static_cast<float>(state >> 8) / 16777216.0f;
    }
};

uint32_t byte(float v) {
    return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

uint32_t signed_half(float v) {
    return static_cast<uint32_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f)) & 0xFFFFu;
}

uint32_t half(float v) {
    return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 65535.0f));
}

// Smooth hills between 0 and 1, about this wide.
float hills(float x, float z, float wide, uint32_t seed) {
    const auto corner = [&](int i, int k) {
        return static_cast<float>(hash(static_cast<uint32_t>(i) * 73856093u ^ static_cast<uint32_t>(k) * 19349663u ^ seed) >> 8) /
               16777216.0f;
    };
    x /= wide;
    z /= wide;
    const float fx = std::floor(x);
    const float fz = std::floor(z);
    const int i = static_cast<int>(fx);
    const int k = static_cast<int>(fz);
    float u = x - fx;
    float v = z - fz;
    u = u * u * (3.0f - 2.0f * u);
    v = v * v * (3.0f - 2.0f * v);
    return std::lerp(std::lerp(corner(i, k), corner(i + 1, k), u), std::lerp(corner(i, k + 1), corner(i + 1, k + 1), u), v);
}

using Color = std::array<float, 4>;

int wrapped(int at, int size, uint32_t mode) {
    if (mode == 0) {
        return std::clamp(at, 0, size - 1);
    }
    const int period = mode == 2 ? 2 * size : size;
    at %= period;
    at = at < 0 ? at + period : at;
    return mode == 2 && at >= size ? period - 1 - at : at;
}

Color color_bytes(uint32_t c) {
    return {static_cast<float>(c & 255) / 255.0f, static_cast<float>(c >> 8 & 255) / 255.0f,
        static_cast<float>(c >> 16 & 255) / 255.0f, static_cast<float>(c >> 24) / 255.0f};
}

// Averaged over a few pixels: a blade shouldn't take the color of one dark speck.
Color sample(const LawnImage& image, float u, float v) {
    const int w = static_cast<int>(image.width);
    const int h = static_cast<int>(image.height);
    if (!std::isfinite(u) || !std::isfinite(v) || std::abs(u) > 1e5f || std::abs(v) > 1e5f) {
        return {};
    }
    const int x = static_cast<int>(std::floor(u * static_cast<float>(w)));
    const int y = static_cast<int>(std::floor(v * static_cast<float>(h)));
    Color sum{};
    constexpr std::array<std::array<int, 2>, 5> kAround{{{0, 0}, {2, 1}, {-1, 2}, {-2, -1}, {1, -2}}};
    for (const auto& o : kAround) {
        const size_t at = (static_cast<size_t>(wrapped(y + o[1], h, image.wrapT)) * image.width +
                              static_cast<size_t>(wrapped(x + o[0], w, image.wrapS))) *
                          4;
        for (size_t c = 0; c < 4; ++c) {
            sum[c] += static_cast<float>(image.rgba[at + c]) / (255.0f * kAround.size());
        }
    }
    return sum;
}

// Like materialColor in scene.hlsli.
Color color_at(const LawnGround& ground, const Vertex* v, const std::array<float, 3>& w) {
    const Geometry& g = ground.geometry;
    float uv[2]{};
    float uv2[2]{};
    Color vertex{};
    for (size_t i = 0; i < 3; ++i) {
        const Color c = color_bytes(v[i].color);
        for (size_t k = 0; k < 4; ++k) {
            vertex[k] += c[k] * w[i];
        }
        for (size_t k = 0; k < 2; ++k) {
            uv[k] += v[i].uv[k] * w[i];
            uv2[k] += v[i].uv2[k] * w[i];
        }
    }
    const Color base = (g.flags & GeomVertexColor) != 0 ? vertex : color_bytes(g.matColor);
    Color color = base;
    if (ground.image != nullptr) {
        const Color texel = sample(*ground.image, uv[0], uv[1]);
        for (size_t c = 0; c < 4; ++c) {
            color[c] *= texel[c];
        }
    }
    for (size_t c = 0; c < 4; ++c) {
        color[c] *= g.tint[c];
    }
    if ((g.flags & GeomFade) != 0 && ground.fade != nullptr) {
        const float* from = (g.flags & GeomFadeUv2) != 0 ? uv2 : uv;
        const auto& m = g.fadeMatrix;
        const Color texel = sample(*ground.fade, m[0][0] * from[0] + m[0][1] * from[1] + m[0][2],
            m[1][0] * from[0] + m[1][1] * from[1] + m[1][2]);
        const float part = (g.flags & GeomFadeInverse) != 0 ? vertex[3] : 1.0f - vertex[3];
        for (size_t c = 0; c < 3; ++c) {
            color[c] += (texel[c] * g.fadeTint[c] * base[c] - color[c]) * part;
        }
    }
    return color;
}

// 1 where grass is painted, 0 on earth, rock and sand.
float greenness(const Color& c, float wanted) {
    const float green = std::max(c[1], 1e-3f);
    const float overRed = green / std::max(c[0], 1e-3f);
    const float overBlue = c[2] / green;
    const float least = 0.86f + 0.1f * (wanted - 1.0f);
    return std::clamp((overRed - least) / 0.14f, 0.0f, 1.0f) * std::clamp((0.9f - overBlue) / 0.14f, 0.0f, 1.0f) *
           std::clamp((green - 0.03f) / 0.05f, 0.0f, 1.0f);
}

struct Hit {
    float y;
    const LawnGround* ground;
    const Vertex* corner;
    std::array<float, 3> weights;
};

Grown grow(const Cell& cell, const std::vector<std::shared_ptr<const Patch>>& patches, const GrassStyle& style) {
    Grown out{cell, {}};
    struct Triangle {
        const LawnGround* ground;
        const Vertex* corner;
    };
    std::vector<Triangle> triangles;
    for (const auto& patch : patches) {
        if (const auto here = patch->cells.find(cell); here != patch->cells.end()) {
            for (const uint32_t first : here->second) {
                triangles.push_back({&patch->ground, &patch->ground.vertices[first]});
            }
        }
    }
    if (triangles.empty()) {
        return out;
    }
    Random random{hash(static_cast<uint32_t>(cell.first) * 73856093u ^ static_cast<uint32_t>(cell.second) * 19349663u)};
    const float shiftX = random.next();
    const float shiftZ = random.next();
    std::vector<Hit> hits;
    for (uint32_t i = 0; i < kBlades; ++i) {
        // Spreads evenly however many of them are taken.
        const auto number = static_cast<double>(i + 1);
        Random own{hash(random.state ^ i)};
        if (own.next() > style.thick) {
            continue;
        }
        const double offX = (own.next() - 0.5) * 0.03;
        const double offZ = (own.next() - 0.5) * 0.03;
        double at[2]{shiftX + offX + number * 0.7548776662466927, shiftZ + offZ + number * 0.5698402909980532};
        const float x = (static_cast<float>(cell.first) + static_cast<float>(at[0] - std::floor(at[0]))) * kTile;
        const float z = (static_cast<float>(cell.second) + static_cast<float>(at[1] - std::floor(at[1]))) * kTile;
        hits.clear();
        for (const Triangle& t : triangles) {
            const float* a = t.corner[0].pos;
            const float* b = t.corner[1].pos;
            const float* c = t.corner[2].pos;
            const float area = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2]);
            const float w1 = ((x - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (z - a[2])) / area;
            const float w2 = ((b[0] - a[0]) * (z - a[2]) - (x - a[0]) * (b[2] - a[2])) / area;
            if (!(w1 >= 0.0f && w2 >= 0.0f && w1 + w2 <= 1.0f)) {
                continue;
            }
            const std::array<float, 3> w{1.0f - w1 - w2, w1, w2};
            hits.push_back({a[1] * w[0] + b[1] * w[1] + c[1] * w[2], t.ground, t.corner, w});
        }
        std::ranges::sort(hits, std::greater{}, &Hit::y);
        for (size_t h = 0; h < hits.size() && out.blades.size() < kBlades; ++h) {
            const Hit& hit = hits[h];
            if (hit.ground->layer != Layer::Solid || hit.ground->bare) {
                continue;
            }
            const bool covered = std::any_of(hits.begin(), hits.begin() + static_cast<ptrdiff_t>(h), [&](const Hit& above) {
                const float over = above.y - hit.y;
                return above.ground->layer == Layer::Solid ? over < 60.0f :
                       above.ground->layer == Layer::Water ? over > 6.0f && over < 2000.0f :
                                                             false;
            });
            if (covered) {
                continue;
            }
            Color color = color_at(*hit.ground, hit.corner, hit.weights);
            for (const Hit& layer : hits) {
                if (layer.ground->layer == Layer::Paint && std::abs(layer.y - hit.y) < 16.0f) {
                    const Color paint = color_at(*layer.ground, layer.corner, layer.weights);
                    const float part = std::clamp(paint[3], 0.0f, 1.0f);
                    for (size_t c = 0; c < 3; ++c) {
                        color[c] += (paint[c] - color[c]) * part;
                    }
                }
            }
            float normal[3]{};
            for (size_t k = 0; k < 3; ++k) {
                for (int c = 0; c < 3; ++c) {
                    normal[c] += hit.weights[k] *
                                 static_cast<float>(static_cast<int32_t>(hit.corner[k].nrm << (22 - c * 10)) >> 22) / 511.0f;
                }
            }
            const float length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
            if (!(length > 0.1f)) {
                continue;
            }
            const float upright = normal[1] / length;
            const float green = greenness(color, style.green) * std::clamp((upright - 0.66f) / 0.14f, 0.0f, 1.0f);
            // In tufts, with thinner places between them.
            const float tufts = hills(x, z, 42.0f, 1) * 0.6f + hills(x, z, 150.0f, 2) * 0.4f;
            if (own.next() * 0.9f + 0.05f > green * std::clamp(0.35f + 1.5f * tufts, 0.0f, 1.0f)) {
                continue;
            }
            const float tall = style.height * (0.5f + 0.5f * green) * (0.4f + 1.1f * tufts) * (0.7f + 0.6f * own.next());
            GpuBlade blade{};
            blade.pos[0] = x;
            blade.pos[1] = hit.y - 1.0f;
            blade.pos[2] = z;
            blade.normal = signed_half(normal[0] / length) | signed_half(normal[2] / length) << 16;
            blade.color = byte(color[0]) | byte(color[1]) << 8 | byte(color[2]) << 16 | 255u << 24;
            blade.size = half(tall / 128.0f) | half(style.width * (0.7f + 0.6f * own.next()) / 128.0f) << 16;
            blade.random = byte(own.next()) | byte(own.next()) << 8 | byte(own.next()) << 16 | byte(own.next()) << 24;
            blade.rank = static_cast<float>(i) / kBlades;
            out.blades.push_back(blade);
        }
    }
    return out;
}

void drop_tiles() {
    for (auto& [cell, tile] : g_tiles) {
        if (tile.slot != ~0u) {
            g_free.push_back(tile.slot);
        }
    }
    g_tiles.clear();
    g_stale = g_job.valid();
}

}  // namespace

void load_grass_rules(const std::string& text, std::string& error) {
    g_rules.clear();
    g_not.clear();
    std::istringstream lines{text};
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
        std::istringstream in{line.substr(0, line.find('#'))};
        GrassRule rule;
        if (!(in >> rule.stage)) {
            continue;
        }
        const auto wrong = [&](std::string_view what) { error += fmt::format("grass.txt:{}: {}\n", number, what); };
        std::string room;
        if (!(in >> room)) {
            wrong("needs a room number or *");
            continue;
        }
        if (rule.stage == "not") {
            std::ranges::transform(room, room.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            g_not.push_back(room);
            continue;
        }
        if (room != "*" && (room.find_first_not_of("0123456789") != std::string::npos || room.size() > 3)) {
            wrong("needs a room number or *");
            continue;
        }
        rule.room = room == "*" ? -1 : std::stoi(room);
        GrassStyle& s = rule.style;
        std::string word;
        bool good = true;
        while (good && in >> word) {
            const auto read = [&](float& value, float low, float high, float scale = 1.0f) {
                good = static_cast<bool>(in >> value);
                value = std::clamp(value, low, high) * scale;
            };
            if (word == "height") {
                read(s.height, 1.0f, 60.0f);
            } else if (word == "width") {
                read(s.width, 0.2f, 20.0f);
            } else if (word == "thick") {
                read(s.thick, 0.0f, 100.0f, 0.01f);
            } else if (word == "green") {
                read(s.green, 0.0f, 300.0f, 0.01f);
            } else if (word == "wind") {
                read(s.wind, 0.0f, 500.0f, 0.01f);
            } else if (word == "wild") {
                read(s.wild, 0.0f, 300.0f, 0.01f);
            } else if (word == "far") {
                read(s.far, 300.0f, 3600.0f);
            } else if (word == "tip") {
                good = static_cast<bool>(in >> s.tip[0] >> s.tip[1] >> s.tip[2]);
            } else {
                good = false;
            }
        }
        if (good) {
            g_rules.push_back(rule);
        } else {
            wrong(fmt::format("doesn't understand \"{}\"", word));
        }
    }
    forget_lawn();
}

bool begin_lawn(float amount) {
    const char* stage = dComIfGp_getStartStageName();
    const int room = dComIfGp_roomControl_getStayNo();
    const auto before = g_style.grown();
    const bool grew = g_growing;
    g_growing = false;
    if (stage != nullptr && amount > 0.0f) {
        if (g_stage != stage) {
            g_stage = stage;
            forget_lawn();
        }
        // Between two rooms the last one counts.
        const auto rule = std::ranges::find_if(g_rules, [&](const GrassRule& r) {
            return fits(r.stage, stage) && (r.room < 0 || r.room == room);
        });
        if (rule != g_rules.end()) {
            g_style = rule->style;
            const auto override_value = [](const char* name, float& value, float scale) {
                long long number = -1;
                dev::override_option(name, number);
                if (number >= 0) {
                    value = static_cast<float>(number) * scale;
                }
            };
            override_value("grassHeight", g_style.height, 1.0f);
            override_value("grassWidth", g_style.width, 0.1f);
            override_value("grassWind", g_style.wind, 0.01f);
            override_value("grassGreen", g_style.green, 0.01f);
            g_style.thick = std::min(g_style.thick * amount, 1.0f);
            g_growing = g_style.thick > 0.0f;
        }
    }
    if (g_growing && (!grew || g_style.grown() != before)) {
        drop_tiles();
    }
    return g_growing;
}

bool lawn_leaves_out(const char* texture, const char* material) {
    return std::ranges::any_of(g_not, [&](const std::string& pattern) {
        return (texture != nullptr && name_fits(pattern.c_str(), texture)) ||
               (material != nullptr && name_fits(pattern.c_str(), material));
    });
}

bool lawn_knows(uint32_t mesh, uint32_t shape, Layer layer) {
    return g_known.contains({mesh, shape, layer});
}

void add_lawn_ground(LawnGround ground) {
    g_known.insert({ground.mesh, ground.shape, ground.layer});
    auto patch = std::make_shared<Patch>();
    std::vector<Vertex>& all = ground.vertices;
    // Only what can be seen from above.
    std::vector<Vertex> facing;
    for (size_t i = 0; i + 2 < all.size(); i += 3) {
        const Vertex* v = &all[i];
        const float area = (v[1].pos[0] - v[0].pos[0]) * (v[2].pos[2] - v[0].pos[2]) -
                           (v[2].pos[0] - v[0].pos[0]) * (v[1].pos[2] - v[0].pos[2]);
        float up = 0.0f;
        for (int k = 0; k < 3; ++k) {
            up += static_cast<float>(static_cast<int32_t>(v[k].nrm << 12) >> 22);
        }
        if (std::abs(area) > 1.0f && (up > 0.0f || ground.layer == Layer::Water)) {
            facing.insert(facing.end(), v, v + 3);
        }
    }
    all = std::move(facing);
    for (size_t i = 0; i + 2 < all.size(); i += 3) {
        const Vertex* v = &all[i];
        const auto [lowX, highX] = std::minmax({v[0].pos[0], v[1].pos[0], v[2].pos[0]});
        const auto [lowZ, highZ] = std::minmax({v[0].pos[2], v[1].pos[2], v[2].pos[2]});
        const Cell from = cell_of(lowX, lowZ);
        const Cell to = cell_of(highX, highZ);
        if (to.first - from.first > 400 || to.second - from.second > 400) {
            continue;  // the sky and the like
        }
        for (int z = from.second; z <= to.second; ++z) {
            for (int x = from.first; x <= to.first; ++x) {
                patch->cells[{x, z}].push_back(static_cast<uint32_t>(i));
            }
        }
    }
    if (patch->cells.empty()) {
        return;
    }
    for (const auto& [cell, triangles] : patch->cells) {
        if (const auto tile = g_tiles.find(cell); tile != g_tiles.end()) {
            tile->second.dirty = true;
        }
    }
    patch->ground = std::move(ground);
    g_patches.push_back(std::move(patch));
}

void forget_lawn_mesh(uint32_t mesh) {
    std::erase_if(g_known, [&](const auto& key) { return std::get<0>(key) == mesh; });
    for (const auto& patch : g_patches) {
        if (patch->ground.mesh == mesh) {
            for (const auto& [cell, triangles] : patch->cells) {
                if (const auto tile = g_tiles.find(cell); tile != g_tiles.end()) {
                    tile->second.dirty = true;
                }
            }
        }
    }
    std::erase_if(g_patches, [&](const auto& patch) { return patch->ground.mesh == mesh; });
}

void forget_lawn() {
    g_known.clear();
    g_patches.clear();
    drop_tiles();
}

uint32_t push_lawn(const FrameData& frame, const GfxService* gfx, ModContext* ctx, GfxDrawTypeHandle type) {
    if (!g_growing || g_patches.empty()) {
        return 0;
    }
    if (g_free.empty() && g_tiles.empty()) {
        for (uint32_t i = 0; i < kSlots; ++i) {
            g_free.push_back(kSlots - 1 - i);
        }
    }
    const FrameConstants& c = frame.constants;
    Order order{g_nextOrder++, {}, {}};

    if (g_job.valid() && g_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        std::vector<Grown> grown = g_job.get();
        for (Grown& g : grown) {
            const auto found = g_tiles.find(g.cell);
            if (g_stale || found == g_tiles.end()) {
                continue;
            }
            Tile& tile = found->second;
            tile.growing = false;
            tile.count = static_cast<uint32_t>(g.blades.size());
            if (tile.count == 0) {
                if (tile.slot != ~0u) {
                    g_free.push_back(tile.slot);
                    tile.slot = ~0u;
                }
                continue;
            }
            if (tile.slot == ~0u) {
                if (g_free.empty()) {
                    tile.count = 0;
                    continue;
                }
                tile.slot = g_free.back();
                g_free.pop_back();
            }
            tile.low = 1e9f;
            tile.high = -1e9f;
            tile.upTo = {};
            for (const GpuBlade& b : g.blades) {
                tile.low = std::min(tile.low, b.pos[1]);
                tile.high = std::max(tile.high, b.pos[1]);
                for (uint32_t i = static_cast<uint32_t>(b.rank * 16.0f) + 1; i <= 16; ++i) {
                    ++tile.upTo[i];
                }
            }
            order.uploads.push_back({tile.slot, std::move(g.blades)});
        }
        g_stale = false;
    }

    // Around the eye, which squares are there, and which to grow next.
    const Cell middle = cell_of(c.eye[0], c.eye[2]);
    const int reach = static_cast<int>(std::ceil(g_style.far / kTile));
    const auto distance_to = [&](const Cell& cell) {
        const float x = std::max(std::abs((static_cast<float>(cell.first) + 0.5f) * kTile - c.eye[0]) - 0.5f * kTile, 0.0f);
        const float z = std::max(std::abs((static_cast<float>(cell.second) + 0.5f) * kTile - c.eye[2]) - 0.5f * kTile, 0.0f);
        return std::sqrt(x * x + z * z);
    };
    for (auto it = g_tiles.begin(); it != g_tiles.end();) {
        if (distance_to(it->first) > g_style.far + 2.0f * kTile) {
            if (it->second.slot != ~0u) {
                g_free.push_back(it->second.slot);
            }
            it = g_tiles.erase(it);
        } else {
            ++it;
        }
    }
    std::vector<std::pair<float, Cell>> wanted;
    for (int z = -reach; z <= reach; ++z) {
        for (int x = -reach; x <= reach; ++x) {
            const Cell cell{middle.first + x, middle.second + z};
            const float away = distance_to(cell);
            if (away < g_style.far) {
                if (const Tile& tile = g_tiles[cell]; tile.dirty && !tile.growing) {
                    wanted.emplace_back(away, cell);
                }
            }
        }
    }
    if (!g_job.valid() && !wanted.empty()) {
        const size_t count = std::min<size_t>(wanted.size(), kJobTiles);
        std::ranges::partial_sort(wanted, wanted.begin() + static_cast<ptrdiff_t>(count));
        std::vector<Cell> cells;
        for (size_t i = 0; i < count; ++i) {
            cells.push_back(wanted[i].second);
            g_tiles[cells.back()].dirty = false;
            g_tiles[cells.back()].growing = true;
        }
        g_job = std::async(std::launch::async, [cells = std::move(cells), patches = g_patches, style = g_style] {
            std::vector<Grown> grown;
            for (const Cell& cell : cells) {
                grown.push_back(grow(cell, patches, style));
            }
            return grown;
        });
    }

    GfxRenderTargetLayout layout = GFX_RENDER_TARGET_LAYOUT_INIT;
    if (gfx->get_scene_target_layout(ctx, &layout) != MOD_OK || layout.color_attachment_count == 0) {
        return 0;
    }
    GpuFrame data{};
    std::memcpy(data.projFromWorld, c.projFromWorld, sizeof(data.projFromWorld));
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            data.viewFromWorld[row][column] = c.worldFromView[row * 4 + column];
        }
    }
    std::memcpy(data.eye, c.eye, sizeof(data.eye));
    const float* p = c.projFromWorld;
    const float zoom = std::sqrt(p[1] * p[1] + p[5] * p[5] + p[9] * p[9]);
    data.pixel = 2.0f / (zoom * static_cast<float>(layout.color_attachments[0].height));
    data.time = c.time;
    data.sway = g_style.wind;
    data.wild = g_style.wild;
    data.far = g_style.far;
    std::ranges::copy(g_style.tip, data.tip);
    const uint32_t movers = std::min(c.mistMovers, kMovers);
    data.movers = static_cast<float>(movers);
    std::memcpy(data.mover, c.movers, movers * 2 * sizeof(data.mover[0]));

    uint32_t total = 0;
    const auto& m = c.projFromWorld;
    for (const auto& [cell, tile] : g_tiles) {
        const float away = distance_to(cell);
        if (tile.slot == ~0u || tile.count == 0 || away > g_style.far) {
            continue;
        }
        // Left out when all corners lie beyond the same edge of the screen.
        uint32_t beyond = 15;
        for (int k = 0; k < 8 && beyond != 0; ++k) {
            const float x = (static_cast<float>(cell.first) + static_cast<float>(k & 1)) * kTile + ((k & 1) != 0 ? 30.0f : -30.0f);
            const float y = (k & 2) != 0 ? tile.high + 60.0f : tile.low;
            const float z = (static_cast<float>(cell.second) + static_cast<float>(k >> 2)) * kTile + ((k >> 2) != 0 ? 30.0f : -30.0f);
            const float cx = m[0] * x + m[4] * y + m[8] * z + m[12];
            const float cy = m[1] * x + m[5] * y + m[9] * z + m[13];
            const float cw = m[3] * x + m[7] * y + m[11] * z + m[15];
            beyond &= (cx < -cw ? 1u : 0u) | (cx > cw ? 2u : 0u) | (cy < -cw ? 4u : 0u) | (cy > cw ? 8u : 0u);
        }
        if (beyond != 0) {
            continue;
        }
        // The widest blades decide, see lawn.wgsl.
        const float share = std::min(1.3f * g_style.width / (data.pixel * std::max(away, 1.0f) * 1.25f), 1.0f);
        const uint32_t count = std::min(tile.upTo[static_cast<size_t>(std::ceil(std::max(share, 0.05f) * 16.0f))], tile.count);
        if (count > 0) {
            order.draws.push_back({tile.slot * kBlades, count});
            total += count;
        }
    }
    if (order.draws.empty() && order.uploads.empty()) {
        return 0;
    }
    Payload payload{order.id, {}};
    if (gfx->push_uniform(ctx, &data, sizeof(data), &payload.frame) != MOD_OK) {
        return 0;
    }
    {
        std::lock_guard lock{g_mutex};
        g_orders.push_back(std::move(order));
    }
    return gfx->push_draw(ctx, type, &payload, sizeof(payload)) == MOD_OK ? total : 0;
}

void set_lawn_shader(const std::string& source) {
    std::lock_guard lock{g_mutex};
    g_source = source;
    g_newSource = true;
}

namespace {

void release_pipeline() {
    if (g_pipeline != nullptr) {
        wgpuRenderPipelineRelease(g_pipeline);
        wgpuBindGroupLayoutRelease(g_layout);
        g_pipeline = nullptr;
    }
}

bool ensure_pipeline(WGPUDevice device, const GfxRenderTargetLayout& layout, bool reversedZ) {
    std::string source;
    {
        std::lock_guard lock{g_mutex};
        if (!g_newSource && g_key == layout.key) {
            return g_pipeline != nullptr;
        }
        g_newSource = false;
        source = g_source;
    }
    g_key = layout.key;
    release_pipeline();
    uint32_t normalAt = ~0u;
    for (uint32_t i = 0; i < layout.color_attachment_count; ++i) {
        if (layout.color_attachments[i].semantic == GFX_ATTACHMENT_NORMAL) {
            normalAt = i;
        }
    }
    if (normalAt == ~0u) {
        return false;  // they come with the next frame
    }
    const std::string from = "@location(1) normal: vec4f";
    if (const size_t at = source.find(from); at != std::string::npos) {
        source.replace(at, from.size(), fmt::format("@location({}) normal: vec4f", normalAt));
    }
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = {source.data(), source.size()};
    WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    moduleDesc.nextInChain = &wgsl.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(device, &moduleDesc);
    if (module == nullptr) {
        return false;
    }
    WGPUColorTargetState targets[GFX_MAX_COLOR_ATTACHMENTS];
    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = module;
    fragment.entryPoint = {"fs_main", WGPU_STRLEN};
    fragment.targetCount = gfx_init_color_target_states(&layout, targets, nullptr, WGPUColorWriteMask_All);
    targets[normalAt].writeMask = WGPUColorWriteMask_All;
    fragment.targets = targets;
    WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
    depth.format = layout.depth_stencil_format;
    depth.depthWriteEnabled = WGPUOptionalBool_True;
    depth.depthCompare = reversedZ ? WGPUCompareFunction_GreaterEqual : WGPUCompareFunction_LessEqual;
    WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    desc.label = {"Grass", WGPU_STRLEN};
    desc.vertex.module = module;
    desc.vertex.entryPoint = {"vs_main", WGPU_STRLEN};
    desc.primitive.topology = WGPUPrimitiveTopology_TriangleStrip;
    desc.primitive.cullMode = WGPUCullMode_None;
    desc.depthStencil = &depth;
    desc.multisample.count = layout.sample_count;
    desc.fragment = &fragment;
    g_pipeline = wgpuDeviceCreateRenderPipeline(device, &desc);
    wgpuShaderModuleRelease(module);
    if (g_pipeline == nullptr) {
        return false;
    }
    g_layout = wgpuRenderPipelineGetBindGroupLayout(g_pipeline, 0);
    return true;
}

}  // namespace

void draw_lawn(ModContext*, const GfxDrawContext* ctx, const void* data, size_t, void*) {
    Payload payload;
    std::memcpy(&payload, data, sizeof(payload));
    std::vector<Upload> uploads;
    std::vector<Draw> draws;
    {
        std::lock_guard lock{g_mutex};
        while (!g_orders.empty() && g_orders.front().id <= payload.order) {
            // A frame that was never drawn still brings its blades.
            std::ranges::move(g_orders.front().uploads, std::back_inserter(uploads));
            draws = std::move(g_orders.front().draws);
            g_orders.pop_front();
        }
    }
    if (g_buffer == nullptr) {
        WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
        desc.label = {"Grass", WGPU_STRLEN};
        desc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
        desc.size = uint64_t{kSlots} * kBlades * sizeof(GpuBlade);
        g_buffer = wgpuDeviceCreateBuffer(ctx->device, &desc);
        if (g_buffer == nullptr) {
            return;
        }
    }
    if (!uploads.empty()) {
        WGPUQueue queue = wgpuDeviceGetQueue(ctx->device);
        for (const Upload& u : uploads) {
            wgpuQueueWriteBuffer(queue, g_buffer, uint64_t{u.slot} * kBlades * sizeof(GpuBlade), u.blades.data(),
                u.blades.size() * sizeof(GpuBlade));
        }
        wgpuQueueRelease(queue);
    }
    if (draws.empty() || !ensure_pipeline(ctx->device, ctx->layout, ctx->uses_reversed_z)) {
        return;
    }
    WGPUBindGroupEntry entries[2];
    for (uint32_t i = 0; i < 2; ++i) {
        entries[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        entries[i].binding = i;
    }
    entries[0].buffer = ctx->uniform_buffer;
    entries[0].offset = payload.frame.offset;
    entries[0].size = sizeof(GpuFrame);
    entries[1].buffer = g_buffer;
    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.layout = g_layout;
    desc.entryCount = 2;
    desc.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(ctx->device, &desc);
    if (group == nullptr) {
        return;
    }
    wgpuRenderPassEncoderSetPipeline(ctx->pass, g_pipeline);
    wgpuRenderPassEncoderSetBindGroup(ctx->pass, 0, group, 0, nullptr);
    for (const Draw& d : draws) {
        wgpuRenderPassEncoderDraw(ctx->pass, kBladePoints, d.count, 0, d.first);
    }
    wgpuBindGroupRelease(group);
}

void release_lawn() {
    if (g_job.valid()) {
        g_job.wait();
        g_job = {};
    }
    forget_lawn();
    g_free.clear();
    g_stale = false;
    release_pipeline();
    g_key = 0;
    if (g_buffer != nullptr) {
        wgpuBufferRelease(g_buffer);
        g_buffer = nullptr;
    }
    std::lock_guard lock{g_mutex};
    g_orders.clear();
}

}  // namespace pt
