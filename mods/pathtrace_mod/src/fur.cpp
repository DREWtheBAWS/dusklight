#include "fur.hpp"

#include "materials.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <sstream>

namespace pt {
namespace {

constexpr size_t kMaxStrands = 220000;  // per shape
constexpr uint32_t kRibbonPoints = 10;  // SEGMENTS in fur.wgsl, plus one, times two
constexpr uint32_t kNodes = 8;          // places along a hair, NODES in fur.wgsl
constexpr uint32_t kNowhere = ~0u;

using Vec3 = std::array<float, 3>;

Vec3 operator+(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
Vec3 operator-(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Vec3 operator*(const Vec3& a, float b) {
    return {a[0] * b, a[1] * b, a[2] * b};
}
float dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec3 normalize(const Vec3& a) {
    return a * (1.0f / std::max(std::sqrt(dot(a, a)), 1e-6f));
}
Vec3 turn(const Matrix34& m, const Vec3& v) {
    return {m.m[0][0] * v[0] + m.m[0][1] * v[1] + m.m[0][2] * v[2],
        m.m[1][0] * v[0] + m.m[1][1] * v[1] + m.m[1][2] * v[2],
        m.m[2][0] * v[0] + m.m[2][1] * v[1] + m.m[2][2] * v[2]};
}
Vec3 move(const Matrix34& m, const Vec3& v) {
    return turn(m, v) + Vec3{m.m[0][3], m.m[1][3], m.m[2][3]};
}
// Back into the space of a joint. Good enough while joints are not stretched one way.
Vec3 turn_back(const Matrix34& m, const Vec3& v) {
    return {m.m[0][0] * v[0] + m.m[1][0] * v[1] + m.m[2][0] * v[2],
        m.m[0][1] * v[0] + m.m[1][1] * v[1] + m.m[2][1] * v[2],
        m.m[0][2] * v[0] + m.m[1][2] * v[1] + m.m[2][2] * v[2]};
}

// These mirror the structs in res/fur.wgsl.
struct GpuPoint {
    Vec3 pos;
    uint32_t mtx;
    Vec3 normal;
    float pad0;
    Vec3 comb;
    float pad1;
};
static_assert(sizeof(GpuPoint) == 48);

struct GpuStrand {
    uint32_t corners[3];
    uint32_t place;
    uint32_t color;
    uint32_t lean;
    uint32_t firstNode;
    uint32_t pad;
};
static_assert(sizeof(GpuStrand) == 32);

// A place on the model, or a little past its edge.
struct GpuNode {
    uint32_t corners01;
    uint32_t corner2;
    uint32_t weights;  // of corners 1 and 2, a quarter of them, 16 bits each
    uint32_t color;
};
static_assert(sizeof(GpuNode) == 16);

struct GpuFrame {
    float projFromWorld[16];
    float viewFromWorld[3][4];
    float eye[3];
    float pixel;
    float length;
    float width;
    float lie;
    float droop;
    float dark;
    float bright;
    float count;
    float lift;  // above 0 for hair
};
static_assert(sizeof(GpuFrame) == 160);

struct Payload {
    Fur* fur;
    GfxRange frame;
    GfxRange matrices;
    uint32_t count;
};
static_assert(sizeof(Payload) <= GFX_INLINE_DRAW_PAYLOAD_SIZE);

std::vector<FurRule> g_rules;
std::mutex g_mutex;  // for what follows
std::string g_source;
bool g_newSource = false;
std::vector<WGPUBuffer> g_garbage;

// Render worker only.
WGPURenderPipeline g_pipeline = nullptr;
WGPUBindGroupLayout g_layout = nullptr;
uint64_t g_key = 0;

void release_pipeline() {
    if (g_pipeline != nullptr) {
        wgpuRenderPipelineRelease(g_pipeline);
        wgpuBindGroupLayoutRelease(g_layout);
        g_pipeline = nullptr;
    }
}

void release_garbage() {
    for (WGPUBuffer buffer : g_garbage) {
        wgpuBufferRelease(buffer);
    }
    g_garbage.clear();
}

bool inside(const std::vector<std::array<float, 2>>& outline, float x, float y) {
    bool in = false;
    for (size_t i = 0, j = outline.size() - 1; i < outline.size(); j = i++) {
        const auto& a = outline[i];
        const auto& b = outline[j];
        if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) {
            in = !in;
        }
    }
    return in;
}

// Smooth random numbers in space, -1 to 1.
float noise(const Vec3& at, uint32_t seed) {
    int cell[3];
    float f[3];
    for (int i = 0; i < 3; ++i) {
        const float low = std::floor(at[i]);
        cell[i] = static_cast<int>(low);
        f[i] = at[i] - low;
        f[i] = f[i] * f[i] * (3.0f - 2.0f * f[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        uint32_t h = seed;
        float w = 1.0f;
        for (int k = 0; k < 3; ++k) {
            const int o = i >> k & 1;
            h = (h ^ static_cast<uint32_t>(cell[k] + o)) * 0x9E3779B1u;
            h ^= h >> 15;
            w *= o != 0 ? f[k] : 1.0f - f[k];
        }
        h = (h * 0x85EBCA77u) ^ (h >> 13);
        sum += w * (static_cast<float>(h & 0xFFFF) / 32767.5f - 1.0f);
    }
    return sum;
}

float wrapped(float v, uint32_t size, uint32_t mode) {
    const auto n = static_cast<float>(size);
    v *= n;
    if (mode == 0) {
        return std::clamp(v, 0.0f, n - 0.01f);
    }
    const float period = mode == 2 ? 2.0f * n : n;
    v -= std::floor(v / period) * period;
    return std::clamp(v < n ? v : 2.0f * n - v, 0.0f, n - 0.01f);
}

// The last area that a pixel of the texture is in, if any.
const FurArea* area_at(const FurRule& rule, const FurSource& source, float x, float y) {
    const float scale = rule.style.size > 0.0f ? rule.style.size / static_cast<float>(source.width) : 1.0f;
    const FurArea* last = nullptr;
    for (const FurArea& area : rule.areas) {
        if (area.wide > 0.0f &&
            std::abs(static_cast<float>(source.width) / static_cast<float>(source.height) - area.wide) > 0.1f)
        {
            continue;
        }
        if (inside(area.outline, x * scale, y * scale)) {
            last = &area;
        }
    }
    return last;
}

// How long fur is at a pixel of the texture, 0 where none grows.
float length_at(const FurRule& rule, const FurSource& source, float x, float y) {
    const FurArea* area = area_at(rule, source, x, y);
    if (!source.bare.empty()) {
        const int px = std::clamp(static_cast<int>(x), 0, static_cast<int>(source.width) - 1);
        const int py = std::clamp(static_cast<int>(y), 0, static_cast<int>(source.height) - 1);
        const uint8_t bare = source.bare[static_cast<size_t>(py) * source.width + px];
        if (bare == 1 || (bare == 2 && (area == nullptr || !area->whole))) {
            return 0.0f;
        }
    }
    if (area == nullptr) {
        return !rule.areas.empty() && rule.areas.front().grows ? 0.0f : 1.0f;
    }
    if (!area->grows) {
        return 0.0f;
    }
    if (area->below < 1.0f) {
        const int px = std::clamp(static_cast<int>(x), 0, static_cast<int>(source.width) - 1);
        const int py = std::clamp(static_cast<int>(y), 0, static_cast<int>(source.height) - 1);
        const uint8_t* p = source.rgba.data() + (static_cast<size_t>(py) * source.width + px) * 4;
        if (0.3f * p[0] + 0.59f * p[1] + 0.11f * p[2] > area->below * 255.0f) {
            return 0.0f;
        }
    }
    return area->length;
}

// At a place in pixels: whether the texture is not transparent there.
bool solid(const FurSource& source, const std::array<float, 2>& at) {
    const float x = wrapped(at[0] / static_cast<float>(source.width), source.width, source.wrapS);
    const float y = wrapped(at[1] / static_cast<float>(source.height), source.height, source.wrapT);
    return source.rgba[(static_cast<size_t>(y) * source.width + static_cast<size_t>(x)) * 4 + 3] >= 128;
}

// The average around a pixel, without what isn't fur next to it.
Vec3 texture_color(const FurRule& rule, const FurSource& source, float x, float y, int reach) {
    Vec3 sum{};
    int count = 0;
    for (int dy = -reach; dy <= reach; ++dy) {
        for (int dx = -reach; dx <= reach; ++dx) {
            const int px = std::clamp(static_cast<int>(x) + dx, 0, static_cast<int>(source.width) - 1);
            const int py = std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(source.height) - 1);
            if ((dx != 0 || dy != 0) &&
                length_at(rule, source, static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f) <= 0.0f)
            {
                continue;
            }
            const uint8_t* p = source.rgba.data() + (static_cast<size_t>(py) * source.width + px) * 4;
            sum = sum + Vec3{p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f};
            ++count;
        }
    }
    return sum * (1.0f / static_cast<float>(count));
}

// Which way the lines painted on a texture run, as the cosine and sine of twice the angle, which are the same for both
// ways along a line.
struct Lines {
    std::vector<std::array<float, 2>> texels;
    uint32_t width = 0;
    uint32_t height = 0;
};

std::vector<float> blurred(const std::vector<float>& image, int width, int height, float sigma) {
    const int reach = static_cast<int>(std::ceil(3.0f * sigma));
    std::vector<float> kernel;
    for (int i = -reach; i <= reach; ++i) {
        kernel.push_back(std::exp(-0.5f * static_cast<float>(i * i) / (sigma * sigma)));
    }
    const float whole = std::accumulate(kernel.begin(), kernel.end(), 0.0f);
    std::vector<float> from = image;
    std::vector<float> to(image.size());
    for (const bool down : {false, true}) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float sum = 0.0f;
                for (int i = -reach; i <= reach; ++i) {
                    const int px = down ? x : std::clamp(x + i, 0, width - 1);
                    const int py = down ? std::clamp(y + i, 0, height - 1) : y;
                    sum += kernel[i + reach] * from[py * width + px];
                }
                to[y * width + x] = sum / whole;
            }
        }
        std::swap(from, to);
    }
    return from;
}

// Pixels where the style lets nothing grow: skin, and the partings between braids.
std::vector<uint8_t> find_bare(const FurSource& source, const FurStyle& style) {
    const int w = static_cast<int>(source.width);
    const int h = static_cast<int>(source.height);
    const size_t size = source.width * static_cast<size_t>(source.height);
    const float scale = style.size > 0.0f ? static_cast<float>(source.width) / style.size : 1.0f;
    std::vector<float> channels[3];
    for (int c = 0; c < 3; ++c) {
        channels[c].resize(size);
        for (size_t i = 0; i < size; ++i) {
            channels[c][i] = source.rgba[i * 4 + c] / 255.0f;
        }
        channels[c] = blurred(channels[c], w, h, 0.6f * scale);
    }
    std::vector<float> light(size);
    for (size_t i = 0; i < size; ++i) {
        light[i] = 0.3f * channels[0][i] + 0.59f * channels[1][i] + 0.11f * channels[2][i];
    }
    const std::vector<float> around = blurred(light, w, h, 2.6f * scale);
    std::vector<uint8_t> bare(size);
    for (size_t i = 0; i < size; ++i) {
        const bool skin = light[i] > 0.18f && channels[0][i] < style.red * channels[1][i];
        bare[i] = skin ? 1 : light[i] < style.parting * around[i] ? 2 : 0;
    }
    return bare;
}

Lines find_lines(const FurSource& source, float fine) {
    const int w = static_cast<int>(source.width);
    const int h = static_cast<int>(source.height);
    const size_t size = source.width * static_cast<size_t>(source.height);
    std::vector<float> light(size);
    std::vector<float> solid(size);
    for (size_t i = 0; i < size; ++i) {
        const uint8_t* p = source.rgba.data() + i * 4;
        light[i] = (0.3f * p[0] + 0.59f * p[1] + 0.11f * p[2]) / 255.0f;
        // Between the locks it is black.
        solid[i] = light[i] > 0.1f && p[3] >= 128 ? 1.0f : 0.0f;
    }
    // Only the thinnest lines are strands: wide light and dark bands run across them.
    std::vector<float> thin = blurred(light, w, h, 0.5f);
    const std::vector<float> wide = blurred(light, w, h, 1.4f);
    const std::vector<float> inner = blurred(solid, w, h, 0.8f);
    for (size_t i = 0; i < size; ++i) {
        thin[i] -= wide[i];
    }
    std::vector<float> level(size);
    std::vector<float> slope(size);
    for (int y = 1; y + 1 < h; ++y) {
        for (int x = 1; x + 1 < w; ++x) {
            const int i = y * w + x;
            const float gx = thin[i + 1] - thin[i - 1];
            const float gy = thin[i + w] - thin[i - w];
            const float weight = std::clamp((inner[i] - 0.75f) * 4.0f, 0.0f, 1.0f);
            level[i] = -weight * (gx * gx - gy * gy);
            slope[i] = -weight * 2.0f * gx * gy;
        }
    }
    level = blurred(level, w, h, fine);
    slope = blurred(slope, w, h, fine);
    Lines lines{{}, source.width, source.height};
    for (size_t i = 0; i < size; ++i) {
        const float length = std::sqrt(level[i] * level[i] + slope[i] * slope[i]) + 1e-12f;
        lines.texels.push_back({level[i] / length, slope[i] / length});
    }
    return lines;
}

// Direction at a place in texels, of length 1.
std::array<float, 2> line_at(const Lines& lines, float x, float y) {
    const int w = static_cast<int>(lines.width);
    const int h = static_cast<int>(lines.height);
    const float fx = std::floor(x - 0.5f);
    const float fy = std::floor(y - 0.5f);
    std::array<float, 2> sum{};
    for (int i = 0; i < 4; ++i) {
        const int px = std::clamp(static_cast<int>(fx) + (i & 1), 0, w - 1);
        const int py = std::clamp(static_cast<int>(fy) + (i >> 1), 0, h - 1);
        const float weight = ((i & 1) != 0 ? x - 0.5f - fx : 1.0f - (x - 0.5f - fx)) *
                             ((i >> 1) != 0 ? y - 0.5f - fy : 1.0f - (y - 0.5f - fy));
        for (int c = 0; c < 2; ++c) {
            sum[c] += weight * lines.texels[py * w + px][c];
        }
    }
    const float angle = 0.5f * std::atan2(sum[1], sum[0]);
    return {std::cos(angle), std::sin(angle)};
}

uint32_t byte(float v) {
    return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

uint32_t color_bytes(const Vec3& c) {
    return 0xFF000000u | byte(c[0]) | byte(c[1]) << 8 | byte(c[2]) << 16;
}

uint32_t signed_half(float v) {
    return static_cast<uint32_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f)) & 0xFFFF;
}

WGPUBuffer make_buffer(WGPUDevice device, const void* data, size_t size) {
    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.label = {"Fur", WGPU_STRLEN};
    desc.usage = WGPUBufferUsage_Storage;
    desc.size = (size + 3) & ~size_t{3};
    desc.mappedAtCreation = true;
    WGPUBuffer buffer = wgpuDeviceCreateBuffer(device, &desc);
    if (buffer != nullptr) {
        if (void* to = wgpuBufferGetMappedRange(buffer, 0, desc.size)) {
            std::memcpy(to, data, size);
        }
        wgpuBufferUnmap(buffer);
    }
    return buffer;
}

}  // namespace

struct Fur {
    FurStyle style;
    std::vector<GpuPoint> points;  // gone once they are on the GPU
    std::vector<GpuStrand> strands;
    std::vector<GpuNode> nodes;  // of hair
    uint32_t count = 0;
    // Made by the render worker.
    WGPUBuffer pointBuffer = nullptr;
    WGPUBuffer strandBuffer = nullptr;
    WGPUBuffer nodeBuffer = nullptr;

    ~Fur() {
        std::lock_guard lock{g_mutex};
        for (WGPUBuffer buffer : {pointBuffer, strandBuffer, nodeBuffer}) {
            if (buffer != nullptr) {
                g_garbage.push_back(buffer);
            }
        }
    }
};

void load_fur_rules(const std::string& text, std::string& error) {
    g_rules.clear();
    std::istringstream lines{text};
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
        std::istringstream in{line.substr(0, line.find('#'))};
        std::string first;
        if (!(in >> first)) {
            continue;
        }
        const auto complain = [&](const std::string& what) {
            error += fmt::format("fur.txt:{}: {}\n", number, what);
        };
        if (first == "on" || first == "off") {
            if (g_rules.empty()) {
                complain("an area comes after the fur it belongs to");
                continue;
            }
            FurArea area{first == "on"};
            std::string word;
            while (in >> word) {
                float x = 0.0f;
                float y = 0.0f;
                if (word.starts_with("length=")) {
                    area.length = std::strtof(word.c_str() + 7, nullptr);
                } else if (word.starts_with("below=")) {
                    area.below = std::strtof(word.c_str() + 6, nullptr);
                } else if (word.starts_with("wide=")) {
                    area.wide = std::strtof(word.c_str() + 5, nullptr);
                } else if (word.starts_with("share=")) {
                    area.share = std::strtof(word.c_str() + 6, nullptr);
                } else if (word == "whole") {
                    area.whole = true;
                } else if (std::sscanf(word.c_str(), "way=%f,%f", &x, &y) == 2) {
                    const float size = std::max(std::hypot(x, y), 1e-6f);
                    area.way = {x / size, y / size};
                } else if (std::sscanf(word.c_str(), "%f,%f", &x, &y) == 2) {
                    area.outline.push_back({x, y});
                } else {
                    complain("not a point: " + word);
                }
            }
            if (area.outline.size() >= 3) {
                g_rules.back().areas.push_back(std::move(area));
            } else {
                complain("an area needs three points");
            }
            continue;
        }
        std::transform(first.begin(), first.end(), first.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        FurRule rule{first};
        FurStyle& s = rule.style;
        std::string word;
        while (in >> word) {
            const size_t is = word.find('=');
            const std::string name = word.substr(0, is);
            const char* value = is != std::string::npos ? word.c_str() + is + 1 : "";
            const std::pair<const char*, float*> numbers[] = {{"length", &s.length},
                {"width", &s.width}, {"density", &s.density}, {"lie", &s.lie}, {"droop", &s.droop},
                {"tuft", &s.tuft}, {"tuftsize", &s.tuftSize}, {"wild", &s.wild},
                {"uneven", &s.uneven}, {"dark", &s.dark}, {"bright", &s.bright},
                {"outward", &s.outward}, {"follow", &s.follow}, {"lift", &s.lift},
                {"loose", &s.loose}, {"fill", &s.fill},
                {"early", &s.early}, {"paint", &s.paint}, {"fine", &s.fine}, {"size", &s.size},
                {"red", &s.red}, {"parting", &s.parting}};
            const auto it = std::find_if(std::begin(numbers), std::end(numbers),
                [&](const auto& entry) { return name == entry.first; });
            if (it != std::end(numbers)) {
                *it->second = std::strtof(value, nullptr);
            } else if (name != "comb" ||
                       std::sscanf(value, "%f,%f,%f", &s.comb[0], &s.comb[1], &s.comb[2]) != 3)
            {
                complain("unknown: " + word);
            }
        }
        g_rules.push_back(std::move(rule));
    }
}

const FurRule* find_fur(const char* texture, const char* material) {
    for (const char* name : {texture, material}) {
        for (const FurRule& rule : g_rules) {
            if (name != nullptr && name_fits(rule.pattern.c_str(), name)) {
                return &rule;
            }
        }
    }
    return nullptr;
}

namespace {

// The shape that hair lies on, to walk over.
class Ground {
public:
    struct Place {
        uint32_t triangle;
        float weights[3];
    };

    Ground(const std::vector<Vec3>& points, const std::vector<std::array<float, 2>>& texels,
        const std::vector<uint32_t>& indices)
        : m_points(points), m_texels(texels), m_indices(indices), m_next(indices.size(), kNowhere) {
        // Points in the same place are one, even where the texture has a seam.
        std::map<std::array<int, 3>, uint32_t> places;
        std::vector<uint32_t> same;
        for (const Vec3& p : points) {
            const std::array<int, 3> at{static_cast<int>(std::lround(p[0] * 200.0f)),
                static_cast<int>(std::lround(p[1] * 200.0f)), static_cast<int>(std::lround(p[2] * 200.0f))};
            same.push_back(places.try_emplace(at, static_cast<uint32_t>(places.size())).first->second);
        }
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> edges;
        for (uint32_t i = 0; i < indices.size(); ++i) {
            edges[{same[indices[i]], same[indices[next(i)]]}] = i;
        }
        for (uint32_t i = 0; i < indices.size(); ++i) {
            const auto it = edges.find({same[indices[next(i)]], same[indices[i]]});
            // Not around the edge of a flat lock.
            if (it != edges.end() && dot(normal(i / 3), normal(it->second / 3)) > 0.1f) {
                m_next[i] = it->second / 3;
            }
        }
    }

    [[nodiscard]] uint32_t triangles() const { return static_cast<uint32_t>(m_indices.size() / 3); }
    // On the other side of an edge, or kNowhere.
    [[nodiscard]] uint32_t neighbor(uint32_t triangle, uint32_t k) const { return m_next[triangle * 3 + k]; }
    [[nodiscard]] Vec3 normal(uint32_t triangle) const {
        return normalize(cross(edge(triangle, 1), edge(triangle, 2)));
    }
    [[nodiscard]] Vec3 position(const Place& p) const {
        return corner(p.triangle, 0) * p.weights[0] + corner(p.triangle, 1) * p.weights[1] +
               corner(p.triangle, 2) * p.weights[2];
    }
    [[nodiscard]] std::array<float, 2> texel(const Place& p) const {
        std::array<float, 2> sum{};
        for (uint32_t k = 0; k < 3; ++k) {
            for (int c = 0; c < 2; ++c) {
                sum[c] += p.weights[k] * m_texels[m_indices[p.triangle * 3 + k]][c];
            }
        }
        return sum;
    }
    // A direction on the texture, on the model.
    [[nodiscard]] Vec3 from_texture(uint32_t triangle, const std::array<float, 2>& d) const {
        const auto& a = m_texels[m_indices[triangle * 3]];
        const auto& b = m_texels[m_indices[triangle * 3 + 1]];
        const auto& c = m_texels[m_indices[triangle * 3 + 2]];
        const float e[4] = {b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]};
        const float size = e[0] * e[3] - e[1] * e[2];
        if (std::abs(size) < 1e-6f) {
            return {};
        }
        return normalize(edge(triangle, 1) * ((d[0] * e[3] - d[1] * e[2]) / size) +
                         edge(triangle, 2) * ((d[1] * e[0] - d[0] * e[1]) / size));
    }
    // Whether it ends in a point.
    [[nodiscard]] bool narrow(uint32_t triangle) const {
        int open = 0;
        for (uint32_t k = 0; k < 3; ++k) {
            open += m_next[triangle * 3 + k] == kNowhere ? 1 : 0;
        }
        return open > 1;
    }
    // Goes on for a distance and turns the direction along with the surface. Past an edge only when told to, and then
    // rather along it, to where the lock ends. Gives whether it stayed on the model.
    bool walk(Place& p, Vec3& direction, float distance, bool pastEdge) const {
        bool stuck = false;
        for (int hops = 0; hops < 12; ++hops) {
            const Vec3 n = normal(p.triangle);
            direction = normalize(direction - n * dot(direction, n));
            const Vec3 a = edge(p.triangle, 1);
            const Vec3 b = edge(p.triangle, 2);
            const float aa = dot(a, a);
            const float ab = dot(a, b);
            const float bb = dot(b, b);
            const float size = std::max(aa * bb - ab * ab, 1e-9f);
            const float da = dot(direction, a);
            const float db = dot(direction, b);
            float rate[3] = {0.0f, (da * bb - db * ab) / size, (db * aa - da * ab) / size};
            rate[0] = -rate[1] - rate[2];
            float until = distance;
            uint32_t out = 3;
            for (uint32_t k = 0; k < 3; ++k) {
                if (rate[k] < -1e-9f && -p.weights[k] / rate[k] < until) {
                    until = std::max(-p.weights[k] / rate[k], 0.0f);
                    out = k;
                }
            }
            // The edge across from corner k begins at the corner after it.
            const uint32_t other = out < 3 ? m_next[p.triangle * 3 + (out + 1) % 3] : kNowhere;
            if (out < 3 && other == kNowhere && pastEdge) {
                const Vec3 side = normalize(corner(p.triangle, (out + 2) % 3) - corner(p.triangle, (out + 1) % 3));
                const float with = dot(direction, side);
                if (until > 1e-4f) {
                    stuck = false;
                }
                if (!stuck && std::abs(with) > 0.35f) {
                    for (uint32_t k = 0; k < 3; ++k) {
                        p.weights[k] = k == out ? 0.0f : p.weights[k] + rate[k] * until;
                    }
                    distance -= until;
                    direction = with > 0.0f ? side : side * -1.0f;
                    stuck = true;
                    continue;
                }
                until = distance;
            }
            for (uint32_t k = 0; k < 3; ++k) {
                p.weights[k] += rate[k] * until;
            }
            if (out == 3) {
                return true;
            }
            if (other == kNowhere) {
                return false;
            }
            distance -= until;
            place(p, position(p), other);
        }
        return true;
    }

private:
    static uint32_t next(uint32_t i) { return i % 3 == 2 ? i - 2 : i + 1; }
    [[nodiscard]] const Vec3& corner(uint32_t triangle, uint32_t k) const {
        return m_points[m_indices[triangle * 3 + k]];
    }
    [[nodiscard]] Vec3 edge(uint32_t triangle, uint32_t k) const {
        return corner(triangle, k) - corner(triangle, 0);
    }
    void place(Place& p, const Vec3& at, uint32_t triangle) const {
        p.triangle = triangle;
        const Vec3 a = edge(triangle, 1);
        const Vec3 b = edge(triangle, 2);
        const Vec3 d = at - corner(triangle, 0);
        const float aa = dot(a, a);
        const float ab = dot(a, b);
        const float bb = dot(b, b);
        const float size = std::max(aa * bb - ab * ab, 1e-9f);
        p.weights[1] = std::clamp((dot(d, a) * bb - dot(d, b) * ab) / size, 0.0f, 1.0f);
        p.weights[2] = std::clamp((dot(d, b) * aa - dot(d, a) * ab) / size, 0.0f, 1.0f - p.weights[1]);
        p.weights[0] = 1.0f - p.weights[1] - p.weights[2];
    }

    const std::vector<Vec3>& m_points;
    const std::vector<std::array<float, 2>>& m_texels;
    const std::vector<uint32_t>& m_indices;
    std::vector<uint32_t> m_next;  // triangle on the other side of the edge that starts at each index
};

// Hair that goes through a place on the model, both ways along the painted lines.
class Comb {
public:
    Comb(const FurRule& rule, const FurSource& source, const Ground& ground)
        : m_source(source), m_ground(ground), m_rule(rule), m_style(rule.style),
          m_lines(find_lines(source, std::max(rule.style.fine, 0.5f))), m_ways(ground.triangles()) {
        // Lines have no beginning. The combing tells where that is, and where it hardly does, what is next to it.
        std::vector<Vec3> lines;
        std::vector<float> combed;
        for (uint32_t i = 0; i < ground.triangles(); ++i) {
            const Ground::Place middle{i, {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f}};
            const Vec3 towards = combed_to(middle);
            lines.push_back(along(middle, towards));
            combed.push_back(dot(lines.back(), towards));
        }
        std::vector<uint32_t> order(lines.size());
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(),
            [&](uint32_t a, uint32_t b) { return combed[a] > combed[b]; });
        std::vector<bool> known(lines.size());
        for (const uint32_t first : order) {
            if (known[first]) {
                continue;
            }
            std::priority_queue<std::pair<float, uint32_t>> open;
            m_ways[first] = lines[first];
            known[first] = true;
            open.push({combed[first], first});
            while (!open.empty()) {
                const uint32_t i = open.top().second;
                open.pop();
                for (uint32_t k = 0; k < 3; ++k) {
                    const uint32_t other = ground.neighbor(i, k);
                    if (other != kNowhere && !known[other]) {
                        m_ways[other] = dot(lines[other], m_ways[i]) < 0.0f ? lines[other] * -1.0f : lines[other];
                        known[other] = true;
                        open.push({combed[other], other});
                    }
                }
            }
        }
    }

    [[nodiscard]] std::vector<Ground::Place> strand(
        const Ground::Place& from, float length, float past, float loose, float early) const {
        constexpr int kSteps = 28;
        const float step = length / static_cast<float>(kSteps);
        const Vec3 start = along(from, m_ways[from.triangle]);
        // Back to the root, as far as the lock goes.
        std::vector<Ground::Place> places;
        Ground::Place p = from;
        Vec3 direction = start * -1.0f;
        const int back = static_cast<int>(past * kSteps);
        for (int i = 0; i < back; ++i) {
            if (!m_ground.walk(p, direction, step, false)) {
                // At the hairline some begin a little before it, or it is as straight as the edge of the model.
                for (float more = step; more < early; more += step) {
                    m_ground.walk(p, direction, step, true);
                    places.push_back(p);
                }
                break;
            }
            places.push_back(p);
            direction = normalize(direction + along(p, direction));
            if (dot(direction, start) > 0.2f) {
                break;  // it turns back
            }
        }
        std::reverse(places.begin(), places.end());
        places.push_back(from);
        p = from;
        direction = start;
        for (int i = back; i < kSteps; ++i) {
            const Vec3 before = direction;
            const bool on = m_ground.walk(p, direction, step, true);
            places.push_back(p);
            if (!on) {
                // Off the end of the lock. Not far where it ends sideways.
                if (dot(before, direction) > 0.98f && !m_ground.narrow(p.triangle)) {
                    loose *= 0.3f;
                }
                for (float more = step; more < loose; more += step) {
                    m_ground.walk(p, direction, step, true);
                    places.push_back(p);
                }
                break;
            }
            direction = normalize(direction + along(p, direction));
            if (dot(direction, start) < -0.2f || dot(direction, before) < 0.3f) {
                break;
            }
        }
        return places;
    }

private:
    [[nodiscard]] Vec3 combed_to(const Ground::Place& p) const {
        return Vec3{m_style.comb[0], m_style.comb[1], m_style.comb[2]} +
               normalize(m_ground.position(p) - m_source.middle) * m_style.outward;
    }
    [[nodiscard]] Vec3 along(const Ground::Place& p, const Vec3& way) const {
        const auto at = m_ground.texel(p);
        const float u = at[0] / static_cast<float>(m_source.width);
        const float v = at[1] / static_cast<float>(m_source.height);
        const float x = wrapped(u, m_source.width, m_source.wrapS);
        const float y = wrapped(v, m_source.height, m_source.wrapT);
        auto line = line_at(m_lines, x, y);
        if (const FurArea* area = area_at(m_rule, m_source, x, y);
            area != nullptr && (area->way[0] != 0.0f || area->way[1] != 0.0f))
        {
            line = area->way;
        }
        if (m_source.wrapS == 2 && static_cast<int>(std::floor(u)) % 2 != 0) {
            line[0] = -line[0];
        }
        if (m_source.wrapT == 2 && static_cast<int>(std::floor(v)) % 2 != 0) {
            line[1] = -line[1];
        }
        const Vec3 d = m_ground.from_texture(p.triangle, line);
        return dot(d, way) < 0.0f ? d * -1.0f : d;
    }

    const FurSource& m_source;
    const Ground& m_ground;
    const FurRule& m_rule;
    const FurStyle& m_style;
    Lines m_lines;
    std::vector<Vec3> m_ways;  // from root to tip, by triangle
};

}  // namespace

std::shared_ptr<Fur> grow_fur(const FurRule& rule, FurSource source) {
    auto fur = std::make_shared<Fur>();
    fur->style = rule.style;
    const FurStyle& style = rule.style;
    if (source.rgba.size() < static_cast<size_t>(source.width) * source.height * 4 ||
        source.indices.empty())
    {
        return fur;
    }

    if (style.red > 0.0f || style.parting > 0.0f) {
        source.bare = find_bare(source, style);
    }

    // Only the points this shape uses, numbered again.
    std::vector<uint32_t> numbers(source.vertices.size(), ~0u);
    std::vector<Vec3> rest;
    std::vector<Vec3> restNormals;
    std::vector<const Vertex*> used;
    std::vector<uint32_t> indices;
    for (const uint32_t index : source.indices) {
        if (numbers[index] == ~0u) {
            const Vertex& v = source.vertices[index];
            const Matrix34& m = source.rest[v.mtx];
            numbers[index] = static_cast<uint32_t>(used.size());
            used.push_back(&v);
            Vec3 n;
            for (int c = 0; c < 3; ++c) {
                n[c] = static_cast<float>(static_cast<int32_t>(v.nrm << (22 - c * 10)) >> 22) / 511.0f;
            }
            const Vec3 pos = move(m, {v.pos[0], v.pos[1], v.pos[2]});
            const Vec3 normal = normalize(turn(m, n));
            rest.push_back(pos);
            restNormals.push_back(normal);
            Vec3 comb = Vec3{style.comb[0], style.comb[1], style.comb[2]} +
                        normalize(pos - source.middle) * style.outward;
            comb = comb - normal * dot(comb, normal);
            if (dot(comb, comb) < 1e-4f) {
                comb = cross(normal, {1.0f, 0.0f, 0.0f});
            }
            fur->points.push_back({{v.pos[0], v.pos[1], v.pos[2]}, v.mtx, n, 0.0f,
                turn_back(m, normalize(comb)), 0.0f});
        }
        indices.push_back(numbers[index]);
    }

    std::vector<std::array<float, 2>> texels;
    for (const Vertex* v : used) {
        texels.push_back({(v->uv[0] + source.shift[0]) * static_cast<float>(source.width),
            (v->uv[1] + source.shift[1]) * static_cast<float>(source.height)});
    }
    const Ground ground{rest, texels, indices};
    std::optional<Comb> comb;
    if (style.follow > 0.0f && used.size() <= 0x10000) {
        comb.emplace(rule, source, ground);
    }

    std::mt19937 random{static_cast<uint32_t>(indices.size())};
    std::uniform_real_distribution<float> any{0.0f, 1.0f};
    std::normal_distribution<float> spread{0.0f, 1.0f};
    double wanted = 0.0;
    std::vector<float> sizes;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        const Vec3 c = cross(rest[indices[i + 1]] - rest[indices[i]], rest[indices[i + 2]] - rest[indices[i]]);
        // What is far from the areas takes nothing of the number of strands.
        bool grows = rule.areas.empty();
        for (int k = 0; k < 16 && !grows; ++k) {
            float a = static_cast<float>(k & 3) / 3.0f;
            float b = static_cast<float>(k >> 2) / 3.0f;
            if (a + b > 1.0f) {
                a = 1.0f - a;
                b = 1.0f - b;
            }
            float at[2]{};
            for (int n = 0; n < 2; ++n) {
                at[n] = used[indices[i]]->uv[n] * (1.0f - a - b) + used[indices[i + 1]]->uv[n] * a +
                        used[indices[i + 2]]->uv[n] * b + source.shift[n];
            }
            grows = length_at(rule, source, wrapped(at[0], source.width, source.wrapS),
                        wrapped(at[1], source.height, source.wrapT)) > 0.0f;
        }
        sizes.push_back(grows ? 0.5f * std::sqrt(dot(c, c)) : 0.0f);
        wanted += sizes.back() * style.density;
    }
    const double limit = std::min(1.0, static_cast<double>(kMaxStrands) / std::max(wanted, 1.0));
    double owed = 0.0;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        const uint32_t corner[3] = {indices[i], indices[i + 1], indices[i + 2]};
        for (owed += sizes[i / 3] * style.density * limit; owed >= 1.0; owed -= 1.0) {
            float b = any(random);
            float c = any(random);
            if (b + c > 1.0f) {
                b = 1.0f - b;
                c = 1.0f - c;
            }
            const float weights[3] = {1.0f - b - c, b, c};
            float uv[2]{};
            Vec3 color = source.vertexColor ? Vec3{} : Vec3{1.0f, 1.0f, 1.0f};
            Vec3 at{};
            for (int k = 0; k < 3; ++k) {
                const Vertex& v = *used[corner[k]];
                uv[0] += weights[k] * v.uv[0];
                uv[1] += weights[k] * v.uv[1];
                at = at + rest[corner[k]] * weights[k];
                if (source.vertexColor) {
                    color = color + Vec3{static_cast<float>(v.color & 255),
                                        static_cast<float>(v.color >> 8 & 255),
                                        static_cast<float>(v.color >> 16 & 255)} *
                                        (weights[k] / 255.0f);
                }
            }
            const float x = wrapped(uv[0] + source.shift[0], source.width, source.wrapS);
            const float y = wrapped(uv[1] + source.shift[1], source.height, source.wrapT);
            const size_t texel = static_cast<size_t>(y) * source.width + static_cast<size_t>(x);
            if (source.rgba[texel * 4 + 3] < 128) {
                continue;
            }
            // Edges of areas are ragged.
            float length = 1.0f;
            if (!rule.areas.empty()) {
                const float ax = x + spread(random) * 1.5f;
                length = length_at(rule, source, ax, y + spread(random) * 1.5f);
                const FurArea* area = area_at(rule, source, x, y);
                if (area != nullptr && area->share < 1.0f && any(random) > area->share) {
                    continue;
                }
            }
            if (length <= 0.0f) {
                continue;
            }
            length *= 1.0f - style.uneven * any(random);
            const Vec3 where = at * (1.0f / std::max(style.tuftSize, 0.1f));
            length *= 1.0f + 0.35f * style.tuft * noise(where + Vec3{7.0f, 3.0f, 1.0f}, 3);
            const float side = style.tuft * 1.6f * noise(where, 1) + style.wild * spread(random);
            const float up = style.tuft * noise(where, 2) + style.wild * spread(random);

            const Vec3 painted =
                texture_color(rule, source, x, y, 0) * 0.5f + texture_color(rule, source, x, y, 2) * 0.5f;
            GpuStrand strand{};
            std::copy(std::begin(corner), std::end(corner), strand.corners);
            strand.place = byte(b) | byte(c) << 8 | byte(length * 0.5f) << 16 | byte(any(random)) << 24;
            const Vec3 tint{color[0] * source.color[0], color[1] * source.color[1], color[2] * source.color[2]};
            strand.color = color_bytes({painted[0] * tint[0], painted[1] * tint[1], painted[2] * tint[2]});
            strand.lean = signed_half(side * 0.5f) | signed_half(up * 0.5f) << 16;
            if (comb) {
                const Ground::Place from{static_cast<uint32_t>(i / 3), {weights[0], weights[1], weights[2]}};
                std::vector<Ground::Place> places =
                    comb->strand(from, style.length * length, any(random), style.loose * any(random),
                        style.early * std::pow(any(random), 3.0f));
                // Locks can be cut out of their texture. Strands end with them.
                const auto gone = [&](const Ground::Place& p) {
                    const auto texel = ground.texel(p);
                    if (style.fill <= 0.0f && !solid(source, texel)) {
                        return true;
                    }
                    return !rule.areas.empty() &&
                           length_at(rule, source, wrapped(texel[0] / static_cast<float>(source.width), source.width, source.wrapS),
                               wrapped(texel[1] / static_cast<float>(source.height), source.height, source.wrapT)) <= 0.0f;
                };
                places.erase(places.begin(), std::find_if_not(places.begin(), places.end(), gone));
                places.erase(std::find_if(places.begin(), places.end(), gone), places.end());
                // Short ones, on small locks, are finer and stray less.
                const float part = std::min(static_cast<float>(places.size()) / 15.0f, 1.0f);
                if (part < 0.33f) {
                    continue;
                }
                strand.place = (strand.place & 0xFF00FFFFu) | byte(part) << 16;
                strand.lean = signed_half(side * part * 0.5f) | signed_half(up * part * 0.5f) << 16;
                // Painted light lies across the strands. Most of it goes, as the light is traced.
                Vec3 colors[kNodes];
                Vec3 average{};
                strand.firstNode = static_cast<uint32_t>(fur->nodes.size());
                for (uint32_t k = 0; k < kNodes; ++k) {
                    const Ground::Place& p = places[k * (places.size() - 1) / (kNodes - 1)];
                    const auto texel = ground.texel(p);
                    colors[k] = texture_color(rule, source,
                        wrapped(texel[0] / static_cast<float>(source.width), source.width, source.wrapS),
                        wrapped(texel[1] / static_cast<float>(source.height), source.height, source.wrapT), 1);
                    // The black between the locks is not a color of hair.
                    const Vec3 all{1.0f, 1.0f, 1.0f};
                    if (style.paint <= 0.0f && k > 0 && dot(colors[k], all) < 0.7f * dot(colors[k - 1], all)) {
                        colors[k] = colors[k - 1];
                    }
                    average = average + colors[k] * (1.0f / static_cast<float>(kNodes));
                    const uint32_t* c = &indices[p.triangle * 3];
                    fur->nodes.push_back({c[0] | c[1] << 16, c[2],
                        signed_half(p.weights[1] * 0.25f) | signed_half(p.weights[2] * 0.25f) << 16, 0});
                }
                for (uint32_t k = 0; k < kNodes; ++k) {
                    const Vec3 mixed = average * (0.4f * (1.0f - style.paint)) + colors[k] * (0.6f + 0.4f * style.paint);
                    fur->nodes[strand.firstNode + k].color =
                        color_bytes({mixed[0] * tint[0], mixed[1] * tint[1], mixed[2] * tint[2]});
                }
            }
            fur->strands.push_back(strand);
        }
    }
    // Far away only the first ones get drawn.
    std::shuffle(fur->strands.begin(), fur->strands.end(), random);
    fur->count = static_cast<uint32_t>(fur->strands.size());
    return fur;
}

uint32_t strand_count(const Fur& fur) {
    return fur.count;
}

uint32_t push_fur(const FrameData& frame, const GfxService* gfx, ModContext* ctx,
    GfxDrawTypeHandle type) {
    if (frame.furs.empty()) {
        return 0;
    }
    GfxRenderTargetLayout layout = GFX_RENDER_TARGET_LAYOUT_INIT;
    if (gfx->get_scene_target_layout(ctx, &layout) != MOD_OK || layout.color_attachment_count == 0) {
        return 0;
    }
    const FrameConstants& c = frame.constants;
    GpuFrame common{};
    std::memcpy(common.projFromWorld, c.projFromWorld, sizeof(common.projFromWorld));
    for (int row = 0; row < 3; ++row) {
        // The way back of a rotation is its transpose.
        for (int column = 0; column < 3; ++column) {
            common.viewFromWorld[row][column] = c.worldFromView[row * 4 + column];
        }
    }
    std::memcpy(common.eye, c.eye, sizeof(common.eye));
    const float* p = c.projFromWorld;
    const float zoom = std::sqrt(p[1] * p[1] + p[5] * p[5] + p[9] * p[9]);
    common.pixel = 2.0f / (zoom * static_cast<float>(layout.color_attachments[0].height));

    uint32_t total = 0;
    for (const FurPatch& patch : frame.furs) {
        Fur& fur = *patch.fur;
        if (fur.count == 0) {
            continue;
        }
        const FurStyle& s = fur.style;
        GpuFrame data = common;
        data.length = s.length;
        data.width = s.width;
        data.lie = s.lie;
        data.droop = s.droop;
        data.dark = s.dark;
        data.bright = s.bright;
        data.count = static_cast<float>(fur.count);
        data.lift = s.follow > 0.0f ? std::max(s.lift, 0.001f) : 0.0f;
        const float share = std::clamp(
            s.width * patch.scale / (common.pixel * std::max(patch.distance, 1.0f) * 1.1f), 0.04f, 1.0f);
        Payload payload{&fur};
        payload.count = std::min(fur.count, static_cast<uint32_t>(share * data.count) + 1);
        if (gfx->push_uniform(ctx, &data, sizeof(data), &payload.frame) == MOD_OK &&
            gfx->push_storage(ctx, frame.matrices.data() + patch.firstMatrix,
                patch.matrixCount * sizeof(Matrix34), &payload.matrices) == MOD_OK &&
            gfx->push_draw(ctx, type, &payload, sizeof(payload)) == MOD_OK)
        {
            total += payload.count;
        }
    }
    return total;
}

void set_fur_shader(const std::string& source) {
    std::lock_guard lock{g_mutex};
    g_source = source;
    g_newSource = true;
}

namespace {

bool ensure_pipeline(WGPUDevice device, const GfxRenderTargetLayout& layout, bool reversedZ) {
    std::string source;
    {
        std::lock_guard lock{g_mutex};
        release_garbage();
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
    fragment.targetCount =
        gfx_init_color_target_states(&layout, targets, nullptr, WGPUColorWriteMask_All);
    targets[normalAt].writeMask = WGPUColorWriteMask_All;
    fragment.targets = targets;
    WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
    depth.format = layout.depth_stencil_format;
    depth.depthWriteEnabled = WGPUOptionalBool_True;
    depth.depthCompare =
        reversedZ ? WGPUCompareFunction_GreaterEqual : WGPUCompareFunction_LessEqual;
    WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    desc.label = {"Fur", WGPU_STRLEN};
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

void draw_fur(ModContext*, const GfxDrawContext* ctx, const void* data, size_t, void*) {
    Payload payload;
    std::memcpy(&payload, data, sizeof(payload));
    Fur& fur = *payload.fur;
    if (!ensure_pipeline(ctx->device, ctx->layout, ctx->uses_reversed_z)) {
        return;
    }
    if (fur.pointBuffer == nullptr) {
        fur.pointBuffer =
            make_buffer(ctx->device, fur.points.data(), fur.points.size() * sizeof(GpuPoint));
        fur.strandBuffer =
            make_buffer(ctx->device, fur.strands.data(), fur.strands.size() * sizeof(GpuStrand));
        if (!fur.nodes.empty()) {
            fur.nodeBuffer =
                make_buffer(ctx->device, fur.nodes.data(), fur.nodes.size() * sizeof(GpuNode));
        }
        fur.points = {};
        fur.strands = {};
        fur.nodes = {};
    }
    if (fur.pointBuffer == nullptr || fur.strandBuffer == nullptr) {
        return;
    }
    WGPUBindGroupEntry entries[5];
    for (uint32_t i = 0; i < 5; ++i) {
        entries[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        entries[i].binding = i;
    }
    entries[0].buffer = ctx->uniform_buffer;
    entries[0].offset = payload.frame.offset;
    entries[0].size = sizeof(GpuFrame);
    entries[1].buffer = fur.pointBuffer;
    entries[2].buffer = fur.strandBuffer;
    entries[3].buffer = ctx->storage_buffer;
    entries[3].offset = payload.matrices.offset;
    entries[3].size = payload.matrices.size;
    const bool hair = fur.nodeBuffer != nullptr;
    entries[4].buffer = hair ? fur.nodeBuffer : fur.strandBuffer;  // not read for fur
    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.layout = g_layout;
    desc.entryCount = 5;
    desc.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(ctx->device, &desc);
    if (group == nullptr) {
        return;
    }
    wgpuRenderPassEncoderSetPipeline(ctx->pass, g_pipeline);
    wgpuRenderPassEncoderSetBindGroup(ctx->pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(ctx->pass, hair ? 2 * kNodes : kRibbonPoints, payload.count, 0, 0);
    wgpuBindGroupRelease(group);
}

void release_fur() {
    release_pipeline();
    g_key = 0;
    std::lock_guard lock{g_mutex};
    release_garbage();
}

}  // namespace pt
