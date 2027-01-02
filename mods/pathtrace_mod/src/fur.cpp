#include "fur.hpp"

#include "materials.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>

namespace pt {
namespace {

constexpr size_t kMaxStrands = 220000;  // per shape
constexpr uint32_t kRibbonPoints = 10;  // SEGMENTS in fur.wgsl, plus one, times two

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
    uint32_t pad[2];
};
static_assert(sizeof(GpuStrand) == 32);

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
    float time;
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

Vec3 texture_color(const FurSource& source, float x, float y, int reach) {
    Vec3 sum{};
    int count = 0;
    for (int dy = -reach; dy <= reach; ++dy) {
        for (int dx = -reach; dx <= reach; ++dx) {
            const int px = std::clamp(static_cast<int>(x) + dx, 0, static_cast<int>(source.width) - 1);
            const int py = std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(source.height) - 1);
            const uint8_t* p = source.rgba.data() + (static_cast<size_t>(py) * source.width + px) * 4;
            sum = sum + Vec3{p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f};
            ++count;
        }
    }
    return sum * (1.0f / static_cast<float>(count));
}

uint32_t byte(float v) {
    return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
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
    uint32_t count = 0;
    // Made by the render worker.
    WGPUBuffer pointBuffer = nullptr;
    WGPUBuffer strandBuffer = nullptr;

    ~Fur() {
        std::lock_guard lock{g_mutex};
        for (WGPUBuffer buffer : {pointBuffer, strandBuffer}) {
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
                {"outward", &s.outward}};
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

std::shared_ptr<Fur> grow_fur(const FurRule& rule, const FurSource& source) {
    auto fur = std::make_shared<Fur>();
    fur->style = rule.style;
    const FurStyle& style = rule.style;
    if (source.rgba.size() < static_cast<size_t>(source.width) * source.height * 4 ||
        source.indices.empty())
    {
        return fur;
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

    std::mt19937 random{static_cast<uint32_t>(indices.size())};
    std::uniform_real_distribution<float> any{0.0f, 1.0f};
    std::normal_distribution<float> spread{0.0f, 1.0f};
    double wanted = 0.0;
    std::vector<float> sizes;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        const Vec3 c = cross(rest[indices[i + 1]] - rest[indices[i]], rest[indices[i + 2]] - rest[indices[i]]);
        sizes.push_back(0.5f * std::sqrt(dot(c, c)));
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
                length = rule.areas.front().grows ? 0.0f : 1.0f;
                const float ax = x + spread(random) * 1.5f;
                const float ay = y + spread(random) * 1.5f;
                for (const FurArea& area : rule.areas) {
                    if (inside(area.outline, ax, ay)) {
                        length = area.grows ? area.length : 0.0f;
                    }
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
                texture_color(source, x, y, 0) * 0.5f + texture_color(source, x, y, 2) * 0.5f;
            GpuStrand strand{};
            std::copy(std::begin(corner), std::end(corner), strand.corners);
            strand.place = byte(b) | byte(c) << 8 | byte(length * 0.5f) << 16 | byte(any(random)) << 24;
            strand.color = 0xFF000000u;
            for (int k = 0; k < 3; ++k) {
                strand.color |= byte(painted[k] * color[k] * source.color[k]) << (8 * k);
            }
            strand.lean = signed_half(side * 0.5f) | signed_half(up * 0.5f) << 16;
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
    common.time = c.time;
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
        fur.points = {};
        fur.strands = {};
    }
    if (fur.pointBuffer == nullptr || fur.strandBuffer == nullptr) {
        return;
    }
    WGPUBindGroupEntry entries[4];
    for (uint32_t i = 0; i < 4; ++i) {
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
    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.layout = g_layout;
    desc.entryCount = 4;
    desc.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(ctx->device, &desc);
    if (group == nullptr) {
        return;
    }
    wgpuRenderPassEncoderSetPipeline(ctx->pass, g_pipeline);
    wgpuRenderPassEncoderSetBindGroup(ctx->pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(ctx->pass, kRibbonPoints, payload.count, 0, 0);
    wgpuBindGroupRelease(group);
}

void release_fur() {
    release_pipeline();
    g_key = 0;
    std::lock_guard lock{g_mutex};
    release_garbage();
}

}  // namespace pt
