#include "global.h"

#include "JSystem/J3DGraphAnimator/J3DModelData.h"
#include "JSystem/J3DGraphBase/J3DMaterial.h"
#include "JSystem/J3DGraphBase/J3DShape.h"
#include "JSystem/J3DGraphBase/J3DShapeDraw.h"
#include "JSystem/J3DGraphBase/J3DVertex.h"

#include "display_list.hpp"
#include "round.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace pt {
namespace {

// The game's classes keep these to themselves. Explicit instantiation may name them.
template <typename Tag, typename Tag::Type Member>
struct Open {
    friend typename Tag::Type member(Tag) { return Member; }
};
#define OPEN_MEMBER(tag, type, owner, name)                                                        \
    struct tag {                                                                                   \
        using Type = type owner::*;                                                                \
        friend Type member(tag);                                                                   \
    };                                                                                             \
    template struct Open<tag, &owner::name>

using Colors = GXColor* [2];
using Coords = void* [8];
using Counts = u32[12];
OPEN_MEMBER(VtxNum, u32, J3DVertexData, mVtxNum);
OPEN_MEMBER(NrmNum, u32, J3DVertexData, mNrmNum);
OPEN_MEMBER(ColNum, u32, J3DVertexData, mColNum);
OPEN_MEMBER(CoordNum, u32, J3DVertexData, mTexCoordNum);
OPEN_MEMBER(PosArray, void*, J3DVertexData, mVtxPosArray);
OPEN_MEMBER(NrmArray, void*, J3DVertexData, mVtxNrmArray);
OPEN_MEMBER(ColorArrays, Colors, J3DVertexData, mVtxColorArray);
OPEN_MEMBER(CoordArrays, Coords, J3DVertexData, mVtxTexCoordArray);
OPEN_MEMBER(ArrayCounts, Counts, J3DVertexData, mVtxArrNum);
OPEN_MEMBER(ShapeDesc, GXVtxDescList*, J3DShape, mVtxDesc);
OPEN_MEMBER(ListData, void*, J3DShapeDraw, mDisplayList);

constexpr uint32_t kPos = 0;
constexpr uint32_t kNrm = 1;
constexpr uint32_t kArrays = 12;      // position, normal, two colors, eight texture coordinates
constexpr uint32_t kMatrixBytes = 9;  // GX_VA_PNMTXIDX and after
constexpr uint32_t kPasses = 2;       // six corners become 24

constexpr float kMinTurn = 13.0f;      // degrees from one corner to the next. Less looks round already
constexpr float kMaxTurn = 66.0f;      // a square pillar is meant to be square
constexpr float kMinBulge = 0.2f;      // Link is 170 tall
constexpr float kMaxBulge = 8.0f;      // what blocks Link stays as it was
constexpr float kLargeModel = 800.0f;  // may have ground in it
constexpr float kRadians = 3.14159265f / 180.0f;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(Vec3 a) { return std::sqrt(dot(a, a)); }
Vec3 normalize(Vec3 a) {
    const float l = length(a);
    return l > 1e-8f ? a * (1.0f / l) : Vec3{};
}

struct Array {
    GXCompType type = GX_F32;
    uint32_t stride = 0;
    uint32_t num = 0;
    float scale = 1.0f;
    std::vector<uint8_t> data;

    [[nodiscard]] uint32_t size() const {
        return type == GX_F32 ? 4 : type == GX_S16 || type == GX_U16 ? 2 : 1;
    }
    [[nodiscard]] float get(uint32_t index, uint32_t part) const {
        const uint8_t* p = data.data() + static_cast<size_t>(index) * stride + part * size();
        switch (type) {
        case GX_F32: {
            float v;
            std::memcpy(&v, p, 4);
            return v;
        }
        case GX_S16: {
            int16_t v;
            std::memcpy(&v, p, 2);
            return v * scale;
        }
        case GX_U16: {
            uint16_t v;
            std::memcpy(&v, p, 2);
            return v * scale;
        }
        case GX_S8:
            return static_cast<int8_t>(*p) * scale;
        default:
            return *p * scale;
        }
    }
    void set(uint32_t index, uint32_t part, float value) {
        uint8_t* p = data.data() + static_cast<size_t>(index) * stride + part * size();
        if (type == GX_F32) {
            std::memcpy(p, &value, 4);
            return;
        }
        const long v = std::lround(value / scale);
        if (type == GX_S16) {
            const auto s = static_cast<int16_t>(std::clamp(v, -32768l, 32767l));
            std::memcpy(p, &s, 2);
        } else if (type == GX_U16) {
            const auto s = static_cast<uint16_t>(std::clamp(v, 0l, 65535l));
            std::memcpy(p, &s, 2);
        } else if (type == GX_S8) {
            *p = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(v, -128l, 127l)));
        } else {
            *p = static_cast<uint8_t>(std::clamp(v, 0l, 255l));
        }
    }
    [[nodiscard]] Vec3 vec(uint32_t index) const {
        return index < num ? Vec3{get(index, 0), get(index, 1), get(index, 2)} : Vec3{};
    }
    uint32_t add() {
        data.resize(data.size() + stride);
        return num++;
    }
};

struct Corner {
    std::array<uint8_t, kMatrixBytes> matrix{};
    std::array<uint16_t, kArrays> index{};
    uint32_t space = 0;  // which matrix moves it
    uint32_t point = 0;  // the same for all corners at one place
};

struct Group {
    std::vector<Corner> corners;
    std::vector<uint32_t> triangles;
    bool cut = false;  // leaves and grates
};

struct Shape {
    std::array<GXAttrType, GX_VA_TEX7 + 1> types{};
    std::vector<Group> groups;
};

// Two sides of one leaf count as one.
struct Face {
    uint32_t point[3];
    Vec3 light[3];  // the normals that the model came with
    Vec3 normal;
    float weight[3];
    bool usable = false;
};

struct Edge {
    uint32_t face[2] = {};
    uint8_t corner[2] = {};  // of the face, at which the edge starts
    uint32_t faces = 0;
    bool straight = false;
    bool rim = false;  // of a face, or a sharp bend
    bool split = false;
    Vec3 middle;
};

uint64_t pair_key(uint32_t a, uint32_t b) {
    return static_cast<uint64_t>(std::min(a, b)) << 32 | std::max(a, b);
}

struct PointKey {
    uint32_t space;
    Vec3 pos;
    bool operator==(const PointKey& o) const {
        return space == o.space && pos.x == o.pos.x && pos.y == o.pos.y && pos.z == o.pos.z;
    }
};
struct PointHash {
    size_t operator()(const PointKey& k) const { return XXH3_64bits(&k, sizeof(k)); }
};

struct Model {
    std::array<Array, kArrays> arrays;
    std::vector<Shape> shapes;
    std::vector<Vec3> points;
    std::vector<Face> faces;
    std::vector<uint32_t> smooth;  // for each corner of each face: which others share its normal
    std::vector<Vec3> normals;     // for those, from the shape alone
    std::unordered_map<uint64_t, Edge> edges;
    std::unordered_map<uint32_t, std::vector<uint32_t>> rims;  // where the rims at a point lead
    bool large = false;

    [[nodiscard]] size_t triangle_count() const {
        size_t n = 0;
        for (const Shape& shape : shapes) {
            for (const Group& group : shape.groups) {
                n += group.triangles.size() / 3;
            }
        }
        return n;
    }

    void find_points() {
        std::unordered_map<PointKey, uint32_t, PointHash> known;
        points.clear();
        for (Shape& shape : shapes) {
            for (Group& group : shape.groups) {
                for (Corner& corner : group.corners) {
                    Vec3 p = arrays[kPos].vec(corner.index[kPos]);
                    p = {p.x + 0.0f, p.y + 0.0f, p.z + 0.0f};  // no negative zero
                    const auto [it, added] = known.emplace(
                        PointKey{corner.space, p}, static_cast<uint32_t>(points.size()));
                    if (added) {
                        points.push_back(p);
                    }
                    corner.point = it->second;
                }
            }
        }
    }

    void find_edges() {
        edges.clear();
        faces.clear();
        rims.clear();
        std::unordered_set<PointKey, PointHash> known;  // triangles, by their points
        for (const Shape& shape : shapes) {
            const bool lit = shape.types[GX_VA_NRM] != GX_NONE && arrays[kNrm].num != 0;
            for (const Group& group : shape.groups) {
                for (size_t t = 0; t + 2 < group.triangles.size(); t += 3) {
                    Face face;
                    face.usable = lit && !group.cut;
                    uint32_t space[3];
                    for (int i = 0; i < 3; ++i) {
                        const Corner& c = group.corners[group.triangles[t + i]];
                        face.point[i] = c.point;
                        face.light[i] = lit ? normalize(arrays[kNrm].vec(c.index[kNrm])) : Vec3{};
                        space[i] = c.space;
                    }
                    add_face(face, space, known);
                }
            }
        }
        smooth.resize(faces.size() * 3);
        for (uint32_t i = 0; i < smooth.size(); ++i) {
            smooth[i] = i;
        }
        for (auto& [key, edge] : edges) {
            sort_edge(edge);
            if (edge.rim) {
                const auto a = static_cast<uint32_t>(key >> 32);
                const auto b = static_cast<uint32_t>(key);
                rims[a].push_back(b);
                rims[b].push_back(a);
            }
        }
        normals.assign(smooth.size(), Vec3{});
        for (uint32_t i = 0; i < smooth.size(); ++i) {
            const Face& face = faces[i / 3];
            Vec3& sum = normals[root(i)];
            sum = sum + face.normal * face.weight[i % 3];
        }
        for (Vec3& n : normals) {
            n = normalize(n);
        }
    }

    void add_face(Face& face, const uint32_t (&space)[3],
        std::unordered_set<PointKey, PointHash>& known) {
        uint32_t sorted[3] = {face.point[0], face.point[1], face.point[2]};
        std::sort(std::begin(sorted), std::end(sorted));
        if (sorted[0] == sorted[1] || sorted[1] == sorted[2] ||
            !known.insert({sorted[0], {static_cast<float>(sorted[1]), static_cast<float>(sorted[2]), 0}})
                 .second)
        {
            return;
        }
        const Vec3 p[3] = {points[face.point[0]], points[face.point[1]], points[face.point[2]]};
        const Vec3 area = cross(p[1] - p[0], p[2] - p[0]);
        face.normal = normalize(area);
        const auto index = static_cast<uint32_t>(faces.size());
        for (uint8_t i = 0; i < 3; ++i) {
            const int k = (i + 1) % 3;
            const int l = (i + 2) % 3;
            // Large faces stay flat next to a narrow bevel.
            face.weight[i] = length(area) *
                             std::acos(std::clamp(
                                 dot(normalize(p[k] - p[i]), normalize(p[l] - p[i])), -1.0f, 1.0f));
            Edge& edge = edges[pair_key(face.point[i], face.point[k])];
            if (edge.faces < 2) {
                edge.face[edge.faces] = index;
                edge.corner[edge.faces] = i;
            }
            ++edge.faces;
            edge.straight |= !face.usable || space[i] != space[k] || length(area) < 1e-6f;
        }
        faces.push_back(face);
    }

    uint32_t root(uint32_t i) {
        while (smooth[i] != i) {
            smooth[i] = smooth[smooth[i]];
            i = smooth[i];
        }
        return i;
    }

    void sort_edge(Edge& edge) {
        if (edge.faces != 2) {
            edge.rim = true;
            return;
        }
        const Face& f = faces[edge.face[0]];
        const Face& g = faces[edge.face[1]];
        const int fi = edge.corner[0];
        const int gi = edge.corner[1];
        const int fk = (fi + 1) % 3;
        const int gk = (gi + 1) % 3;
        if (f.point[fi] == g.point[gi]) {
            edge.rim = edge.straight = true;  // one of the two is inside out
            return;
        }
        constexpr float kSame = 0.94f;
        edge.rim = dot(f.normal, g.normal) < std::cos(kMaxTurn * kRadians) ||
                   dot(f.light[fi], g.light[gk]) < kSame || dot(f.light[fk], g.light[gi]) < kSame;
        if (!edge.rim) {
            smooth[root(edge.face[0] * 3 + fi)] = root(edge.face[1] * 3 + gk);
            smooth[root(edge.face[0] * 3 + fk)] = root(edge.face[1] * 3 + gi);
        }
    }

    // Where a long edge lies against several short ones, a curve would open gaps.
    void keep_seams() {
        std::vector<uint32_t> rim;
        std::unordered_map<uint32_t, std::vector<uint32_t>> next;
        std::vector<uint64_t> candidates;
        for (const auto& [key, edge] : edges) {
            if (!edge.rim) {
                continue;
            }
            const auto a = static_cast<uint32_t>(key >> 32);
            const auto b = static_cast<uint32_t>(key);
            for (const uint32_t p : {a, b}) {
                auto& list = next[p];
                if (list.empty()) {
                    rim.push_back(p);
                }
                list.push_back(p == a ? b : a);
            }
            candidates.push_back(key);
        }
        std::sort(rim.begin(), rim.end(),
            [&](uint32_t a, uint32_t b) { return points[a].x < points[b].x; });
        std::unordered_set<uint32_t> on;
        for (const uint64_t key : candidates) {
            const auto a = static_cast<uint32_t>(key >> 32);
            const auto b = static_cast<uint32_t>(key);
            const Vec3 from = points[a];
            const Vec3 way = points[b] - from;
            const float l = length(way);
            const float reach = std::max(0.05f, l * 0.002f);
            const float low = std::min(from.x, points[b].x) - reach;
            const float high = std::max(from.x, points[b].x) + reach;
            const Vec3 lowest{0, std::min(0.0f, way.y) - reach, std::min(0.0f, way.z) - reach};
            const Vec3 highest{0, std::max(0.0f, way.y) + reach, std::max(0.0f, way.z) + reach};
            on.clear();
            auto it = std::lower_bound(
                rim.begin(), rim.end(), low, [&](uint32_t p, float x) { return points[p].x < x; });
            for (; it != rim.end() && points[*it].x <= high; ++it) {
                const Vec3 d = points[*it] - from;
                if (d.y < lowest.y || d.y > highest.y || d.z < lowest.z || d.z > highest.z) {
                    continue;
                }
                const float along = dot(d, way) / l;
                if (*it == a || *it == b || along < reach || along > l - reach) {
                    continue;
                }
                if (length(d - way * (along / l)) < reach) {
                    on.insert(*it);
                }
            }
            if (on.empty()) {
                continue;
            }
            on.insert(a);
            on.insert(b);
            for (const uint32_t p : on) {
                for (const uint32_t q : next[p]) {
                    if (on.contains(q)) {
                        edges[pair_key(p, q)].straight = true;
                    }
                }
            }
        }
    }

    // Direction of a rim that runs on through a point without a corner.
    bool rim_way(uint32_t at, uint32_t to, Vec3& out) const {
        const auto it = rims.find(at);
        if (it == rims.end() || it->second.size() != 2) {
            return false;
        }
        const uint32_t from = it->second[0] == to ? it->second[1] : it->second[0];
        const Vec3 before = normalize(points[at] - points[from]);
        const Vec3 after = normalize(points[to] - points[at]);
        out = normalize(points[to] - points[from]);
        return from != to && dot(before, after) > std::cos(kMaxTurn * kRadians);
    }

    // Directions in which the curve leaves one end of an edge and arrives at the other, as long as
    // their share of the way.
    bool tangents(uint32_t a, uint32_t b, const Edge& edge, Vec3 way, Vec3& ta, Vec3& tb) {
        if (edge.rim && (edge.faces != 1 || !large)) {
            const Vec3 line = normalize(way);
            const auto mirrored = [&](Vec3 v) { return line * (2.0f * dot(line, v)) - v; };
            const bool first = rim_way(a, b, ta);
            const bool second = rim_way(b, a, tb);
            tb = tb * -1.0f;
            if (!first && !second) {
                return false;
            }
            ta = first ? ta : mirrored(tb);
            tb = second ? tb : mirrored(ta);
            ta = ta * dot(ta, way);
            tb = tb * dot(tb, way);
        } else {
            const Face& face = faces[edge.face[0]];
            const uint32_t i = edge.corner[0];
            const uint32_t at[2] = {edge.face[0] * 3 + i, edge.face[0] * 3 + (i + 1) % 3};
            const bool turned = face.point[i] != a;
            const Vec3 na = normals[root(at[turned ? 1 : 0])];
            const Vec3 nb = normals[root(at[turned ? 0 : 1])];
            ta = way - na * dot(way, na);
            tb = way - nb * dot(way, nb);
        }
        return dot(ta, way) > 0.5f * dot(way, way) && dot(tb, way) > 0.5f * dot(way, way);
    }

    uint32_t place_middles() {
        uint32_t count = 0;
        for (auto& [key, edge] : edges) {
            if (edge.straight) {
                continue;
            }
            const auto first = static_cast<uint32_t>(key >> 32);
            const auto second = static_cast<uint32_t>(key);
            const Vec3 a = points[first];
            const Vec3 b = points[second];
            const Vec3 way = b - a;
            Vec3 ta;
            Vec3 tb;
            if (!tangents(first, second, edge, way, ta, tb)) {
                continue;
            }
            const float turn = std::acos(std::clamp(dot(normalize(ta), normalize(tb)), -1.0f, 1.0f));
            if (turn < kMinTurn * kRadians || turn > kMaxTurn * kRadians) {
                continue;
            }
            // A cubic curve, and then the little that it lacks to a circle.
            Vec3 bulge = (ta - tb) * 0.125f;
            bulge = bulge * (2.0f * std::tan(turn / 4) / (std::sin(turn / 2) * std::cos(turn / 2)));
            if (large) {
                // Link walks on the ground that the game knows.
                float up = faces[edge.face[0]].normal.y;
                if (edge.faces > 1) {
                    up = std::max(up, faces[edge.face[1]].normal.y);
                }
                bulge.y *= std::clamp((0.75f - up) / 0.2f, 0.0f, 1.0f);
            }
            const float size = length(bulge);
            if (size < kMinBulge) {
                continue;
            }
            bulge = bulge * (kMaxBulge * (1.0f - std::exp(-size / kMaxBulge)) / size);
            edge.middle = (a + b) * 0.5f + bulge;
            edge.split = true;
            ++count;
        }
        return count;
    }

    struct Halves {
        std::unordered_map<uint64_t, uint16_t> made[kArrays];
    };

    void fill_half(uint32_t i, uint32_t at, const Corner& a, const Corner& b, const Edge& edge) {
        Array& array = arrays[i];
        const uint32_t from = a.index[i];
        const uint32_t to = b.index[i];
        const auto set = [&](Vec3 v) {
            array.set(at, 0, v.x);
            array.set(at, 1, v.y);
            array.set(at, 2, v.z);
        };
        if (i == kPos) {
            set(edge.middle);
        } else if (i == kNrm) {
            set(normalize(normalize(array.vec(from)) + normalize(array.vec(to))));
        } else if (i <= 3) {
            uint8_t* bytes = array.data.data();
            for (uint32_t k = 0; k < array.stride; ++k) {
                const int first = bytes[from * array.stride + k];
                const int second = bytes[to * array.stride + k];
                // Two bytes hold colors that don't add up byte by byte.
                bytes[at * array.stride + k] =
                    static_cast<uint8_t>(array.stride == 2 ? first : (first + second + 1) / 2);
            }
        } else {
            for (uint32_t k = 0; k < array.stride / array.size(); ++k) {
                array.set(at, k, 0.5f * (array.get(from, k) + array.get(to, k)));
            }
        }
    }

    bool halve(const Shape& shape, const Corner& a, const Corner& b, const Edge& edge, Halves& halves,
        Corner& out) {
        out = a;
        for (uint32_t i = 0; i < kArrays; ++i) {
            if (shape.types[GX_VA_POS + i] == GX_NONE || a.index[i] >= arrays[i].num ||
                b.index[i] >= arrays[i].num || (a.index[i] == b.index[i] && i != kPos))
            {
                continue;
            }
            const uint64_t key =
                i == kPos ? pair_key(a.point, b.point) : pair_key(a.index[i], b.index[i]);
            const auto [it, added] = halves.made[i].emplace(key, uint16_t{0});
            if (added) {
                if (arrays[i].num >= 0xFFFE) {
                    return false;
                }
                const uint32_t at = arrays[i].add();
                it->second = static_cast<uint16_t>(at);
                fill_half(i, at, a, b, edge);
            }
            out.index[i] = it->second;
        }
        return true;
    }

    bool split_group(const Shape& shape, Group& group, Halves& halves) {
        constexpr uint32_t kNone = UINT32_MAX;
        std::unordered_map<uint64_t, uint32_t> made;
        std::vector<uint32_t> out;
        out.reserve(group.triangles.size() * 2);
        const auto add = [&](uint32_t a, uint32_t b, uint32_t c) {
            out.insert(out.end(), {a, b, c});
        };
        const auto apart = [&](uint32_t a, uint32_t b) {
            return length(arrays[kPos].vec(group.corners[a].index[kPos]) -
                          arrays[kPos].vec(group.corners[b].index[kPos]));
        };
        for (size_t t = 0; t + 2 < group.triangles.size(); t += 3) {
            const uint32_t v[3] = {
                group.triangles[t], group.triangles[t + 1], group.triangles[t + 2]};
            uint32_t m[3] = {kNone, kNone, kNone};  // between this corner and the next
            int count = 0;
            for (int i = 0; i < 3; ++i) {
                const uint32_t a = v[i];
                const uint32_t b = v[(i + 1) % 3];
                const auto edge =
                    edges.find(pair_key(group.corners[a].point, group.corners[b].point));
                if (edge == edges.end() || !edge->second.split) {
                    continue;
                }
                const auto [it, added] = made.emplace(pair_key(a, b), 0u);
                if (added) {
                    Corner corner;
                    if (!halve(shape, group.corners[a], group.corners[b], edge->second, halves, corner))
                    {
                        return false;
                    }
                    it->second = static_cast<uint32_t>(group.corners.size());
                    group.corners.push_back(corner);
                }
                m[i] = it->second;
                ++count;
            }
            if (count == 0) {
                add(v[0], v[1], v[2]);
            } else if (count == 3) {
                add(v[0], m[0], m[2]);
                add(m[0], v[1], m[1]);
                add(m[2], m[1], v[2]);
                add(m[0], m[1], m[2]);
            } else if (count == 1) {
                const int i = m[0] != kNone ? 0 : m[1] != kNone ? 1 : 2;
                add(v[i], m[i], v[(i + 2) % 3]);
                add(m[i], v[(i + 1) % 3], v[(i + 2) % 3]);
            } else {
                // i is the whole edge: a triangle at the corner across from it, and four corners
                // left, cut the short way.
                const int i = m[0] == kNone ? 0 : m[1] == kNone ? 1 : 2;
                const int j = (i + 1) % 3;
                const int k = (i + 2) % 3;
                add(m[j], v[k], m[k]);
                if (apart(v[i], m[j]) < apart(v[j], m[k])) {
                    add(v[i], v[j], m[j]);
                    add(v[i], m[j], m[k]);
                } else {
                    add(v[i], v[j], m[k]);
                    add(v[j], m[j], m[k]);
                }
            }
        }
        group.triangles = std::move(out);
        return true;
    }

    bool split_triangles() {
        Halves halves;
        for (Shape& shape : shapes) {
            for (Group& group : shape.groups) {
                if (!split_group(shape, group, halves)) {
                    return false;
                }
            }
        }
        return true;
    }
};

void* array_of(J3DVertexData& vtx, uint32_t i) {
    return i == kPos ? vtx.getVtxPosArray() :
           i == kNrm ? vtx.getVtxNrmArray() :
           i <= 3    ? vtx.getVtxColorArray(static_cast<u8>(i - 2)) :
                       vtx.getVtxTexCoordArray(static_cast<u8>(i - 4));
}

bool read_arrays(J3DVertexData& vtx, Model& model) {
    for (const GXVtxAttrFmtList* fmt = vtx.getVtxAttrFmtList(); fmt->attr != GX_VA_NULL; ++fmt) {
        if (fmt->attr < GX_VA_POS || fmt->attr > GX_VA_TEX7) {
            continue;
        }
        const auto i = static_cast<uint32_t>(fmt->attr - GX_VA_POS);
        const auto* bytes = static_cast<const uint8_t*>(array_of(vtx, i));
        if (bytes == nullptr) {
            continue;
        }
        Array& array = model.arrays[i];
        array.type = fmt->type;
        array.stride = vtx.getVtxArrStride(fmt->attr);
        array.num = vtx.getVtxArrNum(fmt->attr);
        array.scale = fmt->type == GX_F32 ? 1.0f : 1.0f / static_cast<float>(1u << fmt->frac);
        if (i == kNrm && fmt->type != GX_F32) {
            array.scale = fmt->type == GX_S8 ? 1.0f / 64.0f : 1.0f / 16384.0f;
        }
        if (array.num > 0xFFFE || array.stride == 0 ||
            (i <= kNrm && array.stride != array.size() * 3))
        {
            return false;
        }
        array.data.assign(bytes, bytes + static_cast<size_t>(array.num) * array.stride);
    }
    return true;
}

bool is_cut(J3DShape* shape) {
    J3DMaterial* material = shape->getMaterial();
    J3DPEBlock* pe = material != nullptr ? material->getPEBlock() : nullptr;
    J3DAlphaComp* alpha = pe != nullptr ? pe->getAlphaComp() : nullptr;
    const auto passes = [](u8 compare, u8 reference) {
        return compare == GX_ALWAYS || (compare == GX_GEQUAL && reference == 0);
    };
    return alpha != nullptr && !(passes(alpha->getComp0(), alpha->getRef0()) &&
                                   passes(alpha->getComp1(), alpha->getRef1()));
}

bool read_group(J3DShapeDraw* draw, const GXVtxDescList* desc, const Shape& shape,
    const uint16_t (&slots)[10], Group& group) {
    DlReader reader{draw->getDisplayList(), draw->getDisplayListSize(), desc};
    while (const auto d = reader.next()) {
        if (d->prim != GX_TRIANGLES && d->prim != GX_TRIANGLESTRIP && d->prim != GX_TRIANGLEFAN &&
            d->prim != GX_QUADS)
        {
            return false;
        }
        const auto base = static_cast<uint32_t>(group.corners.size());
        for (uint32_t v = 0; v < d->vtxCount; ++v) {
            Corner corner;
            for (uint32_t i = 0; i < kMatrixBytes; ++i) {
                if (shape.types[GX_VA_PNMTXIDX + i] != GX_NONE) {
                    corner.matrix[i] = static_cast<uint8_t>(
                        reader.attr_index(*d, v, static_cast<GXAttr>(GX_VA_PNMTXIDX + i)));
                }
            }
            for (uint32_t i = 0; i < kArrays; ++i) {
                if (shape.types[GX_VA_POS + i] != GX_NONE) {
                    corner.index[i] = static_cast<uint16_t>(
                        reader.attr_index(*d, v, static_cast<GXAttr>(GX_VA_POS + i)));
                }
            }
            const int slot = shape.types[GX_VA_PNMTXIDX] != GX_NONE ? corner.matrix[0] / 3 : 0;
            corner.space = slots[std::min(slot, 9)];
            group.corners.push_back(corner);
        }
        const auto triangle = [&](uint32_t a, uint32_t b, uint32_t c) {
            if (a != b && b != c && a != c && a < d->vtxCount && b < d->vtxCount && c < d->vtxCount) {
                group.triangles.insert(group.triangles.end(), {base + a, base + b, base + c});
            }
        };
        if (d->indexCount != 0) {
            for (uint32_t i = 0; i + 2 < d->indexCount; i += 3) {
                triangle(DlReader::index(*d, i), DlReader::index(*d, i + 1), DlReader::index(*d, i + 2));
            }
        } else {
            aurora::gx::dl::expand_triangles(d->prim, static_cast<u16>(d->vtxCount), triangle);
        }
    }
    return !reader.failed() && !reader.states();
}

bool read_model(J3DModelData* data, Model& model) {
    J3DVertexData& vtx = data->getVertexData();
    if (vtx.getVtxAttrFmtList() == nullptr || vtx.getVtxPosArray() == nullptr ||
        vtx.getVtxNrmArray() == nullptr || vtx.getVtxNBTArray() != nullptr ||
        data->checkBBoardFlag() || !read_arrays(vtx, model))
    {
        return false;
    }
    model.shapes.resize(data->getShapeNum());
    for (uint16_t s = 0; s < data->getShapeNum(); ++s) {
        J3DShape* shape = data->getShapeNodePointer(s);
        if (shape == nullptr || shape->getVtxDesc() == nullptr) {
            return false;
        }
        Shape& out = model.shapes[s];
        for (const GXVtxDescList* desc = shape->getVtxDesc(); desc->attr != GX_VA_NULL; ++desc) {
            if (desc->attr > GX_VA_TEX7 || (desc->attr >= GX_VA_POS && desc->type == GX_DIRECT)) {
                return false;
            }
            out.types[desc->attr] = desc->type;
        }
        if (out.types[GX_VA_POS] == GX_NONE) {
            return false;
        }
        const bool cut = is_cut(shape);
        // Matrix slots persist from one group to the next unless overwritten.
        uint16_t slots[10]{};
        out.groups.resize(shape->getMtxGroupNum());
        for (uint16_t g = 0; g < shape->getMtxGroupNum(); ++g) {
            J3DShapeMtx* mtx = shape->getShapeMtx(g);
            J3DShapeDraw* draw = shape->getShapeDraw(g);
            if (mtx == nullptr || draw == nullptr) {
                return false;
            }
            for (uint16_t i = 0; i < std::min<uint16_t>(mtx->getUseMtxNum(), 10); ++i) {
                if (const uint16_t index = mtx->getUseMtxIndex(i); index != 0xFFFF) {
                    slots[i] = index;
                }
            }
            out.groups[g].cut = cut;
            if (!read_group(draw, shape->getVtxDesc(), out, slots, out.groups[g])) {
                return false;
            }
        }
    }
    Vec3 low{1e9f, 1e9f, 1e9f};
    Vec3 high{-1e9f, -1e9f, -1e9f};
    for (const Shape& shape : model.shapes) {
        for (const Group& group : shape.groups) {
            for (const Corner& corner : group.corners) {
                const Vec3 p = model.arrays[kPos].vec(corner.index[kPos]);
                low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
                high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
            }
        }
    }
    model.large = std::max({high.x - low.x, high.y - low.y, high.z - low.z}) > kLargeModel;
    return true;
}

struct List {
    void* data = nullptr;
    uint32_t size = 0;
};

// What a model points at: once as it loaded, once rounded.
struct Parts {
    std::array<void*, kArrays> arrays{};
    std::array<uint32_t, kArrays> counts{};
    std::array<uint32_t, 4> nums{};
    std::vector<GXVtxDescList*> descs;
    std::vector<List> lists;  // shape by shape
};

// The game keeps pointers to these for as long as it likes, so they stay.
void* keep(const void* data, size_t size, size_t room) {
    void* out = ::operator new(room, std::align_val_t{32});
    std::memset(out, 0, room);
    if (size != 0) {
        std::memcpy(out, data, size);
    }
    return out;
}

bool write_list(const Shape& shape, const Group& group, List& out) {
    if (group.corners.size() > 0xFFFF) {
        return false;
    }
    std::vector<uint8_t> bytes;
    if (!group.triangles.empty()) {
        const auto be16 = [&](uint32_t v) {
            bytes.push_back(static_cast<uint8_t>(v >> 8));
            bytes.push_back(static_cast<uint8_t>(v));
        };
        const auto indices = static_cast<uint32_t>(group.triangles.size());
        bytes.push_back(GX_AURORA);
        be16(GX_AURORA_DRAW_INDEXED);
        bytes.push_back(static_cast<uint8_t>(GX_TRIANGLES) | static_cast<uint8_t>(GX_VTXFMT0));
        be16(static_cast<uint32_t>(group.corners.size()));
        be16(indices >> 16);
        be16(indices & 0xFFFF);
        for (const uint32_t i : group.triangles) {
            const auto v = static_cast<uint16_t>(i);  // in host byte order, unlike the rest
            const auto* p = reinterpret_cast<const uint8_t*>(&v);
            bytes.insert(bytes.end(), p, p + 2);
        }
        for (const Corner& corner : group.corners) {
            for (uint32_t i = 0; i < kMatrixBytes; ++i) {
                if (shape.types[GX_VA_PNMTXIDX + i] != GX_NONE) {
                    bytes.push_back(corner.matrix[i]);
                }
            }
            for (uint32_t i = 0; i < kArrays; ++i) {
                if (shape.types[GX_VA_POS + i] != GX_NONE) {
                    be16(corner.index[i]);
                }
            }
        }
    }
    out.size = (static_cast<uint32_t>(bytes.size()) + 31) & ~31u;
    out.data = keep(bytes.data(), bytes.size(), std::max(out.size, 32u));
    return true;
}

Parts current_parts(J3DModelData* data) {
    J3DVertexData& vtx = data->getVertexData();
    Parts parts;
    for (uint32_t i = 0; i < kArrays; ++i) {
        parts.arrays[i] = array_of(vtx, i);
        parts.counts[i] = (vtx.*member(ArrayCounts{}))[i];
    }
    parts.nums = {vtx.*member(VtxNum{}), vtx.*member(NrmNum{}), vtx.*member(ColNum{}),
        vtx.*member(CoordNum{})};
    for (uint16_t s = 0; s < data->getShapeNum(); ++s) {
        J3DShape* shape = data->getShapeNodePointer(s);
        parts.descs.push_back(shape->getVtxDesc());
        for (uint16_t g = 0; g < shape->getMtxGroupNum(); ++g) {
            J3DShapeDraw* draw = shape->getShapeDraw(g);
            parts.lists.push_back({draw->getDisplayList(), draw->getDisplayListSize()});
        }
    }
    return parts;
}

void use_parts(J3DModelData* data, const Parts& parts) {
    J3DVertexData& vtx = data->getVertexData();
    vtx.*member(PosArray{}) = parts.arrays[kPos];
    vtx.*member(NrmArray{}) = parts.arrays[kNrm];
    for (uint32_t i = 0; i < 2; ++i) {
        (vtx.*member(ColorArrays{}))[i] = static_cast<GXColor*>(parts.arrays[2 + i]);
    }
    for (uint32_t i = 0; i < 8; ++i) {
        (vtx.*member(CoordArrays{}))[i] = parts.arrays[4 + i];
    }
    for (uint32_t i = 0; i < kArrays; ++i) {
        (vtx.*member(ArrayCounts{}))[i] = parts.counts[i];
    }
    vtx.*member(VtxNum{}) = parts.nums[0];
    vtx.*member(NrmNum{}) = parts.nums[1];
    vtx.*member(ColNum{}) = parts.nums[2];
    vtx.*member(CoordNum{}) = parts.nums[3];
    size_t list = 0;
    for (uint16_t s = 0; s < data->getShapeNum(); ++s) {
        J3DShape* shape = data->getShapeNodePointer(s);
        shape->*member(ShapeDesc{}) = parts.descs[s];
        for (uint16_t g = 0; g < shape->getMtxGroupNum(); ++g, ++list) {
            J3DShapeDraw* draw = shape->getShapeDraw(g);
            draw->*member(ListData{}) = parts.lists[list].data;
            draw->setDisplayListSize(parts.lists[list].size);
        }
        shape->makeVcdVatCmd();
    }
}

struct Rounded {
    bool changed = false;
    uint32_t before = 0;
    uint32_t after = 0;
    Parts parts;
};

GXVtxDescList* wide_desc(const GXVtxDescList* desc) {
    std::vector<GXVtxDescList> list;
    for (;; ++desc) {
        list.push_back(*desc);
        if (desc->attr == GX_VA_NULL) {
            break;
        }
        if (desc->type == GX_INDEX8) {
            list.back().type = GX_INDEX16;
        }
    }
    const size_t size = list.size() * sizeof(GXVtxDescList);
    return static_cast<GXVtxDescList*>(keep(list.data(), size, size));
}

Rounded make_rounded(J3DModelData* data, const Parts& original) {
    Rounded out;
    Model model;
    if (!read_model(data, model)) {
        return out;
    }
    out.before = static_cast<uint32_t>(model.triangle_count());
    bool any = false;
    for (uint32_t pass = 0; pass < kPasses; ++pass) {
        model.find_points();
        model.find_edges();
        model.keep_seams();
        if (model.place_middles() == 0) {
            break;
        }
        if (!model.split_triangles()) {
            return out;
        }
        any = true;
    }
    if (!any) {
        return out;
    }
    out.after = static_cast<uint32_t>(model.triangle_count());
    Parts& parts = out.parts;
    for (const Shape& shape : model.shapes) {
        for (const Group& group : shape.groups) {
            List list;
            if (!write_list(shape, group, list)) {
                return out;
            }
            parts.lists.push_back(list);
        }
    }
    parts.counts = original.counts;
    parts.nums = original.nums;
    for (uint32_t i = 0; i < kArrays; ++i) {
        const Array& array = model.arrays[i];
        if (array.data.empty()) {
            parts.arrays[i] = original.arrays[i];
            continue;
        }
        parts.arrays[i] = keep(array.data.data(), array.data.size(), (array.data.size() + 63) & ~size_t{31});
        parts.counts[i] = array.num;
    }
    parts.nums[0] = parts.counts[kPos];
    parts.nums[1] = parts.counts[kNrm];
    parts.nums[2] = parts.counts[2] != 0 ? parts.counts[2] : original.nums[2];
    parts.nums[3] = parts.counts[4] != 0 ? parts.counts[4] : original.nums[3];
    for (const GXVtxDescList* desc : original.descs) {
        parts.descs.push_back(wide_desc(desc));
    }
    out.changed = true;
    return out;
}

uint64_t content_hash(J3DModelData* data, const Parts& parts) {
    J3DVertexData& vtx = data->getVertexData();
    uint64_t h = data->getShapeNum();
    const auto add = [&](const void* bytes, size_t size) { h = XXH3_64bits_withSeed(bytes, size, h); };
    for (uint32_t i = 0; i < kArrays; ++i) {
        if (parts.arrays[i] != nullptr) {
            add(parts.arrays[i], static_cast<size_t>(parts.counts[i]) *
                                     vtx.getVtxArrStride(static_cast<GXAttr>(GX_VA_POS + i)));
        }
    }
    for (const List& list : parts.lists) {
        add(list.data, list.size);
    }
    for (const GXVtxDescList* desc : parts.descs) {
        for (; desc->attr != GX_VA_NULL; ++desc) {
            const uint32_t v[2] = {static_cast<uint32_t>(desc->attr), static_cast<uint32_t>(desc->type)};
            add(v, sizeof(v));
        }
    }
    return h;
}

struct State {
    std::mutex mutex;
    std::unordered_map<uint64_t, std::unique_ptr<Rounded>> rounded;  // by content
    struct Use {
        Parts original;
        const Rounded* rounded = nullptr;
    };
    std::unordered_map<J3DModelData*, Use> uses;
    RoundStats stats;
};

// Never freed: the game may still draw after the mod is gone.
State& state() {
    static State* s = new State;
    return *s;
}

}  // namespace

void round_model(J3DModelData* data) {
    if (data == nullptr || data->getShapeNum() == 0) {
        return;
    }
    Parts original = current_parts(data);
    const uint64_t hash = content_hash(data, original);
    State& s = state();
    std::lock_guard lock{s.mutex};
    s.uses.erase(data);
    auto& rounded = s.rounded[hash];
    if (rounded == nullptr) {
        rounded = std::make_unique<Rounded>(make_rounded(data, original));
    }
    s.stats.trianglesBefore += rounded->before;
    s.stats.trianglesAfter += rounded->changed ? rounded->after : rounded->before;
    if (rounded->changed) {
        ++s.stats.models;
        use_parts(data, rounded->parts);
        s.uses[data] = {std::move(original), rounded.get()};
    }
}

void restore_model(J3DModelData* data) {
    State& s = state();
    std::lock_guard lock{s.mutex};
    const auto it = s.uses.find(data);
    if (it == s.uses.end()) {
        return;
    }
    if (data->getVertexData().getVtxPosArray() == it->second.rounded->parts.arrays[kPos]) {
        use_parts(data, it->second.original);
    }
    s.uses.erase(it);
}

RoundStats take_round_stats() {
    State& s = state();
    std::lock_guard lock{s.mutex};
    return std::exchange(s.stats, {});
}

}  // namespace pt
