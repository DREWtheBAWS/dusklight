#pragma once

// Data handed from the game thread to the render worker. No game or D3D12 types in here.

#include <cstdint>
#include <memory>
#include <vector>

namespace pt {

struct Vertex {
    float pos[3];
    uint32_t nrm;  // snorm 10:10:10
    float uv[2];
    uint32_t color;  // RGBA8, R in the low byte
    uint32_t mtx;    // index into the model's draw matrices
    float uv2[2];    // second set of texture coordinates
};
static_assert(sizeof(Vertex) == 40);

struct MeshUpload {
    uint32_t id = 0;
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

struct TextureUpload {
    uint32_t id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
    bool relief = false;  // slopes in red and green, roughness in blue
    bool onlyRed = false;
};

enum GeomFlags : uint32_t {
    GeomAlphaTest = 1,
    GeomVertexColor = 2,
    // Faces the game would not draw. Rays still hit them: a wall blocks light from both sides.
    GeomCullFront = 4,
    GeomCullBack = 8,
    // Two bits each, a GXTexWrapMode.
    GeomWrapShiftS = 4,
    GeomWrapShiftT = 6,
    // An object the game gives the ambient of the room, not that of the characters.
    GeomRoomAmbient = 256,
    GeomAlphaWrapShiftS = 9,
    GeomAlphaWrapShiftT = 11,
    // The game never lights it: lava, ice, glowing eyes. Shows its own color and gives off light.
    GeomSelfLit = 1 << 13,
    // The vertex alpha fades between two textures, like a path into grass.
    GeomFade = 1 << 19,
    GeomFadeInverse = 1 << 20,  // alpha shows the second texture rather than the first
    GeomFadeWrapShiftS = 21,
    GeomFadeWrapShiftT = 23,
    GeomFadeUv2 = 1 << 25,  // the second texture uses Vertex::uv2
    GeomFlesh = 1 << 26,    // light goes into it
    GeomLeaf = 1 << 27,     // thin; where it is green, light comes through
};

struct Geometry {
    uint32_t firstIndex;
    uint32_t indexCount;
    uint32_t texture;  // texture id, 0 = none
    uint32_t flags;
    uint32_t alphaRef;
    uint32_t matColor;      // RGBA8
    uint32_t alphaTexture;  // cuts the holes when that is not the color texture, 0 = none
    float tint[4] = {1.0f, 1.0f, 1.0f, 1.0f};  // what the rest of the material does to the color
    // With GeomFade: the second texture, its tint, and where it sits.
    uint32_t fadeTexture = 0;
    float fadeTint[3] = {1.0f, 1.0f, 1.0f};
    float fadeMatrix[2][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    uint32_t materialMap = 0;  // texture id of the relief and roughness, 0 = none
    uint32_t heightMap = 0;    // texture id, 0 = flat
    uint32_t surface = 255;    // from pack_surface
    uint32_t modelTexture = ~0u;  // number of the texture in its model
    uint32_t fadeModelTexture = ~0u;
};

struct Matrix34 {
    float m[3][4];  // row-major, object -> world
};

enum class Layer : uint8_t {
    Solid,
    Water,  // only reflects; no other ray sees it
    Paint,  // blended onto the solid surface behind it, which takes its color
};

struct Instance {
    uint32_t mesh;
    uint32_t firstGeometry;
    uint32_t geometryCount;
    uint32_t firstMatrix;
    uint32_t matrixCount;  // 1 = rigid, more = skinned on the GPU
    bool actor = false;    // characters and objects, as opposed to the room
    Layer layer = Layer::Solid;
    // Tells from frame to frame which object this is, to follow its movement. 0 = doesn't matter.
    uint64_t key = 0;
};

struct Fur;
// One shape of a model that fur grows on.
struct FurPatch {
    std::shared_ptr<Fur> fur;
    uint32_t firstMatrix;
    uint32_t matrixCount;
    float distance;  // from the eye to its nearest part, or less
    float scale;     // of the model
};

struct Light {
    float pos[3];
    float halfDistance;  // where the light looks half as bright
    float color[3];
    float shadowRange;  // occluders farther than this are ignored
    float dir[3];
    float sunShadow;  // not 0: shadows of objects fall the way those of the sun do
    float cone[3];    // brightness by cosine off the axis: x + y * cos + z * cos^2
    // Filled in by the renderer, and not about this light: where the light with this index in the
    // last frame is now, or -1.
    float successor;
    // Windows: daylight comes through a rectangle around pos, all in the direction dir.
    float across[3];  // unit length, like down
    float halfWidth;  // 0 = a lamp
    float down[3];
    float halfHeight;
    float uv[2];  // of the texture in the middle, and how it changes per unit
    float uvAcross[2];
    float uvDown[2];
    uint32_t texture;  // id, which the renderer turns into a slot. Its holes let the light through
    uint32_t wrap;     // as in GeomWrapShiftS and T
    float pane[4];     // the part of the texture that isn't wall: left, top, right, bottom
    float glass;       // how much the rest of it lets through, in its color
    float unused[3];
};
static_assert(sizeof(Light) == 160);

// What NVIDIA's Ray Reconstruction gets to clean up.
enum DlssMode : uint32_t {
    DlssOff,
    DlssLight,  // light without surface color, like our own denoiser
    DlssColor,  // the picture before tone mapping
};

// Mirrors cbuffer Frame in res/common.hlsl.
constexpr uint32_t kMaxMistMovers = 24;

struct FrameConstants {
    float worldFromProj[16];  // column-major
    float projFromWorld[16];
    float prevProjFromWorld[16];
    float worldFromView[16];
    float eye[3];
    uint32_t frame;
    float prevEye[3];
    uint32_t lightCount;
    float sunDir[3];  // where shadow rays go
    float sunAngle;
    float sunColor[3];
    uint32_t bounces;
    float skyColor[3];
    uint32_t debugView;
    float horizonColor[3];
    float exposure;
    float ambient[3];
    uint32_t historyValid;
    float fogColor[3];
    float fogStart;
    float fogEnd;
    float nearPlane;
    uint32_t size[2];
    uint32_t denoise;
    uint32_t samples;
    uint32_t autoExposure;  // 0 off, 1 on, 2 on in twilight
    float sunRange;         // occluders farther than this don't block the sun
    float actorAmbient[3];
    float roomLight;       // how strongly lamps act on the room, next to characters
    float sunShadeDir[3];  // decides how much a surface catches
    uint32_t hasPaint;     // whether there are instances of Layer::Paint
    float skyShown[3];     // as on screen, not as light
    float time;            // seconds
    float horizonShown[3];
    uint32_t bounceStride;  // bounced light is traced for one in this many pixels per frame, 1 or 2
    uint32_t lightSize[2];  // light is calculated at this size, see lightScale
    uint32_t lightScale;    // screen pixels per light pixel, across and down
    float shafts;           // how strongly light shows in the air, 0 = not at all
    uint32_t shaftScale;    // screen pixels per pixel of them, across and down
    float wetness;          // of ground under the open sky, 0 to 1
    uint32_t gloss;         // whether surfaces reflect
    uint32_t hasWater;      // whether there are instances of Layer::Water
    float realism;          // 0 = like the game's artists lit it, 1 = like light behaves
    uint32_t reuse;         // whether pixels share and remember which lamps reach them
    uint32_t sunBeams;      // whether the sun shows in the air too, not only lamps
    uint32_t dlss;          // a DlssMode
    uint32_t jitter[2];     // which screen pixel of each light pixel is traced this frame
    float look;  // how strongly the picture is graded, 0 = not at all
    float fog;   // how thick it is, 0 = none
    // Fog on the ground, see mist.hlsl.
    float fogTint[3];     // of all fog
    float mistHeight;     // 0 = none
    float mistCenter[3];  // the player's feet
    float mistThickness;
    int32_t mistCell[2];        // of the grid, in its middle
    int32_t mistCellBefore[2];  // in the last frame
    float mistWind[2];
    float mistStep;  // seconds since the last frame
    uint32_t mistMovers;
    float movers[2 * kMaxMistMovers][4];  // position and radius, speed and height
    float motes[5];  // how much dust, pollen, embers, fireflies and ash is in the air, 1 = usual
    float damp;      // wetness of the ground even where no rain falls, 0 to 1
    float relief;    // depth of walls and floors, 1 = as the height maps say, 0 = flat
    float roomFill;  // how much of roomLight counts for lamps without a visible source
    // See clouds.hlsli.
    float clouds;      // how much of the sky they cover, 0 = there are none
    float cloudBase;   // height of their feet
    float cloudLight;  // light per shown color
    float bounce;      // how strongly surfaces light each other, 1 = as they would
    float cloudSun[3];  // light on them, as shown colors
    float rim;          // light along the outline of characters, 0 = none
    float cloudAround[3];
    float dusk;  // how low the sun is, 0 to 1. 0 at night
    float cloudDrift[2];
    float lift;  // how much brighter shade is shown than it is
    float night;  // 1 under the moon
};
static_assert(sizeof(FrameConstants) % 16 == 0);

// A point whose light is wanted on the CPU, see probes.hlsl.
struct Probe {
    uint64_t key;
    float pos[3];
};
constexpr uint32_t kMaxParticleProbes = 256;
constexpr uint32_t kMaxProbes = 768;  // the rest is for see-through models

struct FrameData {
    uint64_t id = 0;
    FrameConstants constants{};
    std::vector<MeshUpload> meshes;
    std::vector<TextureUpload> textures;
    std::vector<uint32_t> removedMeshes;
    std::vector<uint32_t> removedTextures;
    std::vector<Instance> instances;
    std::vector<Geometry> geometries;
    std::vector<Matrix34> matrices;
    std::vector<FurPatch> furs;
    std::vector<Light> lights;
    std::vector<Probe> probes;  // at most kMaxProbes
    bool hasWater = false;
    bool freshClouds = false;  // those of the last frame belong to another place or hour
    // Bounced light is traced for one in this many pixels per frame, 1 or 2. 0 = by resolution.
    uint32_t bounceStride = 0;
    uint32_t filterPasses = 5;  // up to 5
    uint32_t dlss = DlssOff;    // instead of our own denoiser, if it works
    uint32_t lightScale = 1;    // screen pixels per light pixel, across and down
};

}  // namespace pt
