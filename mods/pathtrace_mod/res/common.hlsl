// Shared by every pass. Frame mirrors pt::FrameConstants in src/frame.hpp.

cbuffer Frame : register(b0) {
    column_major float4x4 WorldFromProj;
    column_major float4x4 ProjFromWorld;
    column_major float4x4 PrevProjFromWorld;
    column_major float4x4 WorldFromView;
    float3 Eye;
    uint FrameIndex;
    float3 PrevEye;
    uint LightCount;
    float3 SunDir;
    float SunAngle;
    float3 SunColor;
    uint Bounces;
    float3 SkyColor;
    uint DebugView;
    float3 HorizonColor;
    float Exposure;
    float3 Ambient;
    uint HistoryValid;
    float3 FogColor;
    float FogStart;
    float FogEnd;
    float NearPlane;
    uint2 Size;
    uint Denoise;
    uint Samples;
    uint AutoExposure;  // 0 off, 1 on, or EXPOSURE_TWILIGHT
    float SunRange;
    float3 ActorAmbient;
    float RoomLight;  // how strongly lamps act on the room, next to characters
    float3 SunShadeDir;
    uint HasPaint;  // whether any instance has MASK_PAINT
    float3 SkyShown;  // as on screen, not as light
    float Time;       // seconds
    float3 HorizonShown;
    uint BounceStride;  // bounced light is traced for one in this many pixels per frame, 1 or 2
    // Light is calculated at a lower resolution on low quality. Every internal image has LightSize
    // pixels except IMG_REFLECTION and IMG_SHAFTS; the last pass fits the light to the full picture.
    uint2 LightSize;
    uint LightScale;
    float Shafts;     // how strongly light shows in the air, 0 = not at all
    uint ShaftScale;  // screen pixels per pixel of them, across and down
    float Wetness;    // of ground under the open sky, 0 to 1
    uint Gloss;       // whether surfaces reflect
    uint HasWater;    // whether there are instances in MASK_WATER
    float Realism;    // 0 = like the game's artists lit it, 1 = like light behaves
    uint Reuse;       // whether pixels share and remember which lamps reach them
    uint SunBeams;    // whether the sun shows in the air too, not only lamps
    uint Dlss;        // DLSS_*
    uint2 Jitter;     // which screen pixel of each light pixel is traced this frame
    float Look;       // how strongly the picture is graded, 0 = not at all
    float Fog;        // how thick it is, 0 = none
    // Fog on the ground, see mist.hlsl.
    float3 FogTint;     // of all fog
    float MistHeight;   // 0 = none
    float3 MistCenter;  // the player's feet
    float MistThickness;
    int2 MistCell;        // of the grid, in its middle
    int2 MistCellBefore;  // in the last frame
    float2 MistWind;
    float MistStep;  // seconds since the last frame
    uint MistMovers;
    float4 Movers[48];  // position and radius, speed and height
    float4 Motes;  // how many of the first four kinds of motes.hlsl
    float MotesAsh;
    float Damp;  // wetness of the ground even where no rain falls, 0 to 1
    float ReliefDepth;  // of walls and floors, 1 = as the height maps say, 0 = flat
    float RoomFill;  // how much of RoomLight counts for lamps without a visible source
    // See clouds.hlsli.
    float Clouds;      // how much of the sky they cover, 0 = there are none
    float CloudBase;   // height of their feet
    float CloudLight;  // light per shown color
    float Bounce;      // how strongly surfaces light each other, 1 = as they would
    float3 CloudSun;   // light on them, as shown colors
    float Rim;         // light along the outline of characters, 0 = none
    float3 CloudAround;
    float Dusk;  // how low the sun is, 0 to 1. 0 at night
    float2 CloudDrift;
    float Lift;  // how much brighter shade is shown than it is
    float Night;  // 1 under the moon
};

cbuffer Pass : register(b1) {
    uint PassA;
    uint PassB;
    uint PassC;
    uint PassD;
};

struct Geom {
    uint buffer;       // bindless slot of the mesh buffer
    uint indexOffset;  // bytes
    uint skinOffset;   // bytes into Skinned, ~0 when rigid
    uint texture;      // bindless slot, ~0 when untextured
    uint flags;
    uint alphaRef;
    uint matColor;
    uint alphaTexture;  // cuts the holes when that is not the color texture, ~0 = none
    float4 tint;        // what the rest of the material does to the color
    float3 fadeTint;
    uint fadeTexture;
    float4 fadeMatrix;  // turns and scales the texture coordinates,
    float2 fadeOffset;  // then moves them
    uint materialMap;   // bindless slot: slope across and down, roughness, metal; ~0 = none
    uint surface;       // see materialAt in material.hlsli
    uint heightMap;     // bindless slot, ~0 = flat: see relief.hlsli
    uint3 pad;
};

// How an instance moved since the last frame, in the order of the acceleration structure.
struct Motion {
    uint kind;        // MOTION_*
    uint skinOffset;  // bytes into LastSkinned
    uint2 pad;
    float4 change[3];  // last frame's object to world matrix minus this frame's
};

#define MOTION_NONE 0
#define MOTION_RIGID 1
#define MOTION_SKINNED 2

struct Light {
    float3 pos;
    float halfDistance;  // where the light looks half as bright
    float3 color;
    float shadowRange;  // occluders farther than this are ignored
    float3 dir;
    float sunShadow;  // not 0: shadows of objects fall the way those of the sun do
    float3 cone;  // brightness by cosine off the axis: x + y * cos + z * cos^2
    float successor;  // not about this light: where the one with this index in the last frame is now, or -1
    // Windows: daylight comes through a rectangle around pos, all in the direction dir.
    float3 across;
    float halfWidth;  // 0 = a lamp
    float3 down;
    float halfHeight;
    float2 uv;
    float2 uvAcross;
    float2 uvDown;
    uint texture;
    uint wrap;
    float4 pane;
    float glass;
    float3 unused;
};

#define GEOM_ALPHA_TEST 1
#define GEOM_VERTEX_COLOR 2
#define GEOM_CULL_FRONT 4
#define GEOM_CULL_BACK 8
#define GEOM_WRAP_SHIFT_S 4  // 0 clamp, 1 repeat, 2 mirror
#define GEOM_WRAP_SHIFT_T 6
#define GEOM_ROOM_AMBIENT 256
#define GEOM_ALPHA_WRAP_SHIFT_S 9
#define GEOM_ALPHA_WRAP_SHIFT_T 11
#define GEOM_SELF_LIT 8192
#define GEOM_FADE (1 << 19)          // the vertex alpha fades between two textures
#define GEOM_FADE_INVERSE (1 << 20)  // alpha shows the second one
#define GEOM_FADE_WRAP_SHIFT_S 21
#define GEOM_FADE_WRAP_SHIFT_T 23
#define GEOM_FADE_UV2 (1 << 25)
#define GEOM_FLESH (1 << 26)  // light goes into it and comes out nearby
#define GEOM_LEAF (1 << 27)   // thin; where it is green, light comes through

#define VERTEX_STRIDE 40
#define VERTEX_UV 16
#define VERTEX_COLOR 24
#define VERTEX_UV2 32

#define EXPOSURE_TWILIGHT 2

#define DLSS_LIGHT 1  // it cleans up the light,
#define DLSS_COLOR 2  // or the picture before tone mapping

// Alpha of IMG_RAW_DIRECT holds one of these, plus 4 * Material.f0 in steps of 1/1000, plus PIXEL_LEAF.
// Stays below 2048, as the image has half precision.
#define PIXEL_SKY 0
#define PIXEL_ROOM 1
#define PIXEL_SELF_LIT 2
#define PIXEL_ACTOR 3  // with the ambient of characters
#define PIXEL_KIND(w) (uint(w) & 3)
#define PIXEL_LEAF 1024  // thin and green: light comes through from the other side
#define PIXEL_F0(w) ((uint(w) >> 2 & 255) / 1000.0)

RaytracingAccelerationStructure Scene : register(t0);
StructuredBuffer<Geom> Geoms : register(t1);
StructuredBuffer<Light> Lights : register(t2);
ByteAddressBuffer Skinned : register(t3);
StructuredBuffer<Motion> Motions : register(t4);
ByteAddressBuffer LastSkinned : register(t5);

ByteAddressBuffer Buffers[] : register(t0, space1);
Texture2D<float4> Textures[] : register(t0, space2);

Texture2D<float4> InColor : register(t0, space3);
Texture2D<float> InDepth : register(t1, space3);
Texture2D<float4> InNormal : register(t2, space3);

RWTexture2D<float4> Out : register(u0);
// Internal images. Indices match enum Image in renderer.cpp.
RWTexture2D<float4> Img[38] : register(u1);

SamplerState LinearWrap : register(s0);

#define IMG_GEO 0             // +frame parity: xyz normal, w view depth * DEPTH_SCALE (0 = sky)
#define IMG_RAW_DIRECT 2
#define IMG_RAW_INDIRECT 3
#define IMG_HIST_DIRECT 4     // +parity: rgb, w history length
#define IMG_HIST_INDIRECT 6   // +parity
#define IMG_MOMENTS 8         // +parity: direct m1 m2, indirect m1 m2. Until temporal.hlsl writes them,
                              // this frame's holds the way back to where the surface was: xyz
#define IMG_FILTER_DIRECT 10  // +ping: rgb, variance
#define IMG_FILTER_INDIRECT 12
#define IMG_EXPOSURE 14       // one pixel
#define IMG_REFLECTION 15     // water only: display color, how much of it to show
#define IMG_SHAFTS 16         // +parity: part of the sun's light, length of the view ray, history length
#define IMG_AIR 20            // +parity, size of IMG_SHAFTS: light of lamps caught by the air
#define IMG_LAMP 18           // +parity: the lamp a pixel tried last plus one, whether its light got through, view depth
#define IMG_MATERIAL 22       // what reflectance takes, roughness, metal
#define IMG_FOG 23            // +parity, size of IMG_SHAFTS: light the fog sends, how much it lets through
#define IMG_MIST 25           // +one of two, a grid on the ground: see mist.hlsl
#define IMG_GROUND 27         // same size: height of the ground, whether it is known
#define IMG_RELIEF 28         // size of the screen: the way to the spot that shows, in pixels, how deep it is, and can be
#define IMG_CLOUDS 29         // panorama of the sky: light, how much they hide. See clouds.hlsli
#define IMG_CLOUD_SHADE 30    // on the land: the part of the sun they let through
// Only there with DLSS, see guides.hlsl. All of LightSize but the last, which has Size.
#define IMG_DLSS_COLOR 31
#define IMG_DLSS_NORMAL 32    // and roughness
#define IMG_DLSS_MOTION 33
#define IMG_DLSS_DIFFUSE 34
#define IMG_DLSS_SPECULAR 35
#define IMG_DLSS_DEPTH 36
#define IMG_DLSS_OUT 37

// Keeps far away depths inside the range of a 16-bit float.
#define DEPTH_SCALE (1.0 / 16.0)

static const float PI = 3.14159265;

float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float3 toLinear(float3 c) { return pow(max(c, 0), 2.2); }
float3 toGamma(float3 c) { return pow(max(c, 0), 1.0 / 2.2); }

// Narkowicz ACES fit.
float3 acesCurve(float3 c) {
    return saturate(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14));
}

// With a curve per channel, torch light loses its blue and turns from orange to yellow. So most of the result
// has the curve on the brightness only and keeps the color, pulled towards white where that is out of range.
float3 tonemap(float3 c) {
    static const float kKeepColor = 0.8;
    const float level = max(luma(c), 1e-5);
    const float shown = acesCurve(level).x;
    float3 kept = c * (shown / level);
    const float peak = max(kept.r, max(kept.g, kept.b));
    if (peak > 1) {
        // Halfway between paler and darker: an orange wall in the evening sun stays orange.
        kept = lerp(kept / peak, lerp(shown, kept, (1 - shown) / (peak - shown)), 0.45);
    }
    return lerp(acesCurve(c), kept, kKeepColor);
}

// The part of even light that a surface reflects, diffuse and mirrored together. Traced light is stored as a factor
// of this: dividing by the color alone would break on dark polished surfaces. Share is from shareOf in material.hlsli.
float3 reflectance(float3 albedo, float2 share) { return max(albedo * share.x + share.y, 1e-3); }

// At dusk only the sky around the sun is warm. Overhead and on the other side it is blue already. A factor for the
// color of the sky and the far air.
float3 duskTint(float3 d) {
    const float2 flat = SunShadeDir.xz / max(length(SunShadeDir.xz), 1e-3);
    const float away = 0.5 - 0.5 * dot(d.xz / max(length(d.xz), 1e-3), flat);
    const float cool = saturate(0.35 * away + 0.9 * saturate(d.y * 1.7) * (0.45 + 0.55 * away)) * Dusk;
    const float warm = pow(saturate(dot(d, SunShadeDir)), 6) * Dusk;
    return lerp(1, float3(0.50, 0.66, 1.25), cool) * lerp(1, float3(1.12, 1.03, 0.85), warm);
}

float3 worldAt(float2 uv, float depth) {
    float4 p = mul(WorldFromProj, float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1));
    return p.xyz / p.w;
}

// The screen pixel a light pixel stands for, and where that is on screen.
int2 screenPixel(int2 p) { return min(p * int(LightScale) + int2(Jitter), int2(Size) - 1); }
float2 lightUv(int2 p) { return (screenPixel(p) + 0.5) / Size; }

// What the game has drawn for a pixel, or for the spot that shows there with relief.
float3 colorAt(int2 p) {
    const float2 shift = ReliefDepth > 0 ? Img[IMG_RELIEF][p].xy : 0;
    return all(shift == 0) ? InColor[p].rgb : InColor.SampleLevel(LinearWrap, (p + 0.5 + shift) / Size, 0).rgb;
}

// Strands that fur.wgsl has drawn. They are much thinner than what the neighbours of a pixel can tell about.
bool isHairPixel(int2 p) { return abs(InNormal[p].w - 0.333) < 0.16; }
bool isFurPixel(int2 p) { return abs(InNormal[p].w - 0.5) < 0.33; }
// Blades that lawn.wgsl has drawn. They count as fur as well.
bool isGrassPixel(int2 p) { return abs(InNormal[p].w - 0.667) < 0.16 && InColor[p].a < 0.5; }

float4 unpackColor(uint c) {
    return float4(c & 255, c >> 8 & 255, c >> 16 & 255, c >> 24) / 255.0;
}

float3 unpackNormal(uint n) {
    int3 v = int3(int(n << 22) >> 22, int(n << 12) >> 22, int(n << 2) >> 22);
    return float3(v) / 511.0;
}
