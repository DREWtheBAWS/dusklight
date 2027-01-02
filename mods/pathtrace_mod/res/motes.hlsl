#include "scene.hlsli"

// Small things adrift in the air around the camera: dust and pollen that light up where sun or lamps reach them, embers
// and fireflies that glow by themselves, falling ash. How many of each comes from air.txt.
// One thread per mote, drawn straight into the finished picture. PassA = MOTE_*, PassB = how many.

#define MOTE_DUST 0
#define MOTE_POLLEN 1
#define MOTE_EMBERS 2
#define MOTE_FIREFLIES 3
#define MOTE_ASH 4

struct Kind {
    float2 box;     // they fill this much space around the eye: wide and deep, high
    float size;     // radius
    float3 drift;   // per second
    float wander;   // how far they stray
    float3 color;
};

static const Kind kKinds[5] = {
    {float2(1100, 700), 0.55, float3(5, -3, 3), 16, float3(1.0, 0.95, 0.86)},
    {float2(1700, 800), 1.1, float3(16, 5, 7), 34, float3(0.95, 1.0, 0.62)},
    {float2(1500, 620), 1.1, float3(10, 62, 5), 26, float3(1.0, 0.33, 0.06)},
    {float2(2400, 150), 1.5, float3(0, 0, 0), 75, float3(0.72, 1.0, 0.22)},
    {float2(1900, 900), 1.7, float3(14, -46, 8), 40, float3(0.50, 0.48, 0.46)},
};

static const float kSunOnMote = 0.18;
static const float kLampOnMote = 0.9;
static const float kOpen = 0.12;  // of the sunlight, where nothing is overhead: there dust hardly shows
static const float kMaxPixels = 14;

uint3 hash3(uint3 v) {  // pcg3d
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}
float3 random3(uint index, uint salt) { return float3(hash3(uint3(index, salt, PassA)) >> 8) / 16777216.0; }

// Forwards more than back, so motes between the camera and the light shine.
float scattered(float cosine) { return 0.35 + 1.6 * pow(saturate(0.5 + 0.5 * cosine), 6); }

float3 lightOn(float3 pos, float3 view) {
    float3 light = 0.12 * Ambient;
    if (SunBeams && !occluded(pos, SunDir, SunRange)) {
        const bool covered = occluded(pos, normalize(float3(0.02, 1, 0.01)), 1e5, MASK_ROOM);
        light += SunColor * (kSunOnMote * scattered(dot(view, SunDir)) * (covered || PassA != MOTE_DUST ? 1 : kOpen));
    }
    // The lamp that gives most.
    float best = 0;
    float3 lamp = 0;
    float3 toLamp = 0;
    float reach = 0;
    for (uint i = 0; i < LightCount; ++i) {
        const Light l = Lights[i];
        if (l.shadowRange < 1e5) {
            continue;
        }
        float3 dir;
        float dist;
        const float3 c = lightIrradiance(l, pos, normalize(l.pos - pos), dir, dist);
        if (luma(c) > best) {
            best = luma(c);
            lamp = c;
            toLamp = dir;
            reach = dist;
        }
    }
    if (best > 0.002 && !occluded(pos, toLamp, max(reach - 40, 0.1))) {
        light += lamp * (kLampOnMote * scattered(dot(view, toLamp)));
    }
    return light;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= PassB) {
        return;
    }
    const Kind kind = kKinds[PassA];
    const float3 place = random3(id.x, 1);
    const float3 own = random3(id.x, 2);  // what makes it different from the others
    const float3 box = kind.box.xyx;

    // Stays where it is in the world while the camera moves, and comes back on the other side of the box.
    const float3 turn = Time * (0.25 + 0.5 * own) + 6.283 * place;
    float3 pos = place * box + kind.drift * (Time * (0.6 + 0.8 * own.x));
    pos += kind.wander * float3(sin(turn.x) + 0.4 * sin(2.3 * turn.z), 0.6 * sin(turn.y), cos(turn.z) + 0.4 * sin(1.9 * turn.x));
    float3 middle = Eye;
    if (PassA == MOTE_FIREFLIES) {
        middle.y = MistCenter.y + 0.5 * box.y + 12;  // low over the ground
    }
    const float3 off = frac((pos - middle) / box + 0.5) - 0.5;
    pos = middle + off * box;

    const float4 clip = mul(ProjFromWorld, float4(pos, 1));
    if (clip.w < 12) {
        return;
    }
    const float2 ndc = clip.xy / clip.w;
    if (any(abs(ndc) > 1.05)) {
        return;
    }
    const float2 at = float2(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) * Size;
    // Fades in from the walls of the box, and out right before the eye.
    const float3 edge = smoothstep(0.5, 0.36, abs(off));
    float strength = edge.x * edge.y * edge.z * smoothstep(12, 60, clip.w);

    const float4 side = mul(ProjFromWorld, float4(pos + WorldFromView._m01_m11_m21, 1));
    const float perUnit = abs(side.y / side.w - ndc.y) * 0.5 * Size.y;
    float radius = kind.size * (0.6 + 0.8 * own.y) * perUnit;
    // Less than a pixel: as large as one, and fainter.
    const float smallest = 0.0007 * Size.y;
    if (radius < smallest) {
        strength *= max(radius / smallest, 0.25);
        radius = smallest;
    }
    // Out of focus right in front of the eye.
    const float blurred = radius * smoothstep(160, 30, clip.w) * 1.5;
    strength *= radius * radius / ((radius + blurred) * (radius + blurred));
    radius = min(radius + blurred, kMaxPixels);

    const float3 view = normalize(pos - Eye);
    const float exposure = Exposure * (AutoExposure ? Img[IMG_EXPOSURE][uint2(0, 0)].x : 1);
    float3 light;
    float cover = 0;  // hides what is behind it
    float halo = 0;
    if (PassA == MOTE_EMBERS) {
        // Cools down on its way up, flickering.
        const float age = frac(Time * (0.16 + 0.1 * own.x) + own.z);
        strength *= smoothstep(0, 0.08, age) * pow(1 - age, 1.5) * (0.7 + 0.3 * sin(Time * (17 + 11 * own.y) + 40 * own.z));
        light = lerp(float3(1, 0.62, 0.22), kind.color, smoothstep(0, 0.5, age)) * 3.2;
        halo = 0.05;
    } else if (PassA == MOTE_FIREFLIES) {
        // Each glows up and dies down in its own rhythm.
        strength *= pow(saturate(sin(Time * (0.7 + 0.8 * own.x) + 6.283 * own.z)), 2);
        light = kind.color * 1.5;
        halo = 0.16;
    } else {
        if (strength < 0.01) {
            return;
        }
        light = kind.color * lightOn(pos, view) * exposure;
        if (PassA == MOTE_ASH) {
            cover = 0.75 * strength;
            light = light * 2.2;
        } else {
            // Glints as it turns over.
            light *= 0.35 + 0.65 * abs(sin(Time * (0.9 + 1.6 * own.z) + 6.283 * own.x));
            light = light / (1 + 0.6 * luma(light));
        }
    }
    light *= strength;
    if (max(luma(light), cover) < 0.004) {
        return;
    }

    const float wide = halo > 0 ? min(radius * 7, 2 * kMaxPixels) : radius + 0.5;
    const int2 low = max(int2(floor(at - wide)), 0);
    const int2 high = min(int2(ceil(at + wide)), int2(Size) - 1);
    for (int y = low.y; y <= high.y; ++y) {
        for (int x = low.x; x <= high.x; ++x) {
            const int2 p = int2(x, y);
            const float depth = InDepth[p];
            if (depth > 0 && dot(worldAt((p + 0.5) / Size, depth) - Eye, view) < dot(pos - Eye, view)) {
                continue;
            }
            const float d = distance(p + 0.5, at);
            const float body = saturate(radius + 0.5 - d);
            const float around = halo > 0 ? halo * pow(saturate(1 - d / wide), 2) : 0;
            const float part = body + around;
            if (part <= 0) {
                continue;
            }
            const float4 before = Out[p];
            const float3 shown = toLinear(before.a > 0.5 ? before.rgb : InColor[p].rgb);
            Out[p] = float4(toGamma(shown * (1 - cover * body) + light * part), 1);
        }
    }
}
