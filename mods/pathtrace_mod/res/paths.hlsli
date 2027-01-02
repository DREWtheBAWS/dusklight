#include "scene.hlsli"
#include "material.hlsli"

// What the passes that trace from visible surfaces share.

static uint rngState;

uint pcg() {
    rngState = rngState * 747796405u + 2891336453u;
    const uint w = ((rngState >> ((rngState >> 28) + 4)) ^ rngState) * 277803737u;
    return (w >> 22) ^ w;
}

float rnd() { return (pcg() >> 8) * (1.0 / 16777216.0); }
float2 rnd2() { return float2(rnd(), rnd()); }

uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ x >> 16;
}

float3 cosineDirection(float3 n, float2 u) {
    const float z = 1 - 2 * u.x;
    const float a = 2 * PI * u.y;
    const float r = sqrt(max(0, 1 - z * z));
    return normalize(n + float3(r * cos(a), r * sin(a), z) * 0.999);
}

float3 coneDirection(float3 d, float angle, float2 u) {
    const float3 up = abs(d.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 t = normalize(cross(up, d));
    const float3 b = cross(d, t);
    const float r = angle * sqrt(u.x);
    const float a = 2 * PI * u.y;
    return normalize(d + t * (r * cos(a)) + b * (r * sin(a)));
}

// How near to its outline a point of a character is, as seen from the eye.
float outline(float3 n, float3 view) {
    return smoothstep(0.3, 0.95, 1 - saturate(-dot(n, view)));
}

// Lights behind a character draw its outline.
float rimGain(float3 n, float3 view, float3 toLight) {
    return 1 + 5 * Rim * outline(n, view) * smoothstep(-0.3, 0.7, dot(toLight, view));
}

// Reach of the shadows that objects cast where walls let light through (the key light of twilight and
// lamps with Light.sunShadow).
#define OBJECT_SHADOW 1000

// One lamp out of all, and its light without shadows.
struct Lamp {
    uint index;
    float3 light;
    float3 dir;
    float dist;
};

Lamp lampAt(uint index, float3 pos, float3 n, Triangle corners) {
    Lamp lamp;
    lamp.index = index;
    lamp.light = lampIrradiance(Lights[index], pos, n, corners, lamp.dir, lamp.dist);
    return lamp;
}

// Picks a lamp in proportion to what it would contribute without shadows. Total is that of all lamps; zero
// when there is none to pick.
Lamp pickLamp(float3 pos, float3 n, Triangle corners, out float total) {
    Lamp chosen = (Lamp)0;
    total = 0;
    for (uint i = 0; i < LightCount; ++i) {
        Lamp lamp = lampAt(i, pos, n, corners);
        lamp.light *= roomShare(i);
        const float w = luma(lamp.light);
        total += w;
        if (w > 0 && rnd() * total < w) {
            chosen = lamp;
        }
    }
    return chosen;
}

// Skin. Light that enters it comes out a little further on, red the furthest, so it goes on past the edge of a shadow.
// cosine is that of the light's angle; the result takes its place.
float3 fleshCosine(float cosine) {
    const float3 reach = float3(0.34, 0.13, 0.07);
    return pow(saturate((cosine + reach) / (1 + reach)), 1 + reach);
}

// Where that is beyond the horizon, the ray that looks for the light goes along the surface.
float3 aboveHorizon(float3 d, float3 geoN) { return normalize(d + geoN * max(0.25 - dot(geoN, d), 0)); }

// That ray only tells what is near. It would slip past what casts a shadow from further away, and leave single triangles
// bright, so there the light is looked for in its true direction, from beyond the body part that this is.
bool occludedAbove(float3 origin, float3 along, float3 pos, float3 d, float range, uint mask, float skip) {
    const float body = 45;
    return occluded(origin, along, min(range, body), mask, skip) ||
           (range > body + 1 && occluded(pos, d, range, mask, body));
}

bool lampReaches(Lamp lamp, float3 origin, float3 geoN, bool flesh = false) {
    const float reach = Lights[lamp.index].shadowRange;
    const bool sunShadow = Lights[lamp.index].sunShadow != 0;
    float3 d = coneDirection(lamp.dir, spreadOf(Lights[lamp.index], lamp.dist), rnd2());
    // Stop short of the source: lamps sit inside their own model. A random range fades
    // the shadows of fill lights out instead of cutting them off.
    const float range = reach * (0.3 + 0.7 * rnd());
    // Side faces often carry the normals of the front, to be lit along with it. Fill lights
    // go by those: the true shape would shadow itself to black. Not on skin, where single triangles of a face would
    // stay bright in the shadow of a wall.
    const bool lent = !flesh && reach < 1e5 && dot(geoN, d) <= 0;
    const float far = clamp(lamp.dist - (Lights[lamp.index].halfWidth > 0 ? 8 : 40), 0.1, range);
    const uint mask = sunShadow ? MASK_ROOM : MASK_ALL;
    bool blocked = false;
    if (flesh && dot(geoN, d) < 0.25) {
        const float skip = min(1 + 2.5 * rnd(), 0.5 * far);
        blocked = occludedAbove(origin, aboveHorizon(d, geoN), origin, d, far, mask, skip);
    } else if (!lent) {
        blocked = occluded(origin, d, far, mask, flesh ? min(1 + 2.5 * rnd(), 0.5 * far) : 0.05);
    }
    if (sunShadow && !blocked) {
        const float3 s = coneDirection(SunDir, SunAngle, rnd2());
        blocked = dot(geoN, s) > 0 &&
                  occluded(origin, s, OBJECT_SHADOW * (0.3 + 0.7 * rnd()), MASK_ACTOR);
    }
    return !blocked;
}

float3 sunLight(float3 pos, float3 n, float3 geoN) {
    const float3 origin = offsetOrigin(pos, geoN);
    float3 sum = 0;
    if (any(SunColor > 0)) {
        const float3 d = coneDirection(SunDir, SunAngle, rnd2());
        // Like the game: a low sun grazes the ground, but its shadows are cast from higher up.
        const float nl = dot(n, SunShadeDir);
        const float range = SunRange * (0.3 + 0.7 * rnd());
        if (nl > 0 && dot(geoN, d) > 0 && !occluded(origin, d, range) &&
            (SunRange >= OBJECT_SHADOW ||
                !occluded(origin, d, OBJECT_SHADOW * (0.3 + 0.7 * rnd()), MASK_ACTOR)))
        {
            sum += sunAt(pos) * nl;
        }
    }
    return sum;
}

// The same on skin.
float3 sunLightOnFlesh(float3 pos, float3 n, float3 geoN) {
    if (all(SunColor <= 0)) {
        return 0;
    }
    const float3 d = coneDirection(SunDir, SunAngle, rnd2());
    const float range = SunRange * (0.3 + 0.7 * rnd());
    const float nl = dot(n, SunShadeDir);
    const float3 near = fleshCosine(nl);
    float3 sum = 0;
    if (near.r > 0) {
        // The true shape is flat between its corners, and faces away from the sun in triangles where it should still be
        // lit. There the light is looked for above it, on the side towards the sun.
        float3 along = d;
        // It went in nearby, which softens shadows.
        const float2 u = rnd2();
        const float3 side = normalize(cross(geoN, abs(geoN.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0)));
        float3 origin = offsetOrigin(pos, geoN) +
                        (side * cos(2 * PI * u.x) + cross(geoN, side) * sin(2 * PI * u.x)) * (1.5 * u.y);
        float skip = 0.3 + 2.5 * rnd();
        bool above = false;
        if (rnd() > smoothstep(0, 0.3, dot(geoN, d))) {
            const float dark = 1 - saturate(3 * min(nl, dot(geoN, d)));
            along = aboveHorizon(d, geoN);
            origin += geoN * 0.3 + n * dark;
            skip = 0.3 + 1.5 * rnd();
            above = true;
        }
        const float objects = SunRange >= OBJECT_SHADOW ? 0 : OBJECT_SHADOW * (0.3 + 0.7 * rnd());
        bool blocked;
        if (above) {
            blocked = occludedAbove(origin, along, pos, d, range, MASK_ALL, skip) ||
                      (objects > 0 && occludedAbove(origin, along, pos, d, objects, MASK_ACTOR, skip));
        } else {
            blocked = occluded(origin, along, range, MASK_ALL, skip) ||
                      (objects > 0 && occluded(origin, along, objects, MASK_ACTOR, skip));
        }
        if (!blocked) {
            sum += sunAt(pos) * near;
        }
    }
    // Ears shine when the sun is behind them: from a point beyond, the other side of something thin is in between.
    // Starts well past the edge of the shadow, as edges and corners are thin everywhere.
    const float thickness = 0.6 + 1.8 * rnd();
    const float facing = saturate(-1.6 * (dot(n, d) + 0.25));
    const float3 beyond = pos + d * thickness;
    if (facing > 0 && occluded(beyond, -d, thickness - 0.2) && !occluded(beyond, d, range)) {
        sum += sunAt(pos) * float3(0.34, 0.08, 0.04) * facing;
    }
    return sum;
}

// How much of a thin cut-out surface is leaf, by its color. Bark, ropes and fences in the same texture are not green.
float leafiness(float3 albedo) { return smoothstep(0.95, 1.25, albedo.g / max(max(albedo.r, albedo.b), 1e-3)); }

static const float3 LEAF_GLOW = float3(0.72, 0.85, 0.25);

// Sun that falls on the far side of a leaf and comes out on this one, yellower than what it reflects.
float3 sunLightThroughLeaf(float3 pos, float3 geoN) {
    const float3 d = coneDirection(SunDir, SunAngle, rnd2());
    const float facing = -dot(geoN, d);
    if (facing <= 0 || all(SunColor <= 0)) {
        return 0;
    }
    // It has come through the leaves right behind this one too, more often than not.
    const float3 origin = offsetOrigin(pos, -geoN);
    if (occluded(origin, d, SunRange * (0.3 + 0.7 * rnd()), MASK_ALL, 80 * rnd() * rnd()) ||
        (SunRange < OBJECT_SHADOW && occluded(origin, d, OBJECT_SHADOW * (0.3 + 0.7 * rnd()), MASK_ACTOR)))
    {
        return 0;
    }
    // Leaves are never quite flat: one that is edge on still gets some.
    return sunAt(pos) * LEAF_GLOW * sqrt(facing);
}

// Direct light arriving at a point, as irradiance / pi.
float3 directLight(float3 pos, float3 n, float3 geoN, float lampScale, bool room, Triangle corners) {
    float3 sum = sunLight(pos, n, geoN);
    float total;
    const Lamp lamp = pickLamp(pos, n, corners, total);
    if (total > 0 && lampReaches(lamp, offsetOrigin(pos, geoN), geoN)) {
        const float level = lampScale * total;
        sum += lamp.light * (level * (room ? lampShoulder(level) : 1) / luma(lamp.light));
    }
    return sum;
}

// How wet rain has made the ground at a point, 0 to 1. Above a half it is a puddle. Water gathers in
// patches, and not under a roof.
float wetAt(float3 pos, float3 n, float3 geoN) {
    if (max(Wetness, Damp) <= 0 || !Gloss || n.y < 0.6) {
        return 0;
    }
    const bool open = Wetness > Damp && !occluded(offsetOrigin(pos, geoN), normalize(float3(0.05, 1, 0.03)), 1e5);
    const float wetness = open ? Wetness : Damp;
    if (wetness <= 0) {
        return 0;
    }
    const float2 q = pos.xz / 190;
    const float2 r = pos.xz / 67;
    const float patches = sin(q.x + sin(q.y * 1.7) * 1.3) * sin(q.y * 1.1 + sin(q.x * 0.9) * 1.7) +
                          0.25 * sin(r.x + sin(r.y * 1.3)) * sin(r.y + sin(r.x * 1.6));
    const float flat = saturate((n.y - 0.85) * 10);
    return wetness * saturate((n.y - 0.6) * 4) *
           lerp(0.4, 1, flat * smoothstep(0.25, 0.6, patches + 0.3 * (wetness - 1)));
}

float3 clampSample(float3 c) {
    if (any(isnan(c)) || any(isinf(c))) {
        return 0;
    }
    return c * min(1, 12.0 / max(luma(c), 1e-4));
}

// Normal of the shape under a pixel, from whichever neighbours lie closest in depth.
float3 geometricNormal(int2 p, float3 pos, float depth, float3 view) {
    if (isFurPixel(p)) {
        const float3 n = normalize(mul((float3x3)WorldFromView, InNormal[p].xyz * 2 - 1));
        return dot(n, view) > 0 ? -n : n;
    }
    const float2 uv = (p + 0.5) / Size;
    const int2 last = int2(Size) - 1;
    const float dl = InDepth[max(p - int2(1, 0), 0)];
    const float dr = InDepth[min(p + int2(1, 0), last)];
    const float du = InDepth[max(p - int2(0, 1), 0)];
    const float dd = InDepth[min(p + int2(0, 1), last)];
    const float2 px = 1.0 / Size;
    const float3 ddx = abs(dl - depth) < abs(dr - depth)
                           ? pos - worldAt(uv - float2(px.x, 0), dl)
                           : worldAt(uv + float2(px.x, 0), dr) - pos;
    const float3 ddy = abs(du - depth) < abs(dd - depth)
                           ? pos - worldAt(uv - float2(0, px.y), du)
                           : worldAt(uv + float2(0, px.y), dd) - pos;
    const float3 n = normalize(cross(ddy, ddx));
    return dot(n, view) > 0 ? -n : n;
}
