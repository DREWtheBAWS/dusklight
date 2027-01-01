#include "scene.hlsli"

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

// Reach of the shadows that objects cast where walls let light through (the key light of twilight and
// lamps with Light.sunShadow).
#define OBJECT_SHADOW 1000

// Direct light arriving at a point, as irradiance / pi.
float3 directLight(float3 pos, float3 n, float3 geoN, float lampScale, bool room, Triangle corners) {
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
            sum += SunColor * nl;
        }
    }
    if (LightCount > 0) {
        // Pick one light in proportion to what it would contribute unshadowed.
        float total = 0;
        float3 chosen = 0;
        float chosenWeight = 0;
        float3 chosenDir = 0;
        float chosenDist = 0;
        float chosenRange = 0;
        bool sunShadow = false;
        for (uint i = 0; i < LightCount; ++i) {
            float3 d;
            float dist;
            const float3 e = lampIrradiance(Lights[i], pos, n, corners, d, dist);
            const float w = luma(e);
            total += w;
            if (w > 0 && rnd() * total < w) {
                chosen = e;
                chosenWeight = w;
                chosenDir = d;
                chosenDist = dist;
                chosenRange = Lights[i].shadowRange;
                sunShadow = Lights[i].sunShadow != 0;
            }
        }
        if (chosenWeight > 0) {
            const float3 d = coneDirection(chosenDir, min(0.3, 8 / max(chosenDist, 1)), rnd2());
            // Stop short of the source: lamps sit inside their own model. A random range fades
            // the shadows of fill lights out instead of cutting them off.
            const float range = chosenRange * (0.3 + 0.7 * rnd());
            // Side faces often carry the normals of the front, to be lit along with it. Fill lights
            // go by those: the true shape would shadow itself to black.
            const bool lent = chosenRange < 1e5 && dot(geoN, d) <= 0;
            bool blocked = !lent && occluded(origin, d, clamp(chosenDist - 40, 0.1, range),
                                        sunShadow ? MASK_ROOM : MASK_ALL);
            if (sunShadow && !blocked) {
                const float3 s = coneDirection(SunDir, SunAngle, rnd2());
                blocked = dot(geoN, s) > 0 &&
                          occluded(origin, s, OBJECT_SHADOW * (0.3 + 0.7 * rnd()), MASK_ACTOR);
            }
            if (!blocked) {
                const float level = lampScale * total;
                sum += chosen * (level * (room ? lampShoulder(level) : 1) / chosenWeight);
            }
        }
    }
    return sum;
}

// How wet rain has made the ground at a point, 0 to 1. Above a half it is a puddle. Water gathers in
// patches, and not under a roof.
float wetAt(float3 pos, float3 n, float3 geoN, float w) {
    if (Wetness <= 0 || !Gloss || PIXEL_KIND(w) != PIXEL_ROOM || n.y < 0.6) {
        return 0;
    }
    if (occluded(offsetOrigin(pos, geoN), normalize(float3(0.05, 1, 0.03)), 1e5)) {
        return 0;
    }
    const float2 q = pos.xz / 190;
    const float2 r = pos.xz / 67;
    const float patches = sin(q.x + sin(q.y * 1.7) * 1.3) * sin(q.y * 1.1 + sin(q.x * 0.9) * 1.7) +
                          0.25 * sin(r.x + sin(r.y * 1.3)) * sin(r.y + sin(r.x * 1.6));
    const float flat = saturate((n.y - 0.85) * 10);
    return Wetness * saturate((n.y - 0.6) * 4) *
           lerp(0.4, 1, flat * smoothstep(0.25, 0.6, patches + 0.3 * (Wetness - 1)));
}

float3 clampSample(float3 c) {
    if (any(isnan(c)) || any(isinf(c))) {
        return 0;
    }
    return c * min(1, 12.0 / max(luma(c), 1e-4));
}

// Normal of the shape under a pixel, from whichever neighbours lie closest in depth.
float3 geometricNormal(int2 p, float3 pos, float depth, float3 view) {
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
