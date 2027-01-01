#include "scene.hlsli"

// Primary visibility comes from the raster depth buffer; everything after it is traced.
// Outputs irradiance without surface color, split into direct and indirect light.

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

// Direct light arriving at a point, as irradiance / pi.
float3 directLight(float3 pos, float3 n, float3 geoN, float lampScale, bool room, Triangle corners) {
    const float3 origin = offsetOrigin(pos, geoN);
    float3 sum = 0;
    if (any(SunColor > 0)) {
        const float3 d = coneDirection(SunDir, SunAngle, rnd2());
        // Like the game: a low sun grazes the ground, but its shadows are cast from higher up.
        const float nl = dot(n, SunShadeDir);
        const float range = SunRange * (0.3 + 0.7 * rnd());
        if (nl > 0 && dot(geoN, d) > 0 && !occluded(origin, d, range)) {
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
            if (lent || !occluded(origin, d, clamp(chosenDist - 40, 0.1, range))) {
                const float level = lampScale * total;
                sum += chosen * (level * (room ? lampShoulder(level) : 1) / chosenWeight);
            }
        }
    }
    return sum;
}

float3 clampSample(float3 c) {
    if (any(isnan(c)) || any(isinf(c))) {
        return 0;
    }
    return c * min(1, 12.0 / max(luma(c), 1e-4));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    const uint geo = IMG_GEO + (FrameIndex & 1);
    const float depth = InDepth[id.xy];
    rngState = hash(id.x + hash(id.y + hash(FrameIndex)));

    if (depth <= 0) {
        Img[geo][id.xy] = 0;
        Img[IMG_RAW_DIRECT][id.xy] = 0;
        Img[IMG_RAW_INDIRECT][id.xy] = 0;
        return;
    }

    const float2 uv = (id.xy + 0.5) / Size;
    const float3 pos = worldAt(uv, depth);
    const float dist = distance(pos, Eye);
    const float3 view = (pos - Eye) / dist;

    // Geometric normal from whichever neighbours lie closest in depth.
    const int2 p = id.xy;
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
    float3 geoN = normalize(cross(ddy, ddx));
    if (dot(geoN, view) > 0) {
        geoN = -geoN;
    }
    float3 n = InNormal[id.xy].xyz * 2 - 1;
    if (dot(n, n) < 0.25) {
        n = geoN;
    } else {
        n = normalize(mul((float3x3)WorldFromView, n));
        if (facesAway(n, geoN)) {
            n = -n;
        }
    }
    Img[geo][id.xy] = float4(n, mul(ProjFromWorld, float4(pos, 1)).w * DEPTH_SCALE);

    if (DebugView == 5 || DebugView == 6 || DebugView == 8 || DebugView == 9) {
        // What the rays see, to compare against the raster image.
        Surface s;
        float t;
        const bool hit = closestHit(Eye, view, 1e6, true, MASK_ALL, s, t);
        const float error = hit ? abs(t - dist) / dist : 1;
        if (DebugView >= 8) {
            // Shape (8) or triangle (9) number, three bits per channel, to read back from a capture.
            const uint v = DebugView == 8 ? s.geom : s.primitive;
            Img[IMG_RAW_DIRECT][id.xy] = float4(float3(v & 7, v >> 3 & 7, v >> 6 & 7) / 7.0, 1);
            Img[IMG_RAW_INDIRECT][id.xy] = 0;
            return;
        }
        Img[IMG_RAW_DIRECT][id.xy] =
            float4(DebugView == 5 ? (hit ? s.albedo : float3(1, 0, 1))
                                  : (hit ? lerp(float3(0, 1, 0), float3(1, 0, 0), saturate(error * 50))
                                         : float3(0, 0, 1)), 1);
        Img[IMG_RAW_INDIRECT][id.xy] = 0;
        return;
    }

    // The game lights characters with a brighter ambient than the room, so they stay readable in the
    // dark. A short ray through the pixel's surface tells which of the two this is.
    const float reach = 2 + 0.004 * dist;
    uint flags;
    const bool actor = objectAt(pos - view * reach, view, 2 * reach, flags);
    const float3 ambient = actor && (flags & GEOM_ROOM_AMBIENT) == 0 ? ActorAmbient : Ambient;
    const float lampScale = actor ? 1 : RoomLight;

    Surface under = (Surface)0;
    if (!actor) {
        float t;
        closestHit(pos - view * reach, view, 2 * reach, true, MASK_ALL, under, t);
    }
    if (actor ? (flags & GEOM_SELF_LIT) != 0 : under.selfLit) {
        // Shown as the game drew it; w tells the last pass.
        Img[IMG_RAW_DIRECT][id.xy] = float4(1, 1, 1, SELF_LIT_PIXEL);
        Img[IMG_RAW_INDIRECT][id.xy] = float4(0, 0, 0, 1);
        return;
    }

    float3 direct = 0;
    float3 indirect = 0;
    for (uint sampleIndex = 0; sampleIndex < Samples; ++sampleIndex) {
        direct += directLight(pos, n, geoN, lampScale, !actor, under.corners);

        float3 throughput = 1;
        float3 sum = 0;
        float3 o = offsetOrigin(pos, geoN);
        float3 bn = n;
        float3 bg = geoN;
        for (uint bounce = 0; bounce < Bounces; ++bounce) {
            float3 d = cosineDirection(bn, rnd2());
            if (dot(d, bg) <= 0) {
                d = reflect(d, bg);
            }
            Surface s;
            float t;
            const bool hit = closestHit(o, d, 1e6, false, MASK_ALL, s, t);
            if (bounce == 0) {
                // The artists' flat ambient level, dimmed where something is close by.
                sum += ambient * (hit ? 1 - exp(-t / 250) : 1);
            }
            if (!hit) {
                sum += throughput * skyRadiance(d);
                break;
            }
            throughput *= s.albedo;
            if (s.selfLit) {
                sum += throughput;
                break;
            }
            sum += throughput * directLight(s.pos, s.normal, s.geoNormal, RoomLight, true, s.corners);
            if (bounce + 1 == Bounces) {
                // Whatever light deeper bounces would have carried.
                sum += throughput * Ambient;
            }
            o = offsetOrigin(s.pos, s.geoNormal);
            bn = s.normal;
            bg = s.geoNormal;
        }
        indirect += clampSample(sum);
    }
    Img[IMG_RAW_DIRECT][id.xy] = float4(clampSample(direct / Samples), 1);
    Img[IMG_RAW_INDIRECT][id.xy] = float4(indirect / Samples, 1);
}
