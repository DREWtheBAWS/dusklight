#include "paths.hlsli"

// Light that reaches visible surfaces by way of others. Runs after trace.hlsl.
// Traces one pixel in BounceStride per frame. Each thread has a pixel of its own: threads without work
// would take as long as the rest of their group.

// What a surface does to light that it sends on. Painted textures are darker and greyer than what they show, so light
// would be lost in corners that should glow in the color of what is around them.
float3 passedOn(float3 albedo) {
    const float level = luma(albedo);
    const float3 rich = max(lerp(level, albedo, 1 + 0.35 * Look), 0);
    // Hardly anything out there reflects less than a twentieth.
    const float more = lerp(1, Bounce * (1.8 + 0.05 / max(level, 0.02)), Look);
    return min(rich * more, 0.92);
}

static const float kGlowing = 4;  // lava and the like: as light, next to how they look

// Adds what the surface mirrors, as part of its reflectance (see material.hlsli). Goes through the denoiser with the
// rest of the indirect light.
float3 addMirrored(float3 indirect, uint2 p, float3 pos, float3 n, float3 geoN, Material m, float2 parts) {
    // The rougher, the closer to diffuse light, which is already known. Saves the ray.
    if (rnd() > saturate((0.75 - m.roughness) * 5)) {
        return indirect;
    }
    const float3 view = normalize(pos - Eye);
    const float3 albedo = toLinear(colorAt(screenPixel(p)));
    float3 weight;
    float3 d = mirrorDirection(m, albedo, n, view, rnd2(), weight);
    if (dot(d, geoN) <= 0) {
        d = reflect(d, geoN);
    }
    Surface s;
    float t;
    float3 light;
    if (!closestHit(offsetOrigin(pos, geoN), d, 1e6, false, MASK_ALL, s, t)) {
        light = skyRadiance(d);
    } else if (s.selfLit) {
        light = s.albedo;
    } else {
        light = s.albedo * (directLight(s.pos, s.normal, s.geoNormal, RoomLight, true, s.corners) +
                               Ambient + 0.3 * skyRadiance(s.normal));
    }
    return (indirect * albedo * (1 - m.metal) + clampSample(light) * weight) / reflectance(albedo, parts);
}

// The outline of characters catches what is behind them: sky, a sunlit wall, a fire. Cloth, skin and hair have a fuzz that
// does this, far more than their flat parts do. Where there is next to nothing behind them some light stays, as from a
// lamp that a film crew would put there: it is what lifts them off a dark room.
float3 rimFromBehind(float3 pos, float3 n, float3 geoN, float3 share) {
    const float3 view = normalize(pos - Eye);
    const float edge = outline(n, view);
    if (edge < 0.02) {
        return 0;
    }
    // From above, and more from the side of the sun than from the other.
    const float3 right = normalize(cross(view, float3(0, 1, 0)) + float3(1e-4, 0, 0));
    const float side = dot(right, SunShadeDir) < 0 ? -1 : 1;
    const float3 from = normalize(0.7 * view + float3(0, 0.8, 0) + right * (0.75 * side));
    const float facing = saturate(0.3 + 0.9 * dot(n, from));
    // Well away from the body, or it would only ever find itself.
    float3 d = normalize(0.6 * from + 1.2 * n + 0.45 * cosineDirection(n, rnd2()));
    d = normalize(d + geoN * max(0.05 - dot(d, geoN), 0));
    Surface s;
    float t;
    float3 light = 0;
    float open = 1;
    if (!closestHit(offsetOrigin(pos, geoN), d, 1e6, false, MASK_ALL, s, t)) {
        light = skyRadiance(d);
    } else {
        open = lerp(0.4, 1, saturate(t / 60));
        light = open * (s.selfLit ? s.albedo * kGlowing
                                  : passedOn(s.albedo) * (directLight(s.pos, s.normal, s.geoNormal, RoomLight, true,
                                                                       s.corners) + Ambient));
    }
    const float exposure = Exposure * (AutoExposure ? max(Img[IMG_EXPOSURE][uint2(0, 0)].x, 0.1) : 1);
    const float3 tint = light + 0.5 * ActorAmbient + 0.01;
    const float level = max(2.4 * luma(light), 0.9 * open / exposure);
    // Fuzz is paler than what it grows on.
    const float pale = lerp(1, 0.25 / max(luma(share), 0.03), 0.55);
    return clampSample(tint * (level / luma(tint))) * (4.5 * Rim * edge * facing * min(pale, 4));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 p = id.xy;
    if (BounceStride == 2) {
        p.x = p.x * 2 + ((p.y + FrameIndex) & 1);
    }
    if (any(p >= LightSize) || DebugView == 5 || DebugView == 6 || DebugView == 8 || DebugView == 9) {
        return;
    }
    const float w = Img[IMG_RAW_DIRECT][p].w;
    const uint kind = PIXEL_KIND(w);
    if (kind == PIXEL_SKY || kind == PIXEL_SELF_LIT) {
        return;
    }
    rngState = hash(p.x + hash(p.y + hash(FrameIndex + 0x5bd1e995u)));

    const float depth = InDepth[screenPixel(p)];
    const float3 pos = worldAt(lightUv(p), depth);
    const float3 geoN = geometricNormal(screenPixel(p), pos, depth, normalize(pos - Eye));
    const float3 n = Img[IMG_GEO + (FrameIndex & 1)][p].xyz;
    const float3 ambient = kind == PIXEL_ACTOR ? ActorAmbient : Ambient;

    const bool leaf = (uint(w) & PIXEL_LEAF) != 0;

    float3 indirect = 0;
    for (uint sampleIndex = 0; sampleIndex < Samples; ++sampleIndex) {
        float3 throughput = 1;
        float3 sum = 0;
        float3 o = offsetOrigin(pos, geoN);
        float3 bn = n;
        float3 bg = geoN;
        if (leaf && rnd() < 0.5) {
            // Half of what a leaf shows comes from behind it.
            o = offsetOrigin(pos, -geoN);
            bn = -n;
            bg = -geoN;
            throughput = 2 * LEAF_GLOW;
        }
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
                sum += ambient * (hit ? 1 - exp(-t / lerp(250, 600, Look)) : 1);
            }
            if (!hit) {
                sum += throughput * skyRadiance(d);
                break;
            }
            if (s.selfLit) {
                sum += throughput * s.albedo * lerp(1, kGlowing * Bounce, Look);
                break;
            }
            throughput *= passedOn(s.albedo);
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
    indirect /= Samples;
    if (Rim > 0 && Img[IMG_RAW_INDIRECT][p].w > 0) {
        indirect += rimFromBehind(pos, n, geoN,
            reflectance(toLinear(colorAt(screenPixel(p))), Img[IMG_MATERIAL][p].xy));
    }
    const float4 stored = Img[IMG_MATERIAL][p];
    const Material m = {stored.z, stored.w, PIXEL_F0(w)};
    if (m.f0 > 0 || m.metal > 0) {
        indirect = addMirrored(indirect, p, pos, n, geoN, m, stored.xy);
    }
    Img[IMG_RAW_INDIRECT][p] = float4(indirect, 1);
}
