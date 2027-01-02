#include "paths.hlsli"

// Light that reaches visible surfaces by way of others. Runs after trace.hlsl.
// Traces one pixel in BounceStride per frame. Each thread has a pixel of its own: threads without work
// would take as long as the rest of their group.

// Adds what the surface mirrors, as part of its reflectance (see material.hlsli). Goes through the denoiser with the
// rest of the indirect light.
float3 addMirrored(float3 indirect, uint2 p, float3 pos, float3 n, float3 geoN, Material m, float2 parts) {
    // The rougher, the closer to diffuse light, which is already known. Saves the ray.
    if (rnd() > saturate((0.75 - m.roughness) * 5)) {
        return indirect;
    }
    const float3 view = normalize(pos - Eye);
    const float3 albedo = toLinear(InColor[screenPixel(p)].rgb);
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
    indirect /= Samples;
    const float4 stored = Img[IMG_MATERIAL][p];
    const Material m = {stored.z, stored.w, PIXEL_F0(w)};
    if (m.f0 > 0 || m.metal > 0) {
        indirect = addMirrored(indirect, p, pos, n, geoN, m, stored.xy);
    }
    Img[IMG_RAW_INDIRECT][p] = float4(indirect, 1);
}
