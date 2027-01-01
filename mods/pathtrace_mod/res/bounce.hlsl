#include "paths.hlsli"

// Light that reaches visible surfaces by way of others. Runs after trace.hlsl.
// Traces one pixel in BounceStride per frame. Each thread has a pixel of its own: threads without work
// would take as long as the rest of their group.

// What a metal, polished or wet surface mirrors, softly. The last pass multiplies light with the surface
// color, which is right for metal; for the others the color is divided out here.
// Goes through the denoiser with the rest of the indirect light.
float3 addGloss(float3 indirect, uint2 p, float3 pos, float3 n, float3 geoN, float w) {
    const float3 view = normalize(pos - Eye);
    float shine = PIXEL_SHINE(w);
    bool metal = !PIXEL_POLISHED(w);
    float cone = metal ? lerp(0.35, 0.03, shine) : 0.03;
    const float3 origin = offsetOrigin(pos, geoN);
    float base = 0.04;  // reflected when looking straight at it
    const float wet = wetAt(pos, n, geoN, w);
    if (wet > 0 && shine <= 0) {
        shine = saturate(wet * 1.3);
        cone = lerp(0.25, 0.01, wet);
        // More than real water, which would hardly show from up here.
        base = lerp(0.05, 0.2, wet * wet);
        metal = false;
    }
    if (shine <= 0) {
        return indirect;
    }
    const float3 mirror = reflect(view, n);
    float3 d = coneDirection(mirror, cone, rnd2());
    if (dot(d, geoN) <= 0) {
        d = reflect(d, geoN);
    }
    Surface s;
    float t;
    float3 light;
    if (!closestHit(origin, d, 1e6, false, MASK_ALL, s, t)) {
        light = skyRadiance(d);
    } else if (s.selfLit) {
        light = s.albedo;
    } else {
        light = s.albedo * (directLight(s.pos, s.normal, s.geoNormal, RoomLight, true, s.corners) +
                               Ambient + 0.3 * skyRadiance(s.normal));
    }
    // Rays never meet the sun or a flame, so their glints are added by hand.
    const float power = metal ? lerp(15, 120, shine) : 200;
    const float peak = 0.03 * (power + 2);
    const float sun = pow(saturate(dot(mirror, SunShadeDir)), power) * peak;
    if (sun > 0.01 && dot(geoN, SunDir) > 0 && !occluded(origin, SunDir, SunRange)) {
        light += SunColor * sun;
    }
    for (uint i = 0; i < LightCount; ++i) {
        if (Lights[i].shadowRange >= 1e5) {
            float3 to;
            float dist;
            const float3 e = lightIrradiance(Lights[i], pos, n, to, dist);
            light += e * (pow(saturate(dot(mirror, to)), power) * peak);
        }
    }
    light = clampSample(light);
    if (metal) {
        // Painted metal is darker than the real thing, which mirrors most of the light.
        return indirect * (1 - 0.6 * shine) + light * (4 * shine);
    }
    const float fresnel = base + (1 - base) * pow(1 - saturate(dot(-view, n)), 5);
    const float3 albedo = max(toLinear(InColor[screenPixel(p)].rgb), 0.04);
    return indirect * (1 - max(fresnel, 0.45 * wet)) + light * (fresnel * shine) / albedo;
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

    float3 indirect = 0;
    for (uint sampleIndex = 0; sampleIndex < Samples; ++sampleIndex) {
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
    indirect /= Samples;
    if (Gloss) {
        indirect = addGloss(indirect, p, pos, n, geoN, w);
    }
    Img[IMG_RAW_INDIRECT][p] = float4(indirect, 1);
}
