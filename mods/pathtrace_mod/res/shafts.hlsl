#include "paths.hlsli"

// Light caught by the air between the camera and what it sees: sunbeams under trees and in doorways, and
// the glow around lamps.
// Runs at a fraction of the resolution (ShaftScale). Stores how much of the sun's light each pixel
// collects; resolve.hlsl smooths it and adds the color.

static const uint kSteps = 4;
static const float kReach = 7000;         // air farther away than this stays clear
static const float kDensity = 1 / 60000.0;  // part of the light scattered per unit of distance
static const float kMaxHistory = 24;
static const uint kLampSteps = 2;
static const float kGlow = 0.016;  // of a lamp's color, looking right past a large one

// Henyey-Greenstein, 1 on average. Brighter towards the sun.
float phase(float cosine) {
    const float g = 0.45;
    return (1 - g * g) / pow(max(1 + g * g - 2 * g * cosine, 1e-3), 1.5);
}

// The view ray's closest point to a lamp: how far along, and how far off.
void passing(Light l, float3 view, out float along, out float off) {
    along = dot(l.pos - Eye, view);
    off = max(distance(Eye + view * along, l.pos), 1);
}

// Light of the lamps that the air sends along the view ray. Only lamps with a source in the room count
// (shadowRange), the others just brighten what is around them.
float3 lampGlow(float3 view, float reach) {
    uint chosen = 0;
    float chosenWeight = 0;
    float total = 0;
    for (uint i = 0; i < LightCount; ++i) {
        const Light l = Lights[i];
        if (l.shadowRange < 1e5) {
            continue;
        }
        float along;
        float off;
        passing(l, view, along, off);
        const float r = distance(Eye + view * clamp(along, 0, reach), l.pos) / l.halfDistance;
        const float w = luma(l.color) * pow(1 + r * r, -1.7);
        total += w;
        if (w > 0 && rnd() * total < w) {
            chosen = i;
            chosenWeight = w;
        }
    }
    if (total <= 0) {
        return 0;
    }
    const Light l = Lights[chosen];
    float along;
    float off;
    passing(l, view, along, off);
    // Most points go where the ray passes the lamp (equiangular sampling).
    const float from = atan(-along / off);
    const float to = atan((reach - along) / off);
    float3 sum = 0;
    for (uint k = 0; k < kLampSteps; ++k) {
        const float s = off * tan(lerp(from, to, (k + rnd()) / kLampSteps));
        const float3 pos = Eye + view * clamp(along + s, 0, reach);
        float3 dir;
        float dist;
        const float3 light = lightIrradiance(l, pos, normalize(l.pos - pos), dir, dist);
        // Lamps sit inside their own model.
        if (luma(light) > 0 && !occluded(pos, coneDirection(dir, min(0.3, 8 / max(dist, 1)), rnd2()),
                                    max(dist - 40, 0.1)))
        {
            sum += light * ((to - from) * (off * off + s * s) / off);
        }
    }
    // Large lamps light more air, but not without limit.
    return sum * (kGlow * total / (chosenWeight * kLampSteps * (l.halfDistance + 200)));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const uint2 size = (Size + ShaftScale - 1) / ShaftScale;
    if (any(id.xy >= size)) {
        return;
    }
    const uint cur = IMG_SHAFTS + (FrameIndex & 1);
    const uint prev = IMG_SHAFTS + (~FrameIndex & 1);
    rngState = hash(id.x + hash(id.y + hash(FrameIndex + 0x3c6ef372u)));

    const uint2 pixel = id.xy * ShaftScale;
    const float2 uv = (pixel + 0.5) / Size;
    const float depth = InDepth[pixel];
    // The sky has depth 0, which is infinitely far.
    const float3 behind = worldAt(uv, depth > 0 ? depth : 1e-5);
    const float full = depth > 0 ? distance(behind, Eye) : 1e6;
    const float3 view = normalize(behind - Eye);
    const float reach = min(full, kReach);

    float lit = 0;
    for (uint i = 0; i < kSteps && SunBeams; ++i) {
        const float t = reach * (i + rnd()) / kSteps;
        if (!occluded(Eye + view * t, coneDirection(SunDir, SunAngle, rnd2()), SunRange)) {
            // Fades out towards the end, so the limit doesn't show.
            lit += 1 - t / kReach;
        }
    }
    float scatter = lit / kSteps * reach * kDensity * phase(dot(view, SunDir));

    float3 glow = lampGlow(view, full);

    // Reprojects the middle of the lit air, and compares how far the view goes there.
    float length = 1;
    const float middle = reach * 0.5;
    if (HistoryValid) {
        const float4 clip = mul(PrevProjFromWorld, float4(Eye + view * middle, 1));
        const float2 at = (float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5) * Size / ShaftScale - 0.5;
        const int2 base = int2(floor(at));
        const float2 f = at - base;
        float2 sum = 0;
        float3 glowSum = 0;
        float weights = 0;
        for (uint k = 0; k < 4 && clip.w > 0; ++k) {
            const int2 o = int2(k & 1, k >> 1);
            const int2 q = base + o;
            if (any(q < 0) || any(q >= int2(size))) {
                continue;
            }
            const float4 old = Img[prev][q];
            const float w = (o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y);
            if (old.z > 0 && abs(old.y - reach) < 0.1 * reach + 20) {
                sum += old.xz * w;
                glowSum += Img[prev + IMG_AIR - IMG_SHAFTS][q].rgb * w;
                weights += w;
            }
        }
        if (weights > 0.05) {
            length = min(sum.y / weights + 1, kMaxHistory);
            scatter = lerp(sum.x / weights, scatter, 1 / length);
            glow = lerp(glowSum / weights, glow, 1 / length);
        }
    }
    Img[cur][id.xy] = float4(scatter, reach, length, 0);
    Img[cur + IMG_AIR - IMG_SHAFTS][id.xy] = float4(glow, 0);
}
