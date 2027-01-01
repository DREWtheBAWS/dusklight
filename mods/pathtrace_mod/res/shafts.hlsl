#include "paths.hlsli"

// Sunlight caught by the air between the camera and what it sees: beams under trees and in doorways.
// Runs at a fraction of the resolution (ShaftScale). Stores how much of the sun's light each pixel
// collects; resolve.hlsl smooths it and adds the color.

static const uint kSteps = 4;
static const float kReach = 7000;         // air farther away than this stays clear
static const float kDensity = 1 / 60000.0;  // part of the light scattered per unit of distance
static const float kMaxHistory = 24;

// Henyey-Greenstein, 1 on average. Brighter towards the sun.
float phase(float cosine) {
    const float g = 0.45;
    return (1 - g * g) / pow(max(1 + g * g - 2 * g * cosine, 1e-3), 1.5);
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
    for (uint i = 0; i < kSteps; ++i) {
        const float t = reach * (i + rnd()) / kSteps;
        if (!occluded(Eye + view * t, coneDirection(SunDir, SunAngle, rnd2()), SunRange)) {
            // Fades out towards the end, so the limit doesn't show.
            lit += 1 - t / kReach;
        }
    }
    float scatter = lit / kSteps * reach * kDensity * phase(dot(view, SunDir));

    // Reprojects the middle of the lit air, and compares how far the view goes there.
    float length = 1;
    const float middle = reach * 0.5;
    if (HistoryValid) {
        const float4 clip = mul(PrevProjFromWorld, float4(Eye + view * middle, 1));
        const float2 at = (float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5) * Size / ShaftScale - 0.5;
        const int2 base = int2(floor(at));
        const float2 f = at - base;
        float2 sum = 0;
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
                weights += w;
            }
        }
        if (weights > 0.05) {
            length = min(sum.y / weights + 1, kMaxHistory);
            scatter = lerp(sum.x / weights, scatter, 1 / length);
        }
    }
    Img[cur][id.xy] = float4(scatter, reach, length, 0);
}
