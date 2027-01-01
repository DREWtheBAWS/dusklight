#include "common.hlsl"

// Eye adaptation: nudges exposure towards the scene's average brightness. Only part of the way, so
// night stays night. PassA = which filter image holds the final lighting.

static const float kMiddle = 0.12;    // average that needs no correction
static const float kStrength = 0.45;  // 1 would even out everything
static const float2 kLimits = float2(0.7, 2.2);

groupshared float2 gsSums[64];  // log brightness, samples

// Looks at a grid of 32x32 pixels, 16 per thread.
[numthreads(8, 8, 1)]
void main(uint index : SV_GroupIndex) {
    const uint geoImage = IMG_GEO + (FrameIndex & 1);
    float2 sums = 0;
    for (uint i = index; i < 1024; i += 64) {
        const uint2 p = uint2((float2(i % 32, i / 32) + 0.5) / 32 * Size);
        if (Img[geoImage][p].w <= 0) {
            continue;
        }
        const float3 light =
            Img[IMG_FILTER_DIRECT + PassA][p].rgb + Img[IMG_FILTER_INDIRECT + PassA][p].rgb;
        sums += float2(log2(max(luma(toLinear(InColor[p].rgb) * light), 1e-4)), 1);
    }
    gsSums[index] = sums;
    GroupMemoryBarrierWithGroupSync();
    if (index != 0) {
        return;
    }
    sums = 0;
    for (uint t = 0; t < 64; ++t) {
        sums += gsSums[t];
    }
    const float average = sums.y > 0 ? exp2(sums.x / sums.y) : kMiddle;
    const float target = clamp(pow(kMiddle / average, kStrength), kLimits.x, kLimits.y);
    const float old = Img[IMG_EXPOSURE][uint2(0, 0)].x;
    Img[IMG_EXPOSURE][uint2(0, 0)] = HistoryValid && old > 0 ? lerp(old, target, 0.04) : target;
}
