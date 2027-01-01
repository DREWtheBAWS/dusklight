#include "common.hlsl"

// Eye adaptation: nudges exposure towards the scene's average brightness. Only part of the way, so
// night stays night. PassA = which filter image holds the final lighting.

static const float kMiddle = 0.12;    // average that needs no correction
static const float kStrength = 0.45;  // 1 would even out everything
static const float2 kLimits = float2(0.7, 2.2);

[numthreads(1, 1, 1)]
void main() {
    const uint geoImage = IMG_GEO + (FrameIndex & 1);
    float sum = 0;
    float count = 0;
    for (uint y = 0; y < 32; ++y) {
        for (uint x = 0; x < 32; ++x) {
            const uint2 p = uint2((float2(x, y) + 0.5) / 32 * Size);
            if (Img[geoImage][p].w <= 0) {
                continue;
            }
            const float3 light =
                Img[IMG_FILTER_DIRECT + PassA][p].rgb + Img[IMG_FILTER_INDIRECT + PassA][p].rgb;
            sum += log2(max(luma(toLinear(InColor[p].rgb) * light), 1e-4));
            count += 1;
        }
    }
    const float average = count > 0 ? exp2(sum / count) : kMiddle;
    const float target = clamp(pow(kMiddle / average, kStrength), kLimits.x, kLimits.y);
    const float old = Img[IMG_EXPOSURE][uint2(0, 0)].x;
    Img[IMG_EXPOSURE][uint2(0, 0)] = HistoryValid && old > 0 ? lerp(old, target, 0.04) : target;
}
