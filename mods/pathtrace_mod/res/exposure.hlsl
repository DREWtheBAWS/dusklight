#include "common.hlsl"

// Eye adaptation: nudges exposure towards the scene's average brightness. Only part of the way, so
// night stays night, and never so bright that lit areas wash out. PassA = which filter image holds the final lighting.

static const float kMiddle = 0.12;    // average that needs no correction
static const float kStrength = 0.45;  // 1 would even out everything
static const float2 kLimits = float2(0.7, 3.2);
// Where brightening stops, for the plain average of brightness. Lower in twilight: the game adds a strong glow later.
static const float kBright = 0.125;
static const float kBrightTwilight = 0.085;

groupshared float3 gsSums[64];  // log brightness, brightness, samples

// Looks at a grid of 32x32 pixels, 16 per thread.
[numthreads(8, 8, 1)]
void main(uint index : SV_GroupIndex) {
    const uint geoImage = IMG_GEO + (FrameIndex & 1);
    float3 sums = 0;
    for (uint i = index; i < 1024; i += 64) {
        const uint2 p = uint2((float2(i % 32, i / 32) + 0.5) / 32 * LightSize);
        if (Img[geoImage][p].w <= 0) {
            continue;
        }
        float3 shown = toLinear(InColor[screenPixel(p)].rgb);
        if (Dlss) {
            const float3 cleaned = max(Img[IMG_DLSS_OUT][screenPixel(p)].rgb, 0);
            shown = Dlss == DLSS_LIGHT ? shown * cleaned : cleaned;
        } else {
            shown *= Img[IMG_FILTER_DIRECT + PassA][p].rgb + Img[IMG_FILTER_INDIRECT + PassA][p].rgb;
        }
        const float l = luma(shown);
        // One lamp or sunlit spot shouldn't decide for the whole picture.
        sums += float3(log2(max(l, 1e-4)), min(l, 0.5), 1);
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
    const float average = sums.z > 0 ? exp2(sums.x / sums.z) : kMiddle;
    const float bright = sums.y / max(sums.z, 1);
    // The eye adapts less with the semi-realistic look, or every dark hall would end up as bright as a room with lamps.
    float target = clamp(pow(kMiddle / average, lerp(kStrength, 0.32, Look)), kLimits.x, lerp(kLimits.y, 2.1, Look));
    const float limit = AutoExposure == EXPOSURE_TWILIGHT ? kBrightTwilight : kBright;
    target = min(target, max(limit / max(bright, 1e-4), 1));
    const float old = Img[IMG_EXPOSURE][uint2(0, 0)].x;
    Img[IMG_EXPOSURE][uint2(0, 0)] = HistoryValid && old > 0 ? lerp(old, target, 0.04) : target;
}
