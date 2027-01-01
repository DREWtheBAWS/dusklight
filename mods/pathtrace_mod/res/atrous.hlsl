#include "common.hlsl"

// Edge-aware a-trous wavelet filter (SVGF). PassA = source ping, PassB = step in pixels.

static const float kKernel[3] = {3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0};

float blurredVariance(uint image, int2 p) {
    float sum = 0;
    float weights = 0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const int2 q = p + int2(x, y);
            if (any(q < 0) || any(q >= int2(Size))) {
                continue;
            }
            const float w = (x == 0 ? 2 : 1) * (y == 0 ? 2 : 1);
            sum += Img[image][q].w * w;
            weights += w;
        }
    }
    return sum / weights;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    const uint srcDirect = IMG_FILTER_DIRECT + PassA;
    const uint dstDirect = IMG_FILTER_DIRECT + (PassA ^ 1);
    const uint srcIndirect = IMG_FILTER_INDIRECT + PassA;
    const uint dstIndirect = IMG_FILTER_INDIRECT + (PassA ^ 1);
    const uint geoImage = IMG_GEO + (FrameIndex & 1);

    const int2 p = id.xy;
    const float4 geo = Img[geoImage][p];
    const float4 centerD = Img[srcDirect][p];
    const float4 centerI = Img[srcIndirect][p];
    if (geo.w <= 0) {
        Img[dstDirect][p] = centerD;
        Img[dstIndirect][p] = centerI;
        return;
    }

    const float3 pos = worldAt((p + 0.5) / Size, InDepth[p]);
    const float sigmaD = 3 * sqrt(max(blurredVariance(srcDirect, p), 0)) + 1e-3;
    const float sigmaI = 5 * sqrt(max(blurredVariance(srcIndirect, p), 0)) + 1e-3;
    const float lD = luma(centerD.rgb);
    const float lI = luma(centerI.rgb);
    // Distance off the surface plane that still counts as the same surface.
    const float planeScale = 1 / (0.003 * geo.w + 0.5);

    float4 sumD = 0;
    float4 sumI = 0;
    float2 weightSum = 0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            const int2 q = p + int2(x, y) * int(PassB);
            if (any(q < 0) || any(q >= int2(Size))) {
                continue;
            }
            const float4 g = Img[geoImage][q];
            if (g.w <= 0) {
                continue;
            }
            const float3 other = worldAt((q + 0.5) / Size, InDepth[q]);
            const float plane = abs(dot(other - pos, geo.xyz)) * planeScale;
            const float wGeo = kKernel[abs(x)] * kKernel[abs(y)] * exp(-plane) *
                               pow(saturate(dot(g.xyz, geo.xyz)), 32);
            const float4 d = Img[srcDirect][q];
            const float4 i = Img[srcIndirect][q];
            const float wD = wGeo * exp(-abs(luma(d.rgb) - lD) / sigmaD);
            const float wI = wGeo * exp(-abs(luma(i.rgb) - lI) / sigmaI);
            sumD += float4(d.rgb * wD, d.w * wD * wD);
            sumI += float4(i.rgb * wI, i.w * wI * wI);
            weightSum += float2(wD, wI);
        }
    }
    Img[dstDirect][p] =
        weightSum.x > 1e-5 ? sumD / float4(weightSum.xxx, weightSum.x * weightSum.x) : centerD;
    Img[dstIndirect][p] =
        weightSum.y > 1e-5 ? sumI / float4(weightSum.yyy, weightSum.y * weightSum.y) : centerI;
}
