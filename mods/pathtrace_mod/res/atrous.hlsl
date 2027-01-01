#include "common.hlsl"

// Edge-aware a-trous wavelet filter (SVGF). PassA = source ping, PassB = step in pixels.

// Taps of the 5x5 kernel farther than this (in steps, along x plus along y) are left out. They hold a
// seventh of the weight but are half of the cost, and the picture doesn't change visibly without them.
#define MAX_REACH 2

static const float kKernel[3] = {3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0};

float blurredVariance(uint image, int2 p, float center) {
    const int2 last = int2(LightSize) - 1;
    return (center * 2 + Img[image][int2(max(p.x - 1, 0), p.y)].w +
               Img[image][int2(min(p.x + 1, last.x), p.y)].w +
               Img[image][int2(p.x, max(p.y - 1, 0))].w +
               Img[image][int2(p.x, min(p.y + 1, last.y))].w) / 6;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= LightSize)) {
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

    // Every position is Eye + ray * view depth, and the ray changes linearly across the screen. So the
    // distance to this pixel's plane takes one depth per tap and no matrix.
    const float2 ndc = float2(2, -2) * lightUv(p) + float2(-1, 1);
    const float4 h = mul(WorldFromProj, float4(ndc, InDepth[screenPixel(p)], 1));
    const float3 ray = h.xyz - Eye * h.w;
    const float3 n = geo.xyz;
    const float planeRay = dot(ray, n);
    const float planeRayX =
        dot(WorldFromProj._m00_m10_m20 - Eye * WorldFromProj._m30, n) * 2 * int(PassB * LightScale) / Size.x;
    const float planeRayY =
        dot(WorldFromProj._m01_m11_m21 - Eye * WorldFromProj._m31, n) * -2 * int(PassB * LightScale) / Size.y;
    const float planeOffset = planeRay / h.w;
    const float invSigmaD = 1 / (3 * sqrt(max(blurredVariance(srcDirect, p, centerD.w), 0)) + 1e-3);
    const float invSigmaI = 1 / (5 * sqrt(max(blurredVariance(srcIndirect, p, centerI.w), 0)) + 1e-3);
    const float lD = luma(centerD.rgb);
    const float lI = luma(centerI.rgb);
    // Distance off the surface plane that still counts as the same surface.
    const float planeScale = 1 / (0.003 * length(ray) / h.w + 0.5);

    float4 sumD = 0;
    float4 sumI = 0;
    float2 weightSum = 0;
    [unroll] for (int y = -2; y <= 2; ++y) {
        [unroll] for (int x = -2; x <= 2; ++x) {
            if (abs(x) + abs(y) > MAX_REACH) {
                continue;
            }
            const int2 q = p + int2(x, y) * int(PassB);
            if (any(q < 0) || any(q >= int2(LightSize))) {
                continue;
            }
            const float4 g = Img[geoImage][q];
            if (g.w <= 0) {
                continue;
            }
            const float along = planeRay + planeRayX * x + planeRayY * y;
            const float plane = abs(g.w * (1 / DEPTH_SCALE) * along - planeOffset) * planeScale;
            float facing = saturate(dot(g.xyz, n));
            facing *= facing;
            facing *= facing;
            facing *= facing;
            facing *= facing;
            facing *= facing;  // to the power of 32
            const float wGeo = kKernel[abs(x)] * kKernel[abs(y)] * facing;
            const float4 d = Img[srcDirect][q];
            const float4 i = Img[srcIndirect][q];
            const float wD = wGeo * exp(-plane - abs(luma(d.rgb) - lD) * invSigmaD);
            const float wI = wGeo * exp(-plane - abs(luma(i.rgb) - lI) * invSigmaI);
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
