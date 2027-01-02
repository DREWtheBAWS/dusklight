// What lies between a surface and the screen: the air, and the grading of the picture.

// Light the air adds in front of a pixel, blurred over neighbours whose view goes about as far. Fog: what it sends,
// and how much of the surface shows through it.
float3 shaftsFor(uint2 p, out float4 fog) {
    fog = float4(0, 0, 0, 1);
    if (Shafts <= 0 && Fog <= 0 && MistHeight <= 0) {
        return 0;
    }
    float4 fogSum = float4(0, 0, 0, 1e-5);
    const int2 last = int2((Size + ShaftScale - 1) / ShaftScale) - 1;
    const float depth = InDepth[p];
    const float reach =
        min(depth > 0 ? distance(worldAt((p + 0.5) / Size, depth), Eye) : 1e6, 7000);
    const float2 at = float2(p) / ShaftScale;
    const int2 base = int2(floor(at));
    float sum = 0;
    float3 glow = 0;
    float weights = 1e-5;
    for (int y = -2; y <= 3; ++y) {
        for (int x = -2; x <= 3; ++x) {
            const int2 q = clamp(base + int2(x, y), 0, last);
            const float4 s = Img[IMG_SHAFTS + (FrameIndex & 1)][q];
            const float2 d = base + int2(x, y) - at;
            const float w = exp(-dot(d, d) * 0.35 - abs(s.y - reach) / (0.05 * reach + 10)) + 1e-5;
            sum += s.x * w;
            glow += Img[IMG_AIR + (FrameIndex & 1)][q].rgb * w;
            fogSum += Img[IMG_FOG + (FrameIndex & 1)][q] * w;
            weights += w;
        }
    }
    if (Fog > 0 || MistHeight > 0) {
        fog = fogSum / weights;
    }
    return (SunColor * sum + glow) * (Shafts / weights);
}

// Fog over a color on the screen. Goes through the same curve as surfaces do.
float3 throughFog(float3 shown, float4 fog) {
    const float exposure = Exposure * (AutoExposure ? Img[IMG_EXPOSURE][uint2(0, 0)].x : 1);
    const float there = saturate(1 - fog.a);
    return there < 0.002 ? shown : shown * (1 - there) + tonemap(fog.rgb / there * exposure) * there;
}

// Deep shadows on the cool side, warm highlights, and richer colors. Takes and gives display colors.
float3 grade(float3 c) {
    static const float kMiddle = 0.33;
    static const float kContrast = 1.2;
    static const float kHighlights = 1.05;  // more would bleach sunlit ground
    const float l = max(luma(c), 1e-4);
    const float curved = l < kMiddle ? kMiddle * pow(l / kMiddle, kContrast)
                                     : 1 - (1 - kMiddle) * pow(saturate(1 - l) / (1 - kMiddle), kHighlights);
    // Black stays readable.
    const float level = lerp(l, curved, smoothstep(0.02, 0.12, l));
    const float3 cool = float3(0.97, 1.0, 1.05);
    const float3 warm = float3(1.04, 1.0, 0.94);
    // Strong colors are left as they are: torchlight is warm enough.
    const float high = max(c.r, max(c.g, c.b));
    const float pale = 1 - smoothstep(0.15, 0.55, (high - min(c.r, min(c.g, c.b))) / max(high, 1e-4));
    float3 graded = c * (level / l) * lerp(1, lerp(cool, warm, smoothstep(0.1, 0.6, level)), 0.25 + 0.75 * pale);
    graded = lerp(luma(graded), graded, 1.06 + 0.14 * pale);
    return lerp(c, saturate(graded), Look);
}
