#include "common.hlsl"

// Reprojects last frame's lighting and blends it with this frame's samples (SVGF).

static const float kMaxHistory = 48;

// Pulls remembered light into the range of this frame's samples around the pixel, so that shadows of
// moving things don't smear. Noisy surroundings have a wide range and keep their history.
float3 clampHistory(float3 history, uint image, int2 p, int radius, float width) {
    float3 m1 = 0;
    float3 m2 = 0;
    float count = 0;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            const int2 q = clamp(p + int2(x, y), 0, int2(Size) - 1);
            if (Img[IMG_GEO + (FrameIndex & 1)][q].w <= 0) {
                continue;
            }
            const float3 c = Img[image][q].rgb;
            m1 += c;
            m2 += c * c;
            count += 1;
        }
    }
    m1 /= max(count, 1);
    const float3 sigma = sqrt(max(m2 / max(count, 1) - m1 * m1, 0));
    return clamp(history, m1 - sigma * width, m1 + sigma * width);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    const uint cur = FrameIndex & 1;
    const uint prev = cur ^ 1;
    const float4 geo = Img[IMG_GEO + cur][id.xy];
    const float3 direct = Img[IMG_RAW_DIRECT][id.xy].rgb;
    const float3 indirect = Img[IMG_RAW_INDIRECT][id.xy].rgb;

    float4 histDirect = 0;
    float4 histIndirect = 0;
    float4 moments = 0;
    float weightSum = 0;

    if (geo.w > 0 && HistoryValid && Denoise) {
        const float2 uv = (id.xy + 0.5) / Size;
        const float3 pos = worldAt(uv, InDepth[id.xy]);
        const float4 clip = mul(PrevProjFromWorld, float4(pos, 1));
        if (clip.w > 0) {
            const float2 prevPixel =
                (float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5) * Size - 0.5;
            const float expected = distance(pos, PrevEye);
            const int2 base = int2(floor(prevPixel));
            const float2 f = prevPixel - base;
            for (int i = 0; i < 4; ++i) {
                const int2 o = int2(i & 1, i >> 1);
                const int2 q = base + o;
                if (any(q < 0) || any(q >= int2(Size))) {
                    continue;
                }
                const float4 old = Img[IMG_GEO + prev][q];
                if (old.w <= 0 || abs(old.w - expected) > 0.02 * expected + 2 ||
                    dot(old.xyz, geo.xyz) < 0.85)
                {
                    continue;
                }
                const float w = max((o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y), 1e-4);
                histDirect += Img[IMG_HIST_DIRECT + prev][q] * w;
                histIndirect += Img[IMG_HIST_INDIRECT + prev][q] * w;
                moments += Img[IMG_MOMENTS + prev][q] * w;
                weightSum += w;
            }
        }
    }

    float length = 1;
    if (weightSum > 1e-3) {
        histDirect /= weightSum;
        histIndirect /= weightSum;
        moments /= weightSum;
        length = min(histIndirect.w + 1, kMaxHistory);
        histDirect.rgb = clampHistory(histDirect.rgb, IMG_RAW_DIRECT, id.xy, 3, 1.0);
        histIndirect.rgb = clampHistory(histIndirect.rgb, IMG_RAW_INDIRECT, id.xy, 3, 1.5);
    }
    const float2 l = float2(luma(direct), luma(indirect));
    const float4 newMoments = float4(l.x, l.x * l.x, l.y, l.y * l.y);
    // Shadows move, so direct light forgets faster than bounced light.
    const float alphaDirect = max(1 / length, 0.08);
    const float alphaIndirect = 1 / length;

    const float3 outDirect = lerp(histDirect.rgb, direct, alphaDirect);
    const float3 outIndirect = lerp(histIndirect.rgb, indirect, alphaIndirect);
    moments = lerp(moments, newMoments, float4(alphaDirect.xx, alphaIndirect.xx));

    float2 variance = max(float2(moments.y - moments.x * moments.x,
                              moments.w - moments.z * moments.z), 0);
    // Too little history to trust: assume it is noisy so the filter does the work.
    if (length < 4) {
        variance = max(variance, (l * l + 0.05) * (4 / length));
    }

    Img[IMG_HIST_DIRECT + cur][id.xy] = float4(outDirect, length);
    Img[IMG_HIST_INDIRECT + cur][id.xy] = float4(outIndirect, length);
    Img[IMG_MOMENTS + cur][id.xy] = moments;
    Img[IMG_FILTER_DIRECT][id.xy] = float4(outDirect, variance.x);
    Img[IMG_FILTER_INDIRECT][id.xy] = float4(outIndirect, variance.y);
}
