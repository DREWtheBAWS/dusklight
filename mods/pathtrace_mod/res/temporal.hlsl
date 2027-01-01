#include "common.hlsl"

// Reprojects last frame's lighting and blends it with this frame's samples (SVGF).

static const float kMaxHistory = 48;

// Pulls remembered light into the range of this frame's samples around the pixel, so that shadows of
// moving things don't smear. Noisy surroundings have a wide range and keep their history.
// A group loads its neighbourhood once and sums it along x, then each pixel sums along y.
#define RADIUS 3
#define TILE (8 + 2 * RADIUS)

struct Sums {
    float3 direct;
    float3 direct2;
    float3 indirect;
    float3 indirect2;
    float count;
};

groupshared float4 gsDirect[TILE * TILE];  // w = 0 for sky
groupshared float3 gsIndirect[TILE * TILE];
groupshared Sums gsRows[TILE * 8];

void loadTile(int2 group, uint index) {
    for (uint i = index; i < TILE * TILE; i += 64) {
        const int2 q = group * 8 - RADIUS + int2(i % TILE, i / TILE);
        const int2 c = clamp(q, 0, int2(Size) - 1);
        gsDirect[i] = Img[IMG_RAW_DIRECT][c];
        gsIndirect[i] = Img[IMG_RAW_INDIRECT][c].rgb;
    }
}

void sumRows(uint index) {
    for (uint i = index; i < TILE * 8; i += 64) {
        Sums sums = (Sums)0;
        const uint first = i / 8 * TILE + i % 8;
        for (uint x = 0; x <= 2 * RADIUS; ++x) {
            const float4 d = gsDirect[first + x];
            if (d.w > 0) {
                const float3 s = gsIndirect[first + x];
                sums.direct += d.rgb;
                sums.direct2 += d.rgb * d.rgb;
                sums.indirect += s;
                sums.indirect2 += s * s;
                sums.count += 1;
            }
        }
        gsRows[i] = sums;
    }
}

float3 clampToRange(float3 history, float3 sum, float3 sum2, float count, float width) {
    const float3 mean = sum / max(count, 1);
    const float3 sigma = sqrt(max(sum2 / max(count, 1) - mean * mean, 0));
    return clamp(history, mean - sigma * width, mean + sigma * width);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID,
    uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex) {
    loadTile(group.xy, index);
    GroupMemoryBarrierWithGroupSync();
    sumRows(index);
    GroupMemoryBarrierWithGroupSync();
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
            const float expected = clip.w * DEPTH_SCALE;
            const int2 base = int2(floor(prevPixel));
            const float2 f = prevPixel - base;
            for (int i = 0; i < 4; ++i) {
                const int2 o = int2(i & 1, i >> 1);
                const int2 q = base + o;
                if (any(q < 0) || any(q >= int2(Size))) {
                    continue;
                }
                const float4 old = Img[IMG_GEO + prev][q];
                if (old.w <= 0 || abs(old.w - expected) > 0.02 * expected + 2 * DEPTH_SCALE ||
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
        Sums sums = (Sums)0;
        for (uint y = 0; y <= 2 * RADIUS; ++y) {
            const Sums row = gsRows[(local.y + y) * 8 + local.x];
            sums.direct += row.direct;
            sums.direct2 += row.direct2;
            sums.indirect += row.indirect;
            sums.indirect2 += row.indirect2;
            sums.count += row.count;
        }
        histDirect.rgb = clampToRange(histDirect.rgb, sums.direct, sums.direct2, sums.count, 1.0);
        histIndirect.rgb =
            clampToRange(histIndirect.rgb, sums.indirect, sums.indirect2, sums.count, 1.5);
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
