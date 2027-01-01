#include "common.hlsl"

// Surface color times traced light, tone mapped, with the game's distance fog on top.
// PassA = which filter image holds the final lighting.

float3 tonemap(float3 c) {
    // Narkowicz ACES fit.
    return saturate(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    const float4 color = InColor[id.xy];
    const float4 geo = Img[IMG_GEO + (FrameIndex & 1)][id.xy];
    if (geo.w <= 0) {
        // Sky: alpha 0 leaves the raster pixel alone.
        Out[id.xy] = float4(color.rgb, 0);
        return;
    }
    const float3 albedo = toLinear(color.rgb);
    const float3 direct = Img[IMG_FILTER_DIRECT + PassA][id.xy].rgb;
    const float3 indirect = Img[IMG_FILTER_INDIRECT + PassA][id.xy].rgb;

    const float exposure = Exposure * (AutoExposure ? Img[IMG_EXPOSURE][uint2(0, 0)].x : 1);

    float3 result;
    switch (DebugView) {
    case 1:
        result = color.rgb;
        break;
    case 2:
        result = geo.xyz * 0.5 + 0.5;
        break;
    case 3:
        result = toGamma(tonemap(direct * exposure));
        break;
    case 4:
        result = toGamma(tonemap(indirect * exposure));
        break;
    case 5:
    case 6:
        result = toGamma(Img[IMG_RAW_DIRECT][id.xy].rgb);
        break;
    case 7:
        result = toGamma(tonemap((Img[IMG_RAW_DIRECT][id.xy].rgb +
                                  Img[IMG_RAW_INDIRECT][id.xy].rgb) * exposure));
        break;
    case 8:
    case 9:
        result = Img[IMG_RAW_DIRECT][id.xy].rgb;
        break;
    default: {
        result = toGamma(tonemap(albedo * (direct + indirect) * exposure));
        if (FogEnd > FogStart) {
            const float4 clip = mul(ProjFromWorld,
                float4(worldAt((id.xy + 0.5) / Size, InDepth[id.xy]), 1));
            const float fog = saturate((clip.w - FogStart) / (FogEnd - FogStart));
            result = lerp(result, FogColor, fog);
        }
        break;
    }
    }
    Out[id.xy] = float4(result, 1);
}
