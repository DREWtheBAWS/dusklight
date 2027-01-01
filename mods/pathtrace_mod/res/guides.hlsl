#include "paths.hlsli"

// What DLSS Ray Reconstruction wants to know: the noisy light, and the surfaces it falls on. Runs in place of
// our own denoiser.

// The light that resolve.hlsl turns into this color.
float3 undoDisplay(float3 shown) {
    const float3 y = min(toLinear(shown), 0.98);
    const float3 a = 2.51 - 2.43 * y;
    const float3 b = 0.03 - 0.59 * y;
    const float exposure = Exposure * (AutoExposure ? max(Img[IMG_EXPOSURE][uint2(0, 0)].x, 0.1) : 1);
    return (sqrt(b * b + 0.56 * a * y) - b) / (2 * a * exposure);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const uint2 p = id.xy;
    if (any(p >= LightSize)) {
        return;
    }
    const int2 pixel = screenPixel(p);
    const float2 uv = lightUv(p);
    const float depth = InDepth[pixel];
    const float4 raw = Img[IMG_RAW_DIRECT][p];
    const uint kind = PIXEL_KIND(raw.w);
    const bool sky = depth <= 0;
    // The sky is infinitely far, but still turns with the camera.
    const float3 pos = worldAt(uv, sky ? 1e-5 : depth);

    const float3 motion = sky ? 0 : Img[IMG_MOMENTS + (FrameIndex & 1)][p].xyz;
    const float4 clip = mul(PrevProjFromWorld, float4(pos + motion, 1));
    float2 way = 0;
    if (clip.w > 0) {
        way = (float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5 - uv) * LightSize;
    }

    const float3 color = InColor[pixel].rgb;
    const float3 albedo = toLinear(color);
    const float4 geo = Img[IMG_GEO + (FrameIndex & 1)][p];
    float3 light = raw.rgb + Img[IMG_RAW_INDIRECT][p].rgb;
    float3 diffuse = Dlss == DLSS_LIGHT ? 1 : albedo;
    float3 specular = 0;
    float roughness = 1;
    if (sky) {
        light = Dlss == DLSS_LIGHT ? Ambient + 0.5 * SkyColor : undoDisplay(color);
        diffuse = 0.5;
        roughness = 0;
    } else if (kind == PIXEL_SELF_LIT) {
        light = Dlss == DLSS_LIGHT ? 1 : undoDisplay(color);
    } else {
        if (Dlss != DLSS_LIGHT) {
            light *= albedo;
        }
        if (Gloss) {
            // See addGloss in bounce.hlsl.
            const float shine = PIXEL_SHINE(raw.w);
            const bool polished = PIXEL_POLISHED(raw.w);
            const float3 view = normalize(pos - Eye);
            const float wet = wetAt(pos, geo.xyz, geometricNormal(pixel, pos, depth, view), raw.w);
            const float fresnel = pow(1 - saturate(dot(-view, geo.xyz)), 5);
            if (shine > 0 && !polished) {
                roughness = sqrt(lerp(0.35, 0.03, shine));
                specular = saturate(diffuse * 2 * shine);
                diffuse *= 1 - 0.6 * shine;
            } else if (shine > 0) {
                roughness = 0.17;
                specular = lerp(0.04, 1, fresnel) * shine;
            } else if (wet > 0) {
                roughness = sqrt(lerp(0.25, 0.01, wet));
                specular = lerp(lerp(0.05, 0.2, wet * wet), 1, fresnel) * wet;
            }
        }
    }

    Img[IMG_DLSS_COLOR][p] = float4(light, 1);
    Img[IMG_DLSS_NORMAL][p] = float4(sky ? 0 : geo.xyz, roughness);
    Img[IMG_DLSS_MOTION][p] = float4(way, 0, 0);
    Img[IMG_DLSS_DIFFUSE][p] = float4(diffuse, 1);
    Img[IMG_DLSS_SPECULAR][p] = float4(specular, 1);
    Img[IMG_DLSS_DEPTH][p] = depth;
}
