#include "scene.hlsli"
#include "water.hlsli"

// Surface color times traced light, tone mapped, with the game's distance fog on top.
// PassA = which filter image holds the final lighting.

struct Lit {
    uint2 pixel;  // the light pixel that fits best
    float3 direct;
    float3 indirect;  // with DLSS all of it is in direct
    float2 share;     // for reflectance
};

// Light for a screen pixel, from the light pixels around it that lie on the same surface.
Lit lightFor(uint2 p) {
    Lit lit;
    lit.pixel = p / LightScale;
    lit.share = Img[IMG_MATERIAL][lit.pixel].xy;
    if (LightScale == 1 && Dlss) {
        lit.direct = max(Img[IMG_DLSS_OUT][p].rgb, 0);
        lit.indirect = 0;
        return lit;
    }
    if (LightScale == 1) {
        lit.direct = Img[IMG_FILTER_DIRECT + PassA][p].rgb;
        lit.indirect = Img[IMG_FILTER_INDIRECT + PassA][p].rgb;
        return lit;
    }
    const float3 pos = worldAt((p + 0.5) / Size, InDepth[p]);
    const float3 viewNormal = InNormal[p].xyz * 2 - 1;
    const bool hasNormal = dot(viewNormal, viewNormal) >= 0.25;
    const float3 n = hasNormal ? normalize(mul((float3x3)WorldFromView, viewNormal)) : 0;
    const float scale = 1 / (0.004 * distance(pos, Eye) + 0.5);
    const float2 at = (float2(p) - Jitter) / LightScale;
    const int2 base = int2(floor(at));
    const float2 f = at - base;
    float weights[4];
    uint2 pixels[4];
    bool selfLit[4];
    float best = 0;
    bool bestSelfLit = false;
    uint i;
    for (i = 0; i < 4; ++i) {
        const int2 o = int2(i & 1, i >> 1);
        const uint2 q = clamp(base + o, 0, int2(LightSize) - 1);
        const float4 geo = Img[IMG_GEO + (FrameIndex & 1)][q];
        const float3 d = worldAt(lightUv(q), InDepth[screenPixel(q)]) - pos;
        // Plants can face either way.
        const float facing = hasNormal ? abs(dot(geo.xyz, n)) : 1;
        const float off = abs(dot(d, geo.xyz)) + 0.05 * length(d);
        pixels[i] = q;
        selfLit[i] = PIXEL_KIND(Img[IMG_RAW_DIRECT][q].w) == PIXEL_SELF_LIT;
        weights[i] = geo.w <= 0 ? 0
                                : ((o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y) + 0.01) *
                                      (pow(facing, 8) * exp(-off * scale) + 1e-4);
        if (weights[i] > best) {
            best = weights[i];
            lit.pixel = q;
            bestSelfLit = selfLit[i];
        }
    }
    float2 share = 0;
    float shares = 0;
    for (i = 0; i < 4; ++i) {
        share += Img[IMG_MATERIAL][pixels[i]].xy * weights[i];
        shares += weights[i];
    }
    lit.share = shares > 0 ? share / shares : float2(1, 0);
    if (Dlss) {
        lit.direct = max(Img[IMG_DLSS_OUT][p].rgb, 0);
        lit.indirect = 0;
        return lit;
    }
    if (best <= 0) {
        // Something thin in front of the sky that fell between the light pixels.
        lit.direct = 0;
        lit.indirect = Ambient + 0.5 * SkyColor;
        return lit;
    }
    float3 direct = 0;
    float3 indirect = 0;
    float sum = 0;
    for (i = 0; i < 4; ++i) {
        if (selfLit[i] == bestSelfLit) {
            direct += Img[IMG_FILTER_DIRECT + PassA][pixels[i]].rgb * weights[i];
            indirect += Img[IMG_FILTER_INDIRECT + PassA][pixels[i]].rgb * weights[i];
            sum += weights[i];
        }
    }
    lit.direct = direct / sum;
    lit.indirect = indirect / sum;
    return lit;
}

// Light the air adds in front of a pixel, blurred over neighbours whose view goes about as far.
float3 shaftsFor(uint2 p) {
    if (Shafts <= 0) {
        return 0;
    }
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
            weights += w;
        }
    }
    return (SunColor * sum + glow) * (Shafts / weights);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    const float4 color = InColor[id.xy];
    if (InDepth[id.xy] <= 0) {
        // Sky: alpha 0 leaves the raster pixel alone.
        const float3 air = DebugView == 0 ? shaftsFor(id.xy) : 0;
        Out[id.xy] = float4(toGamma(toLinear(color.rgb) + air), any(air > 0) ? 1 : 0);
        return;
    }
    const float3 albedo = toLinear(color.rgb);
    const Lit lit = lightFor(id.xy);
    float3 direct = lit.direct;
    const float3 indirect = lit.indirect;
    if (HasWater && any(direct > 0)) {
        // Here and not in the trace pass, or the denoiser would smear the moving pattern.
        direct *= underWater(worldAt((id.xy + 0.5) / Size, InDepth[id.xy]));
    }

    const float exposure = Exposure * (AutoExposure ? Img[IMG_EXPOSURE][uint2(0, 0)].x : 1);

    float3 result;
    switch (DebugView) {
    case 1:
        result = color.rgb;
        break;
    case 2:
        result = Img[IMG_GEO + (FrameIndex & 1)][lit.pixel].xyz * 0.5 + 0.5;
        break;
    case 3:
        result = toGamma(tonemap(direct * exposure));
        break;
    case 4:
        result = toGamma(tonemap(indirect * exposure));
        break;
    case 5:
    case 6:
        result = toGamma(Img[IMG_RAW_DIRECT][lit.pixel].rgb);
        break;
    case 7:
        result = toGamma(tonemap((Img[IMG_RAW_DIRECT][lit.pixel].rgb +
                                  Img[IMG_RAW_INDIRECT][lit.pixel].rgb) * exposure));
        break;
    case 8:
    case 9:
        result = Img[IMG_RAW_DIRECT][lit.pixel].rgb;
        break;
    case 11:
        // How many frames of direct light the pixel has gathered.
        result = Img[IMG_HIST_DIRECT + (FrameIndex & 1)][lit.pixel].w / 48;
        break;
    case 12: {
        // Roughness, metal in yellow.
        const float4 material = Img[IMG_MATERIAL][lit.pixel];
        result = lerp(material.z, material.z * float3(1, 0.8, 0), material.w);
        break;
    }
    case 13:
        // As if everything that isn't metal had the same color.
        result = toGamma(tonemap(reflectance(lerp(0.25, albedo, Img[IMG_MATERIAL][lit.pixel].w), lit.share) *
                                 (direct + indirect) * exposure));
        break;
    default: {
        result = PIXEL_KIND(Img[IMG_RAW_DIRECT][lit.pixel].w) == PIXEL_SELF_LIT
                     ? color.rgb
                     : toGamma(tonemap((Dlss == DLSS_COLOR ? 1 : reflectance(albedo, lit.share)) * (direct + indirect) * exposure));
        if (FogEnd > FogStart) {
            const float4 clip = mul(ProjFromWorld,
                float4(worldAt((id.xy + 0.5) / Size, InDepth[id.xy]), 1));
            const float fog = saturate((clip.w - FogStart) / (FogEnd - FogStart));
            result = lerp(result, FogColor, fog);
        }
        if (Shafts > 0) {
            result = toGamma(toLinear(result) + shaftsFor(id.xy));
        }
        break;
    }
    }
    Out[id.xy] = float4(result, 1);
}
