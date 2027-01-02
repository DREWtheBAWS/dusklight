#include "scene.hlsli"
#include "water.hlsli"
#include "shown.hlsli"

// Mirror reflections on water, drawn over the game's own water once that is on screen.
// Nothing here is random, so the result needs no denoising.
// PassA = which filter image holds the final lighting.

// Where a world position lands on screen; z = view depth, negative behind the camera.
float3 screenAt(float3 pos) {
    const float4 clip = mul(ProjFromWorld, float4(pos, 1));
    return float3(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5, clip.w);
}

// 1 well inside the screen, 0 at its border.
float insideScreen(float2 uv) {
    const float2 edge = min(uv, 1 - uv);
    return saturate(min(edge.x, edge.y) * 8);
}

float3 skyShown(float3 pos, float3 d) {
    float3 flat = lerp(HorizonShown, SkyShown, pow(saturate(d.y), 0.5));
    const float4 clouds = cloudsIn(d);
    flat = lerp(flat, toGamma(1 - exp(-1.15 * clouds.rgb / max(clouds.a, 1e-3))), clouds.a);
    // The drawn sky has clouds: use it where the camera sees that part.
    const float3 at = screenAt(pos + d * 1e5);
    if (at.z <= 0) {
        return flat;
    }
    const float weight = insideScreen(at.xy);
    if (weight <= 0 || InDepth[uint2(at.xy * Size)] > 0) {
        return flat;
    }
    return lerp(flat, InColor[uint2(at.xy * Size)].rgb, weight);
}

// Light on what the reflection shows, without surface color.
float3 lightAt(Surface s) {
    const float3 origin = offsetOrigin(s.pos, s.geoNormal);
    float3 sum = Ambient + skyRadiance(normalize(s.normal + float3(0, 0.5, 0))) * 0.4;
    const float nl = dot(s.normal, SunShadeDir);
    if (any(SunColor > 0) && nl > 0 && !occluded(origin, SunDir, SunRange)) {
        sum += sunAt(origin) * nl;
    }
    float3 lamps = 0;
    for (uint i = 0; i < LightCount; ++i) {
        float3 d;
        float dist;
        lamps += RoomLight * roomShare(i) * lampIrradiance(Lights[i], s.pos, s.normal, s.corners, d, dist);
    }
    sum += lamps * lampShoulder(luma(lamps));
    // On screen the finished lighting is already there.
    const float3 at = screenAt(s.pos);
    const float weight = at.z > 0 ? insideScreen(at.xy) : 0;
    if (weight > 0) {
        const uint2 p = uint2(at.xy * Size) / LightScale;
        const float4 geo = Img[IMG_GEO + (FrameIndex & 1)][p];
        const float error = abs(geo.w / DEPTH_SCALE - at.z) / at.z;
        if (geo.w > 0 && dot(geo.xyz, s.normal) > 0.5) {
            const uint2 on = min(uint2(at.xy * Size), Size - 1);
            const float3 known =
                Dlss == DLSS_LIGHT   ? max(Img[IMG_DLSS_OUT][on].rgb, 0)
                : Dlss == DLSS_COLOR ? max(Img[IMG_DLSS_OUT][on].rgb, 0) /
                                           max(toLinear(InColor[on].rgb), 0.02)
                                     : Img[IMG_FILTER_DIRECT + PassA][p].rgb +
                                           Img[IMG_FILTER_INDIRECT + PassA][p].rgb;
            sum = lerp(sum, known, weight * saturate(2 - error * 100));
        }
    }
    return sum;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    Img[IMG_REFLECTION][id.xy] = 0;
    if (DebugView != 0 && DebugView != 10) {
        return;
    }

    const float depth = InDepth[id.xy];
    const float2 uv = (id.xy + 0.5) / Size;
    // The sky has depth 0, which is infinitely far; anything tiny gives its direction.
    const float anyDepth = depth > 0 ? depth : 1e-5;
    const float3 behind = worldAt(uv, anyDepth);
    const float3 view = normalize(behind - Eye);
    const float maxT = depth > 0 ? distance(behind, Eye) : 1e6;
    Surface water;
    float dist;
    // From below, or on a waterfall, the game's look stays.
    if (!closestHit(Eye, view, maxT, false, MASK_WATER, water, dist) || water.geoNormal.y < 0.7) {
        return;
    }

    const float3 up = water.geoNormal;
    const float3 next = normalize(worldAt(uv + float2(0, 1.0 / Size.y), anyDepth) - Eye);
    const float footprint = dist * distance(next, view) / max(dot(-view, up), 0.03);
    const float2 slope = waterSlope(water.pos.xz, footprint);
    const float3 n = normalize(up - float3(slope.x, 0, slope.y));
    float3 d = reflect(view, n);
    d = normalize(d + up * max(0.02 - dot(d, up), 0));
    const float fresnel = 0.02 + 0.98 * pow(1 - saturate(dot(-view, n)), 5);

    const float3 origin = offsetOrigin(water.pos, up);
    const float exposure = Exposure * (AutoExposure ? Img[IMG_EXPOSURE][uint2(0, 0)].x : 1);
    Surface s;
    float t;
    float3 color;
    if (closestHit(origin, d, 1e6, false, MASK_ALL, s, t)) {
        color = toGamma(s.selfLit ? s.albedo : tonemap(s.albedo * lightAt(s) * exposure));
        if (FogEnd > FogStart) {
            const float far = screenAt(water.pos).z + t;
            color = lerp(color, FogColor, saturate((far - FogStart) / (FogEnd - FogStart)));
        }
    } else {
        color = skyShown(origin, d);
    }
    if (DebugView == 10) {
        Img[IMG_REFLECTION][id.xy] = float4(color, 1);
        return;
    }
    // Far water lies in the same haze as the land around it, which already has it. Close by there is hardly any.
    float cover = fresnel;
    const float away = smoothstep(1500, 6000, dist);
    if (away > 0 && Look > 0) {
        float4 fog;
        const float3 beams = shaftsFor(id.xy, fog);
        fog = lerp(float4(0, 0, 0, 1), fog, away);
        cover = 1 - (1 - fresnel) * fog.a;
        const float3 mirrored = toLinear(color) * fresnel * fog.a;
        const float3 air = throughFog(0, fog) + beams * away;
        color = lerp(color, grade(toGamma((mirrored + air) / max(cover, 1e-3))), away);
    }
    Img[IMG_REFLECTION][id.xy] = float4(color, cover);
}
