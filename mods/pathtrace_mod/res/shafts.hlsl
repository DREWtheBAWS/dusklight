#include "paths.hlsli"
#include "mist.hlsli"

// Light caught by the air between the camera and what it sees: sunbeams under trees and in doorways, and
// the glow around lamps.
// Runs at a fraction of the resolution (ShaftScale). Stores how much of the sun's light each pixel
// collects; resolve.hlsl smooths it and adds the color.

static const uint kSteps = 4;
static const float kReach = 7000;         // air farther away than this stays clear
static const float kDensity = 1 / 110000.0;  // part of the light scattered per unit of distance
static const float kMaxHistory = 24;
static const uint kLampSteps = 2;
static const float kGlow = 0.024;  // of a lamp's color, looking right past a large one

// Henyey-Greenstein, 1 on average. Brighter towards the sun.
float phase(float cosine) {
    const float g = 0.45;
    return (1 - g * g) / pow(max(1 + g * g - 2 * g * cosine, 1e-3), 1.5);
}

// The view ray's closest point to a lamp: how far along, and how far off.
void passing(Light l, float3 view, out float along, out float off) {
    along = dot(l.pos - Eye, view);
    off = max(distance(Eye + view * along, l.pos), 1);
}

// Light of the lamps that the air sends along the view ray. Only lamps with a source in the room count
// (shadowRange), the others just brighten what is around them.
float3 lampGlow(float3 view, float reach) {
    uint chosen = 0;
    float chosenWeight = 0;
    float total = 0;
    for (uint i = 0; i < LightCount; ++i) {
        const Light l = Lights[i];
        if (l.shadowRange < 1e5 || l.halfWidth > 0) {
            continue;
        }
        float along;
        float off;
        passing(l, view, along, off);
        const float r = distance(Eye + view * clamp(along, 0, reach), l.pos) / l.halfDistance;
        const float w = luma(l.color) * pow(1 + r * r, -1.7);
        total += w;
        if (w > 0 && rnd() * total < w) {
            chosen = i;
            chosenWeight = w;
        }
    }
    if (total <= 0) {
        return 0;
    }
    const Light l = Lights[chosen];
    float along;
    float off;
    passing(l, view, along, off);
    // Most points go where the ray passes the lamp (equiangular sampling).
    const float from = atan(-along / off);
    const float to = atan((reach - along) / off);
    float3 sum = 0;
    for (uint k = 0; k < kLampSteps; ++k) {
        const float s = off * tan(lerp(from, to, (k + rnd()) / kLampSteps));
        const float3 pos = Eye + view * clamp(along + s, 0, reach);
        float3 dir;
        float dist;
        const float3 light = lightIrradiance(l, pos, wayToLight(l, pos), dir, dist);
        // Lamps sit inside their own model.
        if (luma(light) > 0 && !occluded(pos, coneDirection(dir, min(0.3, 8 / max(dist, 1)), rnd2()),
                                    max(dist - 40, 0.1)))
        {
            sum += light * ((to - from) * (off * off + s * s) / off);
        }
    }
    // Large lamps light more air, but not without limit.
    return sum * (kGlow * total / (chosenWeight * kLampSteps * (l.halfDistance + 200)));
}

// Fog: air that shows the light in it. Sun falls through gaps as beams, lamps get halos, and whatever stands in the
// way throws its shadow through the air. Thin everywhere, so far things step back, and thicker low over the ground,
// where it drifts. Shade stays dark, or it would only be a grey veil.
static const uint kFogSteps = 8;
static const float kFogReach = 9000;       // traced this far, a plain guess from there on
static const float kHaze = 1 / 95000.0;    // part of the light lost per unit of distance
static const float kMist = 1 / 14000.0;     // more, right above the ground
static const float kMistHeight = 130;
static const float kIndoors = 1.5;         // rooms are small, so their air is thicker
static const float kSkyLayer = 2200;       // how high the haze reaches
static const float kAround = 0.12;         // light from all sides
static const float kSun = 0.16;
static const float kBeams = 9;             // more of the sun where leaves, arches or roofs break it up
static const float kLamps = 1.3;
static const float kWindows = 2;           // their beams
static const float kFill = 0.15;           // lamps without a source in the room

// The fog keeps the hue the game gives each place, at the brightness of the light in it.
float3 fogTint() {
    const float3 c = toLinear(FogColor);
    const float level = luma(c);
    // Less of it under the sun, whose light has the color of the hour already.
    return FogTint * lerp(1, level > 0.002 ? min(c / level, 2.5) : 1, SunBeams ? 0.15 : 0.5);
}

// Never brighter than a well lit wall, however strong the lamps of a place are.
float3 softLimit(float3 light) {
    const float exposure = Exposure * (AutoExposure ? Img[IMG_EXPOSURE][uint2(0, 0)].x : 1);
    return light / (1 + 0.9 * luma(light) * exposure);
}

float3 sunInFog(float3 view) { return SunColor * (kSun * clamp(phase(dot(view, SunDir)), 0.7, 2)); }

// One lamp's light in the air at a point, picked by how much each would give.
float3 lampInFog(float3 pos, float3 view) {
    uint chosen = 0;
    float total = 0;
    float weight = 0;
    float3 dir;
    float dist;
    for (uint i = 0; i < LightCount; ++i) {
        const Light l = Lights[i];
        const float w = luma(lightIrradiance(l, pos, wayToLight(l, pos), dir, dist)) *
                        (l.shadowRange < 1e5 ? kFill : l.halfWidth > 0 ? kWindows * clamp(phase(dot(view, -l.dir)), 0.7, 2) : kLamps);
        total += w;
        if (w > 0 && rnd() * total < w) {
            chosen = i;
            weight = w;
        }
    }
    if (weight <= 0) {
        return 0;
    }
    const Light l = Lights[chosen];
    const float3 light = lightIrradiance(l, pos, wayToLight(l, pos), dir, dist);
    if (occluded(pos, coneDirection(dir, spreadOf(l, dist), rnd2()),
            clamp(dist - 40, 0.1, l.shadowRange)))
    {
        return 0;
    }
    return light * (total / max(luma(light), 1e-6) * lampShoulder(total));
}

float wave(float3 p) { return sin(p.x + 1.7 * sin(p.z * 0.6)) * sin(p.z + 1.3 * sin(p.x * 0.7 + p.y)); }

// Drifting banks: 0 in the gaps, 2 at most, 1 on average.
float banks(float3 p) {
    const float3 drift = float3(Time * 22, 0, Time * 9);
    const float a = wave((p + drift) / float3(420, 300, 420));
    const float b = wave((p.zyx + 1.6 * drift) / float3(150, 110, 150));
    return saturate(0.5 + 0.38 * a + 0.2 * b) * 2;
}

// Fog on the ground. PassA = which image of mist.hlsl counts.
static const uint kMistSteps = 28;
static const float kMistReach = 2500;

// How much fog there is in the grid, and how high the ground is.
float2 mistCellAt(int2 cell) {
    if (!inWindow(cell, MistCell)) {
        return float2(0, kNoGround);
    }
    const uint2 p = texelOf(cell);
    return float2(Img[IMG_MIST + PassA][p].z, Img[IMG_GROUND][p].z);
}

float mistAt(float3 pos) {
    const float2 at = pos.xz / kCell - 0.5;
    const int2 base = int2(floor(at));
    const float2 f = at - base;
    const float2 mixed = lerp(lerp(mistCellAt(base), mistCellAt(base + int2(1, 0)), f.x),
        lerp(mistCellAt(base + int2(0, 1)), mistCellAt(base + int2(1, 1)), f.x), f.y);
    const float high = pos.y - mixed.y;
    if (high < -30 || high > 2 * MistHeight) {
        return 0;
    }
    // Ragged on top: higher where there is more of it.
    const float top = MistHeight * (0.25 + 1.1 * mixed.x);
    const float edge = smoothstep(kMistReach, 0.7 * kMistReach, distance(pos.xz, MistCenter.xz));
    return mixed.x * edge * smoothstep(top, 0.15 * top, high);
}

float4 mistAlong(float3 view, float full) {
    const float reach = min(full, distance(Eye, MistCenter) + kMistReach);
    const float shift = rnd();
    float through = 1;
    float last = 0;
    float chosen = 0;
    float total = 0;
    for (uint i = 0; i < kMistSteps; ++i) {
        const float end = reach * pow((i + 1.0) / kMistSteps, 1.5);
        const float t = lerp(last, end, shift);
        const float lost = 1 - exp(-mistAt(Eye + view * t) * smoothstep(20, 120, t) * MistThickness * (end - last) / 75);
        last = end;
        const float w = through * lost;
        total += w;
        if (w > 0 && rnd() * total < w) {
            chosen = t;
        }
        through *= 1 - lost;
    }
    if (total < 0.002) {
        return float4(0, 0, 0, 1);
    }
    // One point stands for all, which evens out over the frames.
    const float3 pos = Eye + view * chosen + float3(0, 8, 0);
    float3 light = 0.5 * Ambient;
    const float3 up = cosineDirection(float3(0, 1, 0), rnd2());
    if (!occluded(pos, up, 1e5, MASK_ROOM)) {
        light += 0.5 * skyRadiance(up);
    }
    if (SunBeams && !occluded(pos, coneDirection(SunDir, SunAngle, rnd2()), SunRange)) {
        light += 3 * cloudShade(pos) * sunInFog(view);
    }
    light += lampInFog(pos, view);
    return float4(softLimit(light * fogTint()) * total, through);
}

// Light towards the eye in rgb, and the part of what is behind that still shows.
float4 fogAlong(float3 view, float full) {
    const float reach = min(full, kFogReach);
    const float3 tint = fogTint();
    float3 sum = 0;
    float through = 1;
    float last = 0;
    for (uint i = 0; i < kFogSteps; ++i) {
        // Shorter steps near the eye.
        const float end = reach * pow((i + 1.0) / kFogSteps, 1.6);
        const float t = lerp(last, end, rnd());
        const float3 pos = Eye + view * t;
        // How high above the ground: the mist follows hills and stairs.
        Surface s;
        float high;
        float mist = 0;
        if (closestHit(pos, normalize(float3(0.02, -1, 0.01)), 5 * kMistHeight, false, MASK_ROOM, s, high)) {
            mist = exp(-high / kMistHeight) * banks(pos);
        }
        // All around, but not in the camera's face.
        float density = Fog * smoothstep(80, 700, t) * (kHaze * (0.6 + 0.4 * banks(pos * 0.5)) + kMist * mist);
        float3 light = kAround * Ambient;
        const float3 up = cosineDirection(float3(0, 1, 0), rnd2());
        const bool covered = occluded(pos, up, 1e5, MASK_ROOM);
        if (!covered) {
            light += kAround * skyRadiance(up);
        } else {
            density *= kIndoors;
        }
        if (SunBeams && !occluded(pos, coneDirection(SunDir, SunAngle, rnd2()), SunRange)) {
            light += sunInFog(view) * (cloudShade(pos) * (covered ? kBeams : 1));
        }
        light += lampInFog(pos, view);
        const float lost = 1 - exp(-density * (end - last));
        last = end;
        sum += softLimit(light * tint) * (through * lost);
        through *= 1 - lost;
    }
    // The rest of the way to far hills, and for the sky as much air as there is above.
    const float rest = min(full, kSkyLayer / max(view.y, 0.12)) - reach;
    if (rest > 0) {
        const float lost = 1 - exp(-Fog * kHaze * rest);
        // Shadows of clouds stand in the far haze as beams.
        float open = 1;
        if (Clouds > 0 && SunBeams) {
            open = 0;
            for (uint k = 0; k < 3; ++k) {
                open += cloudShade(Eye + view * (reach + min(rest, 60000) * (k + rnd()) / 3)) / 3;
            }
        }
        const float3 light = kAround * (Ambient + HorizonColor) + SunBeams * open * sunInFog(view);
        sum += softLimit(light * tint * duskTint(view)) * (through * lost);
        through *= 1 - lost;
    }
    return float4(sum, through);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const uint2 size = (Size + ShaftScale - 1) / ShaftScale;
    if (any(id.xy >= size)) {
        return;
    }
    const uint cur = IMG_SHAFTS + (FrameIndex & 1);
    const uint prev = IMG_SHAFTS + (~FrameIndex & 1);
    rngState = hash(id.x + hash(id.y + hash(FrameIndex + 0x3c6ef372u)));

    const uint2 pixel = id.xy * ShaftScale;
    const float2 uv = (pixel + 0.5) / Size;
    const float depth = InDepth[pixel];
    // The sky has depth 0, which is infinitely far.
    const float3 behind = worldAt(uv, depth > 0 ? depth : 1e-5);
    const float full = depth > 0 ? distance(behind, Eye) : 1e6;
    const float3 view = normalize(behind - Eye);
    const float reach = min(full, kReach);

    float lit = 0;
    for (uint i = 0; i < kSteps && SunBeams; ++i) {
        const float t = reach * (i + rnd()) / kSteps;
        if (!occluded(Eye + view * t, coneDirection(SunDir, SunAngle, rnd2()), SunRange)) {
            // Fades out towards the end, so the limit doesn't show.
            lit += (1 - t / kReach) * cloudShade(Eye + view * t);
        }
    }
    float scatter = lit / kSteps * reach * kDensity * phase(dot(view, SunDir));

    float3 glow = lampGlow(view, full);
    float4 fog = Fog > 0 ? fogAlong(view, full) : float4(0, 0, 0, 1);
    if (MistHeight > 0) {
        const float4 mist = mistAlong(view, full);
        fog = float4(mist.rgb + mist.a * fog.rgb, fog.a * mist.a);
    }

    // Reprojects the middle of the lit air, and compares how far the view goes there.
    float length = 1;
    const float middle = reach * 0.5;
    if (HistoryValid) {
        const float4 clip = mul(PrevProjFromWorld, float4(Eye + view * middle, 1));
        const float2 at = (float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5) * Size / ShaftScale - 0.5;
        const int2 base = int2(floor(at));
        const float2 f = at - base;
        float2 sum = 0;
        float3 glowSum = 0;
        float4 fogSum = 0;
        float weights = 0;
        for (uint k = 0; k < 4 && clip.w > 0; ++k) {
            const int2 o = int2(k & 1, k >> 1);
            const int2 q = base + o;
            if (any(q < 0) || any(q >= int2(size))) {
                continue;
            }
            const float4 old = Img[prev][q];
            const float w = (o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y);
            if (old.z > 0 && abs(old.y - reach) < 0.1 * reach + 20) {
                sum += old.xz * w;
                glowSum += Img[prev + IMG_AIR - IMG_SHAFTS][q].rgb * w;
                fogSum += Img[prev + IMG_FOG - IMG_SHAFTS][q] * w;
                weights += w;
            }
        }
        if (weights > 0.05) {
            length = min(sum.y / weights + 1, kMaxHistory);
            scatter = lerp(sum.x / weights, scatter, 1 / length);
            glow = lerp(glowSum / weights, glow, 1 / length);
            // Fog on the ground flows, and would smear.
            fog = lerp(fogSum / weights, fog, 1 / (MistHeight > 0 ? min(length, 12) : length));
        }
    }
    Img[cur][id.xy] = float4(scatter, reach, length, 0);
    Img[cur + IMG_AIR - IMG_SHAFTS][id.xy] = float4(glow, 0);
    Img[cur + IMG_FOG - IMG_SHAFTS][id.xy] = fog;
}
