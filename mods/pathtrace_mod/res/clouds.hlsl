#include "common.hlsl"
#include "clouds.hlsli"

// Paints the clouds, see clouds.hlsli. PassB = 0: the sky, PassA = which pixel of each block gets its turn, PassC = 1 when
// what is there is worth nothing. PassB = 1: the shadow on the land.

static const uint kSteps = 48;
static const float kThick = 0.0042;  // light lost per unit of distance in the middle of one
static const float kFar = 190000;    // where the air has taken most of their color

float cornerNoise(int3 c) {
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu;
    h = (h ^ h >> 13) * 0x5bd1e995u;
    return ((h ^ h >> 15) & 0xffff) / 65535.0;
}

float noise3(float3 p) {
    const int3 i = int3(floor(p));
    float3 f = p - i;
    f = f * f * f * (f * (f * 6 - 15) + 10);
    return lerp(lerp(lerp(cornerNoise(i), cornerNoise(i + int3(1, 0, 0)), f.x),
                    lerp(cornerNoise(i + int3(0, 1, 0)), cornerNoise(i + int3(1, 1, 0)), f.x), f.y),
        lerp(lerp(cornerNoise(i + int3(0, 0, 1)), cornerNoise(i + int3(1, 0, 1)), f.x),
            lerp(cornerNoise(i + int3(0, 1, 1)), cornerNoise(i + int3(1, 1, 1)), f.x), f.y), f.z);
}

// Round heaps side by side, creased where they meet: 1 in the middle of one, 0 in the creases.
float heaps(float3 p) {
    const int3 i = int3(floor(p));
    const float3 f = p - i;
    float nearest = 1;
    for (int k = 0; k < 27; ++k) {
        const int3 o = int3(k % 3, k / 3 % 3, k / 9) - 1;
        const int3 c = i + o;
        uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ uint(c.z) * 0xcb1ab31fu;
        h = (h ^ h >> 13) * 0x5bd1e995u;
        h ^= h >> 15;
        const float3 d = o + float3(h & 1023, h >> 10 & 1023, h >> 20 & 1023) / 1023.0 - f;
        nearest = min(nearest, dot(d, d));
    }
    return 1 - sqrt(nearest);
}

// How thick the cloud is at a place, 0 to 1. fine: with the small heaps on its surface.
float cloudAt(float3 pos, bool fine) {
    const float h = (pos.y - CloudBase) / kCloudDeep;
    if (h <= 0 || h >= 1) {
        return 0;
    }
    const float3 p = float3(pos.x + CloudDrift.x, pos.y * 1.1, pos.z + CloudDrift.y) / 8200;
    // Groups of them, with open sky in between.
    const float group = noise3(float3(p.x * 0.27, 7.5, p.z * 0.27));
    float shape = 0.6 * noise3(p) + 0.4 * heaps(p * 1.7 + 11.3) + 0.45 * (group - 0.5);
    // Flat feet, and the higher the fewer. Large groups tower.
    shape -= lerp(0.86, 0.24, Clouds) + lerp(0.5, 0.16, group) * h * h + 0.3 * saturate(1 - h * 10);
    if (shape <= 0) {
        return 0;
    }
    if (fine) {
        // Heaps on heaps, and wisps at their feet.
        float carve = 0.55 * heaps(p * 5.3 + 3.1) + 0.3 * heaps(p * 12.1 + 5.7) + 0.15 * heaps(p * 27.7 + 9.2);
        carve = lerp(0.9 - carve, carve, smoothstep(0.03, 0.2, h));
        shape -= 0.42 * (1 - carve) * (1 - smoothstep(0.1, 0.5, shape));
    } else {
        shape -= 0.2 * (1 - smoothstep(0.1, 0.5, shape));
    }
    return saturate(shape * 9);
}

// Light that gets through the cloud from the sun to a place. Some of it goes round many corners before it arrives.
float2 throughCloud(float3 pos, float3 sun) {
    float mass = 0;
    float from = 0;
    for (uint i = 0; i < 5; ++i) {
        const float to = 220 * exp2(float(i));
        mass += cloudAt(pos + sun * (0.5 * (from + to)), i < 2) * (to - from);
        from = to;
    }
    mass *= kThick;
    return float2(exp(-mass), exp(-0.18 * mass));
}

float lobe(float cosine, float g) { return (1 - g * g) / pow(max(1 + g * g - 2 * g * cosine, 1e-3), 1.5); }

// Thin streaks of ice, far above.
float streaks(float3 d) {
    const float3 pos = Eye + d * (42000 / (d.y + 0.05));
    const float2 p = (pos.xz + 1.6 * CloudDrift) / 30000;
    const float2 along = float2(p.x * 0.8 + p.y * 0.6, (p.y * 0.8 - p.x * 0.6) * 3.2);
    const float bend = noise3(float3(p * 1.3, 3.5));
    const float n = 0.5 * noise3(float3(along + 2 * bend, 1.5)) + 0.3 * noise3(float3(along * 2.7 + 3 * bend, 4.5)) +
                    0.2 * noise3(float3(along * 7.1 + 4 * bend, 8.5));
    return 0.5 * smoothstep(0.42, 0.78, n) * smoothstep(0.02, 0.2, d.y);
}

float4 cloudsAlong(float3 d, float shift) {
    // The earth is round, or they would never come down to the horizon.
    const float radius = 2.2e6;
    const float b = radius * d.y;
    const float low = max(CloudBase - Eye.y, 500);
    const float near = sqrt(b * b + 2 * radius * low) - b;
    const float far = sqrt(b * b + 2 * radius * (low + kCloudDeep)) - b;
    const float3 sun = normalize(float3(SunShadeDir.x, max(SunShadeDir.y, 0.12), SunShadeDir.z));
    const float towards = dot(d, SunShadeDir);
    // A bright seam around those in front of the sun.
    const float2 glow = float2(0.55 * lobe(towards, 0.72) + 0.45 * lobe(towards, -0.15), 0.8 + 0.2 * lobe(towards, 0.35));

    float3 sum = 0;
    float through = 1;
    float middle = 0;
    const float stride = min((far - near) / kSteps, 700);
    for (uint i = 0; i < kSteps && through > 0.01; ++i) {
        const float t = near + stride * (i + shift);
        // Bent down with the earth.
        const float3 pos = Eye + d * t + float3(0, t * t / (2 * radius), 0);
        const float thick = cloudAt(pos, true);
        if (thick <= 0) {
            continue;
        }
        const float h = saturate((pos.y - CloudBase) / kCloudDeep);
        const float2 sunlight = throughCloud(pos, sun);
        const float3 light = CloudSun * (sunlight.x * glow.x + 0.42 * sunlight.y * glow.y) +
                             CloudAround * lerp(0.4, 1.1, h);
        const float lost = 1 - exp(-thick * kThick * stride);
        sum += light * (through * lost);
        middle += t * (through * lost);
        through *= 1 - lost;
    }
    float cover = 1 - through;
    if (cover > 1e-4) {
        // Far ones fade into the sky.
        const float clear = exp(-middle / cover / kFar) * smoothstep(0, 0.07, d.y);
        sum *= clear;
        cover *= clear;
    }
    const float thin = streaks(d) * saturate(Clouds * 3);
    const float3 ice = CloudSun * (0.5 + 0.3 * lobe(towards, 0.7)) + 0.6 * CloudAround;
    sum += (1 - cover) * thin * ice;
    cover += (1 - cover) * thin;
    return float4(sum, cover);
}

void paintGround(uint2 p) {
    if (any(p >= uint(kCloudGround))) {
        return;
    }
    const float2 lean = cloudLean();
    const float2 at = (cloudGroundCorner() + p + 0.5) * kCloudCell;
    float mass = 0;
    for (uint i = 0; i < 6; ++i) {
        const float up = (i + 0.5) / 6 * kCloudDeep;
        mass += cloudAt(float3(at.x + lean.x * up, CloudBase + up, at.y + lean.y * up), false);
    }
    mass *= kThick * kCloudDeep / 6;
    // Never quite dark: clouds scatter light more than they stop it.
    Img[IMG_CLOUD_SHADE][p] = lerp(0.07, 1, exp(-0.45 * mass));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (PassB == 1) {
        paintGround(id.xy);
        return;
    }
    // Spread out over the block, not in rows.
    const uint turn = (PassA * 5) & 15;
    const uint2 p = id.xy * kCloudBlock + uint2(turn & 3, turn >> 2);
    if (any(p >= kCloudSky)) {
        return;
    }
    const float3 d = cloudSkyDirection((p + 0.5) / kCloudSky);
    // Uneven among neighbours, and another way each time around.
    const float2 q = float2(p) + 5.588238 * (FrameIndex / 16 & 63);
    const float shift = frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
    const float4 now = cloudsAlong(d, shift);
    Img[IMG_CLOUDS][p] = PassC ? now : lerp(Img[IMG_CLOUDS][p], now, 0.35);
}
