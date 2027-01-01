#pragma once

// Waves, and what they do to light.

float hash2(int2 p) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u;
    h = (h ^ h >> 13) * 1274126177u;
    return float((h ^ h >> 16) & 0xFFFF) / 65535.0;
}

// Slope of smooth value noise.
float2 noiseSlope(float2 p) {
    const int2 i = int2(floor(p));
    const float2 f = p - i;
    const float2 u = f * f * f * (f * (f * 6 - 15) + 10);
    const float2 du = 30 * f * f * (f * (f - 2) + 1);
    const float a = hash2(i);
    const float b = hash2(i + int2(1, 0));
    const float c = hash2(i + int2(0, 1));
    const float d = hash2(i + int2(1, 1));
    return du * float2(b - a + (a - b - c + d) * u.y, c - a + (a - b - c + d) * u.x);
}

// Small waves drifting across each other. Waves narrower than a few pixels are left out, or the
// distance would flicker.
float2 waterSlope(float2 p, float footprint) {
    static const float3 waves[3] = {  // length, slope, speed
        float3(310, 0.016, 26), float3(130, 0.02, 34), float3(52, 0.022, 40)};
    static const float2 directions[3] = {float2(0.8, 0.6), float2(-0.5, 0.87), float2(0.3, -0.95)};
    float2 slope = 0;
    for (uint i = 0; i < 3; ++i) {
        const float keep = saturate(waves[i].x / (footprint * 4) - 0.5);
        slope += noiseSlope((p + directions[i] * (Time * waves[i].z)) / waves[i].x) * waves[i].y * keep;
    }
    return slope;
}

// Smooth value noise, 0 to 1.
float noise(float2 p) {
    const int2 i = int2(floor(p));
    const float2 f = p - i;
    const float2 u = f * f * f * (f * (f * 6 - 15) + 10);
    return lerp(lerp(hash2(i), hash2(i + int2(1, 0)), u.x),
        lerp(hash2(i + int2(0, 1)), hash2(i + int2(1, 1)), u.x), u.y);
}

// Bright threads that waves throw on the ground, averaging about 1.
float caustics(float2 p) {
    const float2 drift = float2(Time * 9, Time * -7);
    const float2 bend = float2(noise((p + drift) / 55), noise((p - drift + 400) / 55)) * 48;
    const float a = 1 - abs(2 * noise((p + bend + drift) / 62) - 1);
    const float b = 1 - abs(2 * noise((p * 1.17 - bend + 900 - drift * 0.7) / 47) - 1);
    return 0.62 + 1.5 * pow(a, 7) + 1.5 * pow(b, 7);
}

// What the water above a point leaves of the light from outside.
float3 underWater(float3 pos) {
    Surface water;
    float depth;
    if (!closestHit(pos + float3(0, 1, 0), float3(0, 1, 0), 4000, false, MASK_WATER, water, depth) ||
        abs(water.geoNormal.y) < 0.7)
    {
        return 1;
    }
    // The game's water has a color of its own, so only a little is taken out here.
    const float3 left = max(exp(-depth * float3(0.0011, 0.0005, 0.0004)), 0.45);
    // Near the surface the waves have not focused the light yet, deep down it is a blur.
    const float focus = saturate(depth / 45) * exp(-depth / 900);
    // The light comes in at an angle, bent towards straight down.
    const float2 from = pos.xz + SunShadeDir.xz / max(SunShadeDir.y, 0.3) * depth * 0.6;
    return left * lerp(1, caustics(from), focus);
}
