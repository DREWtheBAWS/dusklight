#include "paths.hlsli"

// Light in the air at a few points, for particles and see-through models that are drawn after the
// scene. The CPU reads the results back a few frames later and tints them with it. The fourth number
// is how much of the light the shadows left.
// PassA = number of points.

StructuredBuffer<float4> Points : register(t0, space4);
RWStructuredBuffer<float4> Results : register(u0, space4);

static const uint kRays = 16;

[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= PassA) {
        return;
    }
    const float3 pos = Points[id.x].xyz;
    rngState = hash(id.x * 7919 + FrameIndex * 104729);

    // What arrives from all around.
    float3 light = Ambient;
    uint i;
    for (i = 0; i < kRays; ++i) {
        const float2 u = rnd2();
        const float z = 1 - 2 * u.x;
        const float r = sqrt(max(0, 1 - z * z));
        const float3 d = float3(r * cos(2 * PI * u.y), z, r * sin(2 * PI * u.y));
        Surface s;
        float t;
        float3 arriving;
        if (!closestHit(pos, d, 1e6, false, MASK_ROOM, s, t)) {
            arriving = skyRadiance(d);
        } else if (s.selfLit) {
            arriving = s.albedo;
        } else {
            arriving = s.albedo *
                       (directLight(s.pos, s.normal, s.geoNormal, RoomLight, true, s.corners) + Ambient);
        }
        light += clampSample(arriving) / kRays;
    }
    float3 blocked = 0;
    if (any(SunColor > 0)) {
        for (i = 0; i < 4; ++i) {
            blocked += sunAt(pos) * (0.6 / 4);
            if (!occluded(pos, coneDirection(SunDir, 0.05, rnd2()), SunRange)) {
                light += sunAt(pos) * (0.6 / 4);
                blocked -= sunAt(pos) * (0.6 / 4);
            }
        }
    }
    float3 lamps = 0;
    for (i = 0; i < LightCount; ++i) {
        const float3 to = wayToLight(Lights[i], pos);
        float3 d;
        float dist;
        const float3 e = lightIrradiance(Lights[i], pos, to, d, dist);
        if (luma(e) <= 0.01) {
            continue;
        }
        if (occluded(pos, d, clamp(dist - 40, 0.1, Lights[i].shadowRange), MASK_ROOM)) {
            blocked += e * 0.6;
        } else {
            lamps += e * 0.6;
        }
    }
    light += lamps * lampShoulder(luma(lamps));

    // How a light grey thing would look here, next to its own color.
    const float exposure = Exposure * (AutoExposure ? Img[IMG_EXPOSURE][uint2(0, 0)].x : 1);
    const float3 shown = toGamma(tonemap(0.5 * clampSample(light) * exposure) / 0.5);
    const float left = luma(light) / max(luma(light + max(blocked, 0)), 1e-4);
    Results[id.x] = float4(shown, pow(saturate(left), 1 / 2.2));
}
