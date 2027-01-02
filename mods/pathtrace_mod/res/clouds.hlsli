// Clouds: a layer of air over the land, thick in places. clouds.hlsl paints them on a panorama of the sky, which the game's
// sky, reflections and bounced light read, and writes down the shadow they throw on the land.

// The panorama: once around by the way up. Finer near the horizon, where most of what is seen of it is.
static const uint2 kCloudSky = uint2(4096, 512);
static const uint2 kCloudBlock = uint2(4, 4);  // one pixel out of each such block per frame
static const int kCloudGround = 256;           // pixels of the shadow, across and down
static const float kCloudCell = 640;           // units that each stands for

static const float kCloudDeep = 7000;  // from their feet to the highest tops

float2 cloudSkyUv(float3 d) {
    return float2(atan2(d.x, d.z) / (2 * PI) + 0.5, sqrt(saturate(asin(clamp(d.y, -1, 1)) / (0.5 * PI))));
}

float3 cloudSkyDirection(float2 uv) {
    const float up = uv.y * uv.y * 0.5 * PI;
    const float around = (uv.x - 0.5) * 2 * PI;
    return float3(sin(around) * cos(up), sin(up), cos(around) * cos(up));
}

// Light the clouds send from a direction, on top of what shows through them, and how much they hide. In the linear
// version of what the screen shows.
float4 cloudsIn(float3 d) {
    if (Clouds <= 0 || d.y <= 0) {
        return 0;
    }
    return Img[IMG_CLOUDS][min(uint2(cloudSkyUv(d) * kCloudSky), kCloudSky - 1)];
}

// How far the sun's light comes sideways per unit of height.
float2 cloudLean() { return SunDir.xz / max(SunDir.y, 0.2); }

// The corner of the shadow image, in its own pixels. The image lies where the light goes through their feet.
float2 cloudGroundCorner() {
    return floor((Eye.xz + cloudLean() * max(CloudBase - Eye.y, 0)) / kCloudCell) - kCloudGround / 2;
}

// The part of the sun that gets through them to a place.
float cloudShade(float3 pos) {
    if (Clouds <= 0) {
        return 1;
    }
    const float2 p = (pos.xz + cloudLean() * max(CloudBase - pos.y, 0)) / kCloudCell;
    const float2 at = clamp(p - cloudGroundCorner() - 0.5, 0, kCloudGround - 1.01);
    const uint2 base = uint2(at);
    const float2 f = at - base;
    return lerp(lerp(Img[IMG_CLOUD_SHADE][base].x, Img[IMG_CLOUD_SHADE][base + uint2(1, 0)].x, f.x),
        lerp(Img[IMG_CLOUD_SHADE][base + uint2(0, 1)].x, Img[IMG_CLOUD_SHADE][base + uint2(1, 1)].x, f.x), f.y);
}
