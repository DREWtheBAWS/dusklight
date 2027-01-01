#include "paths.hlsli"

// Primary visibility comes from the raster depth buffer; everything after it is traced.
// Outputs irradiance without surface color, split into direct light (here) and indirect (bounce.hlsl).
// The alpha of the direct image says what kind of surface a pixel shows (PIXEL_*).

// Pixels of the last frame asked about the lamps, and how far away they are at most.
static const uint kWitnesses = 12;
static const float kSpread = 14;  // pixels

// Light of all lamps on a pixel, from one of them at a time. Pixels around this one remember which lamp they
// tried last and whether its light got through. Lamps that are blocked here get picked less often, and count
// for more when they are, so the light stays right on average. Every pick is a fresh one: lamps handed from
// frame to frame (ReSTIR) repeat themselves, which the blend over time can't average out.
float3 reusedLamps(uint2 p, float3 pos, float3 n, float3 geoN, float viewDepth, float3 motion,
    float lampScale, bool room, Triangle corners) {
    const uint lampImage = IMG_LAMP + (FrameIndex & 1);
    const uint before = IMG_LAMP + (~FrameIndex & 1);
    int seen[kWitnesses];  // lamp, or -1
    bool reached[kWitnesses];
    bool anyBlocked = false;
    uint k;
    for (k = 0; k < kWitnesses; ++k) {
        seen[k] = -1;
        reached[k] = false;
    }
    const float4 clip = mul(PrevProjFromWorld, float4(pos + motion, 1));
    if (HistoryValid && clip.w > 0) {
        const float expected = clip.w * DEPTH_SCALE;
        const float2 at = ((float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5) * Size - 0.5) / LightScale + 0.5;
        const float turn = rnd();
        for (k = 0; k < kWitnesses; ++k) {
            const float angle = 2 * PI * (turn + k * 0.618034);
            const int2 q = int2(floor(at + kSpread * sqrt(k / float(kWitnesses)) * float2(cos(angle), sin(angle))));
            if (any(q < 0) || any(q >= int2(LightSize))) {
                continue;
            }
            const float4 old = Img[before][q];
            if (old.x <= 0 || abs(old.z - expected) > 0.05 * expected + 2 * DEPTH_SCALE) {
                continue;
            }
            seen[k] = int(Lights[uint(old.x) - 1].successor);
            reached[k] = old.y > 0;
            anyBlocked = anyBlocked || !reached[k];
        }
    }

    const float3 origin = offsetOrigin(pos, geoN);
    Img[lampImage][p] = 0;
    float3 sum = 0;
    for (uint i = 0; i < Samples; ++i) {
        Lamp chosen = (Lamp)0;
        float chosenWeight = 0;
        float weights = 0;
        float total = 0;
        for (uint l = 0; l < LightCount; ++l) {
            const Lamp lamp = lampAt(l, pos, n, corners);
            const float level = luma(lamp.light);
            if (level <= 0) {
                continue;
            }
            float tries = 1;
            float hits = 1;
            for (k = 0; k < kWitnesses && anyBlocked; ++k) {
                if (seen[k] == int(l)) {
                    tries += 1;
                    hits += reached[k] ? 1 : 0;
                }
            }
            const float w = level * hits / tries;
            total += level;
            weights += w;
            if (rnd() * weights < w) {
                chosen = lamp;
                chosenWeight = w;
            }
        }
        if (chosenWeight <= 0) {
            return 0;
        }
        const bool reaches = lampReaches(chosen, origin, geoN);
        Img[lampImage][p] = float4(chosen.index + 1, reaches ? 1 : 0, viewDepth, 0);
        if (reaches) {
            sum += chosen.light *
                   (weights / chosenWeight * lampScale * (room ? lampShoulder(lampScale * total) : 1));
        }
    }
    return sum;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= LightSize)) {
        return;
    }
    const uint geo = IMG_GEO + (FrameIndex & 1);
    const float depth = InDepth[screenPixel(id.xy)];
    rngState = hash(id.x + hash(id.y + hash(FrameIndex)));

    if (depth <= 0) {
        Img[geo][id.xy] = 0;
        Img[IMG_RAW_DIRECT][id.xy] = 0;
        Img[IMG_RAW_INDIRECT][id.xy] = 0;
        Img[IMG_LAMP + (FrameIndex & 1)][id.xy] = 0;
        return;
    }

    const float2 uv = lightUv(id.xy);
    const float3 pos = worldAt(uv, depth);
    const float dist = distance(pos, Eye);
    const float3 view = (pos - Eye) / dist;

    const float3 geoN = geometricNormal(screenPixel(id.xy), pos, depth, view);
    float3 n = InNormal[screenPixel(id.xy)].xyz * 2 - 1;
    if (dot(n, n) < 0.25) {
        n = geoN;
    } else {
        n = normalize(mul((float3x3)WorldFromView, n));
        if (facesAway(n, geoN)) {
            n = -n;
        }
    }
    const float viewDepth = mul(ProjFromWorld, float4(pos, 1)).w * DEPTH_SCALE;
    Img[geo][id.xy] = float4(n, viewDepth);

    if (DebugView == 5 || DebugView == 6 || DebugView == 8 || DebugView == 9) {
        // What the rays see, to compare against the raster image.
        Surface s;
        float t;
        const bool hit = closestHit(Eye, view, 1e6, true, MASK_ALL, s, t);
        const float error = hit ? abs(t - dist) / dist : 1;
        if (DebugView >= 8) {
            // Shape (8) or triangle (9) number, three bits per channel, to read back from a capture.
            const uint v = DebugView == 8 ? s.geom : s.primitive;
            Img[IMG_RAW_DIRECT][id.xy] = float4(float3(v & 7, v >> 3 & 7, v >> 6 & 7) / 7.0, 1);
            Img[IMG_RAW_INDIRECT][id.xy] = 0;
            return;
        }
        Img[IMG_RAW_DIRECT][id.xy] =
            float4(DebugView == 5 ? (hit ? s.albedo : float3(1, 0, 1))
                                  : (hit ? lerp(float3(0, 1, 0), float3(1, 0, 0), saturate(error * 50))
                                         : float3(0, 0, 1)), 1);
        Img[IMG_RAW_INDIRECT][id.xy] = 0;
        return;
    }

    // The game lights characters with a brighter ambient than the room, so they stay readable in the
    // dark. A short ray through the pixel's surface tells which of the two this is.
    const float reach = 2 + 0.004 * dist;
    uint flags;
    float3 motion;
    const bool actor = objectAt(pos - view * reach, view, 2 * reach, flags, motion);
    Img[IMG_MOMENTS + (FrameIndex & 1)][id.xy] = float4(motion, 0);
    const bool roomAmbient = !actor || (flags & GEOM_ROOM_AMBIENT) != 0;
    const float lampScale = actor ? 1 : RoomLight;

    Surface under = (Surface)0;
    if (!actor) {
        float t;
        if (!closestHit(pos - view * reach, view, 2 * reach, true, MASK_ALL, under, t)) {
            under.geom = ~0u;
        }
    }
    if (!actor) {
        flags = under.geom != ~0u ? Geoms[under.geom].flags : 0;
    }
    if ((flags & GEOM_SELF_LIT) != 0) {
        // Shown as the game drew it; w tells the last pass.
        Img[IMG_RAW_DIRECT][id.xy] = float4(1, 1, 1, PIXEL_SELF_LIT);
        Img[IMG_RAW_INDIRECT][id.xy] = float4(0, 0, 0, 1);
        Img[IMG_LAMP + (FrameIndex & 1)][id.xy] = 0;
        return;
    }

    const uint shine = (flags >> GEOM_SHINE_SHIFT & 15) * 4 + ((flags & GEOM_POLISHED) != 0 ? 64 : 0);
    float3 direct = 0;
    for (uint sampleIndex = 0; sampleIndex < Samples; ++sampleIndex) {
        direct += Reuse ? sunLight(pos, n, geoN)
                        : directLight(pos, n, geoN, lampScale, !actor, under.corners);
    }
    if (Reuse) {
        direct += reusedLamps(
            id.xy, pos, n, geoN, viewDepth, motion, lampScale, !actor, under.corners);
    }
    const uint kind = (roomAmbient ? PIXEL_ROOM : PIXEL_ACTOR) + shine;
    // Wet ground is darker.
    direct *= 1 - 0.45 * wetAt(pos, n, geoN, kind);
    Img[IMG_RAW_DIRECT][id.xy] = float4(clampSample(direct / Samples), kind);
    Img[IMG_RAW_INDIRECT][id.xy] = 0;
}
