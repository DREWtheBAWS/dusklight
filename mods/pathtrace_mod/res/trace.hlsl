#include "paths.hlsli"
#include "relief.hlsli"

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
float3 reusedLamps(uint2 p, float3 pos, float3 n, float3 geoN, float3 view, float viewDepth, float3 motion,
    float lampScale, bool room, bool flesh, bool rim, Triangle corners, Material m, float3 albedo, float3 share) {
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
    if (Reuse && HistoryValid && clip.w > 0) {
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
        float3 chosenLight = 0;
        float chosenWeight = 0;
        float weights = 0;
        float total = 0;
        for (uint l = 0; l < LightCount; ++l) {
            Lamp lamp = lampAt(l, pos, n, corners);
            if (flesh) {
                const float3 whole = lampAt(l, pos, lamp.dir, corners).light;
                lamp.light = whole * fleshCosine(dot(n, lamp.dir));
            }
            lamp.light *= room ? roomShare(l) : 1;
            lamp.light *= rim ? rimGain(n, view, lamp.dir) : 1;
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
            // Lamps without a visible source only leave a broad sheen.
            const bool visible = Lights[l].shadowRange >= 1e5;
            Material seenAs = m;
            seenAs.roughness = visible ? m.roughness : max(m.roughness, 0.7);
            const float3 light =
                lamp.light *
                response(seenAs, albedo, share, n, view, lamp.dir, 8 / max(lamp.dist, 8), visible);
            const float w = luma(light) * hits / tries;
            total += level;
            weights += w;
            if (rnd() * weights < w) {
                chosen = lamp;
                chosenLight = light;
                chosenWeight = w;
            }
        }
        if (chosenWeight <= 0) {
            return 0;
        }
        const bool reaches = lampReaches(chosen, origin, geoN, flesh);
        Img[lampImage][p] = float4(chosen.index + 1, reaches ? 1 : 0, viewDepth, 0);
        if (reaches) {
            sum += chosenLight *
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
    Img[IMG_MATERIAL][id.xy] = float4(1, 0, 1, 0);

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
    float3 motion;
    Surface under;
    const bool fur = isFurPixel(screenPixel(id.xy));
    const bool grass = fur && isGrassPixel(screenPixel(id.xy));
    bool actor = false;
    motion = 0;
    under = (Surface)0;
    if (!grass) {
        actor = objectAt(pos - view * reach, view, (fur ? 20 : 2) * reach, under, motion);
    }
    if (fur && !grass && !actor) {
        // Past the edge of the body.
        actor = objectAt(pos, -geoN, 60, under, motion);
    }
    Img[IMG_MOMENTS + (FrameIndex & 1)][id.xy] = float4(motion, 0);
    const float lampScale = actor ? 1 : RoomLight;

    if (!actor) {
        float t;
        if (grass || !closestHit(pos - view * reach, view, 2 * reach, true, MASK_ALL, under, t)) {
            under.geom = ~0u;
        }
    }
    const uint flags = under.geom != ~0u ? Geoms[under.geom].flags : 0;
    const bool roomAmbient = !actor || (flags & GEOM_ROOM_AMBIENT) != 0;
    if ((flags & GEOM_SELF_LIT) != 0) {
        // Shown as the game drew it; w tells the last pass.
        Img[IMG_RAW_DIRECT][id.xy] = float4(1, 1, 1, PIXEL_SELF_LIT);
        Img[IMG_RAW_INDIRECT][id.xy] = float4(0, 0, 0, 1);
        Img[IMG_LAMP + (FrameIndex & 1)][id.xy] = 0;
        return;
    }

    const float wet = roomAmbient ? wetAt(pos, n, geoN) : 0;
    const float3 albedo = toLinear(colorAt(screenPixel(id.xy)));
    Material m = {1, 0, 0};
    float shade = 1;
    float pitted = 1;  // sun that the relief lets through
    float hollow = 1;  // lamplight that gets into it
    if (grass) {
        m.roughness = 0.6;
        m.f0 = 0.03;
    } else if (fur) {
        const bool hair = isHairPixel(screenPixel(id.xy));
        m.roughness = hair ? 0.34 : 0.5;
        m.f0 = (hair ? 0.07 : 0.04) * saturate(0.3 + 4 * luma(albedo));
    } else if (under.geom != ~0u) {
        const Geom g = Geoms[under.geom];
        Corner c = cornerOf(g, under.primitive, under.corners.bary.yz);
        const float pixelSize = distance(worldAt(uv + float2(0, 1.0 / Size.y), depth), pos);
        const float4 seen = ReliefDepth > 0 && !actor ? Img[IMG_RELIEF][screenPixel(id.xy)] : 0;
        Relief relief;
        if (seen.z > 0 && reliefOf(g, c, under.corners, view, min(pixelSize, 0.002 * dist), relief)) {
            ReliefUv = uvAlong(relief, sideways(view, relief.n, 0.25)) * seen.z;
            pitted = reliefSun(relief, relief.uv + ReliefUv, seen.z, SunShadeDir, rnd());
            hollow = 1 - 0.3 * saturate(seen.z / relief.deepest);
        }
        m = materialAt(g, c, under.corners, pos, view, pixelSize, max(abs(dot(geoN, view)), 0.05), n);
        shade = actor ? 1 : paintedShade(g, c, m);
        // The dark parts of painted textures are deep or matte: black fur, soot, joints. An even sheen would turn them
        // gray. Polished black stays as it is.
        m.f0 *= lerp(1, saturate(0.1 + 8 * luma(albedo)), smoothstep(0.35, 0.6, m.roughness));
    }
    if (wet > 0) {
        // Water fills the relief in, and reflects more here than the real thing, which would hardly show.
        n = normalize(lerp(n, Img[geo][id.xy].xyz, wet));
        m.roughness = lerp(m.roughness, 0.08, saturate(wet * 1.3));
        m.f0 = lerp(m.f0, 0.2, wet * wet);
        m.metal *= 1 - wet;
    }
    Img[geo][id.xy] = float4(n, viewDepth);
    const float2 parts = shareOf(m, n, view);
    Img[IMG_MATERIAL][id.xy] = float4(parts, m.roughness, m.metal);
    const float3 share = reflectance(albedo, parts);

    if (actor) {
        // Lamps act on them without the limits that rooms need, see lampIrradiance.
        under.corners.bary = 0;
    }
    const bool flesh = Look > 0 && !fur && (flags & GEOM_FLESH) != 0;
    float3 direct = 0;
    for (uint sampleIndex = 0; sampleIndex < Samples; ++sampleIndex) {
        direct += flesh ? sunLightOnFlesh(pos, n, geoN) : sunLight(pos, n, geoN);
    }
    const bool rim = Rim > 0 && actor && !grass;
    direct *= rim ? rimGain(n, view, SunShadeDir) : 1;
    direct *= pitted * shade * response(m, albedo, share, n, view, SunShadeDir, 2 * SunAngle, true);
    const float leaf = Look > 0 && (grass || (!fur && (flags & GEOM_LEAF) != 0)) ? leafiness(albedo) : 0;
    if (leaf > 0) {
        direct += leaf * Samples * sunLightThroughLeaf(pos, geoN);
    }
    direct += hollow * reusedLamps(id.xy, pos, n, geoN, view, viewDepth, motion, lampScale, !actor, flesh, rim, under.corners, m,
        albedo, share);
    const uint kind = (roomAmbient ? PIXEL_ROOM : PIXEL_ACTOR) + 4 * uint(round(min(m.f0, 0.25) * 1000)) +
                      (leaf > 0.5 ? PIXEL_LEAF : 0);
    // Wet ground is darker.
    direct *= 1 - 0.45 * wet;
    Img[IMG_RAW_DIRECT][id.xy] = float4(clampSample(direct / Samples), kind);
    // Tells bounce.hlsl whose outline to light.
    Img[IMG_RAW_INDIRECT][id.xy] = float4(0, 0, 0, rim ? 0.25 : 0);
}
