#include "common.hlsl"

// Primary visibility comes from the raster depth buffer; everything after it is traced.
// Outputs irradiance without surface color, split into direct and indirect light.

static uint rngState;

uint pcg() {
    rngState = rngState * 747796405u + 2891336453u;
    const uint w = ((rngState >> ((rngState >> 28) + 4)) ^ rngState) * 277803737u;
    return (w >> 22) ^ w;
}

float rnd() { return (pcg() >> 8) * (1.0 / 16777216.0); }
float2 rnd2() { return float2(rnd(), rnd()); }

uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ x >> 16;
}

float3 cosineDirection(float3 n, float2 u) {
    const float z = 1 - 2 * u.x;
    const float a = 2 * PI * u.y;
    const float r = sqrt(max(0, 1 - z * z));
    return normalize(n + float3(r * cos(a), r * sin(a), z) * 0.999);
}

float3 coneDirection(float3 d, float angle, float2 u) {
    const float3 up = abs(d.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 t = normalize(cross(up, d));
    const float3 b = cross(d, t);
    const float r = angle * sqrt(u.x);
    const float a = 2 * PI * u.y;
    return normalize(d + t * (r * cos(a)) + b * (r * sin(a)));
}

float3 skyRadiance(float3 d) {
    const float h = saturate(d.y);
    float3 c = lerp(HorizonColor, SkyColor, pow(h, 0.5));
    // Below the horizon there is ground that was never loaded, not more sky.
    return d.y < 0 ? HorizonColor * lerp(1, 0.25, saturate(-d.y * 4)) : c;
}

struct Surface {
    float3 pos;
    float3 normal;
    float3 geoNormal;
    float3 albedo;
    float alpha;
    uint geom;
    uint primitive;
};

struct Corner {
    uint3 index;
    float3 bary;
};

Corner cornerOf(Geom g, uint primitive, float2 bary) {
    Corner c;
    c.index = Buffers[NonUniformResourceIndex(g.buffer)].Load3(g.indexOffset + primitive * 12);
    c.bary = float3(1 - bary.x - bary.y, bary);
    return c;
}

// The sampler repeats; the other modes are folded into the coordinate.
float wrapCoord(float v, uint mode, float texel) {
    if (mode == 2) {
        v = 1 - abs(frac(v * 0.5) * 2 - 1);
    }
    return mode == 1 ? v : clamp(v, 0.5 * texel, 1 - 0.5 * texel);
}

float4 baseColor(Geom g, Corner c, float lod) {
    const ByteAddressBuffer b = Buffers[NonUniformResourceIndex(g.buffer)];
    float4 color = unpackColor(g.matColor);
    if (g.flags & GEOM_VERTEX_COLOR) {
        color = unpackColor(b.Load(c.index.x * 32 + 24)) * c.bary.x +
                unpackColor(b.Load(c.index.y * 32 + 24)) * c.bary.y +
                unpackColor(b.Load(c.index.z * 32 + 24)) * c.bary.z;
    }
    if (g.texture != ~0u) {
        float2 uv = asfloat(b.Load2(c.index.x * 32 + 16)) * c.bary.x +
                          asfloat(b.Load2(c.index.y * 32 + 16)) * c.bary.y +
                          asfloat(b.Load2(c.index.z * 32 + 16)) * c.bary.z;
        const Texture2D<float4> texture = Textures[NonUniformResourceIndex(g.texture)];
        float2 size;
        texture.GetDimensions(size.x, size.y);
        const float2 texel = min(exp2(lod) / size, 1);
        uv.x = wrapCoord(uv.x, g.flags >> GEOM_WRAP_SHIFT_S & 3, texel.x);
        uv.y = wrapCoord(uv.y, g.flags >> GEOM_WRAP_SHIFT_T & 3, texel.y);
        color *= texture.SampleLevel(LinearWrap, uv, lod);
    }
    return color;
}

// asRaster leaves out the faces the game culls, to compare with the raster image.
bool accepts(uint geom, uint primitive, float2 bary, bool frontFace, bool asRaster) {
    const Geom g = Geoms[geom];
    // GX front faces wind the other way around from D3D's.
    const uint culled = frontFace ? GEOM_CULL_BACK : GEOM_CULL_FRONT;
    if (asRaster && (g.flags & culled) != 0) {
        return false;
    }
    return (g.flags & GEOM_ALPHA_TEST) == 0 ||
           baseColor(g, cornerOf(g, primitive, bary), 0).a * 255.0 >= max(g.alphaRef, 1);
}

template<uint Flags>
bool proceed(inout RayQuery<Flags> q, bool asRaster) {
    while (q.Proceed()) {
        if (accepts(q.CandidateInstanceID() + q.CandidateGeometryIndex(),
                q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics(),
                q.CandidateTriangleFrontFace(), asRaster))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

#define MASK_ALL 1
#define MASK_ACTOR 2  // characters and objects, not the room

bool occluded(float3 origin, float3 dir, float maxT, uint mask = MASK_ALL) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.05;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(Scene, 0, mask, ray);
    return proceed(q, false);
}

bool closestHit(float3 origin, float3 dir, float maxT, bool asRaster, out Surface s, out float t) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.05;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(Scene, asRaster ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE, MASK_ALL, ray);
    s = (Surface)0;
    t = maxT;
    if (!proceed(q, asRaster)) {
        return false;
    }
    t = q.CommittedRayT();

    const Geom g = Geoms[q.CommittedInstanceID() + q.CommittedGeometryIndex()];
    const Corner c = cornerOf(g, q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics());
    float3 p[3];
    float3 n[3];
    [unroll]
    for (uint i = 0; i < 3; ++i) {
        if (g.skinOffset != ~0u) {
            const uint4 v = Skinned.Load4(g.skinOffset + c.index[i] * 16);
            p[i] = asfloat(v.xyz);
            n[i] = unpackNormal(v.w);
        } else {
            const uint4 v = Buffers[NonUniformResourceIndex(g.buffer)].Load4(c.index[i] * 32);
            p[i] = mul(q.CommittedObjectToWorld3x4(), float4(asfloat(v.xyz), 1));
            n[i] = mul((float3x3)q.CommittedObjectToWorld3x4(), unpackNormal(v.w));
        }
    }
    s.geoNormal = normalize(cross(p[1] - p[0], p[2] - p[0]));
    if (dot(s.geoNormal, dir) > 0) {
        s.geoNormal = -s.geoNormal;
    }
    float3 smooth = n[0] * c.bary.x + n[1] * c.bary.y + n[2] * c.bary.z;
    s.normal = dot(smooth, smooth) > 1e-4 ? normalize(smooth) : s.geoNormal;
    if (dot(s.normal, s.geoNormal) < 0) {
        s.normal = -s.normal;
    }
    s.pos = origin + dir * t;
    // Rough texel footprint: bounced light only needs the broad color.
    const float4 color = baseColor(g, c, clamp(log2(max(t, 1) * 0.01) + 2, 0, 8));
    s.albedo = min(toLinear(color.rgb), 0.85);
    s.alpha = color.a;
    s.geom = q.CommittedInstanceID() + q.CommittedGeometryIndex();
    s.primitive = q.CommittedPrimitiveIndex();
    return true;
}

float3 offsetOrigin(float3 pos, float3 n) {
    return pos + n * (0.5 + 0.0008 * distance(pos, Eye));
}

float3 lightIrradiance(Light l, float3 pos, float3 n, out float3 dir, out float dist) {
    const float3 d = l.pos - pos;
    const float d2 = dot(d, d);
    dist = sqrt(d2);
    dir = d / max(dist, 1e-3);
    const float r = dist / l.halfDistance;
    float e = saturate(dot(n, dir)) / (1 + r * r);
    if (l.cosCutoff > -1) {
        e *= saturate((dot(-dir, l.dir) - l.cosCutoff) / (1 - l.cosCutoff));
    }
    return l.color * e;
}

// Direct light arriving at a point, as irradiance / pi.
float3 directLight(float3 pos, float3 n, float3 geoN) {
    const float3 origin = offsetOrigin(pos, geoN);
    float3 sum = 0;
    if (any(SunColor > 0)) {
        const float3 d = coneDirection(SunDir, SunAngle, rnd2());
        // Like the game: a low sun grazes the ground, but its shadows are cast from higher up.
        const float nl = dot(n, SunShadeDir);
        const float range = SunRange * (0.3 + 0.7 * rnd());
        if (nl > 0 && dot(geoN, d) > 0 && !occluded(origin, d, range)) {
            sum += SunColor * nl;
        }
    }
    if (LightCount > 0) {
        // Pick one light in proportion to what it would contribute unshadowed.
        float total = 0;
        float3 chosen = 0;
        float chosenWeight = 0;
        float3 chosenDir = 0;
        float chosenDist = 0;
        float chosenRange = 0;
        for (uint i = 0; i < LightCount; ++i) {
            float3 d;
            float dist;
            const float3 e = lightIrradiance(Lights[i], pos, n, d, dist);
            const float w = luma(e);
            total += w;
            if (w > 0 && rnd() * total < w) {
                chosen = e;
                chosenWeight = w;
                chosenDir = d;
                chosenDist = dist;
                chosenRange = Lights[i].shadowRange;
            }
        }
        if (chosenWeight > 0) {
            const float3 d = coneDirection(chosenDir, min(0.3, 8 / max(chosenDist, 1)), rnd2());
            // Stop short of the source: lamps sit inside their own model. A random range fades
            // the shadows of fill lights out instead of cutting them off.
            const float range = chosenRange * (0.3 + 0.7 * rnd());
            if (!occluded(origin, d, clamp(chosenDist - 40, 0.1, range))) {
                sum += chosen * (total / chosenWeight);
            }
        }
    }
    return sum;
}

float3 clampSample(float3 c) {
    if (any(isnan(c)) || any(isinf(c))) {
        return 0;
    }
    return c * min(1, 12.0 / max(luma(c), 1e-4));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    const uint geo = IMG_GEO + (FrameIndex & 1);
    const float depth = InDepth[id.xy];
    rngState = hash(id.x + hash(id.y + hash(FrameIndex)));

    if (depth <= 0) {
        Img[geo][id.xy] = 0;
        Img[IMG_RAW_DIRECT][id.xy] = 0;
        Img[IMG_RAW_INDIRECT][id.xy] = 0;
        return;
    }

    const float2 uv = (id.xy + 0.5) / Size;
    const float3 pos = worldAt(uv, depth);
    const float dist = distance(pos, Eye);
    const float3 view = (pos - Eye) / dist;

    // Geometric normal from whichever neighbours lie closest in depth.
    const int2 p = id.xy;
    const int2 last = int2(Size) - 1;
    const float dl = InDepth[max(p - int2(1, 0), 0)];
    const float dr = InDepth[min(p + int2(1, 0), last)];
    const float du = InDepth[max(p - int2(0, 1), 0)];
    const float dd = InDepth[min(p + int2(0, 1), last)];
    const float2 px = 1.0 / Size;
    const float3 ddx = abs(dl - depth) < abs(dr - depth)
                           ? pos - worldAt(uv - float2(px.x, 0), dl)
                           : worldAt(uv + float2(px.x, 0), dr) - pos;
    const float3 ddy = abs(du - depth) < abs(dd - depth)
                           ? pos - worldAt(uv - float2(0, px.y), du)
                           : worldAt(uv + float2(0, px.y), dd) - pos;
    float3 geoN = normalize(cross(ddy, ddx));
    if (dot(geoN, view) > 0) {
        geoN = -geoN;
    }
    float3 n = InNormal[id.xy].xyz * 2 - 1;
    if (dot(n, n) < 0.25) {
        n = geoN;
    } else {
        n = normalize(mul((float3x3)WorldFromView, n));
        if (dot(n, geoN) < 0) {
            // Two-sided foliage and cloth.
            n = -n;
        }
    }
    Img[geo][id.xy] = float4(n, mul(ProjFromWorld, float4(pos, 1)).w * DEPTH_SCALE);

    if (DebugView == 5 || DebugView == 6 || DebugView >= 8) {
        // What the rays see, to compare against the raster image.
        Surface s;
        float t;
        const bool hit = closestHit(Eye, view, 1e6, true, s, t);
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
    const float3 ambient =
        occluded(pos - view * reach, view, 2 * reach, MASK_ACTOR) ? ActorAmbient : Ambient;

    float3 direct = 0;
    float3 indirect = 0;
    for (uint sampleIndex = 0; sampleIndex < Samples; ++sampleIndex) {
        direct += directLight(pos, n, geoN);

        float3 throughput = 1;
        float3 sum = 0;
        float3 o = offsetOrigin(pos, geoN);
        float3 bn = n;
        float3 bg = geoN;
        for (uint bounce = 0; bounce < Bounces; ++bounce) {
            float3 d = cosineDirection(bn, rnd2());
            if (dot(d, bg) <= 0) {
                d = reflect(d, bg);
            }
            Surface s;
            float t;
            const bool hit = closestHit(o, d, 1e6, false, s, t);
            if (bounce == 0) {
                // The artists' flat ambient level, dimmed where something is close by.
                sum += ambient * (hit ? 1 - exp(-t / 250) : 1);
            }
            if (!hit) {
                sum += throughput * skyRadiance(d);
                break;
            }
            throughput *= s.albedo;
            sum += throughput * directLight(s.pos, s.normal, s.geoNormal);
            if (bounce + 1 == Bounces) {
                // Whatever light deeper bounces would have carried.
                sum += throughput * Ambient;
            }
            o = offsetOrigin(s.pos, s.geoNormal);
            bn = s.normal;
            bg = s.geoNormal;
        }
        indirect += clampSample(sum);
    }
    Img[IMG_RAW_DIRECT][id.xy] = float4(clampSample(direct / Samples), 1);
    Img[IMG_RAW_INDIRECT][id.xy] = float4(indirect / Samples, 1);
}
