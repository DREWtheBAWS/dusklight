#include "common.hlsl"

// Shooting rays into the scene and reading what they hit.

float3 skyRadiance(float3 d) {
    const float h = saturate(d.y);
    float3 c = lerp(HorizonColor, SkyColor, pow(h, 0.5));
    // Below the horizon there is ground that was never loaded, not more sky.
    return d.y < 0 ? HorizonColor * lerp(1, 0.25, saturate(-d.y * 4)) : c;
}

// Two-sided foliage and cloth seen from behind. Plants on upright cards have normals pointing up, square
// to the card; those must not flip back and forth.
bool facesAway(float3 n, float3 geoN) { return dot(n, geoN) < -0.25; }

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

float2 uvOf(Geom g, Corner c) {
    const ByteAddressBuffer b = Buffers[NonUniformResourceIndex(g.buffer)];
    return asfloat(b.Load2(c.index.x * 32 + 16)) * c.bary.x +
           asfloat(b.Load2(c.index.y * 32 + 16)) * c.bary.y +
           asfloat(b.Load2(c.index.z * 32 + 16)) * c.bary.z;
}

float4 sampleTexture(uint slot, float2 uv, uint wrapS, uint wrapT, float lod) {
    const Texture2D<float4> texture = Textures[NonUniformResourceIndex(slot)];
    float2 size;
    texture.GetDimensions(size.x, size.y);
    const float2 texel = min(exp2(lod) / size, 1);
    uv.x = wrapCoord(uv.x, wrapS & 3, texel.x);
    uv.y = wrapCoord(uv.y, wrapT & 3, texel.y);
    return texture.SampleLevel(LinearWrap, uv, lod);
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
        color *= sampleTexture(g.texture, uvOf(g, c), g.flags >> GEOM_WRAP_SHIFT_S,
            g.flags >> GEOM_WRAP_SHIFT_T, lod);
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
    if ((g.flags & GEOM_ALPHA_TEST) == 0) {
        return true;
    }
    const Corner c = cornerOf(g, primitive, bary);
    const float alpha = g.alphaTexture != ~0u
                            ? sampleTexture(g.alphaTexture, uvOf(g, c),
                                  g.flags >> GEOM_ALPHA_WRAP_SHIFT_S,
                                  g.flags >> GEOM_ALPHA_WRAP_SHIFT_T, 0).a
                            : baseColor(g, c, 0).a;
    return alpha * 255.0 >= max(g.alphaRef, 1);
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
#define MASK_WATER 4  // water surfaces, which no other ray sees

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

// Whether an object lies on the ray, and the flags of the surface found.
bool objectAt(float3 origin, float3 dir, float maxT, out uint flags) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.05;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(Scene, 0, MASK_ACTOR, ray);
    const bool hit = proceed(q, false);
    flags = hit ? Geoms[q.CommittedInstanceID() + q.CommittedGeometryIndex()].flags : 0;
    return hit;
}

bool closestHit(float3 origin, float3 dir, float maxT, bool asRaster, uint mask, out Surface s,
    out float t) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.05;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(Scene, asRaster ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE, mask, ray);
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
    if (facesAway(s.normal, s.geoNormal)) {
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
    const float c = max(dot(-dir, l.dir), 0);
    const float fade = saturate(l.cone.x + (l.cone.y + l.cone.z * c) * c) / (1 + r * r);
    // The game fades display brightness, which takes the same power as its colors to become light.
    return l.color * (saturate(dot(n, dir)) * pow(fade, 2.2));
}
