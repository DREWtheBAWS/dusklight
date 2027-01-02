#include "common.hlsl"

// Shooting rays into the scene and reading what they hit.

float cloudNoise(float2 p) {
    const float2 i = floor(p);
    float2 f = p - i;
    f = f * f * (3 - 2 * f);
    float4 corners;
    for (uint k = 0; k < 4; ++k) {
        uint2 c = uint2(int2(i) + int2(k & 1, k >> 1));
        uint h = c.x * 0x8da6b343u ^ c.y * 0xd8163841u;
        h = (h ^ h >> 13) * 0x5bd1e995u;
        corners[k] = ((h ^ h >> 15) & 0xffff) / 65535.0;
    }
    return lerp(lerp(corners.x, corners.y, f.x), lerp(corners.z, corners.w, f.x), f.y);
}

// Shadows of clouds that drift over open land. The part of the sun that gets through.
float cloudShade(float3 pos) {
    if (Clouds <= 0) {
        return 1;
    }
    // Where the light comes through the layer of clouds.
    float2 p = pos.xz + SunDir.xz / max(SunDir.y, 0.2) * (9000 - pos.y);
    p = p / 5200 + Time * float2(0.030, 0.014);
    p += 0.35 * (cloudNoise(p.yx * 1.7 + 9) - 0.5);
    const float thick = 0.6 * cloudNoise(p) + 0.28 * cloudNoise(p * 2.3 + 17) + 0.12 * cloudNoise(p * 5.9 + 41);
    return 1 - Clouds * smoothstep(0.46, 0.62, thick);
}

float3 sunAt(float3 pos) { return SunColor * cloudShade(pos); }

float3 skyRadiance(float3 d) {
    const float h = saturate(d.y);
    float3 c = lerp(HorizonColor, SkyColor, pow(h, 0.5));
    // Below the horizon there is ground that was never loaded, not more sky.
    return d.y < 0 ? HorizonColor * lerp(1, 0.25, saturate(-d.y * 4)) : c;
}

// Two-sided foliage and cloth seen from behind. Plants on upright cards have normals pointing up, square
// to the card; those must not flip back and forth.
bool facesAway(float3 n, float3 geoN) { return dot(n, geoN) < -0.25; }

// The triangle under a point, for what the game would show there. Weights are zero when unknown.
struct Triangle {
    float3 pos[3];
    float3 normal[3];
    float3 bary;
};

struct Surface {
    float3 pos;
    float3 normal;
    float3 geoNormal;
    float3 albedo;
    float alpha;
    bool selfLit;
    uint geom;
    uint primitive;
    Triangle corners;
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

float2 uvOf(Geom g, Corner c, uint offset = VERTEX_UV) {
    const ByteAddressBuffer b = Buffers[NonUniformResourceIndex(g.buffer)];
    return asfloat(b.Load2(c.index.x * VERTEX_STRIDE + offset)) * c.bary.x +
           asfloat(b.Load2(c.index.y * VERTEX_STRIDE + offset)) * c.bary.y +
           asfloat(b.Load2(c.index.z * VERTEX_STRIDE + offset)) * c.bary.z;
}

float4 vertexColorOf(Geom g, Corner c) {
    const ByteAddressBuffer b = Buffers[NonUniformResourceIndex(g.buffer)];
    return unpackColor(b.Load(c.index.x * VERTEX_STRIDE + VERTEX_COLOR)) * c.bary.x +
           unpackColor(b.Load(c.index.y * VERTEX_STRIDE + VERTEX_COLOR)) * c.bary.y +
           unpackColor(b.Load(c.index.z * VERTEX_STRIDE + VERTEX_COLOR)) * c.bary.z;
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
    float4 color = unpackColor(g.matColor);
    if (g.flags & GEOM_VERTEX_COLOR) {
        color = vertexColorOf(g, c);
    }
    if (g.texture != ~0u) {
        color *= sampleTexture(g.texture, uvOf(g, c), g.flags >> GEOM_WRAP_SHIFT_S,
            g.flags >> GEOM_WRAP_SHIFT_T, lod);
    }
    return color;
}

// The color of the whole material.
float4 materialColor(Geom g, Corner c, float lod) {
    float4 color = baseColor(g, c, lod);
    color.rgb *= g.tint.rgb;
    if ((g.flags & GEOM_FADE) != 0 && g.fadeTexture != ~0u) {
        const float4 vertex = vertexColorOf(g, c);
        const float2 uv = uvOf(g, c, (g.flags & GEOM_FADE_UV2) != 0 ? VERTEX_UV2 : VERTEX_UV);
        float3 second =
            sampleTexture(g.fadeTexture,
                float2(dot(g.fadeMatrix.xy, uv), dot(g.fadeMatrix.zw, uv)) + g.fadeOffset,
                g.flags >> GEOM_FADE_WRAP_SHIFT_S, g.flags >> GEOM_FADE_WRAP_SHIFT_T, lod).rgb;
        second *= g.fadeTint *
                  ((g.flags & GEOM_VERTEX_COLOR) != 0 ? vertex.rgb : unpackColor(g.matColor).rgb);
        const float part = (g.flags & GEOM_FADE_INVERSE) != 0 ? vertex.a : 1 - vertex.a;
        color.rgb = lerp(color.rgb, second, part);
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
#define MASK_PAINT 8  // layers blended onto a solid surface, like a path on grass
#define MASK_ROOM 16  // everything solid that isn't MASK_ACTOR

bool occluded(float3 origin, float3 dir, float maxT, uint mask = MASK_ALL, float minT = 0.05) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = minT;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(Scene, 0, mask, ray);
    return proceed(q, false);
}

// The way from a point on an object back to where that point was in the last frame.
float3 motionOf(Geom g, uint instance, uint primitive, float2 bary) {
    const Motion m = Motions[instance];
    if (m.kind == MOTION_NONE) {
        return 0;
    }
    const Corner c = cornerOf(g, primitive, bary);
    float3 sum = 0;
    [unroll]
    for (uint i = 0; i < 3; ++i) {
        float3 change;
        if (m.kind == MOTION_SKINNED) {
            const uint offset = c.index[i] * 16;
            change = asfloat(LastSkinned.Load3(m.skinOffset + offset)) -
                     asfloat(Skinned.Load3(g.skinOffset + offset));
        } else {
            const float4 p = float4(
                asfloat(Buffers[NonUniformResourceIndex(g.buffer)].Load3(c.index[i] * VERTEX_STRIDE)), 1);
            change = float3(dot(m.change[0], p), dot(m.change[1], p), dot(m.change[2], p));
        }
        sum += change * c.bary[i];
    }
    return sum;
}

template<uint Flags>
void cornersOf(RayQuery<Flags> q, Geom g, Corner c, out Triangle corners) {
    [unroll]
    for (uint i = 0; i < 3; ++i) {
        if (g.skinOffset != ~0u) {
            const uint4 v = Skinned.Load4(g.skinOffset + c.index[i] * 16);
            corners.pos[i] = asfloat(v.xyz);
            corners.normal[i] = unpackNormal(v.w);
        } else {
            const uint4 v = Buffers[NonUniformResourceIndex(g.buffer)].Load4(c.index[i] * VERTEX_STRIDE);
            corners.pos[i] = mul(q.CommittedObjectToWorld3x4(), float4(asfloat(v.xyz), 1));
            corners.normal[i] = mul((float3x3)q.CommittedObjectToWorld3x4(), unpackNormal(v.w));
        }
    }
    corners.bary = c.bary;
}

// Whether an object lies on the ray, the first surface found (geom, primitive and corners only) and where it came
// from.
bool objectAt(float3 origin, float3 dir, float maxT, out Surface s, out float3 motion) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.05;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(Scene, 0, MASK_ACTOR, ray);
    const bool hit = proceed(q, false);
    s = (Surface)0;
    motion = 0;
    if (hit) {
        s.geom = q.CommittedInstanceID() + q.CommittedGeometryIndex();
        s.primitive = q.CommittedPrimitiveIndex();
        const Geom g = Geoms[s.geom];
        cornersOf(q, g, cornerOf(g, s.primitive, q.CommittedTriangleBarycentrics()), s.corners);
        motion = motionOf(g, q.CommittedInstanceIndex(), q.CommittedPrimitiveIndex(),
            q.CommittedTriangleBarycentrics());
    }
    return hit;
}

// Blends the painted layer on a solid surface into its color, if there is one.
void applyPaint(float3 pos, float3 n, float lod, inout float3 albedo) {
    RayDesc ray;
    ray.Origin = pos + n * 12;
    ray.Direction = -n;
    ray.TMin = 0;
    ray.TMax = 16;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(Scene, 0, MASK_PAINT, ray);
    if (!proceed(q, false)) {
        return;
    }
    const Geom g = Geoms[q.CommittedInstanceID() + q.CommittedGeometryIndex()];
    const Corner c = cornerOf(g, q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics());
    const float4 color = saturate(materialColor(g, c, lod) * float4(1, 1, 1, g.tint.a));
    albedo = toLinear(lerp(toGamma(albedo), color.rgb, color.a));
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
    cornersOf(q, g, c, s.corners);
    const float3 p[3] = s.corners.pos;
    const float3 n[3] = s.corners.normal;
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
    const float lod = clamp(log2(max(t, 1) * 0.01) + 2, 0, 8);
    const float4 color = materialColor(g, c, lod);
    s.albedo = toLinear(color.rgb);
    if (HasPaint && mask == MASK_ALL && (!asRaster || DebugView == 5)) {
        applyPaint(s.pos, s.geoNormal, lod, s.albedo);
    }
    s.albedo = min(s.albedo, 0.85);
    s.alpha = color.a;
    s.selfLit = (g.flags & GEOM_SELF_LIT) != 0;
    s.geom = q.CommittedInstanceID() + q.CommittedGeometryIndex();
    s.primitive = q.CommittedPrimitiveIndex();
    return true;
}

float3 offsetOrigin(float3 pos, float3 n) {
    return pos + n * (0.5 + 0.0008 * distance(pos, Eye));
}

// What a window lets through at a place, spread over blur units.
float3 throughWindow(Light l, float2 at, float blur) {
    const float2 uv = l.uv + l.uvAcross * at.x + l.uvDown * at.y;
    float2 size;
    Textures[NonUniformResourceIndex(l.texture)].GetDimensions(size.x, size.y);
    const float perTexel = max(length(l.uvAcross * size), length(l.uvDown * size));
    const float4 seen = sampleTexture(l.texture, uv, l.wrap, l.wrap >> 2, clamp(log2(max(blur * perTexel, 1)), 0, 6));
    // Within one picture, as its edges say where the wall starts.
    const float2 whole = float2((l.wrap & 3) == 0 ? saturate(uv.x) : frac(uv.x),
                                (l.wrap >> 2 & 3) == 0 ? saturate(uv.y) : frac(uv.y));
    const bool2 back = bool2((l.wrap & 3) == 2 && frac(uv.x * 0.5) >= 0.5, (l.wrap >> 2 & 3) == 2 && frac(uv.y * 0.5) >= 0.5);
    const float2 in1 = float2(back.x ? 1 - whole.x : whole.x, back.y ? 1 - whole.y : whole.y);
    const float2 soft = max(blur * float2(length(float2(l.uvAcross.x, l.uvDown.x)), length(float2(l.uvAcross.y, l.uvDown.y))),
                            0.004);
    const float2 low = select(l.pane.xy <= 0, 1.0, saturate((in1 - l.pane.xy) / soft + 0.5));
    const float2 high = select(l.pane.zw >= 1, 1.0, saturate((l.pane.zw - in1) / soft + 0.5));
    return (1 - seen.a + seen.a * l.glass * toLinear(seen.rgb)) * (low.x * low.y * high.x * high.y);
}

// Towards the light from a point, without a surface there.
float3 wayToLight(Light l, float3 pos) { return l.halfWidth > 0 ? -l.dir : normalize(l.pos - pos); }

// How far apart the rays to a light are.
float spreadOf(Light l, float dist) { return l.halfWidth > 0 ? 0.015 : min(0.3, 8 / max(dist, 1)); }

float3 windowIrradiance(Light l, float3 pos, float3 n, out float3 dir, out float dist) {
    dir = -l.dir;
    const float3 plane = cross(l.across, l.down);
    dist = dot(pos - l.pos, plane) / dot(l.dir, plane);
    const float facing = dot(n, dir);
    if (dist <= 1 || facing <= 0) {
        dist = max(dist, 1);
        return 0;
    }
    const float3 from = pos - l.dir * dist - l.pos;
    const float2 at = float2(dot(from, l.across), dot(from, l.down));
    const float blur = 2 + 0.03 * dist;
    const float2 inside = saturate((float2(l.halfWidth, l.halfHeight) - abs(at)) / blur + 0.5);
    if (inside.x * inside.y <= 0) {
        return 0;
    }
    const float r = dist / l.halfDistance;
    return l.color * throughWindow(l, at, blur) * (inside.x * inside.y * facing / (1 + r * r));
}

float3 lightIrradiance(Light l, float3 pos, float3 n, out float3 dir, out float dist) {
    if (l.halfWidth > 0) {
        return windowIrradiance(l, pos, n, dir, dist);
    }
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

// Invisible lights are there for the characters. Walls and floors get less of them where the game's artists meant that.
float roomShare(uint index) { return Lights[index].shadowRange < 1e5 ? RoomFill : 1; }

// The game lights rooms at triangle corners only, often meters apart. Lamps placed between them
// hardly show on screen, however strong they are, so keeps their light near what the corners get.
// Lights with a visible source are left alone. Returns irradiance like lightIrradiance.
float3 lampIrradiance(Light l, float3 pos, float3 n, Triangle corners, out float3 dir, out float dist) {
    const float3 light = lightIrradiance(l, pos, n, dir, dist);
    const float level = luma(light);
    if (level <= 0 || l.shadowRange >= 1e5 || !any(corners.bary > 0)) {
        return light;
    }
    float known = 0;
    [unroll]
    for (uint i = 0; i < 3; ++i) {
        // Plants have no normals of their own.
        float3 cn = corners.normal[i];
        cn = dot(cn, cn) < 0.25 ? n : dot(cn, n) < 0 ? -cn : cn;
        float3 d;
        float r;
        const float at = luma(lightIrradiance(l, corners.pos[i], cn, d, r));
        // Blended as display brightness.
        known += corners.bary[i] * pow(at, 1 / 2.2);
    }
    known = pow(known, 2.2) + 0.02;
    const float headroom = 0.5 * known;
    const float over = level - known;
    const float kept = over <= 0 ? 1 : (known + headroom * (1 - exp(-over / headroom))) / level;
    return light * lerp(kept, 1, 0.2 * Realism);
}

// Levels off what is left of the glare right next to lamps. Returns a factor.
float lampShoulder(float level) {
    const float knee = 0.5;
    const float excess = 0.8;
    const float over = level - knee;
    return over <= 0 ? 1 : lerp((knee + excess * (1 - exp(-over / excess))) / level, 1, 0.6 * Realism);
}
