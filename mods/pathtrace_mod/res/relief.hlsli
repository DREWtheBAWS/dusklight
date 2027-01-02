// Real depth in stone joints and carvings, from a height map. Included after paths.hlsli.
// relief.hlsl finds how deep below the flat triangle each pixel looks and which spot of the surface shows there.

// Parts of the texture's longer side between the highest and the lowest value, as in tools/redraw_textures.py.
static const float kReliefRange = 0.05;

static const float kDeepest = 9;  // Link is 170 tall

struct Relief {
    Geom g;
    float2 uv;
    float3 n;  // of the triangle, towards the viewer
    // The way the texture runs across and down the surface, per whole texture.
    float3 across;
    float3 down;
    float deepest;
    float lod;
};

bool reliefOf(Geom g, Corner c, Triangle corners, float3 view, float pixelSize, out Relief r) {
    r = (Relief)0;
    if (g.heightMap == ~0u || (g.flags & (GEOM_ALPHA_TEST | GEOM_FADE | GEOM_SELF_LIT)) != 0) {
        return false;
    }
    const ByteAddressBuffer b = Buffers[NonUniformResourceIndex(g.buffer)];
    const float2 uv0 = asfloat(b.Load2(c.index.x * VERTEX_STRIDE + VERTEX_UV));
    const float2 uv1 = asfloat(b.Load2(c.index.y * VERTEX_STRIDE + VERTEX_UV)) - uv0;
    const float2 uv2 = asfloat(b.Load2(c.index.z * VERTEX_STRIDE + VERTEX_UV)) - uv0;
    const float det = uv1.x * uv2.y - uv2.x * uv1.y;
    if (abs(det) < 1e-9) {
        return false;
    }
    const float3 e1 = corners.pos[1] - corners.pos[0];
    const float3 e2 = corners.pos[2] - corners.pos[0];
    r.g = g;
    r.uv = uv0 + uv1 * c.bary.y + uv2 * c.bary.z;
    r.n = normalize(cross(e1, e2));
    r.n = dot(r.n, view) > 0 ? -r.n : r.n;
    r.across = (e1 * uv2.y - e2 * uv1.y) / det;
    r.down = (e2 * uv1.x - e1 * uv2.x) / det;
    float2 size;
    Textures[NonUniformResourceIndex(g.heightMap)].GetDimensions(size.x, size.y);
    const float longest = size.x >= size.y ? length(r.across) : length(r.down);
    r.lod = clamp(log2(pixelSize * max(size.x, size.y) / max(longest, 1e-4)), 0, 8);
    // Nothing to see in the distance, or where it is hardly wider than a pixel.
    r.deepest = ReliefDepth * kReliefRange * longest;
    // Large pictures would be cut absurdly deep.
    r.deepest = kDeepest * (1 - exp(-r.deepest / kDeepest));
    r.deepest *= smoothstep(1.5, 6, r.deepest / pixelSize);
    return r.deepest > 0.1;
}

// How far below the triangle the surface lies.
float below(Relief r, float2 uv) {
    return (1 - sampleTexture(r.g.heightMap, uv, r.g.flags >> GEOM_WRAP_SHIFT_S, r.g.flags >> GEOM_WRAP_SHIFT_T, r.lod).x) *
           r.deepest;
}

float2 uvAlong(Relief r, float3 way) {
    return float2(dot(way, r.across) / max(dot(r.across, r.across), 1e-9),
                  dot(way, r.down) / max(dot(r.down, r.down), 1e-9));
}

// How far along the surface something moves that goes one unit deeper. At flat angles less than it should, or the
// surface would smear.
float3 sideways(float3 dir, float3 n, float flattest) {
    const float straight = dot(dir, n);
    return (dir - n * straight) / max(abs(straight), flattest);
}

// How much sun reaches a point at this depth past the relief around it.
float reliefSun(Relief r, float2 uv, float depth, float3 sun, float shift) {
    const float facing = dot(sun, r.n);
    if (depth <= 0.02 * r.deepest || facing <= 0) {
        return 1;
    }
    static const uint kSteps = 7;
    const float2 way = uvAlong(r, sideways(sun, r.n, 0.2));
    float hidden = 0;
    for (uint i = 0; i < kSteps; ++i) {
        const float up = depth * (i + 0.2 + shift) / (kSteps + 0.5);
        hidden = max(hidden, (depth - up - below(r, uv + way * up)) / (0.12 * r.deepest + 0.5 * up));
    }
    return 1 - saturate(hidden);
}
