// What a surface does with light. Included by paths.hlsli.
//
// Light is kept as the factor that resolve.hlsl multiplies with everything the surface reflects, diffuse and
// mirrored: see reflectance in common.hlsl. For a surface that mirrors nothing that is plain irradiance.

struct Material {
    float roughness;
    float metal;
    float f0;  // mirrored when looking straight at it, unless it is metal. 0 = mirrors nothing at all
};

// Painted metal is darker than the real thing, which mirrors most of the light.
static const float kMetalGain = 1.5;

// What mirrors hardly anything doesn't at flat angles either.
float3 flatAngleColor(float3 color) { return max(saturate(25 * color) - color, 0); }

float3 mirrorColor(Material m, float3 albedo) { return lerp(m.f0, albedo * kMetalGain, m.metal); }

// How much of the light from everywhere a rough mirror reflects: color * x + y (Karis, "Physically Based Shading
// on Mobile").
float2 mirrorShare(float roughness, float nv) {
    const float4 r = roughness * float4(-1, -0.0275, -0.572, 0.022) + float4(1, 0.0425, 1.04, -0.04);
    const float a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return float2(-1.04, 1.04) * a + r.zw;
}

// For reflectance in common.hlsl.
float2 shareOf(Material m, float3 n, float3 view) {
    if (m.f0 <= 0 && m.metal <= 0) {
        return float2(1, 0);
    }
    const float2 share = mirrorShare(m.roughness, saturate(dot(n, -view)));
    return float2(lerp(1, kMetalGain * share.x, m.metal),
        lerp(m.f0, 0, m.metal) * share.x +
            max(share.y, 0) * saturate(25 * max(m.f0, m.metal)));
}

// What light from one direction does to the surface, next to that from everywhere. Widen is for sources that are
// not points: the radius of the light as seen from here. Lights that nobody can see must not glare at flat angles.
float3 response(
    Material m, float3 albedo, float3 share, float3 n, float3 view, float3 l, float widen, bool glares) {
    if (m.f0 <= 0 && m.metal <= 0) {
        return 1;
    }
    const float sharp = max(m.roughness * m.roughness, 0.002);
    const float a = saturate(sharp + 0.5 * widen);
    const float3 h = normalize(l - view);
    const float nh = saturate(dot(n, h));
    const float nv = max(dot(n, -view), 0.05);
    const float nl = max(dot(n, l), 0.05);
    const float d = nh * nh * (a * a - 1) + 1;
    const float shape = sharp * sharp / max(d * d, 1e-7);
    const float k = 0.5 * sharp;
    const float visible = 0.25 / ((nl * (1 - k) + k) * (nv * (1 - k) + k));
    const float3 color = mirrorColor(m, albedo);
    const float3 fresnel =
        glares ? color + flatAngleColor(color) * pow(1 - saturate(dot(-view, h)), 5) : color;
    return (albedo * (1 - m.metal) + fresnel * (shape * visible)) / share;
}

// A direction that the surface mirrors light from, and how much of it over how likely that is (Heitz 2018,
// "Sampling the GGX Distribution of Visible Normals").
float3 mirrorDirection(Material m, float3 albedo, float3 n, float3 view, float2 u, out float3 weight) {
    const float a = max(m.roughness * m.roughness, 0.002);
    const float3 up = abs(n.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 t = normalize(cross(up, n));
    const float3 b = cross(n, t);
    const float3 v = float3(dot(-view, t), dot(-view, b), max(dot(-view, n), 0.05));
    const float3 vh = normalize(float3(a * v.xy, v.z));
    const float len = dot(vh.xy, vh.xy);
    const float3 t1 = len > 1e-7 ? float3(-vh.y, vh.x, 0) / sqrt(len) : float3(1, 0, 0);
    const float3 t2 = cross(vh, t1);
    const float r = sqrt(u.x);
    const float p1 = r * cos(2 * PI * u.y);
    float p2 = r * sin(2 * PI * u.y);
    const float s = 0.5 * (1 + vh.z);
    p2 = (1 - s) * sqrt(saturate(1 - p1 * p1)) + s * p2;
    const float3 nh = p1 * t1 + p2 * t2 + sqrt(saturate(1 - p1 * p1 - p2 * p2)) * vh;
    const float3 h = normalize(float3(a * nh.xy, max(nh.z, 1e-4)));
    const float3 l = reflect(-normalize(v), h);
    const float3 color = mirrorColor(m, albedo);
    const float3 fresnel = color + flatAngleColor(color) * pow(1 - saturate(dot(normalize(v), h)), 5);
    const float nl = max(l.z, 1e-3);
    // Smith's masking for the way out, given that the way in is known to be free.
    const float masked = 2 * nl / (nl + sqrt(a * a + (1 - a * a) * nl * nl));
    weight = l.z > 0 ? fresnel * min(masked, 1) : 0;
    return normalize(t * l.x + b * l.y + n * max(l.z, 0.01));
}

// Dark blotches and cracks in the color of rough surfaces are shade that was painted in, the original's and ours. Full
// sun would light them too. How much more of it they get, and bright spots less: 1 is as painted.
float paintedShade(Geom g, Corner c, Material m) {
    const float soft = Look * smoothstep(0.55, 0.8, m.roughness) * (1 - m.metal);
    if (soft <= 0 || g.texture == ~0u || (g.flags & (GEOM_ALPHA_TEST | GEOM_FADE)) != 0) {
        return 1;
    }
    float2 size;
    Textures[NonUniformResourceIndex(g.texture)].GetDimensions(size.x, size.y);
    const float2 uv = uvOf(g, c);
    const uint wrapS = g.flags >> GEOM_WRAP_SHIFT_S;
    const uint wrapT = g.flags >> GEOM_WRAP_SHIFT_T;
    // Compares with an eighth of the texture around it, which leaves the picture's own layout alone.
    const float coarse = max(log2(max(size.x, size.y)) - 3, 0);
    const float here = luma(toLinear(sampleTexture(g.texture, uv, wrapS, wrapT, max(coarse - 4, 0)).rgb));
    const float around = luma(toLinear(sampleTexture(g.texture, uv, wrapS, wrapT, coarse).rgb));
    // A little under, as lifting the dark spots makes the whole brighter.
    return pow(clamp((around + 0.01) / (here + 0.01), 0.4, 2.5), 0.5 * soft) * lerp(1, 0.86, soft);
}

// From a point to the spot that shows there, see relief.hlsli.
static float2 ReliefUv = 0;

// How steep the relief of a surface is at a point, as a new normal, and what it is made of. pixelSize is how wide a pixel
// is there, slant how much of the surface faces the viewer: at flat angles a pixel covers a long strip of it.
Material materialAt(Geom g, Corner c, Triangle corners, float3 pos, float3 view, float pixelSize, float slant, inout float3 n) {
    Material m;
    const float roughness = (g.surface & 255) / 255.0;
    const bool reflects = Gloss && (g.surface & 255) != 255;
    const float bump = (g.surface >> 16 & 255) / 127.5;
    const float variation = (g.surface >> 24) / 255.0;
    m.roughness = reflects ? roughness : 1;
    // Below 64 it says how much the surface mirrors, from there on how metallic it is.
    const uint mirror = g.surface >> 8 & 255;
    m.metal = reflects && mirror >= 64 ? (mirror - 64) / 191.0 : 0;
    m.f0 = !reflects ? 0 : mirror < 64 ? mirror / 250.0 : 0.04;
    if (g.materialMap == ~0u) {
        m.roughness = max(m.roughness, 0.04);
        return m;
    }

    const ByteAddressBuffer b = Buffers[NonUniformResourceIndex(g.buffer)];
    const float2 uv0 = asfloat(b.Load2(c.index.x * VERTEX_STRIDE + VERTEX_UV));
    const float2 uv1 = asfloat(b.Load2(c.index.y * VERTEX_STRIDE + VERTEX_UV)) - uv0;
    const float2 uv2 = asfloat(b.Load2(c.index.z * VERTEX_STRIDE + VERTEX_UV)) - uv0;
    const float det = uv1.x * uv2.y - uv2.x * uv1.y;
    if (abs(det) < 1e-9) {
        return m;
    }
    const float3 e1 = corners.pos[1] - corners.pos[0];
    const float3 e2 = corners.pos[2] - corners.pos[0];
    // The way the texture runs across and down the surface, per whole texture.
    const float3 across = (e1 * uv2.y - e2 * uv1.y) / det;
    const float3 down = (e2 * uv1.x - e1 * uv2.x) / det;

    float2 size;
    Textures[NonUniformResourceIndex(g.materialMap)].GetDimensions(size.x, size.y);
    const float texel = sqrt(length(across) * length(down) / (size.x * size.y));
    const uint TAPS = 4;
    const float strip = pixelSize / slant;
    const float lod = clamp(log2(max(pixelSize, strip / TAPS) / max(texel, 1e-5)), 0, 10);
    const float3 away = normalize(view - n * dot(n, view) + 1e-5) * strip;
    const float2 stretch = float2(dot(away, across) / max(dot(across, across), 1e-9),
                                  dot(away, down) / max(dot(down, down), 1e-9));
    const float2 uv = uv0 + uv1 * c.bary.y + uv2 * c.bary.z + ReliefUv;
    const uint wrapS = g.flags >> GEOM_WRAP_SHIFT_S & 3;
    const uint wrapT = g.flags >> GEOM_WRAP_SHIFT_T & 3;
    float4 map = 0;
    for (uint i = 0; i < TAPS; ++i) {
        map += sampleTexture(g.materialMap, uv + stretch * ((i + 0.5) / TAPS - 0.5), wrapS, wrapT, lod) / TAPS;
    }
    m.roughness = reflects ? clamp(m.roughness + (map.b - 0.5) * variation, 0.04, 1) : 1;
    m.metal *= map.a;

    float2 slope = map.xy * 2 - 1;
    // On rough ground and rock, grain in full relief breaks sunlight into hard black and white specks, which looks
    // sharpened. The broad shapes stay, the grain mostly goes.
    const float soft = Look * smoothstep(0.45, 0.75, m.roughness) * (1 - m.metal);
    if (soft > 0) {
        const float2 broad = sampleTexture(g.materialMap, uv, wrapS, wrapT, lod + 2.5).xy * 2 - 1;
        // Light that falls nearly level makes every bump stand out, more than the eye would notice outdoors.
        const float level = any(SunColor > 0) ? 1 - smoothstep(0.15, 0.7, abs(dot(n, SunDir))) : 0.3;
        slope = lerp(slope, (broad * 0.75 + (slope - broad) * 0.22) * (1 - 0.6 * level), soft);
    }
    slope *= bump;
    // Where the texture is mirrored, so is its relief.
    slope.x *= wrapS == 2 && frac(uv.x * 0.5) > 0.5 ? -1 : 1;
    slope.y *= wrapT == 2 && frac(uv.y * 0.5) > 0.5 ? -1 : 1;
    if ((g.flags & GEOM_FADE) != 0) {
        const float a = vertexColorOf(g, c).a;
        slope *= (g.flags & GEOM_FADE_INVERSE) != 0 ? 1 - a : a;
    }
    const float3 t = across - n * dot(n, across);
    const float3 d = down - n * dot(n, down);
    const float3 bent = n * sqrt(saturate(1 - dot(slope, slope))) +
                        t * (slope.x / max(length(t), 1e-5)) + d * (slope.y / max(length(d), 1e-5));
    // Never turned away from the viewer.
    n = normalize(bent - view * max(dot(bent, view) + 0.03, 0));
    return m;
}
