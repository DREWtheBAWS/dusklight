// The clouds of clouds.hlsl over the game's sky, before the land is drawn.

struct Sky {
    world_from_proj: mat4x4f,
    eye: vec4f,
};
@group(0) @binding(0) var<uniform> sky: Sky;
@group(0) @binding(1) var clouds: texture_2d<f32>;

struct Vertex {
    @builtin(position) pos: vec4f,
    @location(0) at: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> Vertex {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
    return Vertex(vec4f(uv, 0.0, 1.0), uv);
}

fn texel(x: i32, y: i32) -> vec4f {
    let size = vec2i(textureDimensions(clouds));
    return textureLoad(clouds, vec2i((x + size.x) % size.x, clamp(y, 0, size.y - 1)), 0);
}

// Smoother than plain blending between four pixels, which shows them when they are larger than those of the screen.
fn weights(f: f32) -> vec4f {
    let g = 1.0 - f;
    return vec4f(g * g * g, 4.0 - 6.0 * f * f + 3.0 * f * f * f, 4.0 - 6.0 * g * g + 3.0 * g * g * g, f * f * f) / 6.0;
}

@fragment
fn fs_main(in: Vertex) -> @location(0) vec4f {
    let far = sky.world_from_proj * vec4f(in.at, 1e-5, 1.0);
    let d = normalize(far.xyz / far.w - sky.eye.xyz);
    if (d.y <= 0.0) {
        discard;
    }
    let uv = vec2f(atan2(d.x, d.z) / 6.2831853 + 0.5, sqrt(clamp(asin(min(d.y, 1.0)) / 1.5707963, 0.0, 1.0)));
    let at = uv * vec2f(textureDimensions(clouds)) - 0.5;
    let base = vec2i(floor(at));
    let f = at - floor(at);
    let wx = weights(f.x);
    let wy = weights(f.y);
    var c = vec4f(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            c += texel(base.x + x - 1, base.y + y - 1) * (wx[x] * wy[y]);
        }
    }
    let cover = clamp(c.a, 0.0, 1.0);
    if (cover < 0.002) {
        discard;
    }
    let light = c.rgb / cover;
    // Bright edges keep some of their color on the way to white.
    let level = max(dot(light, vec3f(0.2126, 0.7152, 0.0722)), 1e-4);
    let shown = 1.0 - exp(-1.15 * level);
    let each = 1.0 - exp(-1.15 * light);
    let color = mix(each, min(light * (shown / level), vec3f(1.0)), 0.5);
    return vec4f(pow(color, vec3f(1.0 / 2.2)), cover);
}
