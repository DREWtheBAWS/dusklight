@group(0) @binding(0) var lit: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let color = textureLoad(lit, vec2u(pos.xy), 0);
    if (color.a < 0.5) {
        discard;
    }
    return vec4f(color.rgb, 1.0);
}

@fragment
fn fs_blend(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return textureLoad(lit, vec2u(pos.xy), 0);
}
