// Strands of fur, grown from the skin of animated models. Each is a ribbon that faces the viewer. Drawn with the
// surface color only, like everything the game draws: the light is traced afterwards.

struct Frame {
    projFromWorld: mat4x4f,
    viewFromWorld: mat3x4f,  // rows
    eye: vec3f,
    pixel: f32,  // how wide a pixel is at distance 1
    length: f32,
    width: f32,
    lie: f32,
    droop: f32,
    dark: f32,
    bright: f32,
    count: f32,
    time: f32,
}

struct Point {
    pos: vec3f,
    mtx: u32,
    normal: vec3f,
    pad0: f32,
    comb: vec3f,
    pad1: f32,
}

struct Strand {
    corners: vec3u,
    place: u32,  // two weights, length, and a random number, 8 bits each
    color: u32,
    lean: u32,  // sideways and up, 16 bits each
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> points: array<Point>;
@group(0) @binding(2) var<storage, read> strands: array<Strand>;
@group(0) @binding(3) var<storage, read> matrices: array<mat3x4f>;

struct Varying {
    @builtin(position) clip: vec4f,
    @location(0) color: vec3f,
    @location(1) skin: vec3f,
    @location(2) across: vec3f,
    @location(3) facing: vec3f,
    @location(4) u: f32,
}

const SEGMENTS = 4u;

@vertex
fn vs_main(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Varying {
    var out: Varying;
    out.clip = vec4f(0.0, 0.0, -1.0, 1.0);
    let s = strands[instance];
    let place = unpack4x8unorm(s.place);
    let weights = vec3f(1.0 - place.x - place.y, place.x, place.y);

    var root = vec3f(0.0);
    var normal = vec3f(0.0);
    var comb = vec3f(0.0);
    for (var i = 0u; i < 3u; i++) {
        let p = points[s.corners[i]];
        let m = matrices[p.mtx];
        root += weights[i] * (vec4f(p.pos, 1.0) * m);
        normal += weights[i] * (vec4f(p.normal, 0.0) * m);
        comb += weights[i] * (vec4f(p.comb, 0.0) * m);
    }
    normal = normalize(normal + vec3f(0.0, 1e-6, 0.0));
    let scale = clamp(length(comb), 0.1, 10.0);
    comb = comb - normal * dot(comb, normal);
    comb = comb / max(length(comb), 1e-4);

    let toEye = frame.eye - root;
    let distance = length(toEye);
    if (dot(normal, toEye) < -0.45 * distance) {
        return out;
    }

    // Far away fewer and wider strands cover as much, and none gets thinner than a pixel.
    let share = clamp(frame.width * scale / (frame.pixel * distance * 1.1), 0.04, 1.0);
    let rank = f32(instance) / frame.count;
    let stays = 1.0 - smoothstep(0.85 * share, share, rank);
    if (share < 1.0 && stays <= 0.0) {
        return out;
    }
    let size = select(1.0, stays, share < 1.0);
    let width = frame.width * scale / share;

    let lean = unpack2x16snorm(s.lean) * 2.0;
    let side = cross(normal, comb);
    let length_ = frame.length * scale * place.z * size * 2.0;
    let up = max(1.0 - frame.lie + lean.y * 0.5, 0.08);
    let start = normalize(normal * (up + 0.25) + comb * frame.lie * 0.7 + side * lean.x * 0.6);
    let end = normalize(normal * up * 0.7 + comb * max(frame.lie, 0.15) + side * lean.x);
    let hang = vec3f(0.0, -frame.droop, 0.0) * (1.0 + 0.3 * dot(normal, vec3f(0.0, 1.0, 0.0)));

    let t = f32(index / 2u) / f32(SEGMENTS);
    let at = root + length_ * (start * t + (end - start) * 0.5 * t * t + hang * t * t);
    let along = normalize(start + (end - start) * t + 2.0 * hang * t);
    let view = normalize(frame.eye - at);
    let across = normalize(cross(along, view) + vec3f(1e-6, 0.0, 0.0));
    let u = f32(index & 1u) * 2.0 - 1.0;
    let half = 0.5 * width * (1.0 - 0.85 * t * t);
    out.clip = frame.projFromWorld * vec4f(at + across * u * half, 1.0);

    // Light hardly gets down to the skin.
    // Strands that would be thinner than a pixel show their average, or they
    // flicker.
    let plain = 0.75 * smoothstep(0.9, 0.3, share);
    let low = mix(1.0, frame.dark, min(place.z * 2.0, 1.0));
    let depth = mix(mix(low, 1.0, pow(t, 0.8)), 0.45 + 0.55 * low, plain);
    let shade = depth * (1.0 + 0.44 * (place.w - 0.5) * (1.0 - plain)) * frame.bright;
    out.color = unpack4x8unorm(s.color).rgb * shade;
    out.skin = normal;
    out.across = across;
    out.facing = cross(across, along);
    if (dot(out.facing, view) < 0.0) {
        out.facing = -out.facing;
    }
    out.u = u;
    return out;
}

struct Targets {
    @location(0) color: vec4f,
    @location(1) normal: vec4f,
}

@fragment
fn fs_main(in: Varying) -> Targets {
    let round = normalize(in.facing + 0.6 * in.across * in.u);
    let n = normalize(in.skin * 0.65 + round * 0.55);
    let v = vec4f(n, 0.0) * frame.viewFromWorld;
    // The alpha says that this is fur, see isFurPixel in common.hlsl.
    return Targets(vec4f(in.color, 1.0), vec4f(normalize(v) * 0.5 + 0.5, 2.0 / 3.0));
}
