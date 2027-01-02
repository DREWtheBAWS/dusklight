// Blades of grass, see lawn.cpp. Each is a narrow curved ribbon. Drawn with the surface color only, like everything
// the game draws: the light is traced afterwards.

struct Frame {
    projFromWorld: mat4x4f,
    viewFromWorld: mat3x4f,  // rows
    eye: vec3f,
    pixel: f32,  // how wide a pixel is at distance 1
    time: f32,
    sway: f32,
    wild: f32,
    far: f32,
    tip: vec3f,
    movers: f32,
    mover: array<vec4f, 32>,  // feet and radius, speed and height
}

struct Blade {
    pos: vec3f,
    normal: u32,  // x and z of the ground's
    color: u32,
    size: u32,    // height and width, in 128ths
    random: u32,  // which way it leans, how far, brightness, when it sways
    rank: f32,    // 0 to 1: the higher ones are left out far away
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> blades: array<Blade>;

struct Varying {
    @builtin(position) clip: vec4f,
    @location(0) color: vec3f,
    @location(1) ground: vec3f,
    @location(2) across: vec3f,
    @location(3) facing: vec3f,
    @location(4) u: f32,
}

const SEGMENTS = 3.0;

// Gusts that run over the land.
fn wind(p: vec2f, when: f32) -> vec2f {
    let t = frame.time;
    let way = vec2f(0.86, 0.51);
    let along = dot(p, way);
    let beside = dot(p, vec2f(-way.y, way.x));
    let gust = 0.5 + 0.5 * sin(along * 0.0042 - t * 1.35 + 1.1 * sin(beside * 0.0031 + t * 0.21));
    let ripple = sin(along * 0.021 - t * 3.1 + 0.9 * sin(beside * 0.017)) * 0.5;
    let own = sin(t * 2.6 + when * 6.28) * 0.3;
    return way * (0.15 + gust * gust * (0.75 + 0.45 * ripple) + 0.12 * own) +
        vec2f(-way.y, way.x) * (0.14 * own + 0.1 * ripple);
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Varying {
    var out: Varying;
    out.clip = vec4f(0.0, 0.0, -1.0, 1.0);
    let b = blades[instance];
    let toEye = frame.eye - b.pos;
    let distance = length(toEye);
    if (distance > frame.far) {
        return out;
    }
    let size = unpack2x16unorm(b.size) * 128.0;
    // Far away fewer and wider ones cover as much, and none gets thinner than a pixel.
    let share = clamp(size.y / (frame.pixel * distance * 1.25), 0.05, 1.0);
    let stays = select(1.0, 1.0 - smoothstep(0.8 * share, share, b.rank), share < 1.0);
    if (stays <= 0.0) {
        return out;
    }
    let random = unpack4x8unorm(b.random);
    let sideways = unpack2x16snorm(b.normal);
    let ground = vec3f(sideways.x, sqrt(max(1.0 - dot(sideways, sideways), 0.05)), sideways.y);
    // Grows up, a little the way the ground faces.
    let up = normalize(ground + vec3f(0.0, 1.5, 0.0));

    let angle = random.x * 6.2832;
    let side = vec3f(cos(angle), 0.0, sin(angle));
    var bend = side * (0.1 + 0.75 * random.y * random.y) * frame.wild;
    let blown = wind(b.pos.xz, random.w) * frame.sway * 0.75;
    bend += vec3f(blown.x, 0.0, blown.y);

    // Out of the way of whoever walks here.
    var pressed = 0.0;
    for (var i = 0u; i < u32(frame.movers); i++) {
        let who = frame.mover[2u * i];
        let speed = frame.mover[2u * i + 1u];
        let d = b.pos - who.xyz;
        if (d.y > speed.w || d.y < -60.0) {
            continue;
        }
        let r = length(d.xz);
        let push = smoothstep(1.45 * who.w, 0.35 * who.w, r) * smoothstep(-60.0, -15.0, d.y);
        bend += vec3f(d.x, 0.0, d.z) / max(r, 1.0) * push * 1.5;
        pressed = max(pressed, push);
    }
    let strength = length(bend);
    bend *= min(1.0, 1.7 / max(strength, 1e-3));

    let fade = 1.0 - smoothstep(0.65 * frame.far, frame.far, distance);
    let height = size.x * stays * (0.25 + 0.75 * fade) * (1.0 - 0.35 * pressed);
    let t = f32(index / 2u) / SEGMENTS;
    // A curve of about the same length however far it bends.
    let lean = min(strength, 1.7);
    let rise = 1.0 / sqrt(1.0 + 0.9 * lean * lean);
    let at = b.pos + height * (up * (t * (1.0 - (1.0 - rise) * t)) + bend * rise * t * t);
    let along = normalize(up * (1.0 - 2.0 * (1.0 - rise) * t) + bend * rise * 2.0 * t + vec3f(0.0, 1e-4, 0.0));
    let view = normalize(frame.eye - at);
    let broad = normalize(cross(along, view) + vec3f(1e-5, 0.0, 0.0));
    // Flat, but never seen from the edge only.
    var own = normalize(cross(along, side) + vec3f(0.0, 0.0, 1e-5));
    own = select(own, -own, dot(own, broad) < 0.0);
    let across = normalize(own * 0.5 + broad);

    let u = f32(index & 1u) * 2.0 - 1.0;
    let half = 0.5 * size.y / share * (1.0 - 0.92 * pow(t, 1.6));
    out.clip = frame.projFromWorld * vec4f(at + across * u * half, 1.0);

    // Hardly any light gets down between them. Their average is the color of the ground, which the far ones show.
    let plain = smoothstep(0.7, 0.25, share);
    let depth = mix(mix(0.5, 1.5, pow(t, 0.8)), 1.0, 0.65 * plain);
    let shade = depth * (1.0 + 0.5 * (random.z - 0.5) * (1.0 - 0.7 * plain));
    out.color = unpack4x8unorm(b.color).rgb * shade * mix(vec3f(1.0), frame.tip, t);
    out.ground = ground;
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
    let round = normalize(in.facing + 0.5 * in.across * in.u);
    let n = normalize(in.ground * 0.75 + round * 0.4);
    let v = vec4f(n, 0.0) * frame.viewFromWorld;
    // Both alphas together say that this is grass, see isGrassPixel in common.hlsl.
    return Targets(vec4f(in.color, 0.0), vec4f(normalize(v) * 0.5 + 0.5, 2.0 / 3.0));
}
