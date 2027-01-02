#include "scene.hlsli"
#include "mist.hlsli"

// Ground fog that gets out of the way of whatever walks through it: a flat fluid on a grid around the player. Each cell
// of IMG_MIST holds speed (units per second), how much fog there is and pressure. IMG_GROUND holds how high the ground
// is there, whether that is known, and the level fog lies from: the ground without small things on it, like steps.
// PassA = which of the two images to read, the other one gets written. PassB = a step:
//   0 finds the ground, moves everything along and adds what pushes it
//   1 evens out the pressure, repeated
//   2 takes the pressure off the speed, which leaves only flow that turns: curls

float4 cellAt(int2 cell) {
    return inWindow(cell, MistCell) ? Img[IMG_MIST + PassA][texelOf(cell)] : 0;
}

float4 flowAt(float2 world) {
    const float2 at = world / kCell - 0.5;
    const int2 base = int2(floor(at));
    const float2 f = at - base;
    return lerp(lerp(cellAt(base), cellAt(base + int2(1, 0)), f.x),
        lerp(cellAt(base + int2(0, 1)), cellAt(base + int2(1, 1)), f.x), f.y);
}

float turning(int2 cell) {
    return cellAt(cell + int2(1, 0)).y - cellAt(cell - int2(1, 0)).y - cellAt(cell + int2(0, 1)).x +
           cellAt(cell - int2(0, 1)).x;
}

void findGround(int2 cell, bool fresh) {
    // Close to the player from the height they stand at, farther out step by step from the ground before.
    const float2 from = MistCenter.xz / kCell - cell;
    float start = MistCenter.y;
    if (dot(from, from) > 900) {
        const int2 nearer = cell + int2(round(normalize(from) * 8));
        const float2 known = Img[IMG_GROUND][texelOf(nearer)].xy;
        if (known.y > 0 && known.x > kNoGround) {
            start = known.x;
        }
    }
    Surface s;
    float t;
    const float3 top = float3((cell.x + 0.5) * kCell, start + 110, (cell.y + 0.5) * kCell);
    const bool found =
        closestHit(top, normalize(float3(0.002, -1, 0.001)), 1500, false, MASK_ROOM | MASK_WATER, s, t);
    const float ground = found ? top.y - t : kNoGround;
    // Spreads from cell to cell, a little every time.
    const float before = fresh ? ground : Img[IMG_GROUND][texelOf(cell)].z;
    float sum = 0;
    for (uint i = 0; i < 4; ++i) {
        const int2 side = i == 0 ? int2(4, 0) : i == 1 ? int2(-4, 0) : i == 2 ? int2(0, 4) : int2(0, -4);
        const float3 next = inWindow(cell + side, MistCell) ? Img[IMG_GROUND][texelOf(cell + side)].xyz : 0;
        // Not over cliffs.
        sum += next.y > 0 && abs(next.z - ground) < 150 ? next.z : ground;
    }
    const float level = abs(before - ground) < 150 ? lerp(before, lerp(sum / 4, ground, 0.06), 0.8) : ground;
    Img[IMG_GROUND][texelOf(cell)] = float4(ground, 1, level, 0);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const int2 corner = MistCell - kCells / 2;
    const int2 cell = corner + ((int2(id.xy) - corner) & (kCells - 1));
    const uint target = IMG_MIST + (PassA ^ 1);

    if (PassB == 1) {
        float4 here = cellAt(cell);
        const float4 e = cellAt(cell + int2(1, 0));
        const float4 w = cellAt(cell - int2(1, 0));
        const float4 n = cellAt(cell + int2(0, 1));
        const float4 s = cellAt(cell - int2(0, 1));
        here.w = 0.25 * (e.w + w.w + n.w + s.w - 0.5 * (e.x - w.x + n.y - s.y));
        Img[target][id.xy] = here;
        return;
    }
    if (PassB == 2) {
        float4 here = cellAt(cell);
        here.x -= 0.5 * (cellAt(cell + int2(1, 0)).w - cellAt(cell - int2(1, 0)).w);
        here.y -= 0.5 * (cellAt(cell + int2(0, 1)).w - cellAt(cell - int2(0, 1)).w);
        Img[target][id.xy] = here;
        return;
    }

    const float2 world = (cell + 0.5) * kCell;
    const bool fresh = !inWindow(cell, MistCellBefore);
    if (fresh) {
        Img[IMG_GROUND][id.xy] = 0;
    }
    if (fresh || ((id.x + 2 * id.y + FrameIndex) & 3) == 0) {
        findGround(cell, fresh);
    }
    const float calm = mistPattern(world);
    if (fresh) {
        Img[target][id.xy] = float4(0, 0, calm, 0);
        return;
    }

    const float4 here = cellAt(cell);
    float4 moved = flowAt(world - here.xy * MistStep);
    moved.w = here.w;
    // Slows down, and fills up again.
    moved.xy *= exp(-MistStep * 0.6);
    moved.z = lerp(calm, moved.z, exp(-MistStep * 0.15));
    // Keeps small curls alive, which a grid would smooth away.
    const float2 slope = float2(abs(turning(cell + int2(1, 0))) - abs(turning(cell - int2(1, 0))),
        abs(turning(cell + int2(0, 1))) - abs(turning(cell - int2(0, 1))));
    const float2 uphill = slope / (length(slope) + 1);
    moved.xy += float2(uphill.y, -uphill.x) * turning(cell) * (7 * MistStep);

    const float ground = Img[IMG_GROUND][id.xy].x;
    for (uint i = 0; i < MistMovers; ++i) {
        const float4 at = Movers[2 * i];            // feet, radius
        const float4 speed = Movers[2 * i + 1];     // and height
        if (at.y > ground + MistHeight || at.y + speed.w < ground - 20) {
            continue;
        }
        const float2 d = world - at.xz;
        const float r = length(d);
        const float push = smoothstep(1.7 * at.w, 0.6 * at.w, r);
        if (push <= 0) {
            continue;
        }
        const float fast = min(length(speed.xyz), 1500);
        // Taken along, and shoved to the sides.
        // Steps to the left and right make it swirl.
        const float sway = sin(Time * 8 + i * 2.1) * 0.55;
        const float2 wanted = speed.xz * 0.75 + speed.zx * float2(-sway, sway) + d / max(r, 1) * (0.4 * fast);
        moved.xy = lerp(moved.xy, wanted, push * saturate(MistStep * 25) * saturate(fast / 60));
        moved.z *= 1 - push * saturate(MistStep * (0.35 + fast / 45));
    }
    moved.xy = clamp(moved.xy, -1500, 1500);
    Img[target][id.xy] = float4(moved.xy, saturate(moved.z), moved.w);
}
