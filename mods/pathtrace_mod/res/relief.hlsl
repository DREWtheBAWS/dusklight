#include "paths.hlsli"
#include "relief.hlsli"

// Lets the eye look into the relief of walls and floors: follows each view ray below the flat triangle until it meets
// the height map. What belongs there is on the screen already, a little to the side, as the game draws the triangle flat.
// Writes for every screen pixel the way to that spot, in pixels, and how deep it lies.

static const uint kSteps = 18;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= Size)) {
        return;
    }
    Img[IMG_RELIEF][id.xy] = 0;
    const float depth = InDepth[id.xy];
    if (depth <= 0 || isFurPixel(id.xy)) {
        return;
    }
    const float2 uv = (id.xy + 0.5) / Size;
    const float3 pos = worldAt(uv, depth);
    const float dist = distance(pos, Eye);
    if (dist > 7000) {
        return;
    }
    const float3 view = (pos - Eye) / dist;
    const float reach = 2 + 0.004 * dist;
    RayDesc ray;
    ray.Origin = pos - view * reach;
    ray.Direction = view;
    ray.TMin = 0;
    ray.TMax = 2 * reach;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(Scene, 0, MASK_ROOM, ray);
    if (!proceed(q, true) || abs(q.CommittedRayT() - reach) > 0.4 + 0.0015 * dist) {
        return;
    }
    const Geom g = Geoms[q.CommittedInstanceID() + q.CommittedGeometryIndex()];
    if (g.heightMap == ~0u) {
        return;
    }
    const Corner c = cornerOf(g, q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics());
    Triangle corners;
    cornersOf(q, g, c, corners);
    const float pixelSize = distance(worldAt(uv + float2(0, 1.0 / Size.y), depth), pos);
    Relief r;
    if (!reliefOf(g, c, corners, view, min(pixelSize, 0.002 * dist), r)) {
        return;
    }

    const float3 side = sideways(view, r.n, 0.25);
    const float2 way = uvAlong(r, side);
    float deep = 0;
    float gap = below(r, r.uv);
    for (uint i = 1; i <= kSteps && gap > 0; ++i) {
        float next = r.deepest * i / kSteps;
        float left = below(r, r.uv + way * next) - next;
        if (left <= 0) {
            // It is between the two.
            for (uint k = 0; k < 4; ++k) {
                const float between = 0.5 * (deep + next);
                const float there = below(r, r.uv + way * between) - between;
                if (there <= 0) {
                    next = between;
                    left = there;
                } else {
                    deep = between;
                    gap = there;
                }
            }
            deep += (next - deep) * gap / max(gap - left, 1e-4);
            break;
        }
        deep = next;
        gap = left;
    }
    if (deep <= 0.01 * r.deepest) {
        Img[IMG_RELIEF][id.xy] = float4(0, 0, 0, r.deepest);
        return;
    }
    const float4 clip = mul(ProjFromWorld, float4(pos + side * deep, 1));
    const float2 there = (float2(clip.x, -clip.y) / clip.w * 0.5 + 0.5) * Size - 0.5;
    const float2 shift = there - id.xy;
    // Only as long as the same surface is there, and not something standing on it, or the edge of the picture.
    const float2 further = normalize(shift + 1e-4) * 2;
    for (uint k = 0; k < 3; ++k) {
        const int2 p = int2(round(k == 0 ? there : k == 1 ? there + further : id.xy + 0.5 * shift));
        if (any(p < 0) || any(p >= int2(Size)) || InDepth[p] <= 0 ||
            abs(dot(worldAt((p + 0.5) / Size, InDepth[p]) - pos, r.n)) > 1 + 0.002 * dist)
        {
            return;
        }
    }
    Img[IMG_RELIEF][id.xy] = float4(shift, deep, r.deepest);
}
