RaytracingAccelerationStructure S : register(t0);
StructuredBuffer<float3> P : register(t1);
RWTexture2D<unorm float4> O : register(u0);
RWTexture2D<float4> A : register(u1);
cbuffer C : register(b0) { float4 r0, r1, r2, eye; uint W, H, frame, bounces; float4 sun; };
static uint rs;
uint pcg() { rs = rs * 747796405u + 2891336453u; uint w = ((rs >> ((rs >> 28) + 4)) ^ rs) * 277803737u; return (w >> 22) ^ w; }
float rnd() { return (pcg() >> 8) * (1.0 / 16777216.0); }
float3 sky(float3 d) { return lerp(float3(.75, .82, .9), float3(.25, .45, .85), saturate(d.y)) * 0.9; }
float3 cosdir(float3 n) { float z = 1 - 2 * rnd(), a = 6.2831853 * rnd(), r = sqrt(max(0, 1 - z * z)); return normalize(n + float3(r * cos(a), r * sin(a), z) * 0.999); }
bool hit(float3 o, float3 d, out float t, out uint pi) {
  RayQuery<RAY_FLAG_FORCE_OPAQUE> q; RayDesc r; r.Origin = o; r.Direction = d; r.TMin = 0.5; r.TMax = 1e6;
  q.TraceRayInline(S, 0, 255, r); q.Proceed(); t = q.CommittedRayT(); pi = q.CommittedPrimitiveIndex();
  return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
bool occ(float3 o, float3 d) {
  RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q; RayDesc r; r.Origin = o; r.Direction = d; r.TMin = 0.5; r.TMax = 1e6;
  q.TraceRayInline(S, 0, 255, r); q.Proceed(); return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= W || id.y >= H) return;
  // Ordering proof: Dawn cleared O to magenta in the submit immediately before this one.
  float4 before = O[id.xy];
  bool ordered = before.r > .9 && before.g < .1 && before.b > .9;
  rs = id.x * 1973u + id.y * 9277u + frame * 26699u; pcg();
  float2 uv = ((id.xy + float2(rnd(), rnd())) / float2(W, H) * 2 - 1) * float2(float(W) / H, -1) * 0.577;
  float3 d = normalize(r0.xyz * uv.x + r1.xyz * uv.y - r2.xyz), o = eye.xyz, L = 0, T = 1;
  for (uint b = 0; b <= bounces; b++) {
    float t; uint pi;
    if (!hit(o, d, t, pi)) { L += T * sky(d); break; }
    float3 a = P[pi * 3], c = P[pi * 3 + 1], e = P[pi * 3 + 2];
    float3 n = normalize(cross(c - a, e - a)); if (dot(n, d) > 0) n = -n;
    o = o + d * t + n * 0.5; T *= 0.6;
    float3 sd = normalize(sun.xyz + 0.02 * float3(rnd() - .5, rnd() - .5, rnd() - .5));
    float nl = dot(n, sd);
    if (nl > 0 && !occ(o, sd)) L += T * nl * float3(3.2, 2.8, 2.2);
    d = cosdir(n);
  }
  float4 acc = frame == 0 ? 0 : A[id.xy];
  acc += float4(any(isnan(L)) ? 0 : L, 1); A[id.xy] = acc;
  float3 col = acc.rgb / acc.a; col = col / (1 + col * .6);
  O[id.xy] = ordered ? float4(pow(col, 1 / 2.2), 1) : float4(1, 1, 0, 1);
}
