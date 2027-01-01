// Transforms a model's vertices to world space with its draw matrices.

struct Vertex {
    float3 pos;
    uint nrm;
    float2 uv;
    uint color;
    uint mtx;
    float2 uv2;
};

struct Matrix34 {
    float4 r0, r1, r2;
};

cbuffer Skin : register(b0) {
    uint Count;
    uint FirstMatrix;
    uint OutOffset;
};

ByteAddressBuffer Source : register(t0);
StructuredBuffer<Matrix34> Matrices : register(t1);
RWByteAddressBuffer Output : register(u0);

float3 unpackNormal(uint n) {
    int3 v = int3(int(n << 22) >> 22, int(n << 12) >> 22, int(n << 2) >> 22);
    return float3(v) / 511.0;
}

uint packNormal(float3 n) {
    int3 v = int3(round(n * 511.0));
    return (uint(v.x) & 1023) | (uint(v.y) & 1023) << 10 | (uint(v.z) & 1023) << 20;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= Count) {
        return;
    }
    const uint src = id.x * 40;
    const float4 p = float4(asfloat(Source.Load3(src)), 1);
    const float3 n = unpackNormal(Source.Load(src + 12));
    const Matrix34 m = Matrices[FirstMatrix + Source.Load(src + 28)];

    const float3 world = float3(dot(m.r0, p), dot(m.r1, p), dot(m.r2, p));
    float3 normal = float3(dot(m.r0.xyz, n), dot(m.r1.xyz, n), dot(m.r2.xyz, n));
    const float len = length(normal);
    normal = len > 1e-6 ? normal / len : 0;

    Output.Store4(OutOffset + id.x * 16, uint4(asuint(world), packNormal(normal)));
}
