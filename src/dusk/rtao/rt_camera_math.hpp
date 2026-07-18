#pragma once
#include "geometry_collector.hpp"
#include <cmath>
#include <cstring>

// Shared CPU-side camera matrix math for the RT passes (AO, shadow, temporal).
//
// Convention: mathematical matrices stored row-major (M[row][col]).
// The GPU receives column-major (transposed) so WGSL `v * M` = row-vector math.

namespace dusk::rtao {

// Standard cofactor 4×4 inverse (row-major flat input/output).
// Returns false if the matrix is singular.
inline bool mat4_invert_flat(const float m[16], float inv[16]) {
    inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
    inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
    inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
    inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
    inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
    inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];

    float det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (std::abs(det) < 1e-10f) return false;
    float id = 1.f / det;
    for (int i = 0; i < 16; ++i) inv[i] *= id;
    return true;
}

// out = a × b (row-major flat). out must not alias a or b.
inline void mat4_mul_flat(const float a[16], const float b[16], float out[16]) {
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out[r*4 + c] = a[r*4+0]*b[0*4+c] + a[r*4+1]*b[1*4+c] +
                           a[r*4+2]*b[2*4+c] + a[r*4+3]*b[3*4+c];
}

// Build inv(P) for the WGSL mat4x4 uniform.
//
// BVH triangles are in view space (camera at origin), so the unproject only
// needs to invert the GX projection matrix.  Forward transform:
//   clip = P_GX × view_pos  →  inv(P_GX) × clip = view_pos
//
// P_GX comes from cam.proj (row-major: projMtx[row][col]).
//
// WGSL receives inv(P) stored row-major in the column-major slot so that
//   WGSL  v * M_wgsl  =  (inv(P) × v)^T   ✓
//
// GX NDC Z: near=-1, far=0.  Aurora reversed-Z: load_depth returns -raw ∈ [-1,0].
inline bool compute_inv_proj(const GeometryCollector::CameraData& cam,
                             float out_col_major[16]) {
    float P_flat[16] = {};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            P_flat[r*4 + c] = cam.proj[r][c];

    float invP_rm[16];
    if (!mat4_invert_flat(P_flat, invP_rm)) return false;

    // Storing invP_rm row-major into out_col_major puts inv(P)^T in WGSL
    // column-major: `v * M_wgsl = (inv(P) × v)^T`. ✓
    std::memcpy(out_col_major, invP_rm, 16 * sizeof(float));
    return true;
}

// Compute the view→world 3×4 affine matrix (inverse of the view matrix) and
// pack it row-major into out[12].  Returns false if the view matrix is singular.
inline bool compute_view_to_world(const GeometryCollector::CameraData& cam,
                                  float out[12]) {
    float V[16] = {};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            V[r*4+c] = cam.view[r][c];
    if (V[15] == 0.f) V[15] = 1.f;  // ensure homogeneous row is [0,0,0,1]

    float invV[16];
    if (!mat4_invert_flat(V, invV)) return false;

    // Pack the 3×4 portion row-major: out[r*4+c] = invV[r][c], r=0..2, c=0..3.
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            out[r*4+c] = invV[r*4+c];
    return true;
}

// Compute view-proj = P × V (row-major flat), the world→clip transform.
// The homogeneous row of cam.view may be zero (GX 3×4 convention) — fixed up here.
inline void compute_view_proj(const GeometryCollector::CameraData& cam,
                              float out_rm[16]) {
    float P[16], V[16];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            P[r*4+c] = cam.proj[r][c];
            V[r*4+c] = cam.view[r][c];
        }
    if (V[15] == 0.f) V[15] = 1.f;
    mat4_mul_flat(P, V, out_rm);
}

} // namespace dusk::rtao
