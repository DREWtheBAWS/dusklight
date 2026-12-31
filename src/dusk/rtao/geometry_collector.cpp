#include "geometry_collector.hpp"
#include <aurora/geometry_capture.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>

namespace dusk::rtao {

void GeometryCollector::simulate_draw(const AuroraGxCaptureDraw& draw) {
    process_draw(&draw);
}

void GeometryCollector::on_capture(const AuroraGxCaptureDraw* draw, void* userdata) {
    static_cast<GeometryCollector*>(userdata)->process_draw(draw);
}

static Vec3 midpoint(const Vec3& a, const Vec3& b) {
    return {(a.x+b.x)*0.5f, (a.y+b.y)*0.5f, (a.z+b.z)*0.5f};
}

static float edge2(const Vec3& a, const Vec3& b) {
    float dx=a.x-b.x, dy=a.y-b.y, dz=a.z-b.z;
    return dx*dx+dy*dy+dz*dz;
}

// Recursive longest-edge bisection. Stops when all edges are within th2 or depth is 0.
// Depth 3 → up to 8 virtual sub-triangles per oversized input triangle.
static void subdivide(const Triangle& t, float th2, int depth,
                      std::vector<Triangle>& out, uint32_t limit) {
    if (out.size() >= limit) return;
    const float eAB = edge2(t.a, t.b);
    const float eBC = edge2(t.b, t.c);
    const float eCA = edge2(t.c, t.a);
    if (depth == 0 || (eAB <= th2 && eBC <= th2 && eCA <= th2)) {
        out.push_back(t);
        return;
    }
    if (eAB >= eBC && eAB >= eCA) {
        Vec3 m = midpoint(t.a, t.b);
        subdivide({t.a, m,   t.c}, th2, depth-1, out, limit);
        subdivide({m,   t.b, t.c}, th2, depth-1, out, limit);
    } else if (eBC >= eCA) {
        Vec3 m = midpoint(t.b, t.c);
        subdivide({t.a, t.b, m  }, th2, depth-1, out, limit);
        subdivide({t.a, m,   t.c}, th2, depth-1, out, limit);
    } else {
        Vec3 m = midpoint(t.c, t.a);
        subdivide({t.a, t.b, m  }, th2, depth-1, out, limit);
        subdivide({m,   t.b, t.c}, th2, depth-1, out, limit);
    }
}

void GeometryCollector::process_draw(const AuroraGxCaptureDraw* draw) {
    // Deferred clear: discard previous frame's triangles on the first draw of a new frame
    // so raw_triangles() stays valid through the post-render callback.
    if (m_pendingTriClear) {
        m_triangles.clear();
        m_noZWriteLog.clear();
        m_drawCallCount      = 0;
        m_decodeMsAccum      = 0.f;
        m_pendingCameraData  = {};
        m_texViewToSlot.clear();
        m_textureViews.clear();
        m_totalAlphaTexCount = 0;
        m_pendingTriClear    = false;
    }

    if (draw->indexCount == 0 || m_triangles.size() >= kMaxTriangles) return;

    // Skip orthographic draws (UI, HUD) and small render targets (shadow maps, thumbnails).
    if (m_perspectiveOnly && draw->projType != 0) return;
    if (m_minViewportW > 0.f && draw->viewportWidth  < m_minViewportW) return;
    if (m_minViewportH > 0.f && draw->viewportHeight < m_minViewportH) return;

    // Skip draws that don't write depth: sky domes, clouds, and most screen
    // effects.  They are not solid geometry and must not occlude AO/shadow rays
    // (a camera-centered sky dome otherwise puts the whole world in shadow).
    const auto logReject = [&](uint8_t reason) {
        if (m_noZWriteLog.size() >= 96) return;
        NoZWriteInfo ni;
        ni.vertCount    = draw->vertCount;
        ni.triCount     = draw->indexCount / 3;
        ni.alphaComp0   = draw->alphaComp0;
        ni.tex0HasAlpha = draw->tex0HasAlpha;
        ni.blendMode    = draw->blendMode;
        ni.blendFacSrc  = draw->blendFacSrc;
        ni.blendFacDst  = draw->blendFacDst;
        ni.depthCompare = draw->depthCompare;
        ni.reason       = reason;
        const auto& vm = draw->pnMtx[draw->currentPnMtx];
        ni.viewDist = std::sqrt(vm[0][3]*vm[0][3] + vm[1][3]*vm[1][3] + vm[2][3]*vm[2][3]);
        m_noZWriteLog.push_back(ni);
    };

    if (!draw->depthWrite) {
        // depthWrite alone can't separate solid backdrop from sky/effects:
        // distant mountain rings ALSO render without depth writes.  Blend state
        // is the discriminator — opaque (blend off, or src ONE/dst ZERO
        // replace) no-z-write draws are real occluders and are kept; blended /
        // subtractive layers (sky gradient, clouds, glow quads, drop-shadow
        // blobs) are rejected.
        const bool opaque =
            draw->blendMode == 0 /*GX_BM_NONE*/ ||
            (draw->blendMode == 1 /*GX_BM_BLEND*/ &&
             draw->blendFacSrc == 1 /*GX_BL_ONE*/ && draw->blendFacDst == 0 /*GX_BL_ZERO*/);
        if (!opaque) { logReject(1); return; }
        // Opaque but neither testing nor writing depth: pure backdrop (sky dome
        // draws opaque with the z-test fully off).  Solid no-z-write world
        // geometry is expected to still TEST against the depth buffer.
        if (!draw->depthCompare) { logReject(5); return; }
        logReject(4);  // census only: no-z-write draw KEPT because it is opaque
    }

    // Skip camera-anchored draws (vrbox sky dome, cloud/haze layers): their model
    // origin is the camera eye, so the model-view translation is ~zero.  That zero
    // is computed as R·eye − R·eye and carries float cancellation residue that
    // grows with world-coordinate magnitude (~0.004 units at |eye| ≈ 40k) — with
    // an epsilon threshold the dome leaked into the TLAS in large-coordinate
    // areas and shadowed distant terrain with camera-dependent garbage.  Use a
    // scene-scale threshold instead: no legitimate world draw has its model
    // origin within 10 units of the exact eye point.
    {
        const auto& vm = draw->pnMtx[draw->currentPnMtx];
        const float tx = vm[0][3], ty = vm[1][3], tz = vm[2][3];
        // Always rejected, even in RAW mode: bypassing this put the sky dome
        // back into the traced world (verified in Faron — the reason-2 draws
        // ARE the vrbox, not floor geometry).
        if (tx*tx + ty*ty + tz*tz < 100.f) { logReject(2); return; }
    }

    // Skip draws from mirrored render passes (planar water reflections): their
    // view matrix bakes in a mirror, so det(R) < 0.  Composing such a draw's
    // pnMtx with the MAIN camera's view places its geometry at mirrored world
    // positions — a phantom flipped copy of the scene that casts camera-dependent
    // shadows and AO (the large-scene "shadows from geometry that doesn't exist").
    {
        const float (&m)[3][4] = draw->pnMtx[0];
        const float det =
            m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1]) -
            m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0]) +
            m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]);
        if (det < 0.f) { logReject(3); return; }
    }

    // Fire the optional per-draw callback (used by BlasCache::record_draw).
    if (m_drawCb) {
        m_drawCb(*draw, m_drawCbUserdata);
        ++m_drawCbFiredTotal;
    }

    // Capture projection and view matrices from qualifying draws.
    // GX slot 0 is loaded with the pure view matrix (world→view) before any
    // object draws.  Two filters guard against TP's mid-frame camera switches
    // (water-reflection and screen-effect pre-passes render BEFORE the main
    // scene at certain camera positions, and would otherwise poison the frame's
    // camera — visible as an all-red root-AABB debug view at those spots):
    //   1. det(R) must be > 0 and rows unit-length: rejects mirrored/sheared
    //      matrices and object transforms in slot 0.
    //   2. A different camera position is accepted only after
    //      kCameraSwitchThreshold consecutive draws agree on it.  Reflection→
    //      main transitions agree quickly; unrelated object matrices each give
    //      a different position and never accumulate.
    {
        const float (&vm)[3][4] = draw->pnMtx[0];
        const auto row_len2 = [&](int r) {
            return vm[r][0]*vm[r][0] + vm[r][1]*vm[r][1] + vm[r][2]*vm[r][2];
        };
        const bool unitRows = std::abs(row_len2(0) - 1.f) < 0.01f &&
                              std::abs(row_len2(1) - 1.f) < 0.01f &&
                              std::abs(row_len2(2) - 1.f) < 0.01f;
        const float det = vm[0][0]*(vm[1][1]*vm[2][2] - vm[1][2]*vm[2][1])
                        - vm[0][1]*(vm[1][0]*vm[2][2] - vm[1][2]*vm[2][0])
                        + vm[0][2]*(vm[1][0]*vm[2][1] - vm[1][1]*vm[2][0]);
        if (unitRows && det > 0.f) {
            // Camera world position: p = -R^T * t (R orthonormal).
            float wp[3];
            for (int i = 0; i < 3; ++i)
                wp[i] = -(vm[0][i]*vm[0][3] + vm[1][i]*vm[1][3] + vm[2][i]*vm[2][3]);
            const auto close = [](const float a[3], const float b[3]) {
                const float dx = a[0]-b[0], dy = a[1]-b[1], dz = a[2]-b[2];
                return dx*dx + dy*dy + dz*dz < 1.f; // same camera within 1 unit
            };
            const auto accept = [&] {
                memcpy(m_pendingCameraData.proj, draw->projMtx, sizeof(m_pendingCameraData.proj));
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c)
                        m_pendingCameraData.view[r][c] = vm[r][c];
                m_pendingCameraData.view[3][0] = 0.f;
                m_pendingCameraData.view[3][1] = 0.f;
                m_pendingCameraData.view[3][2] = 0.f;
                m_pendingCameraData.view[3][3] = 1.f;
                memcpy(m_pendingCameraData.worldPos, wp, sizeof(wp));
                m_pendingCameraData.valid = true;
                m_switchCandidateCount = 0;
            };
            if (!m_pendingCameraData.valid) {
                accept();
            } else if (!close(wp, m_pendingCameraData.worldPos)) {
                if (m_switchCandidateCount > 0 && close(wp, m_switchCandidatePos)) {
                    if (++m_switchCandidateCount >= kCameraSwitchThreshold) accept();
                } else {
                    memcpy(m_switchCandidatePos, wp, sizeof(wp));
                    m_switchCandidateCount = 1;
                }
            } else {
                m_switchCandidateCount = 0; // consistent with current camera
            }
        }
    }

    ++m_drawCallCount;

    // Register alpha-tested texture before decoding triangles so we can pass the slot.
    // kNoSlot means "overflow / no valid slot" — decode_uvs will leave flags=0.
    static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
    uint32_t texSlot = kNoSlot;
    // GX combined alpha test: result = op(comp0(alpha, ref0), comp1(alpha, ref1)).
    // Trivially passes (no clipping) when both operands are ALWAYS, or when
    // op is OR and at least one operand is ALWAYS.
    static constexpr uint8_t kAlways = 7; // GXCompare::GX_ALWAYS
    static constexpr uint8_t kAopOr  = 1; // GXAlphaOp::GX_AOP_OR
    const bool comp0Always = (draw->alphaComp0 == kAlways);
    const bool comp1Always = (draw->alphaComp1 == kAlways);
    const bool trivialPass = (comp0Always && comp1Always)
                          || (draw->alphaOp == kAopOr && (comp0Always || comp1Always));
    if (draw->tex0View && draw->tex0HasAlpha && !trivialPass) {
        auto [it, inserted] = m_texViewToSlot.emplace(draw->tex0View,
                                                       static_cast<uint32_t>(m_textureViews.size()));
        if (inserted) {
            ++m_totalAlphaTexCount; // count all unique textures, even those that overflow
            if (m_textureViews.size() < kMaxTexSlots) {
                m_textureViews.push_back(draw->tex0View);
            } else {
                m_texViewToSlot.erase(it); // slot table full — treat as opaque
            }
        }
        auto found = m_texViewToSlot.find(draw->tex0View);
        if (found != m_texViewToSlot.end())
            texSlot = found->second;
    }

    // Collection gate: in TLAS mode the decoded triangles feed nothing (instances
    // come from the draw callback above), so skip the decode/cull/subdivide cost.
    // A pending OBJ dump re-enables collection until its frame has been written.
    if (!m_collectTriangles && !m_forceCollectFrame) return;

    const auto decodeT0 = std::chrono::high_resolution_clock::now();
    auto tris = decode_triangles(*draw);
    decode_uvs(*draw, tris, texSlot);
    const float r2  = m_maxAoDistance * m_maxAoDistance;
    // Projection params for frustum culling: cot(fovX/2) and cot(fovY/2).
    // The first qualifying draw already set m_pendingCameraData.proj above, so these are valid.
    const float p00 = m_pendingCameraData.proj[0][0];
    const float p11 = m_pendingCameraData.proj[1][1];
    for (auto& t : tris) {
        if (m_triangles.size() >= kMaxTriangles) break;
        if (r2 > 0.f) {
            const float cx = (t.a.x + t.b.x + t.c.x) * (1.f / 3.f);
            const float cy = (t.a.y + t.b.y + t.c.y) * (1.f / 3.f);
            const float cz = (t.a.z + t.b.z + t.c.z) * (1.f / 3.f);
            // Sphere: too far from camera in any direction.
            if (cx*cx + cy*cy + cz*cz > r2) continue;
            // Frustum + margin: only keep geometry that can contribute AO to visible surfaces.
            // GX view space: -Z is forward, camera at origin.
            if (m_frustumMargin > 0.f && p00 > 0.f && p11 > 0.f) {
                // Behind the camera: keep only if within margin (AO rays from near surfaces can
                // still reach just behind the camera, but not far behind it).
                if (cz > m_frustumMargin) continue;
                // In front: discard if outside the frustum cone expanded by margin.
                // frustum half-width at depth d = d / p00; half-height = d / p11.
                if (cz < 0.f) {
                    const float d = -cz;
                    if (std::abs(cx) > d / p00 + m_frustumMargin) continue;
                    if (std::abs(cy) > d / p11 + m_frustumMargin) continue;
                }
            }
            // Large-triangle subdivision: bisect on the longest edge (depth 3 → up to 8
            // virtual sub-tris).  A single large terrain patch inflates every ancestor AABB
            // in the BVH; splitting gives each piece its own tight Morton code instead.
            if (m_maxEdgeLen > 0.f) {
                const float th2 = m_maxEdgeLen * m_maxEdgeLen;
                if (edge2(t.a,t.b) > th2 || edge2(t.b,t.c) > th2 || edge2(t.a,t.c) > th2) {
                    subdivide(t, th2, 3, m_triangles, kMaxTriangles);
                    continue;
                }
            }
        }
        m_triangles.push_back(t);
    }
    m_decodeMsAccum += std::chrono::duration<float, std::milli>(
        std::chrono::high_resolution_clock::now() - decodeT0).count();
}

void GeometryCollector::end_frame() {
    m_lastStats      = { static_cast<uint32_t>(m_triangles.size()), m_drawCallCount,
                         m_decodeMsAccum };
    m_lastCameraData = m_pendingCameraData;

    // Write the dump only once a frame has actually been collected.  When collection
    // is off (TLAS mode), request_dump() arms m_forceCollectFrame mid-frame — after
    // that frame's draws already ran — so the write is deferred to the next frame.
    if (!m_pendingDumpPath.empty() && (m_collectTriangles || !m_triangles.empty())) {
        if (write_obj(m_pendingDumpPath)) {
            m_lastDumpMsg = "Saved " + std::to_string(m_lastStats.triangleCount) +
                            " tris to " + m_pendingDumpPath;
        } else {
            m_lastDumpMsg = "Write failed: " + m_pendingDumpPath;
        }
        m_pendingDumpPath.clear();
        m_forceCollectFrame = false;
    }

    m_pendingTriClear = true;
}

void GeometryCollector::request_dump(std::string path) {
    m_pendingDumpPath   = std::move(path);
    m_forceCollectFrame = true; // ensures the next frame decodes even in TLAS mode
}

bool GeometryCollector::write_obj(const std::string& path) const {
    std::ofstream f(path);
    if (!f) return false;

    f << "# Dusklight RTAO capture - " << m_triangles.size() << " triangles\n";
    for (const auto& t : m_triangles) {
        f << "v " << t.a.x << ' ' << t.a.y << ' ' << t.a.z << '\n';
        f << "v " << t.b.x << ' ' << t.b.y << ' ' << t.b.z << '\n';
        f << "v " << t.c.x << ' ' << t.c.y << ' ' << t.c.z << '\n';
    }
    const uint32_t n = static_cast<uint32_t>(m_triangles.size());
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t base = i * 3 + 1;
        f << "f " << base << ' ' << base + 1 << ' ' << base + 2 << '\n';
    }
    return f.good();
}

} // namespace dusk::rtao
