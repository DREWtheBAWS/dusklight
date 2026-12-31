#include "blas_cache.hpp"
#include "vertex_decoder.hpp"
#include <aurora/geometry_capture.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace dusk::rtao {

// GX attribute type constants (subset — only what BlasCache needs)
static constexpr uint8_t kGxDirect  = 1;
static constexpr uint8_t kGxIndex8  = 2;
// kGxIndex16 = 3 (else branch)

// Build a compound BLAS key from a draw call.
// Hashes the first ≤8 vertex position sub-indices plus indexCount — unique
// enough to distinguish different mesh shapes sharing the same posArray.
static BlasKey compute_blas_key(const AuroraGxCaptureDraw& draw) {
    uint32_t h = draw.indexCount * 2654435761u;
    if (draw.vertData) {
        const uint32_t N = std::min(draw.vertCount, 8u);
        for (uint32_t vi = 0; vi < N; ++vi) {
            const uint8_t* p = draw.vertData + vi * draw.vertStride + draw.posOffset;
            const uint32_t idx = (draw.posAttrType == kGxIndex8) ? p[0] : (uint32_t(p[0]) << 8) | p[1];
            h = h * 1664525u + idx + 0x9e3779b9u;
        }
    }
    return { reinterpret_cast<uintptr_t>(draw.posArray), h };
}

// Fingerprint the actual position bytes of the first 8 referenced vertices.
// The BlasKey identifies a mesh by array address + index pattern only; for
// CPU-skinned meshes the game rewrites the position CONTENT each frame under
// the same key, which this detects (a stale cached BLAS = frozen-pose shadow).
static uint32_t compute_content_fingerprint(const AuroraGxCaptureDraw& draw) {
    if (!draw.posArray || !draw.vertData || draw.posArrayStride == 0) return 0;
    uint32_t h = 2166136261u;
    const uint32_t N  = std::min(draw.vertCount, 8u);
    const uint32_t nb = std::min<uint32_t>(draw.posArrayStride, 12u);
    for (uint32_t vi = 0; vi < N; ++vi) {
        const uint8_t* p = draw.vertData + vi * draw.vertStride + draw.posOffset;
        const uint32_t idx = (draw.posAttrType == kGxIndex8) ? p[0] : (uint32_t(p[0]) << 8) | p[1];
        const uint8_t* pos = draw.posArray + size_t(idx) * draw.posArrayStride;
        for (uint32_t b = 0; b < nb; ++b) h = (h ^ pos[b]) * 16777619u;
    }
    return h;
}

// ---------------------------------------------------------------------------
// BlasCache
// ---------------------------------------------------------------------------

BlasCache::~BlasCache() = default;

// Accumulates elapsed milliseconds into a float on scope exit — record_draw has
// many early returns, so per-call timing needs RAII rather than manual bookends.
struct ScopeMsAccum {
    std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
    float& acc;
    explicit ScopeMsAccum(float& a) : acc(a) {}
    ~ScopeMsAccum() {
        acc += std::chrono::duration<float, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
    }
};

uint32_t BlasCache::record_draw(const AuroraGxCaptureDraw& draw) {
    // Deferred clear: instances from the previous aurora_end_frame stay alive through
    // all PreDraw() calls (even multiple per aurora frame) and are cleared here on the
    // first record_draw() of the new aurora_end_frame, mirroring GeometryCollector.
    if (m_instancesClearPending) {
        m_instances.clear();
        m_dynamicTrisBuf.clear();
        m_rejSkinnedLog.clear();
        m_recordMsAccum = 0.f;
        m_instancesClearPending = false;
    }
    ScopeMsAccum recTimer(m_recordMsAccum);

    ++m_totalCallsThisFrame;
    ++m_totalCallsEver;

    // Skip direct-attribute draws: no stable posArray pointer for caching.
    if (draw.posAttrType == kGxDirect || !draw.posArray) {
        ++m_rejectedDirect;
        return 0;
    }

    // Determine effective matrix slot.  In GX, hasPnMtxIdx is true for nearly
    // all draws (even static terrain), because PNMTXIDX is almost universally
    // present in the vertex format.  The real check for "skinned" geometry is
    // whether vertices actually switch between slots within one draw call.
    uint32_t matrixSlot = draw.currentPnMtx;
    if (draw.hasPnMtxIdx && draw.vertCount > 0) {
        matrixSlot = draw.vertData[0] / 3u;
        uint32_t usedMask = 1u << std::min(matrixSlot, 9u);
        for (uint32_t vi = 1; vi < draw.vertCount; ++vi)
            usedMask |= 1u << std::min<uint32_t>(draw.vertData[vi * draw.vertStride] / 3u, 9u);

        if (usedMask & (usedMask - 1)) {  // more than one slot referenced
            // J3D batches STATIC meshes over matrix groups too: large terrain and
            // tree meshes carry per-vertex matrix indices even though every
            // referenced slot holds the same matrix.  Classifying them as skinned
            // sent two-thirds of Faron Woods through the per-frame dynamic path
            // (camera-centered distance cull + kMaxDynTris cap) — the large-scene
            // missing/popping shadows.  Only draws whose referenced matrices
            // actually DIFFER (real skinning) go dynamic.
            bool allEqual = true;
            int  firstSlot = -1;
            for (int s = 0; s < 10 && allEqual; ++s) {
                if (!(usedMask & (1u << s))) continue;
                if (firstSlot < 0) { firstSlot = s; continue; }
                for (int r = 0; r < 3 && allEqual; ++r)
                    for (int c = 0; c < 4; ++c)
                        if (std::abs(draw.pnMtx[s][r][c] - draw.pnMtx[firstSlot][r][c]) > 1e-3f) {
                            allEqual = false;
                            break;
                        }
            }
            if (!allEqual) {
                // Rigid matrix-group mesh: cache per slot.  Falls back to the
                // per-frame dynamic path only for true vertex skinning.
                if (record_matrix_group_draw(draw, usedMask)) return 0;
                ++m_rejectedSkinned;
                if (m_rejSkinnedLog.size() < 64) {
                    RejectedSkinnedInfo ri{};
                    ri.vertCount = draw.vertCount;
                    ri.triCount  = draw.indexCount / 3;
                    uint32_t m = usedMask;
                    while (m) { ri.slotCount += m & 1u; m >>= 1; }
                    for (uint32_t t = 0; t + 2 < draw.indexCount; t += 3) {
                        const uint32_t s0 = draw.vertData[draw.indices[t]   * draw.vertStride] / 3u;
                        const uint32_t s1 = draw.vertData[draw.indices[t+1] * draw.vertStride] / 3u;
                        const uint32_t s2 = draw.vertData[draw.indices[t+2] * draw.vertStride] / 3u;
                        if (s0 != s1 || s1 != s2) ++ri.crossTris;
                    }
                    int firstS = -1;
                    for (int s = 0; s < 10; ++s) {
                        if (!(usedMask & (1u << s))) continue;
                        if (firstS < 0) { firstS = s; continue; }
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 4; ++c)
                                ri.maxMtxDiff = std::max(ri.maxMtxDiff,
                                    std::abs(draw.pnMtx[s][r][c] - draw.pnMtx[firstS][r][c]));
                    }
                    m_rejSkinnedLog.push_back(ri);
                }
                append_dynamic_triangles(draw);
                return 0;
            }
            matrixSlot = static_cast<uint32_t>(firstSlot);  // static: fall through to BLAS path
        }
    }

    const BlasKey key = compute_blas_key(draw);

    // CPU-skinned mesh detected earlier this session: content changes per frame,
    // so it draws via the per-frame dynamic LBVH (correct pose every frame).
    if (m_dynContentKeys.count(key)) {
        append_dynamic_triangles(draw);
        return 0;
    }

    // Mark cached entry as seen — and verify its position content is still what
    // the BLAS was built from.  A mismatch means the game re-posed the vertices
    // under the same key (CPU skinning): evict and reroute to the dynamic path.
    auto it = m_entries.find(key);
    if (it != m_entries.end()) {
        if (it->second.contentFp != compute_content_fingerprint(draw)) {
            m_entries.erase(it);
            ++m_generation;
            ++m_evictionGeneration;  // BLAS offsets shift — TLAS must fully repack
            m_dynContentKeys.insert(key);
            append_dynamic_triangles(draw);
            return 0;
        }
        // Record instance for TLAS (Phase 2) and Layer 3 overlay.
        Instance inst{};
        inst.blasKey = key;
        memcpy(inst.pnMtx, draw.pnMtx[matrixSlot], sizeof(inst.pnMtx));
        m_instances.push_back(inst);
        if (it->second.lastSeenFrame != m_frame) {
            it->second.lastSeenFrame = m_frame;
            ++m_seenThisFrame;
        }
        return 0;
    }

    // Record instance for TLAS (Phase 2) and Layer 3 overlay.
    Instance inst{};
    inst.blasKey = key;
    memcpy(inst.pnMtx, draw.pnMtx[matrixSlot], sizeof(inst.pnMtx));
    m_instances.push_back(inst);

    // Skip if already queued for build (O(1) hash check).
    if (m_pendingKeys.count(key)) return 0;

    // Don't grow past the entry cap — bounds monolithic buffer size and GPU memory.
    if (!m_rawMode && m_entries.size() + m_pending.size() >= kMaxEntries) return 0;

    // New mesh: decode local-space triangles and queue for BVH build.
    auto localTris = decode_triangles_local(draw);
    if (localTris.empty()) return 0;

    uint32_t count = static_cast<uint32_t>(localTris.size());
    m_pendingKeys.insert(key);
    m_pending.push_back({ key, std::move(localTris), compute_content_fingerprint(draw) });
    return count;
}

bool BlasCache::record_matrix_group_draw(const AuroraGxCaptureDraw& draw, uint32_t usedMask) {
    const BlasKey baseKey = compute_blas_key(draw);

    const auto slotOfVert = [&](uint32_t vi) {
        return std::min<uint32_t>(draw.vertData[vi * draw.vertStride] / 3u, 9u);
    };
    const auto slotKey = [&](uint32_t s) {
        BlasKey k = baseKey;
        k.meshHash = k.meshHash * 31u + s + 1u;  // per-slot salt
        return k;
    };

    // Pass 1 (cheap, no decode): record instances for every used slot and find
    // out whether any slot still needs its BLAS built.
    bool anyMissing = false;
    for (uint32_t s = 0; s < 10; ++s) {
        if (!(usedMask & (1u << s))) continue;
        const BlasKey key = slotKey(s);

        Instance inst{};
        inst.blasKey = key;
        memcpy(inst.pnMtx, draw.pnMtx[s], sizeof(inst.pnMtx));
        m_instances.push_back(inst);

        auto it = m_entries.find(key);
        if (it != m_entries.end()) {
            if (it->second.lastSeenFrame != m_frame) {
                it->second.lastSeenFrame = m_frame;
                ++m_seenThisFrame;
            }
        } else if (!m_pendingKeys.count(key)) {
            anyMissing = true;
        }
    }

    // Seam triangles (vertices spanning two matrix slots) fit no per-slot BLAS.
    // They must be rerouted EVERY frame — the dynamic buffer is per-frame —
    // otherwise rigid-group terrain meshes show holes along their slot seams.
    {
        uint32_t crossCount = 0;
        for (uint32_t t = 0; t + 2 < draw.indexCount; t += 3) {
            const uint32_t s0 = slotOfVert(draw.indices[t]);
            const uint32_t s1 = slotOfVert(draw.indices[t + 1]);
            const uint32_t s2 = slotOfVert(draw.indices[t + 2]);
            if (s0 != s1 || s1 != s2) ++crossCount;
        }
        if (crossCount) {
            const auto viewTris = decode_triangles(draw);
            const uint32_t n = static_cast<uint32_t>(
                std::min<size_t>(viewTris.size(), draw.indexCount / 3));
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t s0 = slotOfVert(draw.indices[t*3]);
                const uint32_t s1 = slotOfVert(draw.indices[t*3 + 1]);
                const uint32_t s2 = slotOfVert(draw.indices[t*3 + 2]);
                if (s0 == s1 && s1 == s2) continue;
                if (!push_dynamic_triangle(viewTris[t])) break;
                ++m_crossTrisDyn;
            }
        }
    }

    if (!anyMissing) return true;
    if (!m_rawMode && m_entries.size() + m_pending.size() >= kMaxEntries) return true;

    // Pass 2 (once per new mesh): decode raw-local triangles and partition by
    // slot.  Triangles spanning two slots (true skinning seams) are dropped —
    // rigid matrix groups have none.
    auto allTris = decode_triangles_local(draw);
    if (allTris.empty()) return false;
    const uint32_t triCount = static_cast<uint32_t>(
        std::min<size_t>(allTris.size(), draw.indexCount / 3));
    const uint32_t fp = compute_content_fingerprint(draw);

    bool queuedAny = false;
    for (uint32_t s = 0; s < 10; ++s) {
        if (!(usedMask & (1u << s))) continue;
        const BlasKey key = slotKey(s);
        if (m_entries.count(key) || m_pendingKeys.count(key)) continue;

        std::vector<Triangle> tris;
        for (uint32_t t = 0; t < triCount; ++t) {
            const uint32_t i0 = draw.indices[t*3+0];
            const uint32_t i1 = draw.indices[t*3+1];
            const uint32_t i2 = draw.indices[t*3+2];
            if (slotOfVert(i0) == s && slotOfVert(i1) == s && slotOfVert(i2) == s)
                tris.push_back(allTris[t]);
        }
        if (tris.empty()) continue;
        if (!m_rawMode && m_entries.size() + m_pending.size() >= kMaxEntries) break;
        m_pendingKeys.insert(key);
        m_pending.push_back({ key, std::move(tris), fp });
        queuedAny = true;
    }
    return queuedAny || !anyMissing;
}

bool BlasCache::push_dynamic_triangle(const Triangle& t) {
    if (!m_rawMode && m_dynamicTrisBuf.size() >= kMaxDynTris) { m_dynCapHit = true; return false; }
    if (!m_rawMode && m_maxDistSq > 0.f) {
        const float cx = (t.a.x + t.b.x + t.c.x) * (1.f / 3.f);
        const float cy = (t.a.y + t.b.y + t.c.y) * (1.f / 3.f);
        const float cz = (t.a.z + t.b.z + t.c.z) * (1.f / 3.f);
        if (cx*cx + cy*cy + cz*cz > m_maxDistSq) { ++m_dynCulledDist; return true; }
    }
    m_dynamicTrisBuf.push_back(t);
    return true;
}

void BlasCache::append_dynamic_triangles(const AuroraGxCaptureDraw& draw) {
    // Decode view-space triangles for the GPU LBVH.  Apply the same per-triangle
    // distance filter as GeometryCollector (set via set_max_distance()) so that
    // characters beyond the AO range don't pollute the LBVH with out-of-range data.
    if (!m_rawMode && m_dynamicTrisBuf.size() >= kMaxDynTris) {
        m_dynCapHit = true;  // this draw's skinned tris dropped whole
        return;
    }
    auto viewTris = decode_triangles(draw);
    for (const Triangle& t : viewTris)
        if (!push_dynamic_triangle(t)) break;
}

uint32_t BlasCache::flush() {
    const auto t0 = std::chrono::high_resolution_clock::now();

    // Process at most kMaxBuildsPerFrame entries per call to spread CPU/GPU cost
    // over multiple frames.  Remaining entries stay in m_pending for the next flush.
    // RAW mode: no budget — everything recorded this frame is built this frame.
    const uint32_t built = static_cast<uint32_t>(
        m_rawMode ? m_pending.size()
                  : std::min(m_pending.size(), size_t(kMaxBuildsPerFrame)));

    for (uint32_t pi = 0; pi < built; ++pi) {
        auto& p = m_pending[pi];
        Entry entry{};
        entry.bvh.build(p.localTris);
        if (entry.bvh.empty()) continue;

        entry.localAabb  = entry.bvh.nodes()[0].bounds;
        entry.triCount   = static_cast<uint32_t>(entry.bvh.tris().size());
        entry.nodeCount  = entry.bvh.node_count();
        entry.lastSeenFrame = m_frame;
        entry.contentFp  = p.contentFp;

        m_entries[p.key] = std::move(entry);
        ++m_seenThisFrame;
        ++m_generation;
    }
    // Remove only the processed entries; keep the rest for next frame.
    for (uint32_t pi = 0; pi < built; ++pi)
        m_pendingKeys.erase(m_pending[pi].key);
    m_pending.erase(m_pending.begin(), m_pending.begin() + built);

    // Update stats (evictedLastFrame is set by advance_frame()).
    uint64_t totalBytes = 0;
    for (auto& [k, e] : m_entries)
        totalBytes += uint64_t(e.nodeCount) * sizeof(GpuNode)
                    + uint64_t(e.triCount)  * sizeof(GpuTri);

    m_lastStats.totalCached   = static_cast<uint32_t>(m_entries.size());
    m_lastStats.pendingCount  = static_cast<uint32_t>(m_pending.size());
    m_lastStats.seenThisFrame = m_seenThisFrame;
    m_lastStats.newThisFrame  = built;
    m_lastStats.gpuBytesTotal = totalBytes;
    m_lastStats.dynTriCount   = static_cast<uint32_t>(m_dynamicTrisBuf.size());
    m_lastStats.flushMs = std::chrono::duration<float, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();
    // Note: rejectedDirect/rejectedSkinned/totalCallsThisFrame are committed in
    // advance_frame() instead, so they reflect the completed frame's draws.

    return built;
}

void BlasCache::clear_all() {
    if (!m_entries.empty() || !m_pending.empty()) {
        m_entries.clear();
        m_pending.clear();
        m_pendingKeys.clear();
        ++m_generation;
        ++m_evictionGeneration;
    }
    m_dynContentKeys.clear();
}

void BlasCache::advance_frame() {
    uint32_t evicted = 0;
    if (m_rawMode) {
        // RAW mode: drop the entire cache so next frame re-decodes and re-builds
        // every mesh from that frame's draws.  Runs after TlasBuilder::build()
        // has already copied this frame's BVH data into its staging buffers.
        if (!m_entries.empty()) {
            evicted = static_cast<uint32_t>(m_entries.size());
            m_entries.clear();
            ++m_generation;
            ++m_evictionGeneration;
        }
    }
    // Non-raw: no time-based eviction — entries persist until clear_all() on
    // stage change so off-screen occluders keep casting shadows.
    m_lastStats.evictedLastFrame = evicted;

    // Commit per-draw counters before resetting them.
    m_lastStats.rejectedDirect      = m_rejectedDirect;
    m_lastStats.rejectedSkinned     = m_rejectedSkinned;
    m_lastStats.totalCallsThisFrame = m_totalCallsThisFrame;
    m_lastStats.dynTriCulledDist    = m_dynCulledDist;
    m_lastStats.dynCapHit           = m_dynCapHit;
    m_lastStats.crossTrisDyn        = m_crossTrisDyn;
    m_lastStats.dynContentKeys      = static_cast<uint32_t>(m_dynContentKeys.size());
    m_lastStats.recordMs            = m_recordMsAccum;
    // Save instance count from the just-completed aurora_end_frame before deferring the clear.
    m_lastStats.instanceCount       = static_cast<uint32_t>(m_instances.size());

    // Deferred clear: don't destroy instances yet — PreDraw() reads them after advance_frame().
    // The actual clear happens at the start of the first record_draw() in the next aurora frame.
    m_instancesClearPending = true;
    m_seenThisFrame       = 0;
    m_rejectedDirect      = 0;
    m_rejectedSkinned     = 0;
    m_totalCallsThisFrame = 0;
    m_dynCulledDist       = 0;
    m_dynCapHit           = false;
    m_crossTrisDyn        = 0;
    ++m_frame;
}

} // namespace dusk::rtao
