#pragma once
#include "blas_cache.hpp"
#include "bvh.hpp"
#include <webgpu/webgpu.h>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dusk::rtao {

// Builds a world-space Top-Level Acceleration Structure (TLAS) each frame from
// the BlasCache instance list.  Each qualifying draw-call instance becomes one
// TLAS leaf.  Produces four GPU buffers consumed by the Phase 3 AO shader:
//
//   tlas_node_buf  — BVH nodes over world-space AABBs (BvhNode / GpuNode format)
//   instance_buf   — per-instance worldToLocal + BLAS offsets (GpuTlasInstance)
//   blas_node_buf  — monolithic BLAS node buffer (all cached BLASes concatenated)
//   blas_tri_buf   — monolithic BLAS tri buffer
//
// Call order each frame (from the post-render callback, after BlasCache::flush):
//   1. build(cache, viewMtx) — CPU SAH BVH over world-space AABBs, matrix inversion
//   2. flush(device)         — upload all four GPU buffers
//   3. advance_frame()       — reset per-frame CPU state (from afterDraw)
class TlasBuilder {
public:
    // 64 bytes — worldToLocal for ray transform + offsets into monolithic buffers.
    struct GpuTlasInstance {
        float    worldToLocal[3][4]; // world→local; camera-independent (view factors cancel)
        uint32_t blasNodeOffset; // first node index in monolithic blas_node_buf
        uint32_t blasTriOffset;  // first tri  index in monolithic blas_tri_buf
        uint32_t blasNodeCount;
        uint32_t blasTriCount;
    };
    static_assert(sizeof(GpuTlasInstance) == 64);

    struct Stats {
        uint32_t tlasNodeCount;
        uint32_t instanceCount;    // TLAS leaves after dedup
        uint32_t dedupRejected;    // exact (blasKey, pnMtx) duplicates removed
        uint32_t blasEntryCount;   // unique BLASes referenced by instances
        uint32_t blasNodeTotal;    // nodes in monolithic buffer
        uint32_t blasTriTotal;     // tris  in monolithic buffer
        float    rootAabbMin[3];
        float    rootAabbMax[3];
        uint64_t gpuBytesTotal;
        float    buildMs;          // CPU time for build() this frame (ms)
        float    flushMs;          // CPU time for flush() this frame (ms)
        bool     cached;      // true when TLAS BVH nodes were reused (world-space geometry unchanged)
        bool     instCached;  // true when instance buffer was also reused (worldToLocal unchanged)
        uint32_t dynBlasNodeCount; // dynamic (skinned) BLAS nodes uploaded this frame
        uint32_t dynBlasTriCount;  // dynamic (skinned) BLAS tris uploaded this frame
        uint32_t persistedInstances; // instance-cache size (includes currently unseen entries)
        uint32_t persistSkippedNoBlas; // persisted entries NOT emitted: their BLAS left the cache
        uint32_t persistPurgedUnstable; // persisted entries purged this build by the stability rule
        // Key-churn diagnostics: how many upserts inserted a NEW key vs refreshed
        // an existing one, and for sampled inserts that have an older sibling
        // entry with the same blasKey, the nearest sibling's worldToLocal delta
        // (max abs component, split by translation column vs rotation part).
        // Persistent churn (inserted ≈ instance count every frame) with small
        // deltas = quantization jitter; large deltas = genuinely animated
        // transforms (e.g. swaying trees).
        uint32_t persistInserted;
        uint32_t persistRefreshed;
        float    persistJitterT;
        float    persistJitterR;
    };

    // On-demand structural validation — run once per frame when m_validateNext is set.
    struct Validation {
        bool     ran          = false;
        bool     tlasLeafOk   = true;
        bool     blasRangeOk  = true;
        uint32_t badLeaves    = 0;
        uint32_t badInstances = 0;
        uint32_t instanceCount = 0;
        uint32_t blasNodeBufSize = 0;
        uint32_t blasTriBufSize  = 0;
        uint32_t tlasNodeCount   = 0;
    };

    void request_validation() { m_validateNext = true; }
    const Validation& last_validation() const { return m_lastValidation; }

    // Debug: when true, the dynamic (skinned) BLAS is excluded from the TLAS.
    // Use to verify static-geometry caching without animated characters dirtying the hash.
    void set_exclude_skinned(bool v) { m_excludeSkinned = v; }

    // Debug: when true, always run the full slow-path rebuild every frame (disables the
    // fast-path instance-list check and structural-hash caching).  Use to rule out stale
    // TLAS data as the cause of artifacts in large areas.
    void set_force_rebuild(bool v) { m_forceRebuild = v; }

    // Diagnostic RAW mode: implies force-rebuild AND disables instance
    // persistence (the TTL is ignored, the persisted cache is not emitted).
    // Together with BlasCache raw mode the traced world becomes a pure function
    // of the current frame's draw calls — nothing cached, nothing carried over.
    void set_raw_mode(bool v) { m_rawMode = v; }

    ~TlasBuilder();

    // Persist TLAS instances for a TTL after their source draw disappears.
    // The game frustum/fog/LOD-culls draws per frame; a TLAS built from only
    // this frame's draws makes off-screen or distance-culled occluders' shadows
    // pop in and out.  Instance transforms are camera-independent (worldToLocal),
    // so a stale entry stays valid unless the object itself moves — a moved
    // object leaves a ghost shadow for at most ttl frames.  0 disables.
    void set_instance_ttl(uint32_t frames) { m_instanceTtl = frames; }
    uint32_t instance_ttl() const { return m_instanceTtl; }

    // Drop the persistent instance cache.  Call on stage change together with
    // BlasCache::clear_all() — persisted placements from the previous stage
    // would otherwise cast ghost shadows into the new one.
    void clear_persistent() { m_instCache.clear(); }

    // Set this frame's dynamic (skinned) geometry: a world-space BVH re-uploaded
    // every frame into the tail of the monolithic BLAS buffers and referenced by
    // one identity-transform TLAS instance.  Node/tri data is copied out.
    // Call before build(); pass nullptr (or an empty BVH) to clear.
    void set_dynamic_blas(const Bvh* bvh);

    // CPU phase: collect instances, compute world-space AABBs, build SAH BVH.
    // viewMtx is the 4×4 GX world→view matrix (row-major).  Call after BlasCache::flush().
    void build(const BlasCache& cache, const float viewMtx[4][4]);

    // GPU phase: upload TLAS nodes, instance table, and (if cache changed) BLAS buffers.
    void flush(WGPUDevice device);

    // Reset per-frame CPU state.  Call from afterDraw().
    void advance_frame();

    Stats      last_stats()    const { return m_lastStats; }
    bool       is_ready()      const { return m_tlasNodeBuf != nullptr; }
    WGPUBuffer tlas_node_buf() const { return m_tlasNodeBuf; }
    WGPUBuffer instance_buf()  const { return m_instanceBuf; }
    WGPUBuffer blas_node_buf() const { return m_blasNodeBuf; }
    WGPUBuffer blas_tri_buf()  const { return m_blasTriBuf; }

    // Debug: write every TLAS instance's BLAS triangles, transformed to world
    // space, as an OBJ — the literal geometry rays trace against this frame.
    bool dump_world_obj(const char* path) const;

    // Returns the world-space AABB of each TLAS leaf for debug overlays.
    void get_instance_world_aabbs(std::vector<AABB>& out) const {
        out.clear();
        out.reserve(m_instances.size());
        for (const auto& ci : m_instances) out.push_back(ci.worldAabb);
    }

private:
    struct CpuInstance {
        AABB     worldAabb;
        AABB     localAabb;     // cached for fast-path worldAabb recompute without map lookup
        BlasKey  blasKey;       // cached for fast-path draw-source verification
        float    worldToLocal[3][4];
        uint32_t blasNodeOffset;
        uint32_t blasTriOffset;
        uint32_t blasNodeCount;
        uint32_t blasTriCount;
    };

    std::vector<BvhNode>     m_tlasNodes;
    std::vector<CpuInstance> m_instances;

    // BLAS offset lookup: blasKey → (nodeOffset, triOffset)
    std::unordered_map<BlasKey, std::pair<uint32_t,uint32_t>, BlasKeyHash> m_blasOffsets;
    uint32_t m_lastBlasGeneration     = UINT32_MAX;
    uint32_t m_lastEvictionGeneration = UINT32_MAX;

    // Staging data for static monolithic BLAS buffers (rebuilt incrementally).
    std::vector<BlasCache::GpuNode> m_pendingBlasNodes;
    std::vector<BlasCache::GpuTri>  m_pendingBlasTris;
    bool     m_blasNodesDirty        = false;
    bool     m_blasFullRebuildPending = false; // true after eviction: re-upload everything
    uint32_t m_staticBlasNodeCount   = 0;
    uint32_t m_staticBlasTriCount    = 0;
    uint32_t m_uploadedNodeCount     = 0;  // how many nodes are already on the GPU
    uint32_t m_uploadedTriCount      = 0;  // how many tris  are already on the GPU

    // Static BLAS GPU buffer capacity (in node / tri count, not bytes).
    uint32_t m_blasNodeBufCapacity = 0;
    uint32_t m_blasTriBufCapacity  = 0;

    // Per-frame GPU buffers (uploaded each frame)
    WGPUBuffer m_tlasNodeBuf    = nullptr;
    uint32_t   m_tlasNodeBufCap = 0;  // node count the current buffer was sized for
    WGPUBuffer m_instanceBuf    = nullptr;
    uint32_t   m_instanceBufCap = 0;  // instance count the current buffer was sized for

    // Static-only BLAS buffer (stable across frames when no new entries added/evicted).
    WGPUBuffer m_blasNodeBuf = nullptr;
    WGPUBuffer m_blasTriBuf  = nullptr;

    // Per-frame instance dedup (reused scratch, cleared each build()).
    std::unordered_set<size_t> m_dedupSeen;

    // Dynamic (skinned) BLAS: world-space per-frame BVH appended after the
    // static region of the monolithic buffers via one identity instance.
    std::vector<BvhNode>  m_dynNodes;
    std::vector<Triangle> m_dynTris;
    AABB m_dynAabb;
    bool m_hadDynLastBuild = false;  // disables the fast path across dyn transitions

    // Persistent instance cache: keyed by (blasKey, quantized worldToLocal).
    // Persistence is earned by placement stability: an entry that vanishes
    // before kMinStableFrames at one placement is dropped immediately — moving
    // objects (character bone parts, pushed props) spawn a new placement every
    // frame and must not leave ghost trails.
    struct PersistedInstance { CpuInstance ci; uint32_t lastSeen = 0; uint32_t firstSeen = 0; };
    static constexpr uint32_t kMinStableFrames     = 10;
    // Grace period before purging a not-yet-stable placement: absorbs key
    // flip-flop from quantization boundaries without letting moving objects
    // leave more than a fraction of a second of ghost trail.
    static constexpr uint32_t kUnstableGraceFrames = 30;
    std::unordered_map<uint64_t, PersistedInstance> m_instCache;
    // Effectively infinite: instances persist until the stage changes
    // (clear_persistent()).  Any frame-count TTL re-exposes the game's
    // aggressive draw culling as shadow pop-in — off-screen occluders must
    // keep casting shadows for however long the player stays in the area.
    uint32_t m_instanceTtl = UINT32_MAX;
    uint32_t m_buildFrame  = 0;

    bool     m_excludeSkinned   = false; // debug: skip dynamic BLAS instance
    bool     m_forceRebuild     = false; // debug: always run full slow-path rebuild
    bool     m_rawMode          = false; // debug: force rebuild + no instance persistence

    // Split-hash caching: structural hash covers world-space AABBs + BLAS refs.
    // Instance hash covers worldToLocal — both camera-independent, so pure camera
    // motion re-uploads nothing.
    uint64_t m_lastStructHash   = 0;
    uint64_t m_lastInstHash     = 0;
    bool     m_tlasNodesDirty   = true;  // rebuild BVH nodes
    bool     m_tlasInstDirty    = true;  // re-upload instance buffer
    uint64_t m_lastTlasGpuBytes = 0;
    std::vector<uint32_t> m_lastPerm;    // sort permutation from last BVH build

    // Fast-path state: skip full instance rebuild when draw call list is identical.
    // m_instanceDrawIdx[i] = index in cache.instances() that produced m_instances[i] (sorted order).
    std::vector<uint32_t> m_instanceDrawIdx;
    uint32_t m_lastCacheInstCount    = UINT32_MAX; // cache.instances().size() last slow-path frame
    uint64_t m_lastCacheInstBlasHash = 0;          // blasKey-only hash of cache.instances()

    Stats      m_lastStats{};
    Validation m_lastValidation{};
    bool       m_validateNext = false;
};

} // namespace dusk::rtao
