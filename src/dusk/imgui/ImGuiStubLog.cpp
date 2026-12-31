#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>
#include <mutex>

#include "dusk/logging.h"
#include "dusk/rtao/rt_camera_math.hpp"
#include "dusk/settings.h"
#include "dusk/main.h"
#include "d/d_kankyo.h"
#include "d/d_com_inf_game.h"
#include "imgui.h"
#include "ImGuiMenuTools.hpp"

namespace dusk {
    // RT stage-scoped cache tracking (afterDraw + diagnostics census).
    static std::string s_rtStageName;
    static uint32_t    s_rtStageClears = 0;

    static ImGuiTextBuffer StubLogBuffer;
    static std::vector<int> LineOffsets;
    static bool StubLogPaused;
    static std::mutex StubLogMutex;

    const char* LogLevelName(const AuroraLogLevel level) {
        switch (level) {
        case LOG_DEBUG:
            return "DEBUG";
        case LOG_INFO:
            return "INFO";
        case LOG_WARNING:
            return "WARNING";
        case LOG_ERROR:
            return "ERROR";
        case LOG_FATAL:
            return "FATAL";
        default:
            return "UNKNOWN";
        }
    }

    void SendToStubLog(AuroraLogLevel level, const char* module, const char* message) {
        if (StubLogPaused) {
            return;
        }

        std::lock_guard lock(StubLogMutex);

        if (StubLogBuffer.size() > 1024 * 1024) {
            DuskLog.warn("Stub log FULL. Dropping logs!");
            return;
        }

        LineOffsets.push_back(StubLogBuffer.size());
        const auto levelName = LogLevelName(level);
        StubLogBuffer.appendf("[%s | %s] %s\n", levelName, module, message);
    }

    void ImGuiMenuTools::ShowStubLog() {
        std::lock_guard lock(StubLogMutex);

        if (!m_showStubLog) {
            return;
        }

        if (ImGui::Begin("Stub log", &m_showStubLog)) {
            ImGui::Checkbox("Redirect stub log", &StubLogEnabled);
            ImGui::SameLine();
            ImGui::Checkbox("Pause", &StubLogPaused);

            ImGui::Text("Line count (this frame): %zu", LineOffsets.size());

            ImGui::Separator();

            if (ImGui::BeginChild("scrolling")) {
                ImGuiListClipper clipper;
                clipper.Begin(static_cast<int>(LineOffsets.size()));
                while (clipper.Step()) {
                    for (int idx = clipper.DisplayStart; idx < clipper.DisplayEnd; idx++) {
                        const char* lineStart = StubLogBuffer.begin() + LineOffsets[idx];
                        const char* lineEnd = idx == LineOffsets.size() - 1 ? StubLogBuffer.end() : StubLogBuffer.begin() + LineOffsets[idx + 1];
                        ImGui::TextUnformatted(lineStart, lineEnd);
                    }
                }

                clipper.End();
            }

            ImGui::EndChild();
        }

        ImGui::End();
    }

    void ClearPastFrame() {
        if (StubLogPaused) {
            return;
        }
        StubLogBuffer.clear();
        LineOffsets.clear();
    }

    void ImGuiMenuTools::afterDraw() {
        std::lock_guard lock(StubLogMutex);
        ClearPastFrame();
        m_collector.end_frame();

        // ---- Main-thread RT prep -------------------------------------------
        // This is the one point in the frame where the main thread is between
        // frames: all of this frame's draws are recorded and the next frame's
        // draws haven't started.  Everything that reads live collector/cache
        // state runs here; the pre-UI callback (render worker, concurrent with
        // the NEXT frame's draws) only encodes GPU work from the snapshots.

        // Lazy install/uninstall of the geometry capture callback.  Done here
        // (not in the pre-UI callback) because the capture callback fires on
        // this thread during the FIFO drain — installing from the same thread
        // avoids a cross-thread race on the callback pointer.
        const bool rtaoNeeded = m_showRtaoCapture || getSettings().game.rtaoEnabled.getValue();
        if (rtaoNeeded && !m_captureInstalled) {
            m_collector.install();
            m_captureInstalled = true;
        } else if (!rtaoNeeded && m_captureInstalled) {
            m_collector.uninstall();
            m_captureInstalled = false;
        }

        // Stage-scoped persistence: BLAS keys embed raw posArray pointers and
        // persisted TLAS instances embed world placements — both invalid across
        // a stage load (pointers recycled, world replaced).  Within a stage the
        // caches live forever so off-screen occluders keep casting shadows.
        {
            const char* stage = dusk::IsGameLaunched ? dComIfGp_getStartStageName() : nullptr;
            if (stage && s_rtStageName != stage) {
                s_rtStageName = stage;
                ++s_rtStageClears;
                m_blasCache.clear_all();
                m_tlasBuilder.clear_persistent();
            }
        }

        // RAW diagnostic mode: applied before flush() so the uncapped build
        // budget takes effect this frame.  See ImGuiMenuTools::m_rtaoRawMode.
        m_blasCache.set_raw_mode(m_rtaoRawMode);
        m_tlasBuilder.set_raw_mode(m_rtaoRawMode);
        if (m_rtaoRawMode) {
            m_collector.set_max_distance(0.f);
            m_collector.set_frustum_margin(0.f);
            m_collector.set_max_edge_length(0.f);
            m_blasCache.set_max_distance(0.f);
        }

        // Build pending SAH BVHs on the main thread (running them on the render
        // worker caused multi-second stalls when new areas were loaded).
        m_blasCache.flush();

        if (m_captureInstalled) {
            // When the debug capture window is closed, drive everything from
            // persistent settings (the window overrides these when visible).
            if (!m_showRtaoCapture) {
                const float dist = static_cast<float>(getSettings().game.rtaoRayLength.getValue());
                // Temporal accumulation multiplies effective rays/pixel, so the
                // presets drop from the pre-temporal {1,4,8}.
                static constexpr uint32_t kQualityRays[] = {1u, 2u, 4u};
                const int q = std::clamp(getSettings().game.rtaoQuality.getValue(), 0, 2);
                m_aoPass.set_params({kQualityRays[q], dist, 0.01f, 0u, 0u, 0.02f, 3000.f});
                m_aoStrength     = getSettings().game.rtaoIntensity.getValue();
                m_shadowEnabled  = getSettings().game.rtShadowEnabled.getValue();
                m_shadowStrength = getSettings().game.rtShadowIntensity.getValue();
                const int iters = getSettings().game.rtaoDenoiserIterations.getValue();
                m_denoiseIterations = iters;
                m_denoiseEnabled = (iters > 0);
                m_temporalEnabled = getSettings().game.rtaoTemporalEnabled.getValue();
                m_aoEnabled    = true;
                m_tlasBuilder.set_force_rebuild(false);
                if (!m_rtaoRawMode) {
                    m_collector.set_max_distance(dist * 4.f);
                    m_collector.set_frustum_margin(dist);
                    m_collector.set_max_edge_length(dist * 3.f);
                    // Dynamic-path distance cull disabled: far multi-slot static
                    // meshes (background mountain ranges, ~17k units) route
                    // through the dynamic path and the old ~3000-unit cull
                    // silently removed them from the RT world outside raw mode.
                    // Decode cost was already paid pre-cull; the kMaxDynTris cap
                    // still bounds the buffer.
                    m_blasCache.set_max_distance(0.f);
                }
            }
            // Triangle collection stays off: instances come from the BlasCache
            // callback; OBJ dumps force one collected frame via request_dump().
            m_collector.set_collect_triangles(false);

            // The camera snapshot and the TLAS both embed this frame's view
            // matrix; the render worker must never see one without the other,
            // so update them atomically under the RT prep mutex.
            std::lock_guard rtLock(m_rtPrepMutex);

            // Snapshot the camera committed by end_frame() above, and the game's
            // sun position (game state — must be read on this thread).
            // sun_light_pos is the world-space position GX uses for sun
            // diffuse/specular; plight_near_pos would aim rays at the floor.
            m_camSnapshot = m_collector.last_camera_data();

            // In-game, override with the game's authoritative camera.  Deriving
            // the camera from per-draw pnMtx heuristics breaks whenever a
            // reflection/effect pre-pass renders first at certain camera
            // positions (all-red root-AABB view, dead AO/shadows there).  We're
            // a native reimplementation — the real camera is directly readable.
            const view_class* gv = dusk::IsGameLaunched ? dComIfGd_getView() : nullptr;
            if (gv) { // null between IsGameLaunched and first scene init
                const f32 (*V)[4] = gv->viewMtx; // row-major world→view, 3×4
                const float r0len2 = V[0][0]*V[0][0] + V[0][1]*V[0][1] + V[0][2]*V[0][2];
                if (std::abs(r0len2 - 1.f) < 0.05f) { // sane rotation → camera initialized
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 4; ++c)
                            m_camSnapshot.view[r][c] = V[r][c];
                    m_camSnapshot.view[3][0] = 0.f;
                    m_camSnapshot.view[3][1] = 0.f;
                    m_camSnapshot.view[3][2] = 0.f;
                    m_camSnapshot.view[3][3] = 1.f;
                    // CameraData.proj uses the capture convention (column-major,
                    // proj[c][r]); the game's Mtx44 is row-major → transpose.
                    for (int r = 0; r < 4; ++r)
                        for (int c = 0; c < 4; ++c)
                            m_camSnapshot.proj[c][r] = gv->projMtx[r][c];
                    for (int i = 0; i < 3; ++i)
                        m_camSnapshot.worldPos[i] = -(V[0][i]*V[0][3] + V[1][i]*V[1][3] + V[2][i]*V[2][3]);
                    m_camSnapshot.valid = true;
                }
            }

            const cXyz& lightPos = g_env_light.sun_light_pos;
            m_camSnapshot.lightWorldPos[0] = lightPos.x;
            m_camSnapshot.lightWorldPos[1] = lightPos.y;
            m_camSnapshot.lightWorldPos[2] = lightPos.z;

            // Per-frame skinned BLAS: transform this frame's view-space skinned
            // triangles to world space and build a CPU BVH over them.  The
            // TlasBuilder appends it to the monolithic buffers as one
            // identity-transform instance — same traversal path as everything else.
            {
                const auto tDyn0 = std::chrono::high_resolution_clock::now();
                m_dynWorldTris.clear();
                const auto& viewTris = m_blasCache.dynamic_triangles();
                float invV[12];
                if (!m_excludeSkinned && !viewTris.empty() && m_camSnapshot.valid &&
                    dusk::rtao::compute_view_to_world(m_camSnapshot, invV)) {
                    m_dynWorldTris.reserve(viewTris.size());
                    auto xf = [&](const dusk::rtao::Vec3& p) {
                        return dusk::rtao::Vec3{
                            invV[0]*p.x + invV[1]*p.y + invV[2]*p.z  + invV[3],
                            invV[4]*p.x + invV[5]*p.y + invV[6]*p.z  + invV[7],
                            invV[8]*p.x + invV[9]*p.y + invV[10]*p.z + invV[11]};
                    };
                    for (const auto& t : viewTris)
                        m_dynWorldTris.push_back({xf(t.a), xf(t.b), xf(t.c)});
                }
                if (!m_dynWorldTris.empty()) {
                    m_dynBlasBvh.build(m_dynWorldTris);
                    m_tlasBuilder.set_dynamic_blas(&m_dynBlasBvh);
                } else {
                    m_tlasBuilder.set_dynamic_blas(nullptr);
                }
                m_dynBlasBuildMs = std::chrono::duration<float, std::milli>(
                    std::chrono::high_resolution_clock::now() - tDyn0).count();
            }

            // World-space TLAS over this frame's instances (must follow flush()
            // so newly built BLAS entries are visible).
            m_tlasBuilder.set_exclude_skinned(m_excludeSkinned);
            m_tlasBuilder.build(m_blasCache, m_camSnapshot.view);
        }

        // Remote diagnostics trigger: drop `rtao_dump_request.txt` in the working
        // directory to write rtao_instances.txt (every TLAS instance world AABB —
        // the exact RT world) + rtao_capture_cam.txt, and arm an uncapped OBJ
        // dump of the next captured frame.
        {
            static uint32_t s_dumpPoll = 0;
            std::error_code ec;
            if (++s_dumpPoll >= 30 && std::filesystem::exists("rtao_dump_request.txt", ec)) {
                s_dumpPoll = 0;
                std::filesystem::remove("rtao_dump_request.txt", ec);
                // Disable collection culls for the dump frame so the OBJ shows
                // everything the capture sees (normal values restored next frame).
                m_collector.set_max_distance(0.f);
                m_collector.set_frustum_margin(0.f);
                m_collector.set_max_edge_length(0.f);
                m_collector.request_dump("rtao_capture.obj");

                std::lock_guard rtLock(m_rtPrepMutex);
                std::ofstream cf("rtao_capture_cam.txt");
                cf << "camera_world " << m_camSnapshot.worldPos[0] << " "
                   << m_camSnapshot.worldPos[1] << " " << m_camSnapshot.worldPos[2] << "\n";
                cf << "light_world " << m_camSnapshot.lightWorldPos[0] << " "
                   << m_camSnapshot.lightWorldPos[1] << " " << m_camSnapshot.lightWorldPos[2] << "\n";
                for (int r = 0; r < 4; ++r)
                    cf << "view " << m_camSnapshot.view[r][0] << " " << m_camSnapshot.view[r][1]
                       << " " << m_camSnapshot.view[r][2] << " " << m_camSnapshot.view[r][3] << "\n";

                std::vector<dusk::rtao::AABB> aabbs;
                m_tlasBuilder.get_instance_world_aabbs(aabbs);
                std::ofstream inf("rtao_instances.txt");
                {
                    const auto ts = m_tlasBuilder.last_stats();
                    inf << "stage name=" << s_rtStageName << " clears=" << s_rtStageClears << "\n";
                    inf << "tlas emitted=" << ts.instanceCount
                        << " persisted=" << ts.persistedInstances
                        << " skippedNoBlas=" << ts.persistSkippedNoBlas
                        << " purgedUnstable=" << ts.persistPurgedUnstable << "\n";
                    const auto bs = m_blasCache.last_stats();
                    inf << "blas cached=" << bs.totalCached << " pending=" << bs.pendingCount
                        << " calls=" << bs.totalCallsThisFrame
                        << " rejDirect=" << bs.rejectedDirect << " rejSkinned=" << bs.rejectedSkinned
                        << " dynTris=" << bs.dynTriCount << " dynCulled=" << bs.dynTriCulledDist
                        << " capHit=" << (bs.dynCapHit ? 1 : 0)
                        << " cpuSkinnedKeys=" << bs.dynContentKeys
                        << " crossTrisDyn=" << bs.crossTrisDyn << "\n";
                    for (const auto& ri : m_blasCache.rejected_skinned_log())
                        inf << "rej verts=" << ri.vertCount << " tris=" << ri.triCount
                            << " slots=" << ri.slotCount << " crossTris=" << ri.crossTris
                            << " maxMtxDiff=" << ri.maxMtxDiff << "\n";
                    for (const auto& ni : m_collector.nozwrite_log())
                        inf << (ni.reason == 4 ? "colkeep" : "colrej")
                            << " reason=" << int(ni.reason)
                            << " verts=" << ni.vertCount << " tris=" << ni.triCount
                            << " alphaComp=" << int(ni.alphaComp0)
                            << " texAlpha=" << (ni.tex0HasAlpha ? 1 : 0)
                            << " blend=" << int(ni.blendMode)
                            << "/" << int(ni.blendFacSrc) << ":" << int(ni.blendFacDst)
                            << " zcmp=" << int(ni.depthCompare)
                            << " viewDist=" << ni.viewDist << "\n";
                }
                inf << "count " << aabbs.size() << "\n";
                for (const auto& a : aabbs)
                    inf << a.min.x << " " << a.min.y << " " << a.min.z << "  "
                        << a.max.x << " " << a.max.y << " " << a.max.z << "\n";

                // Ground truth: every BLAS triangle in world space.
                m_tlasBuilder.dump_world_obj("rtao_world.obj");
            } else if (s_dumpPoll >= 30) {
                s_dumpPoll = 0;
            }
        }

        m_blasCache.advance_frame();
        // m_tlasBuilder.advance_frame() intentionally NOT called: build() manages
        // m_instances internally, and TlasBuilder::flush() may still run on the
        // render worker for the frame just enqueued.
    }
}
