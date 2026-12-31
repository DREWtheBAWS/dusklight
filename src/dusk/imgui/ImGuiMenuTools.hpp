#ifndef DUSK_IMGUI_MENUTOOLS_HPP
#define DUSK_IMGUI_MENUTOOLS_HPP

#include <aurora/aurora.h>
#include <mutex>
#include <queue>
#include <string>

#include "imgui.h"
#include "ImGuiSaveEditor.hpp"
#include "ImGuiStateShare.hpp"
#include "dusk/rtao/geometry_collector.hpp"
#include "dusk/rtao/blas_cache.hpp"
#include "dusk/rtao/tlas_builder.hpp"
#include "dusk/rtao/depth_viewer.hpp"
#include "dusk/rtao/ao_pass.hpp"
#include "dusk/rtao/ao_denoise.hpp"
#include "dusk/rtao/ao_temporal.hpp"
#include "dusk/rtao/ao_composite.hpp"
#include "dusk/rtao/bvh.hpp"

namespace dusk {
    class ImGuiMenuTools {
    public:
        ImGuiMenuTools();
        void draw();
        void afterDraw();

		void ShowDebugOverlay();
		void ShowCameraOverlay();
		void ShowProcessManager();
		void ShowHeapOverlay();
		void ShowStubLog();
        void ShowBloomWindow();
        void ShowPlayerInfo();
        void ShowAudioDebug();
        void ShowSaveEditor();
        void ShowStateShare();
        void ShowInputViewer();
        void ShowActorSpawner();
        void ShowRtaoCaptureWindow();

    private:
		bool m_showDebugOverlay = false;
		int m_debugOverlayCorner = 2; // bottom-left

		bool m_showCameraOverlay = false;
		int m_cameraOverlayCorner = 3;

		bool m_showProcessManagement = false;

		bool m_showHeapOverlay = false;

		bool m_showStubLog = false;

        bool m_showBloomWindow = false;

        bool m_showAudioDebug = false;

		bool m_showPlayerInfo = false;
		int m_playerInfoOverlayCorner = 1; // top-right

		bool m_showSaveEditor = false;
        ImGuiSaveEditor m_saveEditor;

        bool m_showStateShare = false;
        ImGuiStateShare m_stateShare;

        bool m_showActorSpawner = false;
        int m_inputOverlayCorner = 3;
        std::string m_controllerName;

        bool  m_showRtaoCapture   = false;
        bool  m_captureInstalled  = false; // true once install() has been called
        bool  m_excludeSkinned  = false;  // debug: skip dynamic LBVH for skinned meshes
        // Diagnostic RAW mode: full BLAS+TLAS rebuild from scratch every frame,
        // no caches, no entry/triangle caps, no distance/frustum culls — the
        // traced world is a pure function of this frame's draw calls.  Expect a
        // heavy FPS hit.  Toggle in the RTAO Capture window; default OFF now
        // that the stage-scoped persistence path is the one under test.
        bool  m_rtaoRawMode     = false;
        bool     m_aoEnabled          = true;   // apply composite pass to the EFB
        float    m_aoStrength         = 1.0f;   // [0,1] blend factor for AO composite
        bool     m_shadowEnabled      = true;   // run RT shadow pass each frame
        float    m_shadowStrength     = 0.0f;   // [0,1] blend factor for shadow composite
        bool     m_denoiseEnabled     = true;
        float    m_preUiMs            = 0.f;  // CPU ms of the whole preUICb body (last frame)
        float    m_rtEncodeMs         = 0.f;  // CPU ms of the RT section: TLAS build → composite
        int      m_denoiseIterations  = 3;    // temporal accumulation covers the rest
        float    m_denoiseSigmaZ      = 1.0f;
        float    m_denoiseSigmaL      = 1.0f;
        bool     m_temporalEnabled    = true;   // temporal accumulation (AO + shadow)
        float    m_temporalAlphaMin   = 0.1f;   // min blend factor; 1.0 = temporal off per-pixel
        float    m_temporalDepthEps   = 0.02f;  // reprojection depth-mismatch tolerance
        float    m_dynBlasBuildMs     = 0.f;    // CPU ms: skinned world-transform + BVH build (afterDraw)
        // Main-thread snapshots taken in afterDraw() once the frame's draws are
        // complete.  The pre-UI callback runs on the render worker concurrently
        // with the NEXT frame's draws on the main thread, so it must not read
        // live collector/cache state — only these snapshots, and only under
        // m_rtPrepMutex.  The mutex also bundles the camera snapshot with the
        // matching TLAS state: both embed the view matrix, so mixing frames
        // breaks ray transforms (visible as an all-red root-AABB debug view).
        std::mutex                                m_rtPrepMutex;
        dusk::rtao::GeometryCollector::CameraData m_camSnapshot{};
        // Scratch for the per-frame skinned BLAS (world-space tris + CPU BVH),
        // built in afterDraw() and copied into the TlasBuilder under the mutex.
        std::vector<dusk::rtao::Triangle>         m_dynWorldTris;
        dusk::rtao::Bvh                           m_dynBlasBvh;
        dusk::rtao::BlasCache          m_blasCache;   // declared before m_collector (callback sets up pointer)
        dusk::rtao::TlasBuilder        m_tlasBuilder;
        dusk::rtao::GeometryCollector  m_collector;
        dusk::rtao::DepthTextureViewer m_depthViewer;
        dusk::rtao::AoPass             m_aoPass;
        dusk::rtao::AoTemporalPass     m_temporalPass;
        dusk::rtao::AoTemporalPass     m_shadowTemporalPass;
        dusk::rtao::AoDenoisePass      m_denoisePass;
        dusk::rtao::AoDenoisePass      m_shadowDenoisePass;
        dusk::rtao::AoCompositePass    m_compositePass;
    };
}

#endif  // DUSK_IMGUI_MENUTOOLS_HPP
