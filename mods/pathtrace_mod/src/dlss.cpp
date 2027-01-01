#include "dlss.hpp"

#ifdef PATHTRACE_DLSS

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fmt/format.h>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_helpers_dlssd_d3d.h>

namespace pt {

struct Dlss::Impl {
    ID3D12Device* device = nullptr;
    LogFn log;
    bool started = false;
    std::atomic<bool> usable = false;
    NVSDK_NGX_Parameter* params = nullptr;
    NVSDK_NGX_Handle* feature = nullptr;
    uint32_t size[4] = {};

    bool check(NVSDK_NGX_Result result, const char* what) {
        if (NVSDK_NGX_SUCCEED(result)) {
            return true;
        }
        log(true, fmt::format("DLSS: {} failed ({:#010x})", what, static_cast<uint32_t>(result)));
        usable = false;
        return false;
    }

    void release() {
        if (feature != nullptr) {
            NVSDK_NGX_D3D12_ReleaseFeature(feature);
            feature = nullptr;
        }
    }
};

Dlss::Dlss() : m(std::make_unique<Impl>()) {}
Dlss::~Dlss() = default;

void Dlss::init(ID3D12Device* device, LogFn log) {
    m->device = device;
    m->log = std::move(log);

    // Next to the game, or where the SDK was when this was built.
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const std::wstring nearby = std::filesystem::path{exe}.parent_path().wstring();
    const wchar_t* paths[] = {nearby.c_str(), PATHTRACE_DLSS_DIR};
    std::error_code ignored;
    bool found = false;
    for (const wchar_t* path : paths) {
        found = found ||
                std::filesystem::exists(std::filesystem::path{path} / L"nvngx_dlssd.dll", ignored);
    }
    if (!found) {
        m->log(false, "DLSS: nvngx_dlssd.dll not found");
        return;
    }

    const auto data = std::filesystem::temp_directory_path(ignored);
    NVSDK_NGX_FeatureCommonInfo info{};
    info.PathListInfo = {paths, static_cast<unsigned int>(std::size(paths))};
    info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
    const NVSDK_NGX_Result result =
        NVSDK_NGX_D3D12_Init_with_ProjectID("6c1f0a52-7d0e-4b0c-9a6e-3f5b8d2e41c7",
            NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0", data.c_str(), device, &info);
    if (NVSDK_NGX_FAILED(result)) {
        m->log(false, fmt::format("DLSS: not available ({:#010x})", static_cast<uint32_t>(result)));
        return;
    }
    m->started = true;
    if (!m->check(NVSDK_NGX_D3D12_GetCapabilityParameters(&m->params), "reading what it can do")) {
        return;
    }
    int available = 0;
    int reason = 0;
    m->params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &available);
    m->params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &reason);
    m->usable = available != 0;
    m->log(false, m->usable ? std::string{"DLSS: Ray Reconstruction is available"} :
                              fmt::format("DLSS: no Ray Reconstruction here ({:#010x})",
                                  static_cast<uint32_t>(reason)));
}

void Dlss::shutdown() {
    m->release();
    if (m->params != nullptr) {
        NVSDK_NGX_D3D12_DestroyParameters(m->params);
    }
    if (m->started) {
        NVSDK_NGX_D3D12_Shutdown1(m->device);
    }
    m = std::make_unique<Impl>();
}

bool Dlss::available() const {
    return m->usable;
}

bool Dlss::matches(
    uint32_t width, uint32_t height, uint32_t outputWidth, uint32_t outputHeight) const {
    return m->feature != nullptr && m->size[0] == width && m->size[1] == height &&
           m->size[2] == outputWidth && m->size[3] == outputHeight;
}

bool Dlss::prepare(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height,
    uint32_t outputWidth, uint32_t outputHeight) {
    if (!m->usable || matches(width, height, outputWidth, outputHeight)) {
        return m->usable;
    }
    const auto start = std::chrono::steady_clock::now();
    m->release();
    NVSDK_NGX_DLSSD_Create_Params create{};
    create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
    create.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
    create.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
    create.InWidth = width;
    create.InHeight = height;
    create.InTargetWidth = outputWidth;
    create.InTargetHeight = outputHeight;
    create.InPerfQualityValue = width == outputWidth ? NVSDK_NGX_PerfQuality_Value_DLAA :
                                                       NVSDK_NGX_PerfQuality_Value_MaxPerf;
    create.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                                  NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                                  NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
    if (!m->check(NGX_D3D12_CREATE_DLSSD_EXT(list, 1, 1, &m->feature, m->params, &create),
            "creating Ray Reconstruction"))
    {
        m->feature = nullptr;
        return false;
    }
    m->size[0] = width;
    m->size[1] = height;
    m->size[2] = outputWidth;
    m->size[3] = outputHeight;
    m->log(false,
        fmt::format("DLSS: {}x{} to {}x{}, ready after {:.0f} ms", width, height, outputWidth,
            outputHeight,
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start)
                .count()));
    return true;
}

bool Dlss::evaluate(ID3D12GraphicsCommandList* list, const Inputs& inputs) {
    NVSDK_NGX_D3D12_DLSSD_Eval_Params eval{};
    eval.pInColor = inputs.color;
    eval.pInNormals = inputs.normals;
    eval.pInMotionVectors = inputs.motion;
    eval.pInDiffuseAlbedo = inputs.diffuse;
    eval.pInSpecularAlbedo = inputs.specular;
    eval.pInDepth = inputs.depth;
    eval.pInOutput = inputs.output;
    eval.InRenderSubrectDimensions = {inputs.width, inputs.height};
    eval.InJitterOffsetX = inputs.jitter[0];
    eval.InJitterOffsetY = inputs.jitter[1];
    eval.InReset = inputs.reset ? 1 : 0;
    eval.InMVScaleX = 1.0f;
    eval.InMVScaleY = 1.0f;
    return m->check(NGX_D3D12_EVALUATE_DLSSD_EXT(list, m->feature, m->params, &eval),
        "running Ray Reconstruction");
}

}  // namespace pt

#else

namespace pt {

struct Dlss::Impl {};

Dlss::Dlss() = default;
Dlss::~Dlss() = default;
void Dlss::init(ID3D12Device*, LogFn) {}
void Dlss::shutdown() {}
bool Dlss::available() const {
    return false;
}
bool Dlss::matches(uint32_t, uint32_t, uint32_t, uint32_t) const {
    return false;
}
bool Dlss::prepare(ID3D12GraphicsCommandList*, uint32_t, uint32_t, uint32_t, uint32_t) {
    return false;
}
bool Dlss::evaluate(ID3D12GraphicsCommandList*, const Inputs&) {
    return false;
}

}  // namespace pt

#endif
