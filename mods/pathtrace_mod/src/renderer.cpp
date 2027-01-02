#include "renderer.hpp"

#include "dlss.hpp"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxcapi.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <mutex>
#include <unordered_map>

#include <dawn/native/D3D12Backend.h>
#include <webgpu/webgpu_cpp.h>

namespace pt {
namespace {

using Microsoft::WRL::ComPtr;

constexpr uint32_t kFramesInFlight = 3;
constexpr uint32_t kHeapSize = 32768;
constexpr uint32_t kFixedDescriptors = 48;  // screen textures; bindless resources come after
constexpr uint32_t kInputBase = 0;          // color, depth, normal SRVs
constexpr uint32_t kOutputBase = 3;         // output UAV followed by the internal images
constexpr uint32_t kImageCount = 38;
constexpr uint32_t kCloudImage = 29;       // the sky, shared with the game's renderer, and their shadow on the land
constexpr uint32_t kCloudWidth = 4096;     // as in clouds.hlsli, like the rest
constexpr uint32_t kCloudHeight = 512;
constexpr uint32_t kCloudGround = 256;
constexpr uint32_t kCloudTurns = 16;
constexpr uint32_t kMistImage = 25;        // two of them, and the ground
constexpr uint32_t kMistCells = 512;       // as in mist.hlsli
constexpr uint32_t kReflectionImage = 15;  // shared with the game's renderer
// What DLSS reads and, last, writes. Only exist while it runs.
constexpr uint32_t kDlssImages = 31;
constexpr DXGI_FORMAT kDlssFormats[] = {
    DXGI_FORMAT_R16G16B16A16_FLOAT,  // light
    DXGI_FORMAT_R16G16B16A16_FLOAT,  // normal and roughness
    DXGI_FORMAT_R16G16_FLOAT,        // motion
    DXGI_FORMAT_R16G16B16A16_FLOAT,  // diffuse color
    DXGI_FORMAT_R16G16B16A16_FLOAT,  // specular color
    DXGI_FORMAT_R32_FLOAT,           // depth
    DXGI_FORMAT_R16G16B16A16_FLOAT,  // output
};
constexpr uint32_t kDlssInputs = std::size(kDlssFormats) - 1;
static_assert(kDlssImages + std::size(kDlssFormats) == kImageCount);
static_assert(kOutputBase + 1 + kImageCount <= kFixedDescriptors);
constexpr uint64_t kUploadSize = 48ull << 20;
// Instance masks, same as in trace.hlsl.
constexpr uint32_t kMaskAll = 1;
constexpr uint32_t kMaskActor = 2;
constexpr uint32_t kMaskWater = 4;
constexpr uint32_t kMaskPaint = 8;
constexpr uint32_t kMaskRoom = 16;
constexpr uint32_t kTimestamps = 16;
constexpr uint64_t kReadbackSize = kTimestamps * 8 + kMaxProbes * 16;
constexpr uint64_t kFullBounceMaxPixels = 3'000'000;
constexpr uint32_t kGeomAlphaTest = GeomAlphaTest;

constexpr uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

// Mirrors struct Geom in res/common.hlsl.
struct GpuGeom {
    uint32_t buffer;
    uint32_t indexOffset;
    uint32_t skinOffset;
    uint32_t texture;
    uint32_t flags;
    uint32_t alphaRef;
    uint32_t matColor;
    uint32_t alphaTexture;
    float tint[4];
    float fadeTint[3];
    uint32_t fadeTexture;
    float fadeMatrix[4];
    float fadeOffset[2];
    uint32_t materialMap;
    uint32_t surface;
    uint32_t heightMap;
    uint32_t pad[3];
};
static_assert(sizeof(GpuGeom) == 112);

// Mirrors struct Motion in res/common.hlsl.
enum MotionKind : uint32_t { MotionNone, MotionRigid, MotionSkinned };
struct GpuMotion {
    uint32_t kind;
    uint32_t skinOffset;  // in last frame's buffer
    uint32_t pad[2];
    float change[3][4];  // last frame's matrix minus this frame's
};
static_assert(sizeof(GpuMotion) == 64);

// Where an object was in the last frame.
struct Pose {
    uint32_t mesh;
    uint64_t skinOffset;
    Matrix34 matrix;
};

struct Buffer {
    ComPtr<ID3D12Resource> resource;
    uint64_t size = 0;
    [[nodiscard]] D3D12_GPU_VIRTUAL_ADDRESS address() const {
        return resource ? resource->GetGPUVirtualAddress() : 0;
    }
};

struct Mesh {
    Buffer buffer;
    uint32_t descriptor = 0;
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    uint64_t indexOffset = 0;
    // Rigid models: one structure per combination of visible shapes.
    std::unordered_map<uint64_t, Buffer> blas;
};

struct Texture {
    ComPtr<ID3D12Resource> resource;
    uint32_t descriptor = 0;
};

struct Allocation {
    ID3D12Resource* resource = nullptr;
    uint64_t offset = 0;
    void* cpu = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS gpu = 0;
};

struct FrameSlot {
    ComPtr<ID3D12CommandAllocator> allocator;
    uint64_t fenceValue = 0;
    ComPtr<ID3D12Resource> upload;
    uint8_t* uploadCpu = nullptr;
    uint64_t uploadUsed = 0;
    std::vector<ComPtr<ID3D12Resource>> garbage;  // released once the slot comes around again
    std::vector<uint32_t> freedDescriptors;
    ComPtr<ID3D12Resource> readback;
    bool timed = false;
    std::vector<uint64_t> probes;  // keys of the results in readback, after the timings
};

struct SharedTexture {
    ComPtr<ID3D12Resource> resource;
    wgpu::SharedTextureMemory memory;
    wgpu::Texture texture;
    bool open = false;
};

enum PassId {
    PassTrace,
    PassBounce,
    PassTemporal,
    PassAtrous,
    PassExposure,
    PassResolve,
    PassReflect,
    PassShafts,
    PassMist,
    PassProbes,
    PassGuides,
    PassMotes,
    PassRelief,
    PassClouds,
    PassCount
};

}  // namespace

struct Renderer::Impl {
    ComPtr<ID3D12Device5> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12GraphicsCommandList4> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceNext = 0;
    uint64_t frameCounter = 0;
    std::array<FrameSlot, kFramesInFlight> slots;
    FrameSlot* slot = nullptr;

    ComPtr<ID3D12DescriptorHeap> heap;
    uint32_t descriptorSize = 0;
    std::vector<uint32_t> freeDescriptors;
    uint32_t nextDescriptor = kFixedDescriptors;

    ComPtr<ID3D12RootSignature> mainRoot;
    ComPtr<ID3D12RootSignature> skinRoot;
    std::array<ComPtr<ID3D12PipelineState>, PassCount> passes;
    ComPtr<ID3D12PipelineState> skinPass;

    ComPtr<ID3D12QueryHeap> queries;
    uint64_t timestampFrequency = 1;

    ComPtr<IDxcUtils> dxcUtils;
    ComPtr<IDxcCompiler3> dxcCompiler;

    wgpu::Device wgpuDevice;
    SharedTexture color;
    SharedTexture depth;
    SharedTexture normal;
    SharedTexture output;
    wgpu::TextureView outputView;
    SharedTexture reflection;  // also an internal image
    wgpu::TextureView reflectionView;
    SharedTexture clouds;  // also an internal image
    wgpu::TextureView cloudView;
    bool cloudsFresh = true;            // nothing in there yet
    uint32_t cloudsSettle = 0;          // frames until what is there may be blended with
    std::atomic<bool> cloudsReady = false;
    WGPUTextureFormat colorFormat = WGPUTextureFormat_Undefined;
    uint32_t width = 0;
    uint32_t height = 0;
    std::array<ComPtr<ID3D12Resource>, kImageCount> images;
    std::vector<Light> lastLights;
    bool historyValid = false;
    bool mistFresh = true;  // nothing in its images yet
    uint32_t mistIndex = 0;  // the one of its two images that counts
    uint32_t lightScale = 1;  // of the last frame
    Dlss dlss;
    uint32_t dlssMode = DlssOff;  // of the last frame
    std::array<uint32_t, 4> dlssWanted{};
    uint32_t dlssWaited = 0;  // frames since it changed

    std::unordered_map<uint32_t, Mesh> meshes;
    std::unordered_map<uint32_t, Texture> textures;
    std::array<Buffer, 2> skinnedBuffers;  // this frame's and the last one's
    uint32_t skinnedIndex = 0;
    std::unordered_map<uint64_t, Pose> poses;
    Buffer dynamicBlas;
    Buffer scratch;
    Buffer tlas;
    Buffer probeBuffer;
    std::vector<ProbeResult> probeResults;

    ShaderLoader loader;
    LogFn log;
    mutable std::mutex statsMutex;
    RendererStats latest;
    bool failed = false;
    std::atomic<bool> reload = false;

    bool check(HRESULT hr, const char* what) {
        if (SUCCEEDED(hr)) {
            return true;
        }
        if (!failed) {
            failed = true;
            log(true, fmt::format("{} failed: {:#010x} (device state {:#010x})", what,
                          static_cast<uint32_t>(hr),
                          static_cast<uint32_t>(device->GetDeviceRemovedReason())));
        }
        return false;
    }

    // ---- resources -------------------------------------------------------------------------

    ComPtr<ID3D12Resource> create_buffer(uint64_t size, D3D12_HEAP_TYPE type,
        D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
        D3D12_HEAP_PROPERTIES props{type};
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = std::max<uint64_t>(size, 256);
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = flags;
        ComPtr<ID3D12Resource> out;
        check(device->CreateCommittedResource(
                  &props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&out)),
            "CreateCommittedResource(buffer)");
        return out;
    }

    // Grow-only GPU buffer; the old one stays alive until the frame using it has finished.
    void ensure_buffer(Buffer& buffer, uint64_t size, D3D12_RESOURCE_STATES state) {
        if (buffer.size >= size && buffer.resource) {
            return;
        }
        if (buffer.resource) {
            slot->garbage.push_back(buffer.resource);
        }
        buffer.size = align_up(size + size / 2, 65536);
        buffer.resource = create_buffer(buffer.size, D3D12_HEAP_TYPE_DEFAULT, state,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }

    Allocation upload_space(uint64_t size, uint64_t alignment) {
        const uint64_t offset = align_up(slot->uploadUsed, alignment);
        if (offset + size <= kUploadSize) {
            slot->uploadUsed = offset + size;
            return {slot->upload.Get(), offset, slot->uploadCpu + offset,
                slot->upload->GetGPUVirtualAddress() + offset};
        }
        auto resource =
            create_buffer(size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!resource) {
            return {};
        }
        void* cpu = nullptr;
        resource->Map(0, nullptr, &cpu);
        slot->garbage.push_back(resource);
        return {resource.Get(), 0, cpu, resource->GetGPUVirtualAddress()};
    }

    template <typename T>
    D3D12_GPU_VIRTUAL_ADDRESS upload_array(const T* data, size_t count) {
        const uint64_t size = std::max<uint64_t>(count * sizeof(T), sizeof(T));
        const Allocation space = upload_space(size, 256);
        if (space.cpu != nullptr && count > 0) {
            std::memcpy(space.cpu, data, count * sizeof(T));
        }
        return space.gpu;
    }

    uint32_t allocate_descriptor() {
        if (!freeDescriptors.empty()) {
            const uint32_t index = freeDescriptors.back();
            freeDescriptors.pop_back();
            return index;
        }
        if (nextDescriptor >= kHeapSize) {
            check(E_OUTOFMEMORY, "bindless descriptor allocation");
            return 0;
        }
        return nextDescriptor++;
    }

    D3D12_CPU_DESCRIPTOR_HANDLE cpu_descriptor(uint32_t index) const {
        auto handle = heap->GetCPUDescriptorHandleForHeapStart();
        handle.ptr += static_cast<SIZE_T>(index) * descriptorSize;
        return handle;
    }

    D3D12_GPU_DESCRIPTOR_HANDLE gpu_descriptor(uint32_t index) const {
        auto handle = heap->GetGPUDescriptorHandleForHeapStart();
        handle.ptr += static_cast<UINT64>(index) * descriptorSize;
        return handle;
    }

    void transition(
        ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        list->ResourceBarrier(1, &barrier);
    }

    void uav_barrier() {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1, &barrier);
    }

    void wait_for(uint64_t value) {
        if (value != 0 && fence->GetCompletedValue() < value) {
            fence->SetEventOnCompletion(value, fenceEvent);
            WaitForSingleObject(fenceEvent, 5000);
        }
    }

    // ---- shaders ---------------------------------------------------------------------------

    struct Includes : IDxcIncludeHandler {
        Impl* owner;
        explicit Includes(Impl* impl) : owner(impl) {}
        HRESULT STDMETHODCALLTYPE LoadSource(LPCWSTR name, IDxcBlob** out) override {
            std::string file;
            for (; *name != 0; ++name) {
                file += static_cast<char>(*name);
            }
            if (const auto slash = file.find_last_of("/\\"); slash != std::string::npos) {
                file = file.substr(slash + 1);
            }
            std::string source;
            if (!owner->loader(file, source)) {
                return E_FAIL;
            }
            ComPtr<IDxcBlobEncoding> blob;
            const HRESULT hr = owner->dxcUtils->CreateBlob(
                source.data(), static_cast<UINT32>(source.size()), DXC_CP_UTF8, &blob);
            if (SUCCEEDED(hr)) {
                *out = blob.Detach();
            }
            return hr;
        }
        HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
            if (riid == __uuidof(IDxcIncludeHandler) || riid == __uuidof(IUnknown)) {
                *out = this;
                return S_OK;
            }
            *out = nullptr;
            return E_NOINTERFACE;
        }
        // Lives on the stack for one compile.
        ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
        ULONG STDMETHODCALLTYPE Release() override { return 1; }
    };

    bool compile(const char* file, ID3D12RootSignature* root, ComPtr<ID3D12PipelineState>& out,
        std::string& error) {
        std::string source;
        if (!loader(file, source)) {
            error = fmt::format("{}: could not be loaded", file);
            return false;
        }
        const DxcBuffer buffer{source.data(), source.size(), DXC_CP_UTF8};
        LPCWSTR args[] = {L"-T", L"cs_6_5", L"-E", L"main", L"-O3", L"-HV", L"2021"};
        Includes includes{this};
        ComPtr<IDxcResult> result;
        if (FAILED(dxcCompiler->Compile(&buffer, args, static_cast<UINT32>(std::size(args)),
                &includes, IID_PPV_ARGS(&result))))
        {
            error = fmt::format("{}: the shader compiler did not run", file);
            return false;
        }
        HRESULT status = E_FAIL;
        result->GetStatus(&status);
        if (FAILED(status)) {
            ComPtr<IDxcBlobUtf8> messages;
            result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&messages), nullptr);
            error = fmt::format(
                "{}: {}", file, messages ? messages->GetStringPointer() : "unknown compile error");
            return false;
        }
        ComPtr<IDxcBlob> object;
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = root;
        desc.CS = {object->GetBufferPointer(), object->GetBufferSize()};
        const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&out));
        if (FAILED(hr)) {
            error = fmt::format(
                "{}: CreateComputePipelineState {:#010x}", file, static_cast<uint32_t>(hr));
            return false;
        }
        return true;
    }

    bool compile_all(std::string& error) {
        std::array<ComPtr<ID3D12PipelineState>, PassCount> next;
        ComPtr<ID3D12PipelineState> nextSkin;
        if (!compile("trace.hlsl", mainRoot.Get(), next[PassTrace], error) ||
            !compile("bounce.hlsl", mainRoot.Get(), next[PassBounce], error) ||
            !compile("temporal.hlsl", mainRoot.Get(), next[PassTemporal], error) ||
            !compile("atrous.hlsl", mainRoot.Get(), next[PassAtrous], error) ||
            !compile("exposure.hlsl", mainRoot.Get(), next[PassExposure], error) ||
            !compile("resolve.hlsl", mainRoot.Get(), next[PassResolve], error) ||
            !compile("reflect.hlsl", mainRoot.Get(), next[PassReflect], error) ||
            !compile("shafts.hlsl", mainRoot.Get(), next[PassShafts], error) ||
            !compile("mist.hlsl", mainRoot.Get(), next[PassMist], error) ||
            !compile("probes.hlsl", mainRoot.Get(), next[PassProbes], error) ||
            !compile("guides.hlsl", mainRoot.Get(), next[PassGuides], error) ||
            !compile("motes.hlsl", mainRoot.Get(), next[PassMotes], error) ||
            !compile("relief.hlsl", mainRoot.Get(), next[PassRelief], error) ||
            !compile("clouds.hlsl", mainRoot.Get(), next[PassClouds], error) ||
            !compile("skin.hlsl", skinRoot.Get(), nextSkin, error))
        {
            return false;
        }
        passes = next;
        skinPass = nextSkin;
        return true;
    }

    bool create_root(const D3D12_ROOT_SIGNATURE_DESC& desc, ComPtr<ID3D12RootSignature>& out,
        std::string& error) {
        ComPtr<ID3DBlob> blob;
        ComPtr<ID3DBlob> messages;
        if (FAILED(D3D12SerializeRootSignature(
                &desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &messages)) ||
            FAILED(device->CreateRootSignature(
                0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out))))
        {
            error = fmt::format("root signature: {}",
                messages ? static_cast<const char*>(messages->GetBufferPointer()) : "rejected");
            return false;
        }
        return true;
    }

    bool create_roots(std::string& error) {
        const auto root_view = [](D3D12_ROOT_PARAMETER_TYPE type, UINT reg, UINT space = 0) {
            D3D12_ROOT_PARAMETER p{};
            p.ParameterType = type;
            p.Descriptor = {reg, space};
            return p;
        };
        const auto constants = [](UINT reg, UINT count) {
            D3D12_ROOT_PARAMETER p{};
            p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            p.Constants = {reg, 0, count};
            return p;
        };
        const auto table = [](const D3D12_DESCRIPTOR_RANGE* range, UINT count = 1) {
            D3D12_ROOT_PARAMETER p{};
            p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            p.DescriptorTable = {count, range};
            return p;
        };
        const D3D12_DESCRIPTOR_RANGE buffers{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 1, 0};
        const D3D12_DESCRIPTOR_RANGE texturesRange{
            D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 2, 0};
        const D3D12_DESCRIPTOR_RANGE screen[2] = {
            {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 3, kInputBase},
            {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1 + kImageCount, 0, 0, kOutputBase},
        };
        const D3D12_ROOT_PARAMETER params[] = {
            root_view(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
            constants(1, 4),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 3),
            table(&buffers),
            table(&texturesRange),
            table(screen, 2),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 4),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 5),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 4),
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 4),
        };
        D3D12_STATIC_SAMPLER_DESC sampler{};
        sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        sampler.MaxLOD = D3D12_FLOAT32_MAX;
        sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        const D3D12_ROOT_SIGNATURE_DESC mainDesc{
            static_cast<UINT>(std::size(params)), params, 1, &sampler};
        const D3D12_ROOT_PARAMETER skinParams[] = {
            constants(0, 3),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        };
        const D3D12_ROOT_SIGNATURE_DESC skinDesc{
            static_cast<UINT>(std::size(skinParams)), skinParams};
        return create_root(mainDesc, mainRoot, error) && create_root(skinDesc, skinRoot, error);
    }

    // ---- shared textures -------------------------------------------------------------------

    bool create_shared(
        SharedTexture& out, DXGI_FORMAT format, bool uav, uint32_t w = 0, uint32_t h = 0) {
        release_shared(out);
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = w != 0 ? w : width;
        desc.Height = h != 0 ? h : height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        desc.Flags =
            D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if (uav) {
            desc.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
        const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
        if (!check(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc,
                       D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&out.resource)),
                "CreateCommittedResource(shared texture)"))
        {
            return false;
        }
        dawn::native::d3d12::SharedTextureMemoryD3D12ResourceDescriptor resourceDesc;
        resourceDesc.resource = out.resource;
        wgpu::SharedTextureMemoryDescriptor memoryDesc{};
        memoryDesc.nextInChain = &resourceDesc;
        out.memory = wgpuDevice.ImportSharedTextureMemory(&memoryDesc);
        out.texture = out.memory ? out.memory.CreateTexture() : nullptr;
        if (!out.texture || !begin_access(out, false)) {
            check(E_FAIL, "sharing a texture with the game renderer");
            return false;
        }
        return true;
    }

    static bool begin_access(SharedTexture& shared, bool initialized) {
        wgpu::SharedTextureMemoryBeginAccessDescriptor desc{};
        desc.initialized = initialized;
        desc.concurrentRead = false;
        desc.fenceCount = 0;
        shared.open = static_cast<bool>(shared.memory.BeginAccess(shared.texture, &desc));
        return shared.open;
    }

    static void end_access(SharedTexture& shared) {
        if (shared.open) {
            wgpu::SharedTextureMemoryEndAccessState state{};
            shared.memory.EndAccess(shared.texture, &state);
            shared.open = false;
        }
    }

    void release_shared(SharedTexture& shared) {
        end_access(shared);
        shared = {};
    }

    static DXGI_FORMAT dxgi_format(WGPUTextureFormat format) {
        switch (format) {
        case WGPUTextureFormat_RGBA8Unorm:
            return DXGI_FORMAT_R8G8B8A8_UNORM;
        case WGPUTextureFormat_BGRA8Unorm:
            return DXGI_FORMAT_B8G8R8A8_UNORM;
        case WGPUTextureFormat_RGB10A2Unorm:
            return DXGI_FORMAT_R10G10B10A2_UNORM;
        case WGPUTextureFormat_RGBA16Float:
            return DXGI_FORMAT_R16G16B16A16_FLOAT;
        default:
            return DXGI_FORMAT_UNKNOWN;
        }
    }

    bool create_image(uint32_t index, DXGI_FORMAT format, uint32_t w, uint32_t h) {
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = w;
        desc.Height = h;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
        images[index] = nullptr;
        if (!check(
                device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&images[index])),
                "CreateCommittedResource(image)"))
        {
            return false;
        }
        device->CreateUnorderedAccessView(
            images[index].Get(), nullptr, nullptr, cpu_descriptor(kOutputBase + 1 + index));
        return true;
    }

    // The GPU must be idle.
    void drop_dlss_images() {
        for (uint32_t i = 0; i < std::size(kDlssFormats); ++i) {
            images[kDlssImages + i] = nullptr;
            D3D12_UNORDERED_ACCESS_VIEW_DESC none{};
            none.Format = kDlssFormats[i];
            none.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device->CreateUnorderedAccessView(
                nullptr, nullptr, &none, cpu_descriptor(kOutputBase + 1 + kDlssImages + i));
        }
    }

    bool prepare_dlss(uint32_t lightWidth, uint32_t lightHeight) {
        if (images[kDlssImages] && dlss.matches(lightWidth, lightHeight, width, height)) {
            return true;
        }
        if (!dlss.available()) {
            return false;
        }
        // Takes a moment, so not for every size a window has while it is being resized. Until then
        // our own denoiser does the work.
        const std::array wanted{lightWidth, lightHeight, width, height};
        dlssWaited = wanted == dlssWanted ? dlssWaited + 1 : 0;
        dlssWanted = wanted;
        if (dlssWaited < 20) {
            return false;
        }
        wait_for(fenceNext);
        historyValid = false;
        if (!dlss.prepare(list.Get(), lightWidth, lightHeight, width, height)) {
            return false;
        }
        for (uint32_t i = 0; i < std::size(kDlssFormats); ++i) {
            const bool input = i < kDlssInputs;
            if (!create_image(kDlssImages + i, kDlssFormats[i], input ? lightWidth : width,
                    input ? lightHeight : height))
            {
                return false;
            }
        }
        return true;
    }

    bool run_dlss(const FrameConstants& constants) {
        std::array<D3D12_RESOURCE_BARRIER, kDlssInputs> barriers{};
        const auto turn = [&](D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
            for (uint32_t i = 0; i < kDlssInputs; ++i) {
                barriers[i].Transition = {images[kDlssImages + i].Get(),
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
            }
            list->ResourceBarrier(kDlssInputs, barriers.data());
        };
        turn(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        // How far a traced pixel sits from the middle of its light pixel, the other way around:
        // DLSS expects the shift of the picture.
        const auto shift = [&](uint32_t pixel) {
            return 0.5f - (static_cast<float>(pixel) + 0.5f) / static_cast<float>(lightScale);
        };
        const auto image = [&](uint32_t i) { return images[kDlssImages + i].Get(); };
        const bool ok = dlss.evaluate(
            list.Get(), {.color = image(0),
                            .normals = image(1),
                            .motion = image(2),
                            .diffuse = image(3),
                            .specular = image(4),
                            .depth = image(5),
                            .output = image(6),
                            .width = constants.lightSize[0],
                            .height = constants.lightSize[1],
                            .jitter = {shift(constants.jitter[0]), shift(constants.jitter[1])},
                            .reset = constants.historyValid == 0});
        turn(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        uav_barrier();
        return ok;
    }

    bool ensure_targets(uint32_t newWidth, uint32_t newHeight, WGPUTextureFormat format) {
        if (width == newWidth && height == newHeight && format == colorFormat && output.texture) {
            return true;
        }
        const DXGI_FORMAT dxgi = dxgi_format(format);
        if (dxgi == DXGI_FORMAT_UNKNOWN) {
            check(E_INVALIDARG, "matching the scene color format");
            return false;
        }
        // The descriptors below are about to be rewritten, so nothing may still be using them.
        wait_for(fenceNext);
        width = newWidth;
        height = newHeight;
        colorFormat = format;
        historyValid = false;
        outputView = nullptr;
        reflectionView = nullptr;
        if (!clouds.texture) {
            if (!create_shared(
                    clouds, DXGI_FORMAT_R16G16B16A16_FLOAT, true, kCloudWidth, kCloudHeight))
            {
                return false;
            }
            cloudView = clouds.texture.CreateView();
        }
        if (!create_shared(color, dxgi, false) ||
            !create_shared(depth, DXGI_FORMAT_R32_FLOAT, false) ||
            !create_shared(normal, DXGI_FORMAT_R10G10B10A2_UNORM, false) ||
            !create_shared(output, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
            !create_shared(reflection, DXGI_FORMAT_R16G16B16A16_FLOAT, true))
        {
            return false;
        }
        outputView = output.texture.CreateView();
        reflectionView = reflection.texture.CreateView();
        device->CreateShaderResourceView(
            color.resource.Get(), nullptr, cpu_descriptor(kInputBase + 0));
        device->CreateShaderResourceView(
            depth.resource.Get(), nullptr, cpu_descriptor(kInputBase + 1));
        device->CreateShaderResourceView(
            normal.resource.Get(), nullptr, cpu_descriptor(kInputBase + 2));
        device->CreateUnorderedAccessView(
            output.resource.Get(), nullptr, nullptr, cpu_descriptor(kOutputBase));
        drop_dlss_images();
        for (uint32_t i = 0; i < kDlssImages; ++i) {
            if (i == kReflectionImage) {
                device->CreateUnorderedAccessView(reflection.resource.Get(), nullptr, nullptr,
                    cpu_descriptor(kOutputBase + 1 + i));
            } else if (i == kCloudImage) {
                device->CreateUnorderedAccessView(clouds.resource.Get(), nullptr, nullptr,
                    cpu_descriptor(kOutputBase + 1 + i));
            } else if (i == kCloudImage + 1) {
                if (!create_image(i, DXGI_FORMAT_R16G16B16A16_FLOAT, kCloudGround, kCloudGround)) {
                    return false;
                }
            } else if (i >= kMistImage && i < kMistImage + 3) {
                // The height of the ground needs the precision.
                const DXGI_FORMAT numbers = i == kMistImage + 2 ? DXGI_FORMAT_R32G32B32A32_FLOAT :
                                                                  DXGI_FORMAT_R16G16B16A16_FLOAT;
                if (!create_image(i, numbers, kMistCells, kMistCells)) {
                    return false;
                }
                mistFresh = true;
            } else if (!create_image(i, DXGI_FORMAT_R16G16B16A16_FLOAT, width, height)) {
                return false;
            }
        }
        log(false, fmt::format("render targets: {}x{}", width, height));
        return true;
    }

    // ---- frame -----------------------------------------------------------------------------

    // Notes where the lights of the last frame are now. May add empty ones to hold the notes.
    void follow_lights(std::vector<Light>& lights) {
        constexpr float kFarthest = 150.0f;  // flames dance, and some lights follow the camera
        const std::vector<Light> now = lights;
        std::vector<bool> taken(now.size());
        lights.resize(std::max(now.size(), lastLights.size()));
        for (size_t i = 0; i < lastLights.size(); ++i) {
            const Light& old = lastLights[i];
            float nearest = kFarthest * kFarthest;
            size_t match = now.size();
            for (size_t k = 0; k < now.size(); ++k) {
                float distance = 0.0f;
                for (int axis = 0; axis < 3; ++axis) {
                    const float d = now[k].pos[axis] - old.pos[axis];
                    distance += d * d;
                }
                // Lights can share a place. Their order hardly ever changes.
                if (!taken[k] && (distance < nearest || (distance == nearest && k == i))) {
                    nearest = distance;
                    match = k;
                }
            }
            if (match < now.size()) {
                taken[match] = true;
            }
            lights[i].successor = match < now.size() ? static_cast<float>(match) : -1.0f;
        }
        lastLights = now;
    }

    void upload_mesh(MeshUpload& upload) {
        Mesh mesh;
        mesh.vertexCount = static_cast<uint32_t>(upload.vertices.size());
        mesh.indexCount = static_cast<uint32_t>(upload.indices.size());
        const uint64_t vertexBytes = upload.vertices.size() * sizeof(Vertex);
        const uint64_t indexBytes = upload.indices.size() * sizeof(uint32_t);
        mesh.indexOffset = vertexBytes;
        mesh.buffer.size = std::max<uint64_t>(vertexBytes + indexBytes, 64);
        mesh.buffer.resource =
            create_buffer(mesh.buffer.size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        const Allocation space = upload_space(mesh.buffer.size, 256);
        if (!mesh.buffer.resource || space.cpu == nullptr) {
            return;
        }
        std::memcpy(space.cpu, upload.vertices.data(), vertexBytes);
        std::memcpy(
            static_cast<uint8_t*>(space.cpu) + vertexBytes, upload.indices.data(), indexBytes);
        list->CopyBufferRegion(
            mesh.buffer.resource.Get(), 0, space.resource, space.offset, vertexBytes + indexBytes);
        transition(mesh.buffer.resource.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        mesh.descriptor = allocate_descriptor();
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        view.Format = DXGI_FORMAT_R32_TYPELESS;
        view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        view.Buffer.NumElements = static_cast<UINT>(mesh.buffer.size / 4);
        view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        device->CreateShaderResourceView(
            mesh.buffer.resource.Get(), &view, cpu_descriptor(mesh.descriptor));
        meshes[upload.id] = std::move(mesh);
    }

    void upload_texture(TextureUpload& upload) {
        uint32_t mips = 1;
        while ((std::max(upload.width, upload.height) >> mips) != 0 && mips < 10) {
            ++mips;
        }
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = upload.width;
        desc.Height = upload.height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = static_cast<UINT16>(mips);
        desc.Format = upload.onlyRed ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
        Texture texture;
        if (!check(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc,
                       D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&texture.resource)),
                "CreateCommittedResource(texture)"))
        {
            return;
        }
        // Bumps too small to see still scatter light: what the slopes lose by averaging makes the
        // surface rougher. Without this, polished stone with a relief sparkles in the distance.
        const auto roughen = [](const std::array<const uint8_t*, 4>& from, uint8_t* to) {
            float across = 0.0f;
            float down = 0.0f;
            float squares = 0.0f;
            float rough = 0.0f;
            for (const uint8_t* p : from) {
                const float x = p[0] / 127.5f - 1.0f;
                const float y = p[1] / 127.5f - 1.0f;
                const float r = p[2] / 255.0f;
                across += x / 4.0f;
                down += y / 4.0f;
                squares += (x * x + y * y) / 4.0f;
                rough += r * r * r * r / 4.0f;
            }
            const float lost = std::max(squares - across * across - down * down, 0.0f);
            to[2] = static_cast<uint8_t>(
                std::lround(std::min(std::sqrt(std::sqrt(rough + lost)), 1.0f) * 255.0f));
        };
        std::vector<uint8_t> level = std::move(upload.rgba);
        uint32_t w = upload.width;
        uint32_t h = upload.height;
        for (uint32_t mip = 0; mip < mips; ++mip) {
            const uint32_t bytes = upload.onlyRed ? 1 : 4;
            const uint32_t pitch = static_cast<uint32_t>(align_up(w * bytes, 256));
            const Allocation space = upload_space(static_cast<uint64_t>(pitch) * h, 512);
            if (space.cpu == nullptr) {
                return;
            }
            for (uint32_t y = 0; y < h; ++y) {
                uint8_t* to = static_cast<uint8_t*>(space.cpu) + static_cast<size_t>(y) * pitch;
                const uint8_t* from = &level[static_cast<size_t>(y) * w * 4];
                if (upload.onlyRed) {
                    for (uint32_t x = 0; x < w; ++x) {
                        to[x] = from[x * 4];
                    }
                } else {
                    std::memcpy(to, from, w * 4);
                }
            }
            D3D12_TEXTURE_COPY_LOCATION dst{};
            dst.pResource = texture.resource.Get();
            dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.SubresourceIndex = mip;
            D3D12_TEXTURE_COPY_LOCATION src{};
            src.pResource = space.resource;
            src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint = {space.offset, {desc.Format, w, h, 1, pitch}};
            list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);

            const uint32_t nw = std::max(w / 2, 1u);
            const uint32_t nh = std::max(h / 2, 1u);
            std::vector<uint8_t> next(static_cast<size_t>(nw) * nh * 4);
            for (uint32_t y = 0; y < nh; ++y) {
                for (uint32_t x = 0; x < nw; ++x) {
                    const uint32_t x1 = std::min(x * 2 + 1, w - 1);
                    const uint32_t y1 = std::min(y * 2 + 1, h - 1);
                    for (uint32_t c = 0; c < 4; ++c) {
                        const auto at = [&](uint32_t px, uint32_t py) {
                            return static_cast<uint32_t>(
                                level[(static_cast<size_t>(py) * w + px) * 4 + c]);
                        };
                        next[(static_cast<size_t>(y) * nw + x) * 4 + c] = static_cast<uint8_t>(
                            (at(x * 2, y * 2) + at(x1, y * 2) + at(x * 2, y1) + at(x1, y1) + 2) /
                            4);
                    }
                    if (upload.relief) {
                        const auto texel = [&](uint32_t px, uint32_t py) {
                            return &level[(static_cast<size_t>(py) * w + px) * 4];
                        };
                        roughen({texel(x * 2, y * 2), texel(x1, y * 2), texel(x * 2, y1),
                                    texel(x1, y1)},
                            &next[(static_cast<size_t>(y) * nw + x) * 4]);
                    }
                }
            }
            level = std::move(next);
            w = nw;
            h = nh;
        }
        transition(texture.resource.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        texture.descriptor = allocate_descriptor();
        device->CreateShaderResourceView(
            texture.resource.Get(), nullptr, cpu_descriptor(texture.descriptor));
        Texture& known = textures[upload.id];
        if (known.resource) {
            // Replaced by one from a file.
            slot->garbage.push_back(known.resource);
            slot->freedDescriptors.push_back(known.descriptor);
        }
        known = std::move(texture);
    }

    void remove_unused(const FrameData& frame) {
        for (const uint32_t id : frame.removedMeshes) {
            if (const auto it = meshes.find(id); it != meshes.end()) {
                slot->garbage.push_back(it->second.buffer.resource);
                for (auto& [key, blas] : it->second.blas) {
                    slot->garbage.push_back(blas.resource);
                }
                slot->freedDescriptors.push_back(it->second.descriptor);
                meshes.erase(it);
            }
        }
        for (const uint32_t id : frame.removedTextures) {
            if (const auto it = textures.find(id); it != textures.end()) {
                slot->garbage.push_back(it->second.resource);
                slot->freedDescriptors.push_back(it->second.descriptor);
                textures.erase(it);
            }
        }
    }

    struct Build {
        std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometry;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
        D3D12_GPU_VIRTUAL_ADDRESS target = 0;
        uint64_t targetOffset = 0;  // into dynamicBlas when target is 0
        uint64_t scratchOffset = 0;
        uint32_t instance = 0;
    };

    static GpuMotion find_motion(const Pose& last, const Pose& now, bool isSkinned) {
        GpuMotion motion{};
        if (isSkinned) {
            motion.kind = MotionSkinned;
            motion.skinOffset = static_cast<uint32_t>(last.skinOffset);
            return motion;
        }
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 4; ++column) {
                const float change = last.matrix.m[row][column] - now.matrix.m[row][column];
                motion.change[row][column] = change;
                if (change != 0.0f) {
                    motion.kind = MotionRigid;
                }
            }
        }
        return motion;
    }

    void timestamp(uint32_t index) {
        list->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
            static_cast<UINT>(slot - slots.data()) * kTimestamps + index);
    }

    void read_timings() {
        if (!slot->timed) {
            return;
        }
        uint64_t* data = nullptr;
        const D3D12_RANGE range{0, kReadbackSize};
        if (SUCCEEDED(slot->readback->Map(0, &range, reinterpret_cast<void**>(&data)))) {
            const auto ms = [&](int a, int b) {
                return static_cast<float>(
                    static_cast<double>(data[b] - data[a]) * 1000.0 / timestampFrequency);
            };
            {
                std::lock_guard lock{statsMutex};
                latest.skinMs = ms(0, 1);
                latest.buildMs = ms(1, 2);
                latest.traceMs = ms(2, 3);
                latest.denoiseMs = ms(3, 10);
                latest.temporalMs = ms(3, 4);
                for (int i = 0; i < 5; ++i) {
                    latest.atrousMs[i] = ms(4 + i, 5 + i);
                }
                latest.resolveMs = ms(9, 10);
                latest.reflectMs = ms(10, 11);
                probeResults.clear();
                const auto* light = reinterpret_cast<const float*>(data + kTimestamps);
                for (const uint64_t key : slot->probes) {
                    probeResults.push_back({key, {light[0], light[1], light[2], light[3]}});
                    light += 4;
                }
            }
            const D3D12_RANGE none{0, 0};
            slot->readback->Unmap(0, &none);
        }
    }

    void record(FrameData& frame) {
        std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instances;
        std::vector<GpuGeom> geoms(frame.geometries.size());
        std::vector<Build> builds;
        std::vector<uint64_t> skinOffsets(frame.instances.size(), ~0ull);
        uint64_t skinnedBytes = 0;
        uint32_t triangles = 0;
        std::vector<GpuMotion> motions;
        std::unordered_map<uint64_t, Pose> newPoses;
        std::unordered_map<uint64_t, uint32_t> copies;
        skinnedIndex ^= 1;
        Buffer& skinned = skinnedBuffers[skinnedIndex];
        const Buffer& lastSkinned = skinnedBuffers[skinnedIndex ^ 1];

        for (size_t i = 0; i < frame.instances.size(); ++i) {
            if (frame.instances[i].matrixCount > 1) {
                if (const auto it = meshes.find(frame.instances[i].mesh); it != meshes.end()) {
                    skinOffsets[i] = skinnedBytes;
                    skinnedBytes +=
                        align_up(static_cast<uint64_t>(it->second.vertexCount) * 16, 256);
                }
            }
        }
        ensure_buffer(
            skinned, std::max<uint64_t>(skinnedBytes, 65536), D3D12_RESOURCE_STATE_COMMON);

        // Skinning
        const auto matrices = upload_array(frame.matrices.data(), frame.matrices.size());
        timestamp(0);
        if (skinnedBytes > 0) {
            transition(skinned.resource.Get(), D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list->SetComputeRootSignature(skinRoot.Get());
            list->SetPipelineState(skinPass.Get());
            list->SetComputeRootShaderResourceView(2, matrices);
            list->SetComputeRootUnorderedAccessView(3, skinned.address());
            for (size_t i = 0; i < frame.instances.size(); ++i) {
                if (skinOffsets[i] == ~0ull) {
                    continue;
                }
                const Mesh& mesh = meshes.at(frame.instances[i].mesh);
                const uint32_t constants[3] = {mesh.vertexCount, frame.instances[i].firstMatrix,
                    static_cast<uint32_t>(skinOffsets[i])};
                list->SetComputeRoot32BitConstants(0, 3, constants, 0);
                list->SetComputeRootShaderResourceView(1, mesh.buffer.address());
                list->Dispatch((mesh.vertexCount + 63) / 64, 1, 1);
            }
            transition(skinned.resource.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        timestamp(1);

        // Acceleration structures
        uint64_t dynamicBytes = 0;
        uint64_t scratchBytes = 0;
        for (size_t i = 0; i < frame.instances.size(); ++i) {
            const Instance& instance = frame.instances[i];
            const auto it = meshes.find(instance.mesh);
            if (it == meshes.end()) {
                continue;
            }
            Mesh& mesh = it->second;
            const bool isSkinned = skinOffsets[i] != ~0ull;

            uint64_t key = 14695981039346656037ull;
            Build build;
            for (uint32_t g = 0; g < instance.geometryCount; ++g) {
                const Geometry& source = frame.geometries[instance.firstGeometry + g];
                const bool alphaTest = (source.flags & kGeomAlphaTest) != 0;
                key = (key ^ source.firstIndex) * 1099511628211ull;
                key = (key ^ (alphaTest ? 1 : 2)) * 1099511628211ull;
                triangles += source.indexCount / 3;

                const auto tex = textures.find(source.texture);
                const auto alphaTex = textures.find(source.alphaTexture);
                const auto fadeTex = textures.find(source.fadeTexture);
                const auto map = textures.find(source.materialMap);
                const auto height = textures.find(source.heightMap);
                const auto& fade = source.fadeMatrix;
                geoms[instance.firstGeometry + g] = {
                    .buffer = mesh.descriptor,
                    .indexOffset = static_cast<uint32_t>(mesh.indexOffset) + source.firstIndex * 4,
                    .skinOffset = isSkinned ? static_cast<uint32_t>(skinOffsets[i]) : ~0u,
                    .texture = tex != textures.end() ? tex->second.descriptor : ~0u,
                    .flags = source.flags,
                    .alphaRef = source.alphaRef,
                    .matColor = source.matColor,
                    .alphaTexture = alphaTex != textures.end() ? alphaTex->second.descriptor : ~0u,
                    .tint = {source.tint[0], source.tint[1], source.tint[2], source.tint[3]},
                    .fadeTint = {source.fadeTint[0], source.fadeTint[1], source.fadeTint[2]},
                    .fadeTexture = fadeTex != textures.end() ? fadeTex->second.descriptor : ~0u,
                    .fadeMatrix = {fade[0][0], fade[0][1], fade[1][0], fade[1][1]},
                    .fadeOffset = {fade[0][2], fade[1][2]},
                    .materialMap = map != textures.end() ? map->second.descriptor : ~0u,
                    .surface = source.surface,
                    .heightMap = height != textures.end() ? height->second.descriptor : ~0u,
                };

                D3D12_RAYTRACING_GEOMETRY_DESC desc{};
                desc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
                desc.Flags = alphaTest ?
                                 D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION :
                                 D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
                desc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
                desc.Triangles.VertexCount = mesh.vertexCount;
                desc.Triangles.VertexBuffer =
                    isSkinned ?
                        D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE{
                            skinned.address() + skinOffsets[i], 16} :
                        D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE{mesh.buffer.address(), sizeof(Vertex)};
                desc.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
                desc.Triangles.IndexCount = source.indexCount;
                desc.Triangles.IndexBuffer =
                    mesh.buffer.address() + mesh.indexOffset + source.firstIndex * 4ull;
                build.geometry.push_back(desc);
            }

            GpuMotion motion{};
            if (instance.key != 0) {
                // Links of a chain share a key and are told apart by their order.
                const uint64_t object =
                    instance.key * 0x9E3779B97F4A7C15ull + copies[instance.key]++;
                const Pose pose{
                    instance.mesh, skinOffsets[i], frame.matrices[instance.firstMatrix]};
                const auto last = poses.find(object);
                if (last != poses.end() && last->second.mesh == instance.mesh) {
                    motion = find_motion(last->second, pose, isSkinned);
                }
                newPoses.emplace(object, pose);
            }

            D3D12_RAYTRACING_INSTANCE_DESC out{};
            out.InstanceID = instance.firstGeometry;
            out.InstanceMask = instance.layer == Layer::Water ? kMaskWater :
                               instance.layer == Layer::Paint ? kMaskPaint :
                               instance.actor                 ? kMaskAll | kMaskActor :
                                                                kMaskAll | kMaskRoom;
            if (isSkinned) {
                out.Transform[0][0] = out.Transform[1][1] = out.Transform[2][2] = 1.0f;
            } else {
                std::memcpy(
                    out.Transform, frame.matrices[instance.firstMatrix].m, sizeof(out.Transform));
                if (const auto existing = mesh.blas.find(key); existing != mesh.blas.end()) {
                    out.AccelerationStructure = existing->second.address();
                    instances.push_back(out);
                    motions.push_back(motion);
                    continue;
                }
            }

            build.inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
            build.inputs.Flags =
                isSkinned ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD :
                            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
            build.inputs.NumDescs = static_cast<UINT>(build.geometry.size());
            build.inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            build.inputs.pGeometryDescs = build.geometry.data();
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
            device->GetRaytracingAccelerationStructurePrebuildInfo(&build.inputs, &info);
            if (info.ResultDataMaxSizeInBytes == 0) {
                continue;
            }
            build.scratchOffset = scratchBytes;
            scratchBytes += align_up(info.ScratchDataSizeInBytes, 256);
            build.instance = static_cast<uint32_t>(instances.size());
            if (isSkinned) {
                build.targetOffset = dynamicBytes;
                dynamicBytes += align_up(info.ResultDataMaxSizeInBytes, 256);
            } else {
                Buffer blas;
                blas.size = info.ResultDataMaxSizeInBytes;
                blas.resource = create_buffer(blas.size, D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                if (!blas.resource) {
                    return;
                }
                build.target = blas.address();
                out.AccelerationStructure = blas.address();
                mesh.blas.emplace(key, blas);
            }
            instances.push_back(out);
            motions.push_back(motion);
            builds.push_back(std::move(build));
        }
        poses = std::move(newPoses);

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS top{};
        top.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        top.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        top.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        top.NumDescs = static_cast<UINT>(instances.size());
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO topInfo{};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&top, &topInfo);

        constexpr auto kAsState = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
        ensure_buffer(dynamicBlas, std::max<uint64_t>(dynamicBytes, 65536), kAsState);
        ensure_buffer(tlas, std::max<uint64_t>(topInfo.ResultDataMaxSizeInBytes, 65536), kAsState);
        ensure_buffer(scratch, std::max(scratchBytes, topInfo.ScratchDataSizeInBytes),
            D3D12_RESOURCE_STATE_COMMON);
        if (failed) {
            return;
        }

        transition(scratch.resource.Get(), D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for (Build& build : builds) {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{};
            build.inputs.pGeometryDescs = build.geometry.data();
            desc.Inputs = build.inputs;
            desc.DestAccelerationStructureData =
                build.target != 0 ? build.target : dynamicBlas.address() + build.targetOffset;
            desc.ScratchAccelerationStructureData = scratch.address() + build.scratchOffset;
            instances[build.instance].AccelerationStructure = desc.DestAccelerationStructureData;
            list->BuildRaytracingAccelerationStructure(&desc, 0, nullptr);
        }
        uav_barrier();

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC topDesc{};
        top.InstanceDescs = upload_array(instances.data(), instances.size());
        topDesc.Inputs = top;
        topDesc.DestAccelerationStructureData = tlas.address();
        topDesc.ScratchAccelerationStructureData = scratch.address();
        list->BuildRaytracingAccelerationStructure(&topDesc, 0, nullptr);
        uav_barrier();
        timestamp(2);

        // Screen passes
        historyValid = historyValid && lightScale == frame.lightScale;
        lightScale = frame.lightScale;
        const uint32_t lightWidth = (width + lightScale - 1) / lightScale;
        const uint32_t lightHeight = (height + lightScale - 1) / lightScale;
        uint32_t mode = frame.dlss;
        if (mode != DlssOff && !prepare_dlss(lightWidth, lightHeight)) {
            mode = DlssOff;
        }
        historyValid = historyValid && mode == dlssMode;
        dlssMode = mode;
        frame.constants.dlss = mode;
        if (mode != DlssOff) {
            // Over four frames every screen pixel gets its turn.
            static constexpr uint32_t kTurns[4][2] = {{0, 0}, {1, 1}, {1, 0}, {0, 1}};
            const uint32_t* turn = kTurns[frame.constants.frame % 4];
            frame.constants.jitter[0] = turn[0] % lightScale;
            frame.constants.jitter[1] = turn[1] % lightScale;
        }
        frame.constants.lightSize[0] = lightWidth;
        frame.constants.lightSize[1] = lightHeight;
        frame.constants.lightScale = lightScale;
        const uint32_t shaftScale =
            static_cast<uint64_t>(width) * height > kFullBounceMaxPixels ? 4 : 2;
        frame.constants.shaftScale = shaftScale;
        if (std::exchange(mistFresh, false)) {
            std::ranges::fill(frame.constants.mistCellBefore, 1 << 20);
        }
        frame.constants.historyValid = frame.constants.historyValid != 0 && historyValid ? 1 : 0;
        frame.constants.size[0] = width;
        frame.constants.size[1] = height;
        // Bounced light is smooth. At high resolution half of the pixels do, and take half the
        // time.
        const uint32_t stride =
            frame.bounceStride != 0 ? frame.bounceStride :
            static_cast<uint64_t>(lightWidth) * lightHeight > kFullBounceMaxPixels ? 2 :
                                                                                     1;
        frame.constants.bounceStride = stride;
        frame.constants.lightCount = static_cast<uint32_t>(frame.lights.size());
        for (Light& light : frame.lights) {
            if (light.halfWidth <= 0.0f) {
                continue;
            }
            const auto seen = textures.find(light.texture);
            if (seen == textures.end()) {
                light = {};
            } else {
                light.texture = seen->second.descriptor;
            }
        }
        follow_lights(frame.lights);
        slot->probes.clear();
        std::vector<std::array<float, 4>> points;
        for (const Probe& probe : frame.probes) {
            slot->probes.push_back(probe.key);
            points.push_back({probe.pos[0], probe.pos[1], probe.pos[2], 0.0f});
        }
        ensure_buffer(probeBuffer, kMaxProbes * 16, D3D12_RESOURCE_STATE_COMMON);
        const auto constantsAt = upload_array(&frame.constants, 1);
        const auto geomsAt = upload_array(geoms.data(), geoms.size());
        const auto lightsAt = upload_array(frame.lights.data(), frame.lights.size());
        const auto motionsAt = upload_array(motions.data(), motions.size());
        const auto pointsAt = upload_array(points.data(), points.size());
        const auto bind = [&] {
            ID3D12DescriptorHeap* heaps[] = {heap.Get()};
            list->SetDescriptorHeaps(1, heaps);
            list->SetComputeRootSignature(mainRoot.Get());
            list->SetComputeRootConstantBufferView(0, constantsAt);
            list->SetComputeRootShaderResourceView(2, tlas.address());
            list->SetComputeRootShaderResourceView(3, geomsAt);
            list->SetComputeRootShaderResourceView(4, lightsAt);
            list->SetComputeRootShaderResourceView(5, skinned.address());
            list->SetComputeRootDescriptorTable(6, gpu_descriptor(0));
            list->SetComputeRootDescriptorTable(7, gpu_descriptor(0));
            list->SetComputeRootDescriptorTable(8, gpu_descriptor(0));
            list->SetComputeRootShaderResourceView(9, motionsAt);
            list->SetComputeRootShaderResourceView(
                10, lastSkinned.resource ? lastSkinned.address() : skinned.address());
            list->SetComputeRootShaderResourceView(11, pointsAt);
            list->SetComputeRootUnorderedAccessView(12, probeBuffer.address());
        };
        bind();

        const auto dispatch = [&](PassId pass, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0) {
            const uint32_t constants[4] = {a, b, c, 0};
            list->SetPipelineState(passes[pass].Get());
            list->SetComputeRoot32BitConstants(1, 4, constants, 0);
            if (pass == PassExposure) {
                list->Dispatch(1, 1, 1);
            } else if (pass == PassMotes) {
                list->Dispatch((b + 63) / 64, 1, 1);
            } else if (pass == PassProbes) {
                list->Dispatch((a + 7) / 8, 1, 1);
            } else if (pass == PassBounce) {
                list->Dispatch((lightWidth / stride + 8) / 8, (lightHeight + 7) / 8, 1);
            } else if (pass == PassClouds) {
                b == 1 ? list->Dispatch(kCloudGround / 8, kCloudGround / 8, 1) :
                         list->Dispatch(kCloudWidth / 32, kCloudHeight / 32, 1);
            } else if (pass == PassMist) {
                list->Dispatch(kMistCells / 8, kMistCells / 8, 1);
            } else if (pass == PassShafts) {
                const uint32_t group = 8 * shaftScale;
                list->Dispatch((width + group - 1) / group, (height + group - 1) / group, 1);
            } else if (pass != PassResolve && pass != PassReflect && pass != PassRelief) {
                list->Dispatch((lightWidth + 7) / 8, (lightHeight + 7) / 8, 1);
            } else {
                list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            }
            uav_barrier();
        };
        if (frame.constants.clouds > 0.0f) {
            if (frame.freshClouds || std::exchange(cloudsFresh, false)) {
                cloudsSettle = 60;
                for (uint32_t turn = 0; turn < kCloudTurns; ++turn) {
                    dispatch(PassClouds, turn, 0, 1);
                }
            } else {
                // The game's colors take a moment to settle.
                cloudsSettle -= cloudsSettle > 0 ? 1 : 0;
                dispatch(PassClouds, frame.constants.frame % kCloudTurns, 0, cloudsSettle > 0 ? 1 : 0);
            }
            dispatch(PassClouds, 0, 1);
            cloudsReady = true;
        }
        if (frame.constants.relief > 0.0f) {
            dispatch(PassRelief);
        }
        dispatch(PassTrace);
        dispatch(PassBounce);
        if (frame.constants.mistHeight > 0.0f) {
            constexpr uint32_t kSteps[] = {0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2};
            for (const uint32_t step : kSteps) {
                dispatch(PassMist, mistIndex, step);
                mistIndex ^= 1;
            }
        }
        if (frame.constants.shafts > 0.0f || frame.constants.fog > 0.0f ||
            frame.constants.mistHeight > 0.0f)
        {
            dispatch(PassShafts, mistIndex);
        }
        if (const auto count = static_cast<uint32_t>(points.size()); count > 0) {
            transition(probeBuffer.resource.Get(), D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dispatch(PassProbes, count);
            transition(probeBuffer.resource.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyBufferRegion(slot->readback.Get(), kTimestamps * 8,
                probeBuffer.resource.Get(), 0, static_cast<uint64_t>(count) * 16);
            transition(probeBuffer.resource.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON);
        }
        timestamp(3);
        dispatch(mode != DlssOff ? PassGuides : PassTemporal);
        timestamp(4);
        uint32_t ping = 0;
        if (mode != DlssOff) {
            run_dlss(frame.constants);
            bind();
        }
        for (uint32_t i = 0; i < 5; ++i) {
            if (mode == DlssOff && frame.constants.denoise != 0 && i < frame.filterPasses) {
                dispatch(PassAtrous, ping, 1u << i);
                ping ^= 1;
            }
            timestamp(5 + i);
        }
        dispatch(PassExposure, ping);
        dispatch(PassResolve, ping);
        if (frame.constants.debugView == 0) {
            constexpr float kUsual[] = {1500.0f, 900.0f, 450.0f, 150.0f, 700.0f};
            for (uint32_t kind = 0; kind < std::size(kUsual); ++kind) {
                const float count = std::min(kUsual[kind] * frame.constants.motes[kind], 8192.0f);
                if (count >= 1.0f) {
                    dispatch(PassMotes, kind, static_cast<uint32_t>(count));
                }
            }
        }
        timestamp(10);
        if (frame.hasWater) {
            dispatch(PassReflect, ping);
        }
        timestamp(11);
        list->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
            static_cast<UINT>(slot - slots.data()) * kTimestamps, 12, slot->readback.Get(), 0);
        slot->timed = true;
        historyValid = true;

        std::lock_guard lock{statsMutex};
        latest.triangles = triangles;
        latest.width = frame.constants.size[0];
        latest.height = frame.constants.size[1];
        latest.blasBuilds = static_cast<uint32_t>(builds.size());
    }
};

Renderer::Renderer() : m(std::make_unique<Impl>()) {}
Renderer::~Renderer() = default;

bool Renderer::init(void* d3d12Device, void* d3d12Queue, WGPUDevice device, ShaderLoader loader,
    LogFn log, std::string& error) {
    m->loader = std::move(loader);
    m->log = std::move(log);
    m->wgpuDevice = wgpu::Device{device};
    m->queue = static_cast<ID3D12CommandQueue*>(d3d12Queue);
    if (FAILED(static_cast<ID3D12Device*>(d3d12Device)->QueryInterface(IID_PPV_ARGS(&m->device)))) {
        error = "this Windows version has no DirectX Raytracing";
        return false;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
    m->device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options));
    if (options.RaytracingTier < D3D12_RAYTRACING_TIER_1_1) {
        error = "the graphics card does not support DirectX Raytracing 1.1";
        return false;
    }
    if (!m->wgpuDevice.HasFeature(wgpu::FeatureName::SharedTextureMemoryD3D12Resource)) {
        error = "the renderer was created without D3D12 texture sharing";
        return false;
    }

    for (FrameSlot& slot : m->slots) {
        void* cpu = nullptr;
        slot.upload = m->create_buffer(
            kUploadSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        slot.readback = m->create_buffer(
            kReadbackSize, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!slot.upload || !slot.readback || FAILED(slot.upload->Map(0, nullptr, &cpu)) ||
            FAILED(m->device->CreateCommandAllocator(
                D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&slot.allocator))))
        {
            error = "out of video memory";
            return false;
        }
        slot.uploadCpu = static_cast<uint8_t*>(cpu);
    }
    D3D12_DESCRIPTOR_HEAP_DESC heapDesc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kHeapSize,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    D3D12_QUERY_HEAP_DESC queryDesc{
        D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kTimestamps * kFramesInFlight, 0};
    if (FAILED(m->device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
            m->slots[0].allocator.Get(), nullptr, IID_PPV_ARGS(&m->list))) ||
        FAILED(m->list->Close()) ||
        FAILED(m->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m->fence))) ||
        FAILED(m->device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&m->heap))) ||
        FAILED(m->device->CreateQueryHeap(&queryDesc, IID_PPV_ARGS(&m->queries))))
    {
        error = "could not create the D3D12 objects";
        return false;
    }
    m->queue->GetTimestampFrequency(&m->timestampFrequency);
    m->descriptorSize =
        m->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    m->fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    // Dawn ships and loads this DLL for its own shaders.
    const HMODULE dxc = LoadLibraryW(L"dxcompiler.dll");
    const auto create = dxc != nullptr ? reinterpret_cast<DxcCreateInstanceProc>(
                                             GetProcAddress(dxc, "DxcCreateInstance")) :
                                         nullptr;
    if (create == nullptr || FAILED(create(CLSID_DxcUtils, IID_PPV_ARGS(&m->dxcUtils))) ||
        FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&m->dxcCompiler))))
    {
        error = "dxcompiler.dll is missing";
        return false;
    }
    if (!m->create_roots(error) || !m->compile_all(error)) {
        return false;
    }
    m->dlss.init(m->device.Get(), m->log);
    return true;
}

void Renderer::shutdown() {
    if (!m->device) {
        return;
    }
    if (m->fence) {
        m->wait_for(m->fenceNext);
    }
    m->dlss.shutdown();
    m->outputView = nullptr;
    m->reflectionView = nullptr;
    m->cloudView = nullptr;
    for (SharedTexture* shared :
        {&m->color, &m->depth, &m->normal, &m->output, &m->reflection, &m->clouds})
    {
        m->release_shared(*shared);
    }
    if (m->fenceEvent != nullptr) {
        CloseHandle(m->fenceEvent);
    }
    m = std::make_unique<Impl>();
}

bool Renderer::has_dlss() const {
    return m->dlss.available();
}

void Renderer::request_shader_reload() {
    m->reload = true;
}

bool Renderer::encode_inputs(WGPUCommandEncoder encoder, WGPUTexture color, WGPUTexture depth,
    WGPUTexture normal, WGPUTextureFormat colorFormat, uint32_t width, uint32_t height) {
    if (m->failed || !m->ensure_targets(width, height, colorFormat)) {
        return false;
    }
    const wgpu::CommandEncoder cmd{encoder};
    const wgpu::Extent3D extent{width, height, 1};
    const auto copy = [&](WGPUTexture from, const SharedTexture& to) {
        wgpu::TexelCopyTextureInfo src{};
        src.texture = wgpu::Texture{from};
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = to.texture;
        cmd.CopyTextureToTexture(&src, &dst, &extent);
    };
    copy(color, m->color);
    copy(depth, m->depth);
    copy(normal, m->normal);
    return true;
}

void Renderer::render(FrameData& frame) {
    if (m->failed || !m->output.texture) {
        return;
    }
    Impl& r = *m;
    if (r.reload.exchange(false)) {
        r.wait_for(r.fenceNext);
        std::string error;
        const bool ok = r.compile_all(error);
        r.log(!ok, ok ? "shaders reloaded" : error);
        r.historyValid = false;
        r.cloudsFresh = true;
    }
    r.slot = &r.slots[r.frameCounter++ % kFramesInFlight];
    r.wait_for(r.slot->fenceValue);
    r.read_timings();
    r.slot->garbage.clear();
    r.freeDescriptors.insert(
        r.freeDescriptors.end(), r.slot->freedDescriptors.begin(), r.slot->freedDescriptors.end());
    r.slot->freedDescriptors.clear();
    r.slot->uploadUsed = 0;
    if (!r.check(r.slot->allocator->Reset(), "command allocator reset") ||
        !r.check(r.list->Reset(r.slot->allocator.Get(), nullptr), "command list reset"))
    {
        return;
    }

    SharedTexture* shared[] = {&r.color, &r.depth, &r.normal, &r.output, &r.reflection, &r.clouds};
    for (SharedTexture* texture : shared) {
        r.end_access(*texture);
    }

    r.remove_unused(frame);
    for (MeshUpload& mesh : frame.meshes) {
        r.upload_mesh(mesh);
    }
    for (TextureUpload& texture : frame.textures) {
        r.upload_texture(texture);
    }
    r.record(frame);

    if (r.check(r.list->Close(), "command list") && !r.failed) {
        ID3D12CommandList* lists[] = {r.list.Get()};
        r.queue->ExecuteCommandLists(1, lists);
    }
    r.slot->fenceValue = ++r.fenceNext;
    r.queue->Signal(r.fence.Get(), r.slot->fenceValue);
    r.check(r.device->GetDeviceRemovedReason(), "ray tracing submission");

    for (SharedTexture* texture : shared) {
        Impl::begin_access(*texture, true);
    }
}

WGPUTextureView Renderer::output() const {
    return m->failed ? nullptr : m->outputView.Get();
}

WGPUTextureView Renderer::reflection() const {
    return m->failed ? nullptr : m->reflectionView.Get();
}

WGPUTextureView Renderer::clouds() const {
    return m->failed || !m->cloudsReady ? nullptr : m->cloudView.Get();
}

std::vector<Renderer::ProbeResult> Renderer::take_probes() {
    std::lock_guard lock{m->statsMutex};
    return std::exchange(m->probeResults, {});
}

RendererStats Renderer::stats() const {
    std::lock_guard lock{m->statsMutex};
    return m->latest;
}

}  // namespace pt
