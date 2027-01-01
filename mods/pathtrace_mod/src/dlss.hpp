#pragma once

// NVIDIA DLSS Ray Reconstruction: a neural network that filters the noise out of the traced light
// and scales it up. Optional. Without NVIDIA's SDK at build time this does nothing, and the SDK's
// licence doesn't allow putting its files in this repository.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace pt {

class Dlss {
public:
    using LogFn = std::function<void(bool error, const std::string& message)>;

    // Every texture but the output has the size of the traced light.
    struct Inputs {
        ID3D12Resource* color;    // noisy light
        ID3D12Resource* normals;  // world space, roughness in alpha
        ID3D12Resource* motion;   // pixels to where the surface was
        ID3D12Resource* diffuse;
        ID3D12Resource* specular;
        ID3D12Resource* depth;  // as in the depth buffer, 0 = far
        ID3D12Resource* output;
        uint32_t width;
        uint32_t height;
        float jitter[2];  // in pixels of the inputs
        bool reset;
    };

    Dlss();
    ~Dlss();

    void init(ID3D12Device* device, LogFn log);
    // The GPU must be idle.
    void shutdown();
    // Whether this computer can run it.
    [[nodiscard]] bool available() const;

    [[nodiscard]] bool matches(
        uint32_t width, uint32_t height, uint32_t outputWidth, uint32_t outputHeight) const;
    // Gets ready for these sizes. The GPU must be idle when they differ from the last ones.
    bool prepare(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height,
        uint32_t outputWidth, uint32_t outputHeight);
    // Inputs in the state for compute shader reads, output for unordered access. Forgets everything
    // that was bound to the command list.
    bool evaluate(ID3D12GraphicsCommandList* list, const Inputs& inputs);

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};

}  // namespace pt
