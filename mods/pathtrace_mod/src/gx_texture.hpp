#pragma once

#include <cstdint>
#include <vector>

namespace pt {

// Decodes a big-endian GX texture (top mip only) to RGBA8. Empty when the format is unsupported.
std::vector<uint8_t> decode_gx_texture(uint32_t format, uint32_t width, uint32_t height,
    const uint8_t* image, uint32_t paletteFormat, const uint8_t* palette);

uint32_t gx_texture_size(uint32_t format, uint32_t width, uint32_t height);

}  // namespace pt
