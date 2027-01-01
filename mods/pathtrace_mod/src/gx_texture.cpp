#include "gx_texture.hpp"

#include <cstddef>

namespace pt {
namespace {

enum : uint32_t {
    FmtI4 = 0,
    FmtI8 = 1,
    FmtIA4 = 2,
    FmtIA8 = 3,
    FmtRGB565 = 4,
    FmtRGB5A3 = 5,
    FmtRGBA8 = 6,
    FmtC4 = 8,
    FmtC8 = 9,
    FmtC14X2 = 10,
    FmtCMPR = 14,
};

struct Texel {
    uint8_t r, g, b, a;
};

struct BlockInfo {
    uint32_t w, h, bytes;
};

BlockInfo block_info(uint32_t format) {
    switch (format) {
    case FmtI4:
    case FmtC4:
    case FmtCMPR:
        return {8, 8, 32};
    case FmtI8:
    case FmtIA4:
    case FmtC8:
        return {8, 4, 32};
    case FmtIA8:
    case FmtRGB565:
    case FmtRGB5A3:
    case FmtC14X2:
        return {4, 4, 32};
    case FmtRGBA8:
        return {4, 4, 64};
    default:
        return {0, 0, 0};
    }
}

uint16_t be16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] << 8 | p[1]);
}

uint8_t expand3(uint32_t v) {
    return static_cast<uint8_t>(v << 5 | v << 2 | v >> 1);
}

uint8_t expand4(uint32_t v) {
    return static_cast<uint8_t>(v << 4 | v);
}

uint8_t expand5(uint32_t v) {
    return static_cast<uint8_t>(v << 3 | v >> 2);
}

uint8_t expand6(uint32_t v) {
    return static_cast<uint8_t>(v << 2 | v >> 4);
}

Texel from_565(uint16_t v) {
    return {expand5(v >> 11 & 31), expand6(v >> 5 & 63), expand5(v & 31), 255};
}

Texel from_5a3(uint16_t v) {
    if ((v & 0x8000) != 0) {
        return {expand5(v >> 10 & 31), expand5(v >> 5 & 31), expand5(v & 31), 255};
    }
    return {expand4(v >> 8 & 15), expand4(v >> 4 & 15), expand4(v & 15), expand3(v >> 12 & 7)};
}

Texel from_palette(uint32_t format, const uint8_t* palette, uint32_t index) {
    const uint8_t* p = palette + index * 2;
    switch (format) {
    case 0:
        return {p[1], p[1], p[1], p[0]};
    case 1:
        return from_565(be16(p));
    default:
        return from_5a3(be16(p));
    }
}

uint8_t mix(uint8_t a, uint8_t b, int wa, int wb) {
    return static_cast<uint8_t>((a * wa + b * wb) / (wa + wb));
}

Texel mix(const Texel& a, const Texel& b, int wa, int wb) {
    return {mix(a.r, b.r, wa, wb), mix(a.g, b.g, wa, wb), mix(a.b, b.b, wa, wb), 255};
}

void decode_cmpr_block(const uint8_t* p, Texel out[16]) {
    const uint16_t c0 = be16(p);
    const uint16_t c1 = be16(p + 2);
    Texel c[4] = {from_565(c0), from_565(c1), {}, {}};
    if (c0 > c1) {
        c[2] = mix(c[0], c[1], 5, 3);
        c[3] = mix(c[0], c[1], 3, 5);
    } else {
        c[2] = mix(c[0], c[1], 1, 1);
        c[3] = c[2];
        c[3].a = 0;
    }
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            out[y * 4 + x] = c[p[4 + y] >> (6 - x * 2) & 3];
        }
    }
}

Texel decode_texel(uint32_t format, const uint8_t* src, uint32_t i, uint32_t paletteFormat,
    const uint8_t* palette) {
    const uint32_t nibble = src[i / 2] >> ((i & 1) != 0 ? 0 : 4) & 15;
    switch (format) {
    case FmtI4: {
        const uint8_t v = expand4(nibble);
        return {v, v, v, v};
    }
    case FmtI8:
        return {src[i], src[i], src[i], src[i]};
    case FmtIA4: {
        const uint8_t v = expand4(src[i] & 15);
        return {v, v, v, expand4(src[i] >> 4)};
    }
    case FmtIA8:
        return {src[i * 2 + 1], src[i * 2 + 1], src[i * 2 + 1], src[i * 2]};
    case FmtRGB565:
        return from_565(be16(src + i * 2));
    case FmtRGB5A3:
        return from_5a3(be16(src + i * 2));
    case FmtRGBA8:
        return {src[i * 2 + 1], src[32 + i * 2], src[32 + i * 2 + 1], src[i * 2]};
    case FmtC4:
        return from_palette(paletteFormat, palette, nibble);
    case FmtC8:
        return from_palette(paletteFormat, palette, src[i]);
    case FmtC14X2:
        return from_palette(paletteFormat, palette, be16(src + i * 2) & 0x3FFF);
    default:
        return {};
    }
}

}  // namespace

uint32_t gx_texture_size(uint32_t format, uint32_t width, uint32_t height) {
    const BlockInfo block = block_info(format);
    if (block.w == 0) {
        return 0;
    }
    return (width + block.w - 1) / block.w * ((height + block.h - 1) / block.h) * block.bytes;
}

std::vector<uint8_t> decode_gx_texture(uint32_t format, uint32_t width, uint32_t height,
    const uint8_t* image, uint32_t paletteFormat, const uint8_t* palette) {
    const BlockInfo block = block_info(format);
    const bool indexed = format == FmtC4 || format == FmtC8 || format == FmtC14X2;
    if (block.w == 0 || width == 0 || height == 0 || image == nullptr ||
        (indexed && palette == nullptr))
    {
        return {};
    }

    std::vector<uint8_t> out(static_cast<size_t>(width) * height * 4);
    const uint8_t* src = image;
    for (uint32_t by = 0; by < height; by += block.h) {
        for (uint32_t bx = 0; bx < width; bx += block.w, src += block.bytes) {
            Texel texels[64]{};
            if (format == FmtCMPR) {
                for (uint32_t sub = 0; sub < 4; ++sub) {
                    Texel decoded[16];
                    decode_cmpr_block(src + sub * 8, decoded);
                    for (uint32_t i = 0; i < 16; ++i) {
                        texels[((sub >> 1) * 4 + i / 4) * 8 + (sub & 1) * 4 + i % 4] = decoded[i];
                    }
                }
            } else {
                for (uint32_t i = 0; i < block.w * block.h; ++i) {
                    texels[i] = decode_texel(format, src, i, paletteFormat, palette);
                }
            }
            for (uint32_t y = 0; y < block.h && by + y < height; ++y) {
                for (uint32_t x = 0; x < block.w && bx + x < width; ++x) {
                    const Texel t = texels[y * block.w + x];
                    uint8_t* dst = &out[(static_cast<size_t>(by + y) * width + bx + x) * 4];
                    dst[0] = t.r;
                    dst[1] = t.g;
                    dst[2] = t.b;
                    dst[3] = t.a;
                }
            }
        }
    }
    return out;
}

}  // namespace pt
