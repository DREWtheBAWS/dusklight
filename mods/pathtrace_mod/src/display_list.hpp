#pragma once

#include <aurora/dl.hpp>
#include <cstring>
#include <dolphin/gx/GXAurora.h>
#include <dolphin/gx/GXCommandList.h>
#include <optional>

namespace pt {

// One draw from a display list. Model display lists only hold indexed attributes and one-byte
// matrix indices, so that is all this reads. Aurora's own reader isn't exported to mods.
struct DlDraw {
    GXPrimitive prim = GX_TRIANGLES;
    uint32_t vtxCount = 0;
    uint32_t indexCount = 0;  // 0 for a plain primitive
    const uint8_t* vertices = nullptr;
    const uint8_t* indices = nullptr;
};

class DlReader {
public:
    DlReader(const uint8_t* data, uint32_t size, const GXVtxDescList* desc)
        : m_data(data), m_size(size) {
        for (; desc != nullptr && desc->attr != GX_VA_NULL; ++desc) {
            if (desc->attr < GX_VA_PNMTXIDX || desc->attr > GX_VA_TEX7) {
                m_failed = true;
                return;
            }
            m_types[desc->attr] = desc->type;
        }
        for (uint32_t attr = GX_VA_PNMTXIDX; attr <= GX_VA_TEX7; ++attr) {
            m_offsets[attr] = m_stride;
            switch (m_types[attr]) {
            case GX_NONE:
                break;
            case GX_INDEX8:
                m_stride += 1;
                break;
            case GX_INDEX16:
                m_stride += 2;
                break;
            default:
                if (attr <= GX_VA_TEX7MTXIDX) {
                    m_stride += 1;
                } else {
                    m_failed = true;
                }
                break;
            }
        }
        m_failed |= m_stride == 0;
    }

    [[nodiscard]] bool failed() const { return m_failed; }
    // Whether anything but draws was in the list so far.
    [[nodiscard]] bool states() const { return m_states; }

    [[nodiscard]] uint32_t attr_index(const DlDraw& draw, uint32_t vertex, GXAttr attr) const {
        const uint8_t* p = draw.vertices + static_cast<size_t>(vertex) * m_stride + m_offsets[attr];
        return m_types[attr] == GX_INDEX16 ? be16(p) : *p;
    }

    [[nodiscard]] static uint32_t index(const DlDraw& draw, uint32_t i) {
        uint16_t value;  // host byte order, unlike everything else
        std::memcpy(&value, draw.indices + i * 2, 2);
        return value;
    }

    std::optional<DlDraw> next() {
        while (!m_failed && m_pos < m_size) {
            const uint8_t* p = m_data + m_pos;
            const uint32_t left = m_size - m_pos;
            const uint8_t opcode = *p & GX_OPCODE_MASK;
            switch (opcode) {
            case GX_NOP:
            case GX_CMD_INVL_VC:
                skip(1);
                continue;
            case GX_LOAD_BP_REG& GX_OPCODE_MASK:
            case GX_LOAD_INDX_A:
            case GX_LOAD_INDX_B:
            case GX_LOAD_INDX_C:
            case GX_LOAD_INDX_D:
                m_states = true;
                skip(5);
                continue;
            case GX_LOAD_CP_REG:
                m_states = true;
                skip(6);
                continue;
            case GX_LOAD_XF_REG:
                m_states = true;
                skip(left < 5 ? 5 : 5 + (be16(p + 1) + 1) * 4);
                continue;
            case GX_AURORA: {
                if (left < 10 || be16(p + 1) != GX_AURORA_DRAW_INDEXED) {
                    m_failed = true;
                    continue;
                }
                DlDraw draw;
                draw.prim = static_cast<GXPrimitive>(p[3] & GX_OPCODE_MASK);
                draw.vtxCount = be16(p + 4);
                draw.indexCount = be16(p + 6) << 16 | be16(p + 8);
                draw.indices = p + 10;
                draw.vertices = draw.indices + static_cast<size_t>(draw.indexCount) * 2;
                if (skip(10 + static_cast<uint64_t>(draw.indexCount) * 2 +
                         static_cast<uint64_t>(draw.vtxCount) * m_stride))
                {
                    return draw;
                }
                continue;
            }
            case GX_QUADS:
            case GX_TRIANGLES:
            case GX_TRIANGLESTRIP:
            case GX_TRIANGLEFAN:
            case GX_LINES:
            case GX_LINESTRIP:
            case GX_POINTS: {
                if (left < 3) {
                    m_failed = true;
                    continue;
                }
                DlDraw draw;
                draw.prim = static_cast<GXPrimitive>(opcode);
                draw.vtxCount = be16(p + 1);
                draw.vertices = p + 3;
                if (skip(3 + static_cast<uint64_t>(draw.vtxCount) * m_stride)) {
                    return draw;
                }
                continue;
            }
            default:
                m_failed = true;
                continue;
            }
        }
        return std::nullopt;
    }

private:
    static uint32_t be16(const uint8_t* p) { return static_cast<uint32_t>(p[0]) << 8 | p[1]; }

    bool skip(uint64_t bytes) {
        if (bytes > m_size - m_pos) {
            m_failed = true;
            return false;
        }
        m_pos += static_cast<uint32_t>(bytes);
        return true;
    }

    const uint8_t* m_data;
    uint32_t m_size;
    uint32_t m_pos = 0;
    uint32_t m_stride = 0;
    bool m_failed = false;
    bool m_states = false;
    GXAttrType m_types[GX_VA_TEX7 + 1]{};
    uint32_t m_offsets[GX_VA_TEX7 + 1]{};
};

}  // namespace pt
