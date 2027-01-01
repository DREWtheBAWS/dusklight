#include "global.h"

#include "scene.hpp"

#include "display_list.hpp"
#include "gx_texture.hpp"

#include "JSystem/J3DGraphAnimator/J3DModel.h"
#include "JSystem/J3DGraphAnimator/J3DModelData.h"
#include "JSystem/J3DGraphBase/J3DDrawBuffer.h"
#include "JSystem/J3DGraphBase/J3DMaterial.h"
#include "JSystem/J3DGraphBase/J3DPacket.h"
#include "JSystem/J3DGraphBase/J3DShape.h"
#include "JSystem/J3DGraphBase/J3DShapeMtx.h"
#include "JSystem/J3DGraphBase/J3DTexture.h"
#include "d/actor/d_a_grass.h"
#include "d/actor/d_a_obj_fchain.h"
#include "d/actor/d_a_obj_wchain.h"
#include "d/actor/d_flower.h"
#include "d/actor/d_grass.h"
#include "d/d_com_inf_game.h"
#include "d/d_kankyo_tev_str.h"
#include "mods/service.hpp"
#include "mods/svc/interp.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>

extern const InterpService* svc_interp;

namespace pt {
namespace {

constexpr uint32_t kEvictAfterFrames = 600;
constexpr uint32_t kNoShape = 0xFFFFFFFF;
constexpr uint32_t kPlantAlphaRef = 128;

struct CachedShape {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    bool billboard = false;
};

struct CachedMesh {
    uint32_t id = 0;
    uint64_t signature = 0;
    uint64_t lastUsed = 0;
    // Draw matrices the mesh uses; vertices index into this list.
    std::vector<uint16_t> drawMatrices;
    std::vector<CachedShape> shapes;
};

struct CachedTexture {
    uint32_t id = 0;
    uint64_t signature = 0;
    uint64_t lastUsed = 0;
    bool hasAlpha = false;
};

struct DrawnShape {
    J3DModel* model;
    J3DShape* shape;
    J3DMaterial* material;
    J3DTexture* texture;
    bool packetHidden;
    bool actor;
    int geometry = -1;  // index in the frame, -1 when left out
};

std::unordered_map<J3DModelData*, CachedMesh> g_meshes;
std::unordered_map<const void*, CachedTexture> g_textures;
std::vector<DrawnShape> g_drawn;
std::vector<DrawnShape> g_drawnWater;
std::vector<daObjFchain_c*> g_floorChains;
std::vector<daObjWchain_c*> g_hangingChains;
uint32_t g_nextMeshId = 1;
uint32_t g_nextTextureId = 1;
uint32_t g_unreadableLists = 0;
uint64_t g_frame = 0;

uint64_t hash_bytes(uint64_t h, const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

template <typename T>
uint64_t hash_value(uint64_t h, const T& value) {
    return hash_bytes(h, &value, sizeof(value));
}

// Hashes a few evenly spread chunks: heaps get reused between stages, so a pointer alone is not
// enough to identify a resource.
uint64_t hash_samples(uint64_t h, const void* data, size_t size) {
    constexpr size_t kChunk = 32;
    constexpr size_t kChunks = 8;
    if (data == nullptr || size == 0) {
        return h;
    }
    if (size <= kChunk * kChunks) {
        return hash_bytes(h, data, size);
    }
    for (size_t i = 0; i < kChunks; ++i) {
        h = hash_bytes(
            h, static_cast<const uint8_t*>(data) + (size - kChunk) * i / (kChunks - 1), kChunk);
    }
    return h;
}

struct AttrFormat {
    GXCompType type = GX_F32;
    uint32_t count = 0;
    uint32_t stride = 0;
    uint32_t num = 0;
    float scale = 1.0f;
    const uint8_t* data = nullptr;
};

uint32_t comp_size(GXCompType type) {
    return type == GX_F32 ? 4 : (type == GX_S16 || type == GX_U16) ? 2 : 1;
}

AttrFormat attr_format(J3DVertexData& data, GXAttr attr, const void* array) {
    AttrFormat out;
    out.data = static_cast<const uint8_t*>(array);
    if (array == nullptr) {
        return out;
    }
    for (const GXVtxAttrFmtList* fmt = data.getVtxAttrFmtList();
        fmt != nullptr && fmt->attr != GX_VA_NULL; ++fmt)
    {
        if (fmt->attr != attr) {
            continue;
        }
        out.type = fmt->type;
        out.stride = data.getVtxArrStride(attr);
        out.num = data.getVtxArrNum(attr);
        out.count = out.stride / std::max(comp_size(fmt->type), 1u);
        out.scale = fmt->type == GX_F32 ? 1.0f : 1.0f / static_cast<float>(1u << fmt->frac);
        if (attr == GX_VA_NRM && fmt->type != GX_F32) {
            // Normals ignore frac.
            out.scale = fmt->type == GX_S8 ? 1.0f / 64.0f : 1.0f / 16384.0f;
        }
        return out;
    }
    out.data = nullptr;
    return out;
}

void read_floats(const AttrFormat& fmt, uint32_t index, float* out, uint32_t count) {
    if (fmt.data == nullptr || index >= fmt.num) {
        return;
    }
    const uint8_t* p = fmt.data + static_cast<size_t>(index) * fmt.stride;
    count = std::min(count, fmt.count);
    for (uint32_t i = 0; i < count; ++i) {
        switch (fmt.type) {
        case GX_F32:
            std::memcpy(&out[i], p + i * 4, 4);
            break;
        case GX_S16: {
            int16_t v;
            std::memcpy(&v, p + i * 2, 2);
            out[i] = static_cast<float>(v) * fmt.scale;
            break;
        }
        case GX_U16: {
            uint16_t v;
            std::memcpy(&v, p + i * 2, 2);
            out[i] = static_cast<float>(v) * fmt.scale;
            break;
        }
        case GX_S8:
            out[i] = static_cast<float>(static_cast<int8_t>(p[i])) * fmt.scale;
            break;
        default:
            out[i] = static_cast<float>(p[i]) * fmt.scale;
            break;
        }
    }
}

uint32_t read_color(const AttrFormat& fmt, uint32_t index) {
    if (fmt.data == nullptr || index >= fmt.num) {
        return 0xFFFFFFFF;
    }
    const uint8_t* p = fmt.data + static_cast<size_t>(index) * fmt.stride;
    switch (static_cast<int>(fmt.type)) {
    case GX_RGB8:
    case GX_RGBX8:
        return p[0] | p[1] << 8 | p[2] << 16 | 0xFF000000u;
    case GX_RGBA8:
        return p[0] | p[1] << 8 | p[2] << 16 | static_cast<uint32_t>(p[3]) << 24;
    case GX_RGB565: {
        uint16_t v;
        std::memcpy(&v, p, 2);
        const uint32_t r = v >> 11 & 31;
        const uint32_t g = v >> 5 & 63;
        const uint32_t b = v & 31;
        return (r << 3 | r >> 2) | (g << 2 | g >> 4) << 8 | (b << 3 | b >> 2) << 16 | 0xFF000000u;
    }
    default:
        return 0xFFFFFFFF;
    }
}

uint32_t pack_normal(const float n[3]) {
    const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(length > 1e-6f)) {
        return 0;
    }
    uint32_t out = 0;
    for (int i = 0; i < 3; ++i) {
        const auto v = static_cast<int32_t>(std::lround(n[i] / length * 511.0f));
        out |= (static_cast<uint32_t>(v) & 0x3FF) << (i * 10);
    }
    return out;
}

bool has_attr(const GXVtxDescList* desc, GXAttr attr) {
    for (; desc != nullptr && desc->attr != GX_VA_NULL; ++desc) {
        if (desc->attr == attr) {
            return desc->type != GX_NONE;
        }
    }
    return false;
}

void build_mesh(J3DModelData* modelData, CachedMesh& cached, MeshUpload& upload) {
    J3DVertexData& vtx = modelData->getVertexData();
    const AttrFormat pos = attr_format(vtx, GX_VA_POS, vtx.getVtxPosArray());
    const AttrFormat nrm = attr_format(vtx, GX_VA_NRM, vtx.getVtxNrmArray());
    const AttrFormat col = attr_format(vtx, GX_VA_CLR0, vtx.getVtxColorArray(0));
    const AttrFormat tex = attr_format(vtx, GX_VA_TEX0, vtx.getVtxTexCoordArray(0));

    std::unordered_map<uint16_t, uint32_t> matrixSlots;
    const auto matrix_slot = [&](uint16_t drawMtx) {
        const auto [it, inserted] =
            matrixSlots.emplace(drawMtx, static_cast<uint32_t>(cached.drawMatrices.size()));
        if (inserted) {
            cached.drawMatrices.push_back(drawMtx);
        }
        return it->second;
    };

    cached.shapes.resize(modelData->getShapeNum());
    for (uint16_t s = 0; s < modelData->getShapeNum(); ++s) {
        J3DShape* shape = modelData->getShapeNodePointer(s);
        CachedShape& out = cached.shapes[s];
        out.firstIndex = static_cast<uint32_t>(upload.indices.size());
        if (shape == nullptr || pos.data == nullptr) {
            continue;
        }
        const GXVtxDescList* desc = shape->getVtxDesc();
        const bool perVertexMtx = has_attr(desc, GX_VA_PNMTXIDX);
        const bool hasNrm = has_attr(desc, GX_VA_NRM) && nrm.data != nullptr;
        const bool hasCol = has_attr(desc, GX_VA_CLR0);
        const bool hasTex = has_attr(desc, GX_VA_TEX0);

        // Matrix slots persist from one group to the next unless overwritten (0xFFFF).
        uint16_t slots[10]{};
        for (uint16_t g = 0; g < shape->getMtxGroupNum(); ++g) {
            J3DShapeMtx* mtx = shape->getShapeMtx(g);
            J3DShapeDraw* draw = shape->getShapeDraw(g);
            if (mtx == nullptr || draw == nullptr) {
                continue;
            }
            const u32 type = mtx->getType();
            if (type == 'SMBB' || type == 'SMYB') {
                out.billboard = true;
                break;
            }
            for (uint16_t i = 0; i < std::min<uint16_t>(mtx->getUseMtxNum(), 10); ++i) {
                const uint16_t index = mtx->getUseMtxIndex(i);
                if (index != 0xFFFF) {
                    slots[i] = index;
                }
            }

            DlReader reader{draw->getDisplayList(), draw->getDisplayListSize(), desc};
            while (const auto cmd = reader.next()) {
                const DlDraw& d = *cmd;
                const auto base = static_cast<uint32_t>(upload.vertices.size());
                for (uint32_t v = 0; v < d.vtxCount; ++v) {
                    Vertex vertex{};
                    vertex.color = 0xFFFFFFFF;
                    read_floats(pos, reader.attr_index(d, v, GX_VA_POS), vertex.pos, 3);
                    if (hasNrm) {
                        float n[3]{};
                        read_floats(nrm, reader.attr_index(d, v, GX_VA_NRM), n, 3);
                        vertex.nrm = pack_normal(n);
                    }
                    if (hasCol) {
                        vertex.color = read_color(col, reader.attr_index(d, v, GX_VA_CLR0));
                    }
                    if (hasTex) {
                        read_floats(tex, reader.attr_index(d, v, GX_VA_TEX0), vertex.uv, 2);
                    }
                    const uint32_t slot =
                        perVertexMtx ?
                            std::min<uint32_t>(reader.attr_index(d, v, GX_VA_PNMTXIDX) / 3, 9) :
                            0;
                    vertex.mtx = matrix_slot(slots[slot]);
                    upload.vertices.push_back(vertex);
                }
                const auto triangle = [&](uint32_t a, uint32_t b, uint32_t c) {
                    if (a != b && b != c && a != c && a < d.vtxCount && b < d.vtxCount &&
                        c < d.vtxCount)
                    {
                        upload.indices.push_back(base + a);
                        upload.indices.push_back(base + b);
                        upload.indices.push_back(base + c);
                    }
                };
                if (d.indexCount != 0) {
                    for (uint32_t i = 0; i + 2 < d.indexCount; i += 3) {
                        triangle(
                            reader.index(d, i), reader.index(d, i + 1), reader.index(d, i + 2));
                    }
                } else {
                    aurora::gx::dl::expand_triangles(
                        d.prim, static_cast<u16>(d.vtxCount), triangle);
                }
            }
            if (reader.failed()) {
                ++g_unreadableLists;
            }
        }
        out.indexCount = static_cast<uint32_t>(upload.indices.size()) - out.firstIndex;
    }
}

CachedMesh& get_mesh(J3DModelData* modelData, FrameData& frame) {
    J3DVertexData& vtx = modelData->getVertexData();
    uint64_t signature = 14695981039346656037ull;
    signature = hash_value(signature, modelData->getShapeNum());
    signature = hash_value(signature, vtx.getVtxNum());
    signature = hash_value(signature, vtx.getVtxPosArray());
    if (vtx.getVtxPosArray() != nullptr) {
        signature = hash_samples(signature, vtx.getVtxPosArray(), vtx.getVtxArrByteSize(GX_VA_POS));
    }

    CachedMesh& mesh = g_meshes[modelData];
    if (mesh.id == 0 || mesh.signature != signature) {
        if (mesh.id != 0) {
            frame.removedMeshes.push_back(mesh.id);
        }
        mesh = {};
        mesh.id = g_nextMeshId++;
        mesh.signature = signature;
        MeshUpload upload;
        upload.id = mesh.id;
        build_mesh(modelData, mesh, upload);
        frame.meshes.push_back(std::move(upload));
    }
    mesh.lastUsed = g_frame;
    return mesh;
}

const CachedTexture* get_image(const uint8_t* image, uint32_t format, uint32_t width,
    uint32_t height, uint32_t paletteFormat, const uint8_t* palette, FrameData& frame) {
    if (image == nullptr) {
        return nullptr;
    }
    const uint32_t size = gx_texture_size(format, width, height);
    if (size == 0 || width > 2048 || height > 2048) {
        return nullptr;
    }
    uint64_t signature = 14695981039346656037ull;
    signature = hash_value(signature, width);
    signature = hash_value(signature, height);
    signature = hash_value(signature, format);
    signature = hash_samples(signature, image, size);

    CachedTexture& cached = g_textures[image];
    if (cached.id == 0 || cached.signature != signature) {
        if (cached.id != 0) {
            frame.removedTextures.push_back(cached.id);
        }
        cached = {};
        cached.signature = signature;
        TextureUpload upload;
        upload.rgba = decode_gx_texture(format, width, height, image, paletteFormat, palette);
        if (upload.rgba.empty()) {
            return nullptr;
        }
        for (size_t i = 3; i < upload.rgba.size(); i += 4) {
            if (upload.rgba[i] < 250) {
                cached.hasAlpha = true;
                break;
            }
        }
        cached.id = upload.id = g_nextTextureId++;
        upload.width = width;
        upload.height = height;
        frame.textures.push_back(std::move(upload));
    }
    cached.lastUsed = g_frame;
    return &cached;
}

const CachedTexture* get_texture(J3DTexture* texture, uint16_t index, FrameData& frame) {
    if (texture == nullptr || index >= texture->getNum()) {
        return nullptr;
    }
    const ResTIMG* timg = texture->getResTIMG(index);
    const uint8_t* image = texture->getImgDataPtr(index);
    if (timg == nullptr || image == nullptr) {
        return nullptr;
    }
    // The offsets are relative to the header the image pointer was derived from.
    const uint8_t* header = image - static_cast<int32_t>(timg->imageOffset);
    const uint8_t* palette =
        timg->indexTexture != 0 ? header + static_cast<int32_t>(timg->paletteOffset) : nullptr;
    return get_image(
        image, timg->format, timg->width, timg->height, timg->colorFormat, palette, frame);
}

void resolve_interpolated(MtxP source, Mtx out) {
    InterpMtx replacement;
    if (svc_interp != nullptr && svc_interp->lookup_replacement_mtx(source, replacement)) {
        std::memcpy(out, replacement, sizeof(Mtx));
    } else {
        std::memcpy(out, source, sizeof(Mtx));
    }
}

bool model_matrix(J3DModel* model, uint16_t drawMtx, const Mtx* base, Matrix34& out) {
    J3DModelData* data = model->getModelData();
    if (drawMtx >= data->getDrawMtxNum()) {
        return false;
    }
    Mtx world;
    const uint16_t index = data->getDrawMtxIndex(drawMtx);
    resolve_interpolated(data->getDrawMtxFlag(drawMtx) == 0 ? model->getAnmMtx(index) :
                                                              model->getWeightAnmMtx(index),
        world);
    if (base != nullptr) {
        MTXConcat(*base, world, world);
    }
    float sum = 0.0f;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            out.m[r][c] = world[r][c];
            sum += std::abs(world[r][c]);
        }
    }
    return std::isfinite(sum) && sum < 1e8f;
}

constexpr int kTranslucentLists[] = {dDlst_list_c::DB_XLU_LIST_BG,
    dDlst_list_c::DB_XLU_LIST_DARK_BG, dDlst_list_c::DB_XLU_LIST, dDlst_list_c::DB_XLU_LIST_DARK,
    dDlst_list_c::DB_OPA_LIST_INVISIBLE, dDlst_list_c::DB_XLU_LIST_INVISIBLE};

void collect_buffer(J3DDrawBuffer* buffer, bool actor, std::vector<DrawnShape>& out) {
    if (buffer == nullptr || buffer->mpBuffer == nullptr) {
        return;
    }
    for (u32 i = 0; i < buffer->getEntryTableSize(); ++i) {
        for (J3DPacket* packet = buffer->mpBuffer[i]; packet != nullptr;
            packet = packet->getNextPacket())
        {
            auto* mat = dynamic_cast<J3DMatPacket*>(packet);
            if (mat == nullptr) {
                if (auto* floor = dynamic_cast<daObjFchain_shape_c*>(packet)) {
                    g_floorChains.push_back(static_cast<daObjFchain_c*>(floor->getUserArea()));
                } else if (auto* hanging = dynamic_cast<daObjWchain_shape_c*>(packet)) {
                    g_hangingChains.push_back(static_cast<daObjWchain_c*>(hanging->getUserArea()));
                }
                continue;
            }
            for (J3DShapePacket* sp = mat->getShapePacket(); sp != nullptr;
                sp = static_cast<J3DShapePacket*>(sp->getNextPacket()))
            {
                if (sp->getModel() != nullptr && sp->getShape() != nullptr) {
                    out.push_back({sp->getModel(), sp->getShape(), mat->getMaterial(),
                        mat->mpTexture, sp->checkFlag(J3DShpFlag_Hidden), actor});
                }
            }
        }
    }
}

// Blended layers that leave depth alone: painted onto the surface behind them, not solid.
bool is_decal(J3DMaterial* material) {
    J3DPEBlock* pe = material != nullptr ? material->getPEBlock() : nullptr;
    if (pe == nullptr || pe->getZMode() == nullptr || pe->getBlend() == nullptr) {
        return false;
    }
    return pe->getZMode()->getUpdateEnable() == 0 && pe->getBlend()->getBlendMode() == GX_BM_BLEND;
}

// Water is several layers: refraction (MA02), glitter (MA09), murk (MA06) and foam (MA03). The
// first is on every body of water and covers its whole surface.
bool is_water(const DrawnShape& drawn) {
    JUTNameTab* names = drawn.model->getModelData() != nullptr ?
                            drawn.model->getModelData()->getMaterialName() :
                            nullptr;
    if (names == nullptr || drawn.material == nullptr) {
        return false;
    }
    const char* name = names->getName(static_cast<int>(drawn.material->getIndex()));
    return name != nullptr && std::string_view{name}.substr(0, 7).ends_with("MA02");
}

// Works out the material's alpha where the given texture is fully transparent and everything else
// is opaque. Textures can have alpha that only steers an effect and never cuts holes.
bool texture_cuts_holes(J3DTevBlock* tev, uint32_t texMap, uint8_t alphaRef) {
    const auto konst = [&](uint32_t stage) {
        const u8 sel = tev->getTevKAlphaSel(stage);
        if (sel < 8) {
            return static_cast<float>(8 - sel) / 8.0f;
        }
        const J3DGXColor* k = sel >= 0x10 && sel < 0x20 ? tev->getTevKColor(sel & 3) : nullptr;
        if (k == nullptr) {
            return 1.0f;
        }
        const u8 channels[4] = {k->r, k->g, k->b, k->a};
        return static_cast<float>(channels[(sel - 0x10) >> 2]) / 255.0f;
    };

    float regs[4] = {0.0f, 1.0f, 1.0f, 1.0f};  // previous stage, then the three registers
    for (uint32_t i = 0; i < 3; ++i) {
        if (const J3DGXColorS10* color = tev->getTevColor(i)) {
            regs[i + 1] = static_cast<float>(color->a) / 255.0f;
        }
    }
    for (uint32_t i = 0; i < tev->getTevStageNum(); ++i) {
        const J3DTevStage* stage = tev->getTevStage(i);
        const J3DTevOrder* order = tev->getTevOrder(i);
        if (stage == nullptr || order == nullptr) {
            return true;
        }
        const uint32_t ab = stage->mTevAlphaAB;
        const uint32_t swap = stage->mTevSwapModeInfo;
        const uint32_t op = stage->mTevAlphaOp;
        const uint32_t bias = op & 3;
        if (bias == 3) {
            return true;  // a comparison
        }
        const auto input = [&](uint32_t arg) {
            switch (arg) {
            case GX_CA_TEXA:
                return order->getTexMap() == texMap ? 0.0f : 1.0f;
            case GX_CA_RASA:
                return 1.0f;
            case GX_CA_KONST:
                return konst(i);
            case GX_CA_ZERO:
                return 0.0f;
            default:
                return regs[arg];
            }
        };
        const float a = input(ab >> 5);
        const float b = input(ab >> 2 & 7);
        const float c = input((ab & 3) << 1 | swap >> 7);
        const float d = input(swap >> 4 & 7);
        const float mixed = a + (b - a) * c;
        constexpr float kScales[4] = {1.0f, 2.0f, 4.0f, 0.5f};
        float out = (op & 4) != 0 ? d - mixed : d + mixed;
        out += bias == 1 ? 0.5f : bias == 2 ? -0.5f : 0.0f;
        out *= kScales[op >> 4 & 3];
        regs[op >> 6 & 3] = (op & 8) != 0 ? std::clamp(out, 0.0f, 1.0f) : out;
    }
    return regs[0] * 255.0f <= static_cast<float>(alphaRef);
}

Geometry make_geometry(const DrawnShape& drawn, const CachedShape& shape, FrameData& frame) {
    Geometry geometry{};
    geometry.firstIndex = shape.firstIndex;
    geometry.indexCount = shape.indexCount;
    geometry.matColor = 0xFFFFFFFF;

    J3DMaterial* material = drawn.material;
    if (material == nullptr) {
        return geometry;
    }
    if (J3DColorChan* chan = material->getColorChan(0); chan != nullptr && chan->getMatSrc() != 0) {
        geometry.flags |= GeomVertexColor;
    } else if (const J3DGXColor* color = material->getMatColor(0)) {
        geometry.matColor =
            color->r | color->g << 8 | color->b << 16 | static_cast<uint32_t>(color->a) << 24;
    }

    if (J3DColorBlock* color = material->getColorBlock()) {
        const u8 cull = color->getCullMode();
        geometry.flags |= cull == GX_CULL_FRONT ? GeomCullFront :
                          cull == GX_CULL_BACK  ? GeomCullBack :
                                                  0;
    }

    // The first stage that samples a texture is the base color in nearly every material.
    const CachedTexture* texture = nullptr;
    J3DTevBlock* tev = material->getTevBlock();
    uint32_t texMap = 0;
    if (tev != nullptr) {
        for (u32 stage = 0; stage < tev->getTevStageNum() && texture == nullptr; ++stage) {
            const J3DTevOrder* order = tev->getTevOrder(stage);
            if (order == nullptr || order->getTexMap() >= 8) {
                continue;
            }
            const u16 texNo = tev->getTexNo(order->getTexMap());
            if (texNo != 0xFFFF) {
                texture = get_texture(drawn.texture, texNo, frame);
                if (texture != nullptr) {
                    texMap = order->getTexMap();
                    const ResTIMG* timg = drawn.texture->getResTIMG(texNo);
                    geometry.flags |= (timg->wrapS & 3) << GeomWrapShiftS | (timg->wrapT & 3)
                                                                                << GeomWrapShiftT;
                }
            }
        }
    }
    if (texture != nullptr) {
        geometry.texture = texture->id;
    }

    J3DPEBlock* pe = material->getPEBlock();
    J3DAlphaComp* alpha = pe != nullptr ? pe->getAlphaComp() : nullptr;
    const bool tested = alpha != nullptr && texture != nullptr &&
                        (alpha->getComp0() == GX_GREATER || alpha->getComp0() == GX_GEQUAL);
    if (tested && texture->hasAlpha && texture_cuts_holes(tev, texMap, alpha->getRef0())) {
        geometry.flags |= GeomAlphaTest;
        geometry.alphaRef = alpha->getRef0();
    } else if (tested) {
        // A later texture on the same coordinates can hold the holes instead.
        const J3DTevOrder* base = nullptr;
        for (u32 stage = 0; stage < tev->getTevStageNum(); ++stage) {
            const J3DTevOrder* order = tev->getTevOrder(stage);
            if (order == nullptr || order->getTexMap() >= 8) {
                continue;
            }
            if (base == nullptr) {
                base = order;
                continue;
            }
            const u16 texNo = tev->getTexNo(order->getTexMap());
            if (order->getTexMap() == texMap || order->mTexCoord != base->mTexCoord ||
                texNo == 0xFFFF || !texture_cuts_holes(tev, order->getTexMap(), alpha->getRef0()))
            {
                continue;
            }
            const CachedTexture* cut = get_texture(drawn.texture, texNo, frame);
            if (cut != nullptr && cut->hasAlpha) {
                const ResTIMG* timg = drawn.texture->getResTIMG(texNo);
                geometry.flags |= GeomAlphaTest | (timg->wrapS & 3) << GeomAlphaWrapShiftS |
                                  (timg->wrapT & 3) << GeomAlphaWrapShiftT;
                geometry.alphaRef = alpha->getRef0();
                geometry.alphaTexture = cut->id;
                break;
            }
        }
    }
    return geometry;
}

// ---- grass and flowers -------------------------------------------------------------------------

// The game draws these from a few template meshes, one matrix per plant, outside the model lists.
struct PlantMesh {
    uint32_t id = 0;
    uint32_t indexCount = 0;
};

enum PlantKind {
    GrassLong,
    GrassCut,
    GrassReed,
    FlowerA,
    FlowerACut,
    FlowerB,
    FlowerBCut0,
    FlowerBCut1,
    PlantKinds
};

std::array<PlantMesh, PlantKinds> g_plants;

struct PlantSource {
    const batch::LeafTemplate* shape;
    const Vec* positions;
    const float* texCoords;  // pairs
    const GXColor* colors;   // null for white
    const GXTexObj* texture;
    uint32_t format;
    uint32_t wrapS;
    uint32_t wrapT;
};

// Adds the template to the frame and returns its geometry index, or -1 when it can't be used.
int add_plant_geometry(PlantMesh& mesh, const PlantSource& source, FrameData& frame) {
    if (source.shape->vtxCount == 0 || source.positions == nullptr) {
        return -1;
    }
    const CachedTexture* texture =
        get_image(static_cast<const uint8_t*>(GXGetTexObjData(source.texture)), source.format,
            GXGetTexObjWidth(source.texture), GXGetTexObjHeight(source.texture), 0, nullptr, frame);
    if (texture == nullptr) {
        return -1;
    }
    if (mesh.id == 0) {
        mesh.id = g_nextMeshId++;
        MeshUpload upload;
        upload.id = mesh.id;
        for (uint32_t i = 0; i < source.shape->vtxCount; ++i) {
            const auto& v = source.shape->vtx[i];
            const GXColor c =
                source.colors != nullptr ? source.colors[v.clr] : GXColor{255, 255, 255, 255};
            Vertex vertex{};  // no normal: hits use the triangle's own
            vertex.pos[0] = source.positions[v.pos].x;
            vertex.pos[1] = source.positions[v.pos].y;
            vertex.pos[2] = source.positions[v.pos].z;
            vertex.uv[0] = source.texCoords[v.tex * 2];
            vertex.uv[1] = source.texCoords[v.tex * 2 + 1];
            vertex.color = 0xFF000000u | c.b << 16 | c.g << 8 | c.r;
            upload.vertices.push_back(vertex);
            upload.indices.push_back(i);
        }
        mesh.indexCount = static_cast<uint32_t>(upload.indices.size());
        frame.meshes.push_back(std::move(upload));
    }
    Geometry geometry{};
    geometry.indexCount = mesh.indexCount;
    geometry.texture = texture->id;
    geometry.flags = GeomAlphaTest | GeomVertexColor | source.wrapS << GeomWrapShiftS |
                     source.wrapT << GeomWrapShiftT;
    geometry.alphaRef = kPlantAlphaRef;
    frame.geometries.push_back(geometry);
    return static_cast<int>(frame.geometries.size()) - 1;
}

void capture_plants(FrameData& frame, SceneStats& stats) {
    std::array<int, PlantKinds> geometry;
    geometry.fill(-2);  // not looked at yet
    const auto add = [&](PlantKind kind, MtxP matrix, const PlantSource& source) {
        if (geometry[kind] == -2) {
            geometry[kind] = add_plant_geometry(g_plants[kind], source, frame);
        }
        if (geometry[kind] < 0) {
            return;
        }
        Mtx world;
        resolve_interpolated(matrix, world);
        Matrix34 out;
        std::memcpy(out.m, world, sizeof(out.m));
        frame.instances.push_back({g_plants[kind].id, static_cast<uint32_t>(geometry[kind]), 1,
            static_cast<uint32_t>(frame.matrices.size()), 1});
        frame.matrices.push_back(out);
        stats.triangles += g_plants[kind].indexCount / 3;
        ++stats.plants;
    };

    dGrass_packet_c* grass = daGrass_c::getGrass();
    dFlower_packet_c* flowers = daGrass_c::getFlower();
    for (int room = 0; room < 64; ++room) {
        if (grass != nullptr && dComIfGp_roomControl_checkStatusFlag(room, 0x10)) {
            for (dGrass_data_c* p = grass->m_room[room].getData(); p != nullptr; p = p->mp_next) {
                if ((p->field_0x01 & 2) != 0) {
                    continue;  // too far away to be drawn
                }
                const bool cut = p->field_0x02 == -1 || p->field_0x02 == -2;
                const bool reed = p->field_0x05 > 3 && p->field_0x05 < 10;
                add(cut  ? GrassCut :
                    reed ? GrassReed :
                           GrassLong,
                    p->m_modelMtx,
                    {cut     ? &grass->mTplKusa9qCut :
                        reed ? &grass->mTplTengusa :
                               &grass->mTplKusa9q,
                        grass->mp_pos, reinterpret_cast<const float*>(grass->mp_texCoords),
                        nullptr,  // the vertex color only says how much a blade shines
                        reed && !cut ? &grass->mTexObj_l_M_Hijiki00TEX :
                                       &grass->mTexObj_l_M_kusa05_RGBATEX,
                        GX_TF_RGB5A3, GX_REPEAT, GX_CLAMP});
            }
        }
        if (flowers == nullptr) {
            continue;
        }
        const bool showA = dComIfGp_roomControl_checkStatusFlag(room, 0x10);
        for (dFlower_data_c* p = flowers->m_room[room].getData(); p != nullptr; p = p->mp_next) {
            const bool typeB = (p->m_state & 0x40) != 0;
            if ((p->m_state & 4) != 0 || (!typeB && !showA)) {
                continue;
            }
            const bool cut = (p->m_state & 8) != 0;
            if (typeB) {
                const bool half = !cut && (p->m_state & 0x10) != 0;
                add(cut  ? FlowerBCut1 :
                    half ? FlowerBCut0 :
                           FlowerB,
                    p->m_modelMtx,
                    {cut     ? &flowers->mTplHana01Cut :
                        half ? &flowers->mTplHana01Cut00 :
                               &flowers->mTplHana01,
                        flowers->mp_pos, reinterpret_cast<const float*>(flowers->mp_texCoords),
                        flowers->mp_colors, &flowers->mTexObj_l_J_Ohana01_64128_0419TEX, GX_TF_CMPR,
                        GX_MIRROR, GX_MIRROR});
            } else {
                add(cut ? FlowerACut : FlowerA, p->m_modelMtx,
                    {cut ? &flowers->mTplHana00Cut : &flowers->mTplHana00, flowers->mp_hana00Pos,
                        flowers->mp_hana00TexCoords, flowers->mp_hana00Colors,
                        &flowers->mTexObj_l_J_Ohana00_64TEX, GX_TF_CMPR, GX_MIRROR, GX_MIRROR});
            }
        }
    }
}

// ---- chains ------------------------------------------------------------------------------------

// The game draws these link by link from one model, outside the model lists. Uses the positions of
// the last game tick, so with frame interpolation on they trail the picture slightly.
void add_links(
    J3DModelData* data, const std::vector<Matrix34>& links, FrameData& frame, SceneStats& stats) {
    if (data == nullptr || links.empty()) {
        return;
    }
    const CachedMesh& mesh = get_mesh(data, frame);
    J3DMaterial* material = data->getMaterialNodePointer(0);
    const uint16_t index = material->getShape()->getIndex();
    if (index >= mesh.shapes.size() || mesh.shapes[index].indexCount == 0 ||
        mesh.drawMatrices.size() != 1)
    {
        ++stats.skippedOther;
        return;
    }
    const DrawnShape drawn{
        nullptr, material->getShape(), material, data->getTexture(), false, true};
    const auto geometry = static_cast<uint32_t>(frame.geometries.size());
    frame.geometries.push_back(make_geometry(drawn, mesh.shapes[index], frame));
    for (const Matrix34& link : links) {
        frame.instances.push_back(
            {mesh.id, geometry, 1, static_cast<uint32_t>(frame.matrices.size()), 1, true});
        frame.matrices.push_back(link);
        stats.triangles += mesh.shapes[index].indexCount / 3;
    }
    ++stats.models;
}

void capture_chains(FrameData& frame, SceneStats& stats) {
    std::vector<Matrix34> links;
    const auto push = [&] {
        Matrix34 out;
        std::memcpy(out.m, mDoMtx_stack_c::get(), sizeof(out.m));
        links.push_back(out);
    };

    // Same placement as daObjFchain_shape_c::draw.
    for (daObjFchain_c* chain : g_floorChains) {
        links.clear();
        const int count = dComIfGs_isEventBit(0x510) ? 17 : 22;
        for (int i = 0; i < count; ++i) {
            mDoMtx_stack_c::transS(chain->getPos()[i]);
            mDoMtx_stack_c::ZXYrotM(chain->getAngle()[i]);
            push();
        }
        add_links(chain->getModelData(), links, frame, stats);
    }

    // Same placement as daObjWchain_shape_c::draw.
    for (daObjWchain_c* chain : g_hangingChains) {
        links.clear();
        const cXyz* positions = chain->getChainPos();
        const csXyz* angles = chain->getChainAngle();
        for (int i = 0; i < 16; ++i) {
            mDoMtx_stack_c::transS(positions[i]);
            mDoMtx_stack_c::ZrotM(chain->getChainAngleZ()[i]);
            mDoMtx_stack_c::ZXYrotM(angles[i].x, chain->shape_angle.y, angles[i].z);
            mDoMtx_stack_c::transM(0.0f, 0.0f, -8.75f);
            push();
        }
        // The rest runs straight up to the ceiling.
        constexpr float kLink = 17.5f;
        cXyz pos = positions[0];
        cXyz delta(chain->getRoofPos().x - pos.x, chain->getRealRoofY() - pos.y,
            chain->getRoofPos().z - pos.z);
        const float length = delta.abs();
        if (length > kLink && length < 10000.0f) {
            csXyz angle(delta.atan2sY_XZ(), angles[0].y, angles[0].z + 0x3000);
            delta *= kLink / length;
            for (float left = length; left > kLink; left -= kLink) {
                mDoMtx_stack_c::transS(pos);
                mDoMtx_stack_c::ZXYrotM(angle);
                mDoMtx_stack_c::transM(0.0f, 0.0f, 8.75f);
                push();
                pos += delta;
                angle.z += 0x3000;
            }
        }
        add_links(chain->getChainModelData(), links, frame, stats);
    }
}

// ---- models ------------------------------------------------------------------------------------

// How the game lights an object.
enum class Lighting { Character, RoomAmbient, Room };

Lighting lighting_of(J3DMaterial* material) {
    J3DColorBlock* block = material != nullptr ? material->getColorBlock() : nullptr;
    const J3DLightObj* first = block != nullptr ? block->getLight(0) : nullptr;
    const J3DGXColor* ambient = block != nullptr ? block->getAmbColor(0) : nullptr;
    if (first == nullptr || ambient == nullptr) {
        return Lighting::Character;
    }
    // The first light is a member of the object's light settings, at their very start.
    const auto* settings = reinterpret_cast<const dKy_tevstr_c*>(first);
    if (settings->AmbCol.r != ambient->r || settings->AmbCol.g != ambient->g ||
        settings->AmbCol.b != ambient->b)
    {
        return Lighting::Character;  // a special case, or not the settings after all
    }
    return settings->Type >= 0x10 ? Lighting::Room :
           settings->Type == 8    ? Lighting::RoomAmbient :
                                    Lighting::Character;
}

void add_models(std::vector<DrawnShape>& drawn, bool water, FrameData& frame, SceneStats& stats) {
    std::stable_sort(drawn.begin(), drawn.end(), [](const DrawnShape& a, const DrawnShape& b) {
        return a.model != b.model ? a.model < b.model : a.shape->getIndex() < b.shape->getIndex();
    });

    for (size_t i = 0; i < drawn.size();) {
        J3DModel* model = drawn[i].model;
        size_t end = i;
        while (end < drawn.size() && drawn[end].model == model) {
            ++end;
        }
        const size_t begin = std::exchange(i, end);
        J3DModelData* data = model->getModelData();
        if (data == nullptr || model->getMtxBuffer() == nullptr) {
            ++stats.skippedOther;
            continue;
        }
        if (model->isCpuSkinningOn()) {
            ++stats.skippedCpuSkinned;
            continue;
        }

        Mtx base;
        const Mtx* basePtr = nullptr;
        const u32 calcMode = model->getMtxCalcMode();
        if (calcMode == 2) {
            Mtx identity;
            MTXIdentity(identity);
            J3DCalcViewBaseMtx(identity, *model->getBaseScale(), model->getBaseTRMtx(), base);
            basePtr = &base;
        } else if (calcMode != 0) {
            ++stats.skippedOther;
            continue;
        }

        const CachedMesh& mesh = get_mesh(data, frame);
        if (model->getVertexBuffer()->getCurrentVtxPos() != data->getVertexData().getVtxPosArray())
        {
            ++stats.morphed;
        }

        Instance instance{};
        instance.mesh = mesh.id;
        const Lighting lighting =
            drawn[begin].actor ? lighting_of(drawn[begin].material) : Lighting::Room;
        instance.actor = lighting != Lighting::Room;
        instance.water = water;
        instance.firstGeometry = static_cast<uint32_t>(frame.geometries.size());
        uint32_t lastShape = kNoShape;
        for (size_t k = begin; k < end; ++k) {
            const uint16_t index = drawn[k].shape->getIndex();
            if (index >= mesh.shapes.size() || index == lastShape) {
                continue;
            }
            lastShape = index;
            const CachedShape& shape = mesh.shapes[index];
            if (shape.billboard) {
                ++stats.skippedBillboards;
                continue;
            }
            if (shape.indexCount == 0) {
                continue;
            }
            if (!water && is_decal(drawn[k].material)) {
                ++stats.skippedDecals;
                continue;
            }
            drawn[k].geometry = static_cast<int>(frame.geometries.size());
            frame.geometries.push_back(water ? Geometry{shape.firstIndex, shape.indexCount} :
                                               make_geometry(drawn[k], shape, frame));
            if (lighting == Lighting::RoomAmbient) {
                frame.geometries.back().flags |= GeomRoomAmbient;
            }
            stats.triangles += shape.indexCount / 3;
            ++stats.shapes;
        }
        instance.geometryCount =
            static_cast<uint32_t>(frame.geometries.size()) - instance.firstGeometry;
        if (instance.geometryCount == 0) {
            continue;
        }

        instance.firstMatrix = static_cast<uint32_t>(frame.matrices.size());
        instance.matrixCount = static_cast<uint32_t>(mesh.drawMatrices.size());
        bool valid = instance.matrixCount > 0;
        for (const uint16_t drawMtx : mesh.drawMatrices) {
            Matrix34 matrix{};
            valid = model_matrix(model, drawMtx, basePtr, matrix) && valid;
            frame.matrices.push_back(matrix);
        }
        if (!valid) {
            frame.geometries.resize(instance.firstGeometry);
            frame.matrices.resize(instance.firstMatrix);
            ++stats.skippedOther;
            continue;
        }
        frame.instances.push_back(instance);
        frame.hasWater |= water;
        ++stats.models;
        if (instance.matrixCount > 1) {
            ++stats.skinned;
        }
    }
}

void evict_unused(FrameData& frame) {
    for (auto it = g_meshes.begin(); it != g_meshes.end();) {
        if (g_frame - it->second.lastUsed > kEvictAfterFrames) {
            frame.removedMeshes.push_back(it->second.id);
            it = g_meshes.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_textures.begin(); it != g_textures.end();) {
        if (g_frame - it->second.lastUsed > kEvictAfterFrames) {
            if (it->second.id != 0) {
                frame.removedTextures.push_back(it->second.id);
            }
            it = g_textures.erase(it);
        } else {
            ++it;
        }
    }
}

}  // namespace

void reset_scene() {
    g_meshes.clear();
    g_textures.clear();
    g_drawn.clear();
    g_drawnWater.clear();
    g_floorChains.clear();
    g_hangingChains.clear();
    g_plants = {};
}

void capture_scene(FrameData& frame, SceneStats& stats) {
    ++g_frame;
    g_drawn.clear();
    g_floorChains.clear();
    g_hangingChains.clear();
    auto& lists = g_dComIfG_gameInfo.drawlist;
    for (const int room : {dDlst_list_c::DB_OPA_LIST_BG, dDlst_list_c::DB_OPA_LIST_DARK_BG}) {
        collect_buffer(lists.mDrawBuffers[room], false, g_drawn);
    }
    for (const int actor : {dDlst_list_c::DB_LIST_MIDDLE, dDlst_list_c::DB_OPA_LIST,
             dDlst_list_c::DB_OPA_LIST_DARK, dDlst_list_c::DB_OPA_LIST_PACKET})
    {
        collect_buffer(lists.mDrawBuffers[actor], true, g_drawn);
    }
    add_models(g_drawn, false, frame, stats);
    capture_chains(frame, stats);

    g_drawnWater.clear();
    for (const int list : kTranslucentLists) {
        collect_buffer(lists.mDrawBuffers[list], false, g_drawnWater);
    }
    std::erase_if(g_drawnWater, [](const DrawnShape& d) { return !is_water(d); });
    add_models(g_drawnWater, true, frame, stats);

    capture_plants(frame, stats);
    evict_unused(frame);
    stats.meshesCached = static_cast<uint32_t>(g_meshes.size());
    stats.texturesCached = static_cast<uint32_t>(g_textures.size());
    stats.unreadableLists = g_unreadableLists;
}

void dump_scene(const float eye[3], void (*print)(const std::string&)) {
    std::vector<DrawnShape> all = g_drawn;
    for (const int list : kTranslucentLists) {
        const size_t first = all.size();
        collect_buffer(g_dComIfG_gameInfo.drawlist.mDrawBuffers[list], false, all);
        for (size_t i = first; i < all.size(); ++i) {
            all[i].geometry = -100 - list;
        }
    }
    for (const DrawnShape& d : all) {
        const Vec& lo = *d.shape->getMin();
        const Vec& hi = *d.shape->getMax();
        Vec center{(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2};
        Vec world;
        MTXMultVec(d.model->getBaseTRMtx(), &center, &world);
        std::string line = fmt::format("geom {} shape {} of {} at {:.0f},{:.0f},{:.0f} size {:.0f} "
                                       "packetHidden {}",
            d.geometry, static_cast<int>(d.shape->getIndex()), fmt::ptr(d.model), world.x - eye[0],
            world.y - eye[1], world.z - eye[2], std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z}),
            d.packetHidden);
        line +=
            fmt::format(" lighting {}", d.actor ? static_cast<int>(lighting_of(d.material)) : 2);
        if (J3DMaterial* m = d.material) {
            line += fmt::format(" mat {}", static_cast<int>(m->getIndex()));
            if (JUTNameTab* names = d.model->getModelData()->getMaterialName()) {
                line += fmt::format(" '{}'", names->getName(static_cast<int>(m->getIndex())));
            }
            if (J3DColorChan* c = m->getColorChan(0))
                line += fmt::format(" colorSrc {} enable {} lights {:x} ambSrc {}", c->getMatSrc(),
                    c->getEnable(), c->getLightMask(), c->getAmbSrc());
            if (J3DColorChan* c = m->getColorChan(1))
                line += fmt::format(" alphaSrc {}", c->getMatSrc());
            if (J3DGXColor* c = m->getMatColor(0))
                line += fmt::format(" matAlpha {}", c->a);
            if (J3DPEBlock* pe = m->getPEBlock()) {
                if (J3DAlphaComp* a = pe->getAlphaComp()) {
                    line += fmt::format(" alpha {}:{} op{} {}:{}", a->getComp0(), a->getRef0(),
                        a->getOp(), a->getComp1(), a->getRef1());
                }
                if (pe->getZMode())
                    line += fmt::format(" zwrite {}", pe->getZMode()->getUpdateEnable());
                if (pe->getBlend())
                    line +=
                        fmt::format(" blend {}", static_cast<int>(pe->getBlend()->getBlendMode()));
            }
            if (J3DColorBlock* c = m->getColorBlock())
                line += fmt::format(" cull {}", c->getCullMode());
            if (J3DTevBlock* t = m->getTevBlock()) {
                for (u32 s = 0; s < t->getTevStageNum(); ++s) {
                    J3DTevOrder* o = t->getTevOrder(s);
                    J3DTevStage* v = t->getTevStage(s);
                    if (o == nullptr || v == nullptr)
                        continue;
                    const int ab = v->mTevAlphaAB, sw = v->mTevSwapModeInfo;
                    line += fmt::format(" [map{} coord{} a{} b{} c{} d{} op{:x} cab{:x} ccd{:x}]",
                        static_cast<int>(o->getTexMap()), static_cast<int>(o->mTexCoord), ab >> 5,
                        ab >> 2 & 7, (ab & 3) << 1 | sw >> 7, sw >> 4 & 7,
                        static_cast<int>(v->mTevAlphaOp), static_cast<int>(v->mTevColorAB),
                        static_cast<int>(v->mTevColorCD));
                }
            }
            if (J3DTevBlock* t = m->getTevBlock()) {
                for (u32 s = 0; s < t->getTevStageNum(); ++s)
                    line += fmt::format(" ksel{:x}", static_cast<int>(t->getTevKAlphaSel(s)));
                for (u32 s = 0; s < 4; ++s)
                    if (J3DGXColor* k = t->getTevKColor(s))
                        line += fmt::format(" k{}a{}", s, static_cast<int>(k->a));
            }
            if (J3DTexGenBlock* g = m->getTexGenBlock()) {
                for (u32 s = 0; s < g->getTexGenNum(); ++s) {
                    if (J3DTexCoord* c = g->getTexCoord(s))
                        line += fmt::format(" gen{}:src{}mtx{}", s, static_cast<int>(c->mTexGenSrc),
                            static_cast<int>(c->mTexGenMtx));
                }
            }
        }
        print(line);
    }
}

}  // namespace pt
