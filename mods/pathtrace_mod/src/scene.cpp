#include "global.h"

#include "scene.hpp"

#include "display_list.hpp"
#include "fur.hpp"
#include "lawn.hpp"
#include "gx_texture.hpp"
#include "materials.hpp"
#include "windows.hpp"

#include "JSystem/J3DGraphAnimator/J3DJoint.h"
#include "JSystem/J3DGraphAnimator/J3DModel.h"
#include "JSystem/J3DGraphAnimator/J3DModelData.h"
#include "JSystem/J3DGraphBase/J3DDrawBuffer.h"
#include "JSystem/J3DGraphBase/J3DMaterial.h"
#include "JSystem/J3DGraphBase/J3DPacket.h"
#include "JSystem/J3DGraphBase/J3DShape.h"
#include "JSystem/J3DGraphBase/J3DShapeMtx.h"
#include "JSystem/J3DGraphBase/J3DTexture.h"
#include "d/actor/d_a_alink.h"
#include "d/actor/d_a_grass.h"
#include "d/actor/d_a_mant.h"
#include "d/actor/d_a_obj_fchain.h"
#include "d/actor/d_a_obj_flag2.h"
#include "d/actor/d_a_obj_flag3.h"
#include "d/actor/d_a_obj_wchain.h"
#include "d/actor/d_flower.h"
#include "d/actor/d_grass.h"
#include "d/d_com_inf_game.h"
#include "d/d_kankyo_tev_str.h"
#include "d/d_model.h"
#include "m_Do/m_Do_ext.h"
#include "mods/service.hpp"
#include "mods/svc/interp.h"

#include <fmt/format.h>
#define XXH_INLINE_ALL
#include <filesystem>
#include <fstream>
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <map>
#include <optional>
#include <span>
#include <tuple>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>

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
    float vertexAlpha = 1.0f;  // average
    std::array<Vertex, kSamplePoints> samples{};
    std::vector<Pane> panes;  // when it may be a window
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
    std::array<float, 4> average{1.0f, 1.0f, 1.0f, 1.0f};
    uint32_t map = 0;       // texture id of the relief and roughness
    bool fromFile = false;  // that map
    uint32_t height = 0;    // texture id of the height map, 0 = none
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

// Cloth and ribbons: each point has a matrix of its own, so the mesh stays while they move.
struct SoftMesh {
    uint32_t id = 0;
    uint32_t indexCount = 0;
    uint64_t signature = 0;
    uint64_t lastUsed = 0;
};

std::unordered_map<J3DModelData*, CachedMesh> g_meshes;
std::unordered_map<const void*, SoftMesh> g_softMeshes;
std::unordered_map<const void*, CachedTexture> g_textures;
std::unordered_set<uint32_t> g_fileMaps;  // ids of maps that have arrived from files
bool g_useMaterials = true;

struct CachedFur {
    std::shared_ptr<Fur> fur;  // null while it is growing
    std::future<std::shared_ptr<Fur>> growing;
    uint64_t lastUsed = 0;
};
// Where a texture sits on a model, in steps of a 64th. Dogs and cats have four coats in one picture.
using TextureShift = std::array<int, 2>;
std::map<std::tuple<uint32_t, uint16_t, TextureShift>, CachedFur> g_furs;  // by mesh id and shape
// Models share their materials, so this is only known while one of them enters the draw lists.
std::unordered_set<const J3DModelData*> g_furry;
struct KnownShift {
    TextureShift shift;
    uint64_t lastUsed;
};
std::map<std::pair<const J3DModel*, const J3DMaterial*>, KnownShift> g_shifts;
bool g_useFur = true;
bool g_useLawn = false;
std::unordered_map<const uint8_t*, std::weak_ptr<const LawnImage>> g_lawnImages;  // by the original's data

std::vector<DrawnShape> g_drawn;
std::vector<DrawnShape> g_drawnWater;
std::vector<J3DPacket*> g_handDrawn;  // everything in the lists that is not a model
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

// Name of a texture in the model, or null.
const char* texture_name(J3DModelData* modelData, uint32_t texture) {
    JUTNameTab* names = modelData != nullptr ? modelData->getTextureName() : nullptr;
    return names != nullptr && texture < 0xFFFF ? names->getName(static_cast<u16>(texture)) : nullptr;
}

std::unordered_set<const J3DShape*> window_shapes(J3DModelData* modelData) {
    std::unordered_set<const J3DShape*> found;
    for (u16 i = 0; i < modelData->getMaterialNum(); ++i) {
        J3DMaterial* material = modelData->getMaterialNodePointer(i);
        J3DTevBlock* tev = material != nullptr ? material->getTevBlock() : nullptr;
        for (u32 k = 0; k < 8 && tev != nullptr; ++k) {
            if (may_be_window(texture_name(modelData, tev->getTexNo(k)))) {
                found.insert(material->getShape());
            }
        }
    }
    return found;
}

void build_mesh(J3DModelData* modelData, CachedMesh& cached, MeshUpload& upload) {
    const auto windows = window_shapes(modelData);
    J3DVertexData& vtx = modelData->getVertexData();
    const AttrFormat pos = attr_format(vtx, GX_VA_POS, vtx.getVtxPosArray());
    const AttrFormat nrm = attr_format(vtx, GX_VA_NRM, vtx.getVtxNrmArray());
    const AttrFormat col = attr_format(vtx, GX_VA_CLR0, vtx.getVtxColorArray(0));
    const AttrFormat tex = attr_format(vtx, GX_VA_TEX0, vtx.getVtxTexCoordArray(0));
    const AttrFormat tex2 = attr_format(vtx, GX_VA_TEX1, vtx.getVtxTexCoordArray(1));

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
        const bool hasTex2 = has_attr(desc, GX_VA_TEX1);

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
                    if (hasTex2) {
                        read_floats(tex2, reader.attr_index(d, v, GX_VA_TEX1), vertex.uv2, 2);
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
        if (windows.contains(shape)) {
            out.panes = find_panes(upload.vertices, std::span{upload.indices}.subspan(out.firstIndex));
        }
        if (out.indexCount != 0) {
            uint64_t alpha = 0;
            for (size_t i = out.firstIndex; i < upload.indices.size(); ++i) {
                alpha += upload.vertices[upload.indices[i]].color >> 24;
            }
            out.vertexAlpha =
                static_cast<float>(alpha) / 255.0f / static_cast<float>(out.indexCount);
            for (uint32_t i = 0; i < kSamplePoints; ++i) {
                const uint32_t at = out.firstIndex + (out.indexCount - 1) * i / (kSamplePoints - 1);
                out.samples[i] = upload.vertices[upload.indices[at]];
            }
        }
    }
}

CachedMesh& get_mesh(J3DModelData* modelData, FrameData& frame) {
    J3DVertexData& vtx = modelData->getVertexData();
    uint64_t signature = 14695981039346656037ull;
    signature = hash_value(signature, modelData->getShapeNum());
    signature = hash_value(signature, vtx.getVtxNum());
    signature = hash_value(signature, vtx.getVtxPosArray());
    signature = hash_value(signature, window_rules_version());
    if (vtx.getVtxPosArray() != nullptr) {
        signature = hash_samples(signature, vtx.getVtxPosArray(), vtx.getVtxArrByteSize(GX_VA_POS));
    }

    CachedMesh& mesh = g_meshes[modelData];
    if (mesh.id == 0 || mesh.signature != signature) {
        if (mesh.id != 0) {
            frame.removedMeshes.push_back(mesh.id);
            forget_lawn_mesh(mesh.id);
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

void remove_texture(const CachedTexture& texture, FrameData& frame) {
    for (const uint32_t id : {texture.id, texture.map, texture.height}) {
        if (id != 0) {
            frame.removedTextures.push_back(id);
            g_fileMaps.erase(id);
        }
    }
}

// What files that replace a texture are called, as in
// extern/aurora/lib/gfx/texture_replacement.cpp.
std::string file_name(const uint8_t* image, uint32_t format, uint32_t width, uint32_t height,
    uint32_t size, const uint8_t* palette) {
    const auto hash = static_cast<uint64_t>(XXH64(image, size, 0));
    if (format != GX_TF_C4 && format != GX_TF_C8) {
        return fmt::format("tex1_{}x{}_{:016x}_{}", width, height, hash, format);
    }
    if (palette == nullptr) {
        return {};
    }
    uint32_t first = 255;
    uint32_t last = 0;
    const auto note = [&](uint32_t entry) {
        first = std::min(first, entry);
        last = std::max(last, entry);
    };
    for (uint32_t i = 0; i < size; ++i) {
        if (format == GX_TF_C4) {
            note(image[i] & 15);
            note(image[i] >> 4);
        } else {
            note(image[i]);
        }
    }
    return fmt::format("tex1_{}x{}_{:016x}_{:016x}_{}", width, height, hash,
        static_cast<uint64_t>(XXH64(palette + first * 2, (last + 1 - first) * 2, 0)), format);
}

// Makes the relief and roughness of a texture, and asks for the files that replace it.
void add_material_map(CachedTexture& cached, const uint8_t* image, uint32_t format, uint32_t width,
    uint32_t height, uint32_t paletteFormat, const uint8_t* palette, FrameData& frame) {
    if (cached.map != 0) {
        return;
    }
    cached.map = g_nextTextureId++;
    const uint32_t size = gx_texture_size(format, width, height);
    if (has_material_files()) {
        const std::string name = file_name(image, format, width, height, size, palette);
        cached.fromFile = request_material_file(name, MaterialFile::Map, cached.map);
        request_material_file(name, MaterialFile::Color, cached.id);
        if (const uint32_t id = g_nextTextureId; request_material_file(name, MaterialFile::Height, id)) {
            cached.height = id;
            ++g_nextTextureId;
        }
    }
    TextureUpload upload;
    upload.id = cached.map;
    upload.width = width;
    upload.height = height;
    upload.rgba = make_material_map(
        decode_gx_texture(format, width, height, image, paletteFormat, palette), width, height);
    frame.textures.push_back(std::move(upload));
}

CachedTexture* get_image(const uint8_t* image, uint32_t format, uint32_t width, uint32_t height,
    uint32_t paletteFormat, const uint8_t* palette, FrameData& frame) {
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
        remove_texture(cached, frame);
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
        // Transparent texels are never seen and can hold any color.
        std::array<double, 4> sums{};
        for (size_t i = 0; i < upload.rgba.size(); i += 4) {
            const double alpha = upload.rgba[i + 3] + 0.01;
            for (size_t c = 0; c < 3; ++c) {
                sums[c] += upload.rgba[i + c] * alpha;
            }
            sums[3] += alpha;
        }
        for (size_t c = 0; c < 3; ++c) {
            cached.average[c] = static_cast<float>(sums[c] / sums[3] / 255.0);
        }
        cached.average[3] = std::min(
            static_cast<float>(sums[3] / static_cast<double>(upload.rgba.size() / 4) / 255.0),
            1.0f);
        cached.id = upload.id = g_nextTextureId++;
        upload.width = width;
        upload.height = height;
        frame.textures.push_back(std::move(upload));
    }
    cached.lastUsed = g_frame;
    return &cached;
}

// With a relief and roughness map when asked for.
CachedTexture* get_texture(
    J3DTexture* texture, uint16_t index, FrameData& frame, bool withMap = false) {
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
    CachedTexture* cached = get_image(
        image, timg->format, timg->width, timg->height, timg->colorFormat, palette, frame);
    if (withMap && cached != nullptr) {
        add_material_map(*cached, image, timg->format, timg->width, timg->height,
            timg->colorFormat, palette, frame);
    }
    return cached;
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
                if (actor || &out == &g_drawn) {
                    g_handDrawn.push_back(packet);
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

std::string material_name(const DrawnShape& drawn) {
    J3DModelData* data = drawn.model->getModelData();
    JUTNameTab* names = data != nullptr ? data->getMaterialName() : nullptr;
    const char* name = names != nullptr && drawn.material != nullptr ?
                           names->getName(static_cast<int>(drawn.material->getIndex())) :
                           nullptr;
    return name != nullptr ? name : "";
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
    return std::string_view{material_name(drawn)}.substr(0, 7).ends_with("MA02");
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

using Color = std::array<float, 4>;

// Games keep light low and multiply it back up. Neutral light is one over that factor, the same
// rule as lit_color_gain in Aurora. Nothing when the material compares colors.
std::optional<float> neutral_light(J3DTevBlock* tev) {
    constexpr float kScales[4] = {1.0f, 2.0f, 4.0f, 0.5f};
    std::array<float, 4> gain{};
    for (u32 i = 0; i < tev->getTevStageNum(); ++i) {
        const J3DTevStage* stage = tev->getTevStage(i);
        const J3DTevOrder* order = tev->getTevOrder(i);
        if (stage == nullptr || order == nullptr || (stage->mTevColorOp & 3) == 3) {
            return std::nullopt;  // 3 is a comparison
        }
        // The second color channel holds the game's highlights, which the unlit picture leaves out.
        const bool highlight = (order->mColorChan & 1) != 0;
        float value = 0.0f;
        for (const int arg : {stage->mTevColorAB >> 4, stage->mTevColorAB & 15,
                 stage->mTevColorCD >> 4, stage->mTevColorCD & 15})
        {
            if (arg == GX_CC_RASC && !highlight) {
                value = std::max(value, 1.0f);
            } else if (arg < 8 && (arg & 1) == 0) {
                value = std::max(value, gain[arg >> 1]);
            }
        }
        gain[stage->mTevColorOp >> 6 & 3] = value * kScales[stage->mTevColorOp >> 4 & 3];
    }
    return 1.0f / std::max(gain[0], 1.0f);
}

bool uses_light(J3DTevBlock* tev) {
    for (u32 i = 0; i < tev->getTevStageNum(); ++i) {
        const J3DTevStage* stage = tev->getTevStage(i);
        const J3DTevOrder* order = tev->getTevOrder(i);
        if (stage == nullptr || order == nullptr || (order->mColorChan & 1) != 0) {
            continue;
        }
        for (const int arg : {stage->mTevColorAB >> 4, stage->mTevColorAB & 15,
                 stage->mTevColorCD >> 4, stage->mTevColorCD & 15})
        {
            if (arg == GX_CC_RASC) {
                return true;
            }
        }
    }
    return false;
}

constexpr int kGroundLayerLists[] = {
    dDlst_list_c::DB_XLU_LIST_BG, dDlst_list_c::DB_XLU_LIST_DARK_BG};
std::unordered_set<const J3DMatPacket*> g_layersDrawn;  // in this frame

// Moss, snow, sand, dirt and leaves that the game blends over the ground and walls of a room, in the
// same list as glass and water. They need the light of every pixel below them, so they are drawn
// before the tracing. The names tell them from glass: MA and a number is the game's own code for how a
// surface behaves.
bool is_ground_layer(const DrawnShape& drawn) {
    if (!is_decal(drawn.material)) {
        return false;
    }
    const J3DBlend* blend = drawn.material->getPEBlock()->getBlend();
    const J3DColorChan* chan = drawn.material->getColorChan(0);
    if (blend->getSrcFactor() != GX_BL_SRCALPHA || blend->getDstFactor() != GX_BL_INVSRCALPHA ||
        chan == nullptr || chan->getEnable() == 0 || !uses_light(drawn.material->getTevBlock()))
    {
        return false;
    }
    std::string name = material_name(drawn);
    for (char& c : name) {
        c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
    }
    const auto has = [&](const auto&... words) {
        return ((name.find(words) != std::string::npos) || ...);
    };
    // Painted shadows and light, ice and glass.
    if (has("kage", "shadow", "hikari", "beam", "ice", "glass", "garasu", "window")) {
        return false;
    }
    // Yuka is floor, yogore and yogoshi are dirt, koke is moss.
    return has("ma00", "ma01", "ma04", "ma12", "ma16", "sand", "moss", "koke", "snow", "leaf",
        "yuka", "yogore", "yogoshi");
}

// The color a material comes out with when every texture is replaced by its average and the light
// is neutral, as in the unlit picture. Empty when it can't be told.
// Texture coordinates and textures in the masks are taken to give one even value instead. The
// replacement is also the strength of highlights.
std::optional<Color> average_color(const DrawnShape& drawn, J3DTevBlock* tev, const Color& vertex,
    FrameData& frame, uint32_t replacedCoords = 0, float replacement = 0.0f,
    uint32_t replacedMaps = 0) {
    // The second color channel holds the game's highlights, which the unlit picture leaves out.
    const auto is_highlight = [&](u32 stage) {
        return (tev->getTevOrder(stage)->mColorChan & 1) != 0;
    };
    constexpr float kScales[4] = {1.0f, 2.0f, 4.0f, 0.5f};
    const u32 count = tev->getTevStageNum();
    const auto neutral = neutral_light(tev);
    if (!neutral) {
        return std::nullopt;
    }
    const float light = *neutral;

    std::array<Color, 4> regs{};  // previous stage, then the three registers
    for (u32 i = 0; i < 3; ++i) {
        if (const J3DGXColorS10* c = tev->getTevColor(i)) {
            regs[i + 1] = {c->r / 255.0f, c->g / 255.0f, c->b / 255.0f, c->a / 255.0f};
        }
    }
    const auto konst = [&](u32 stage, u32 channel) {
        const u32 sel = channel == 3 ? tev->getTevKAlphaSel(stage) : tev->getTevKColorSel(stage);
        if (sel < 8) {
            return static_cast<float>(8 - sel) / 8.0f;
        }
        const J3DGXColor* k = sel >= 12 && sel < 32 ? tev->getTevKColor(sel & 3) : nullptr;
        if (k == nullptr) {
            return 1.0f;
        }
        const u8 channels[4] = {k->r, k->g, k->b, k->a};
        return static_cast<float>(channels[sel < 16 ? channel : (sel - 16) >> 2]) / 255.0f;
    };
    const auto combine = [&](float a, float b, float c, float d, u32 op) {
        const float mixed = a + (b - a) * c;
        float out = (op & 4) != 0 ? d - mixed : d + mixed;
        out += (op & 3) == 1 ? 0.5f : (op & 3) == 2 ? -0.5f : 0.0f;
        out *= kScales[op >> 4 & 3];
        return (op & 8) != 0 ? std::clamp(out, 0.0f, 1.0f) : std::clamp(out, -4.0f, 4.0f);
    };
    for (u32 i = 0; i < count; ++i) {
        const J3DTevStage* stage = tev->getTevStage(i);
        const u8 map = tev->getTevOrder(i)->getTexMap();
        Color texture{1.0f, 1.0f, 1.0f, 1.0f};
        if (const u16 texNo = map < 8 ? static_cast<u16>(tev->getTexNo(map)) : 0xFFFF;
            texNo != 0xFFFF)
        {
            if (const CachedTexture* cached = get_texture(drawn.texture, texNo, frame)) {
                texture = cached->average;
            }
        }
        if (const u8 coord = tev->getTevOrder(i)->mTexCoord;
            (coord < 8 && (replacedCoords >> coord & 1) != 0) ||
            (map < 8 && (replacedMaps >> map & 1) != 0))
        {
            texture = {replacement, replacement, replacement, texture[3]};
        }
        const auto colorInput = [&](u32 arg, u32 channel) {
            switch (arg) {
            case GX_CC_TEXC:
                return texture[channel];
            case GX_CC_TEXA:
                return texture[3];
            case GX_CC_RASC:
                return is_highlight(i) ? replacement : vertex[channel] * light;
            case GX_CC_RASA:
                return vertex[3];
            case GX_CC_ONE:
                return 1.0f;
            case GX_CC_HALF:
                return 0.5f;
            case GX_CC_KONST:
                return konst(i, channel);
            case GX_CC_ZERO:
                return 0.0f;
            default:
                return regs[arg >> 1][(arg & 1) != 0 ? 3 : channel];
            }
        };
        const auto alphaInput = [&](u32 arg) {
            switch (arg) {
            case GX_CA_TEXA:
                return texture[3];
            case GX_CA_RASA:
                return vertex[3];
            case GX_CA_KONST:
                return konst(i, 3);
            case GX_CA_ZERO:
                return 0.0f;
            default:
                return regs[arg][3];
            }
        };
        const u32 ab = stage->mTevColorAB;
        const u32 cd = stage->mTevColorCD;
        Color out;
        for (u32 c = 0; c < 3; ++c) {
            out[c] = combine(colorInput(ab >> 4, c), colorInput(ab & 15, c), colorInput(cd >> 4, c),
                colorInput(cd & 15, c), stage->mTevColorOp);
        }
        const u32 alphaAB = stage->mTevAlphaAB;
        const u32 swap = stage->mTevSwapModeInfo;
        const u32 alphaOp = stage->mTevAlphaOp;
        // An alpha comparison is all or nothing; take it as passed.
        out[3] =
            (alphaOp & 3) == 3 ?
                1.0f :
                combine(alphaInput(alphaAB >> 5), alphaInput(alphaAB >> 2 & 7),
                    alphaInput((alphaAB & 3) << 1 | swap >> 7), alphaInput(swap >> 4 & 7), alphaOp);
        // Color and alpha each have their own target.
        std::copy_n(out.begin(), 3, regs[stage->mTevColorOp >> 6 & 3].begin());
        regs[alphaOp >> 6 & 3][3] = out[3];
    }
    return regs[0];
}

// The texture coordinates that follow the surface normal: a picture of made-up surroundings.
uint32_t mirror_coords(J3DMaterial* material) {
    J3DTexGenBlock* gen = material->getTexGenBlock();
    uint32_t coords = 0;
    for (u32 i = 0; gen != nullptr && i < gen->getTexGenNum() && i < 8; ++i) {
        const J3DTexCoord* coord = gen->getTexCoord(i);
        if (coord == nullptr || coord->mTexGenSrc != GX_TG_NRM || coord->mTexGenMtx >= GX_IDENTITY)
        {
            continue;
        }
        J3DTexMtx* matrix = gen->getTexMtx((coord->mTexGenMtx - GX_TEXMTX0) / 3);
        if (matrix == nullptr) {
            continue;
        }
        switch (matrix->getTexMtxInfo().mInfo & 0x3F) {
        case J3DTexMtxMode_EnvmapBasic:
        case J3DTexMtxMode_Unknown5:
        case J3DTexMtxMode_EnvmapOld:
        case J3DTexMtxMode_Envmap:
        case J3DTexMtxMode_EnvmapOldEffectMtx:
        case J3DTexMtxMode_EnvmapEffectMtx:
            coords |= 1u << i;
            break;
        default:
            break;
        }
    }
    return coords;
}

// How much brighter that picture and the game's highlights can make the material.
float shine_of(const DrawnShape& drawn, J3DTevBlock* tev, const Color& vertex, FrameData& frame) {
    const uint32_t coords = mirror_coords(drawn.material);
    const auto dark = average_color(drawn, tev, vertex, frame, coords, 0.0f);
    const auto bright = average_color(drawn, tev, vertex, frame, coords, 1.0f);
    if (!dark || !bright) {
        return 0.0f;
    }
    float most = 0.0f;
    for (u32 c = 0; c < 3; ++c) {
        most = std::max(most, (*bright)[c] - (*dark)[c]);
    }
    return std::clamp(most, 0.0f, 1.0f);
}

// Looks for a second texture that takes the place of the first one where the vertex alpha says so.
void find_fade(const DrawnShape& drawn, J3DTevBlock* tev, Color vertex, FrameData& frame,
    uint32_t firstMap, const Color& first, Geometry& geometry) {
    J3DMaterial* material = drawn.material;
    J3DColorChan* chan = material->getColorChan(1);
    J3DTexGenBlock* gen = material->getTexGenBlock();
    if (chan == nullptr || chan->getMatSrc() == 0 || gen == nullptr) {
        return;
    }
    bool usesAlpha = false;
    uint32_t others = 0;
    std::array<u8, 8> coords{};
    for (u32 i = 0; i < tev->getTevStageNum(); ++i) {
        const J3DTevStage* stage = tev->getTevStage(i);
        const J3DTevOrder* order = tev->getTevOrder(i);
        if (stage == nullptr || order == nullptr) {
            return;
        }
        for (const int arg : {stage->mTevColorAB >> 4, stage->mTevColorAB & 15,
                 stage->mTevColorCD >> 4, stage->mTevColorCD & 15})
        {
            usesAlpha = usesAlpha || arg == GX_CC_RASA;
        }
        if (const u8 map = order->getTexMap();
            map < 8 && map != firstMap && tev->getTexNo(map) != 0xFFFF)
        {
            others |= 1u << map;
            coords[map] = order->mTexCoord;
        }
    }
    if (!usesAlpha || others == 0) {
        return;
    }
    // How much a texture matters with the alpha at zero and at one.
    const auto parts = [&](uint32_t map) {
        std::array<float, 2> out{};
        for (u32 i = 0; i < 2; ++i) {
            vertex[3] = static_cast<float>(i);
            const auto black = average_color(drawn, tev, vertex, frame, 0, 0.0f, 1u << map);
            const auto white = average_color(drawn, tev, vertex, frame, 0, 1.0f, 1u << map);
            if (black && white) {
                out[i] = std::abs((*white)[1] - (*black)[1]);
            }
        }
        return out;
    };
    const auto base = parts(firstMap);
    const u32 shown = base[1] > base[0] ? 1 : 0;  // the alpha that shows the first texture
    if (base[shown] < 0.1f || base[1 - shown] > 0.1f * base[shown]) {
        return;
    }
    for (uint32_t map = 0; map < 8; ++map) {
        if ((others >> map & 1) == 0 || coords[map] >= 8) {
            continue;
        }
        const auto part = parts(map);
        if (part[1 - shown] < 0.1f || part[shown] > 0.1f * part[1 - shown]) {
            continue;
        }
        const J3DTexCoord* coord = gen->getTexCoord(coords[map]);
        if (coord == nullptr ||
            (coord->mTexGenSrc != GX_TG_TEX0 && coord->mTexGenSrc != GX_TG_TEX1))
        {
            continue;
        }
        const u16 texNo = tev->getTexNo(map);
        const CachedTexture* texture = get_texture(drawn.texture, texNo, frame);
        if (texture == nullptr) {
            continue;
        }
        vertex[3] = static_cast<float>(shown);
        const auto one = average_color(drawn, tev, vertex, frame);
        vertex[3] = static_cast<float>(1 - shown);
        const auto two = average_color(drawn, tev, vertex, frame);
        if (!one || !two) {
            return;
        }
        for (u32 c = 0; c < 3; ++c) {
            geometry.tint[c] =
                std::clamp((*one)[c] / std::max(first[c] * vertex[c], 0.02f), 0.0f, 8.0f);
            geometry.fadeTint[c] = std::clamp(
                (*two)[c] / std::max(texture->average[c] * vertex[c], 0.02f), 0.0f, 8.0f);
        }
        if (coord->mTexGenMtx < GX_IDENTITY) {
            J3DTexMtx* matrix = gen->getTexMtx((coord->mTexGenMtx - GX_TEXMTX0) / 3);
            if (matrix != nullptr) {
                const Mtx& m = matrix->getMtx();
                // Not calculated yet when it is all zero.
                if (m[0][0] != 0.0f || m[0][1] != 0.0f) {
                    for (u32 row = 0; row < 2; ++row) {
                        geometry.fadeMatrix[row][0] = m[row][0];
                        geometry.fadeMatrix[row][1] = m[row][1];
                        geometry.fadeMatrix[row][2] = m[row][2] + m[row][3];
                    }
                }
            }
        }
        const ResTIMG* timg = drawn.texture->getResTIMG(texNo);
        geometry.fadeTexture = texture->id;
        geometry.fadeModelTexture = texNo;
        geometry.flags |= GeomFade | (shown == 0 ? GeomFadeInverse : 0) |
                          (coord->mTexGenSrc == GX_TG_TEX1 ? GeomFadeUv2 : 0) |
                          (timg->wrapS & 3) << GeomFadeWrapShiftS |
                          (timg->wrapT & 3) << GeomFadeWrapShiftT;
        return;
    }
}

// What a shape is made of. The game paints that into textures and nothing else sets it apart, but
// the names tell. Shine is what the game's own mirror pictures and highlights add.
void find_surface(const DrawnShape& drawn, uint32_t textureIndex, const CachedTexture* texture,
    float shine, FrameData& frame, Geometry& geometry) {
    J3DModelData* data = drawn.model != nullptr ? drawn.model->getModelData() : nullptr;
    JUTNameTab* materials = data != nullptr ? data->getMaterialName() : nullptr;
    JUTNameTab* textures =
        data != nullptr && drawn.texture == data->getTexture() ? data->getTextureName() : nullptr;
    const Material* known = find_material(
        textures != nullptr && texture != nullptr ? textures->getName(textureIndex) : nullptr,
        materials != nullptr ? materials->getName(drawn.material->getIndex()) : nullptr);
    Material material;
    if (known != nullptr) {
        material = *known;
    } else if (shine > 0.1f) {
        material = {.roughness = 0.6f - 0.4f * shine,
            .metal = std::min(shine * 1.5f, 1.0f),
            .variation = 0.2f,
            .reflects = true};
    } else if (g_useMaterials) {
        material =
            default_material((geometry.flags & GeomAlphaTest) != 0 ? DefaultMaterial::Plant :
                             drawn.actor                           ? DefaultMaterial::Object :
                                                                     DefaultMaterial::Room);
    }
    if (!g_useMaterials) {
        material.bump = material.variation = 0.0f;
        // Only what stands out as metal or polished.
        material.reflects =
            material.reflects && (material.metal > 0.0f || material.roughness < 0.4f);
    }
    geometry.surface = pack_surface(material);
    geometry.flags |= material.flesh ? GeomFlesh : 0;
    // Cut out, and nothing else that has a name.
    geometry.flags |= known == nullptr && (geometry.flags & GeomAlphaTest) != 0 ? GeomLeaf : 0;
    if (texture != nullptr && (material.bump > 0.0f || material.variation > 0.0f)) {
        get_texture(drawn.texture, static_cast<uint16_t>(textureIndex), frame, true);
        geometry.materialMap = texture->map;
        geometry.heightMap = drawn.actor ? 0 : texture->height;
        if (texture->fromFile && g_fileMaps.contains(texture->map)) {
            // The map says it all.
            geometry.surface = pack_surface({.roughness = 0.5f,
                .metal = 1.0f,
                .bump = 1.0f,
                .variation = 1.0f,
                .reflects = true});
        }
    }
}

// Whether the light on a material has no effect on its color.
bool is_self_lit(J3DMaterial* material) {
    const auto lit = [&](u32 channel) {
        const J3DColorChan* chan = material->getColorChan(channel);
        return chan != nullptr && chan->getEnable() != 0;
    };
    if (!lit(0) && !lit(2)) {
        return true;
    }
    J3DTevBlock* tev = material->getTevBlock();
    if (tev == nullptr) {
        return false;
    }
    for (u32 i = 0; i < tev->getTevStageNum(); ++i) {
        const J3DTevStage* stage = tev->getTevStage(i);
        if (stage == nullptr) {
            return false;
        }
        for (const int args : {stage->mTevColorAB, stage->mTevColorCD}) {
            if ((args >> 4 & 15) == GX_CC_RASC || (args & 15) == GX_CC_RASC) {
                return false;
            }
        }
    }
    return true;
}

// Death Mountain's crater glows over Hyrule Field, though the game lights it like rock.
bool is_crater(const DrawnShape& drawn) {
    if (drawn.actor) {
        return false;
    }
    const std::string name = material_name(drawn);
    return name.find("DM_hibi") != std::string::npos || name.find("aa_DM1_v") != std::string::npos;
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

    if (is_self_lit(material) || is_crater(drawn)) {
        geometry.flags |= GeomSelfLit;
    }

    if (J3DColorBlock* color = material->getColorBlock()) {
        const u8 cull = color->getCullMode();
        geometry.flags |= cull == GX_CULL_FRONT ? GeomCullFront :
                          cull == GX_CULL_BACK  ? GeomCullBack :
                                                  0;
    }

    // The first stage that samples a texture is the base color in nearly every material. Some add up
    // their shine first, Zelda's hair for one.
    JUTNameTab* names = drawn.model != nullptr && drawn.texture == drawn.model->getModelData()->getTexture() ?
                            drawn.model->getModelData()->getTextureName() :
                            nullptr;
    const auto is_shine = [&](u16 texNo) {
        const char* name = names != nullptr ? names->getName(texNo) : nullptr;
        return name != nullptr && (name_fits("*spmap*", name) || name_fits("*spenv*", name));
    };
    const CachedTexture* texture = nullptr;
    J3DTevBlock* tev = material->getTevBlock();
    uint32_t texMap = 0;
    uint32_t textureIndex = 0;
    float shine = 0.0f;
    if (tev != nullptr) {
        for (u32 stage = 0; stage < tev->getTevStageNum() && texture == nullptr; ++stage) {
            const J3DTevOrder* order = tev->getTevOrder(stage);
            if (order == nullptr || order->getTexMap() >= 8) {
                continue;
            }
            const u16 texNo = tev->getTexNo(order->getTexMap());
            if (texNo != 0xFFFF && !is_shine(texNo)) {
                texture = get_texture(drawn.texture, texNo, frame);
                if (texture != nullptr) {
                    texMap = order->getTexMap();
                    textureIndex = texNo;
                    geometry.modelTexture = texNo;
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
    if (tev != nullptr) {
        // Rays see the vertex or material color times the first texture. The tint makes that come
        // out at the color of the whole material on average.
        Color vertex{1.0f, 1.0f, 1.0f, 1.0f};
        if ((geometry.flags & GeomVertexColor) == 0) {
            for (u32 c = 0; c < 4; ++c) {
                vertex[c] = static_cast<float>(geometry.matColor >> (c * 8) & 255) / 255.0f;
            }
        }
        // Often the blend between two textures.
        if (J3DColorChan* chan = material->getColorChan(1)) {
            if (chan->getMatSrc() != 0) {
                vertex[3] = shape.vertexAlpha;
            } else if (const J3DGXColor* color = material->getMatColor(0)) {
                vertex[3] = static_cast<float>(color->a) / 255.0f;
            }
        }
        shine = shine_of(drawn, tev, vertex, frame);
        const Color first = texture != nullptr ? texture->average : Color{1.0f, 1.0f, 1.0f, 1.0f};
        if (const auto whole = average_color(drawn, tev, vertex, frame)) {
            for (u32 c = 0; c < 3; ++c) {
                const float seen = std::max(first[c] * vertex[c], 0.02f);
                geometry.tint[c] = std::clamp((*whole)[c] / seen, 0.0f, 8.0f);
            }
            const float alpha = (geometry.flags & GeomVertexColor) != 0 ?
                                    shape.vertexAlpha :
                                    static_cast<float>(geometry.matColor >> 24) / 255.0f;
            geometry.tint[3] =
                std::clamp((*whole)[3] / std::max(first[3] * alpha, 0.02f), 0.0f, 8.0f);
        }
        if (texture != nullptr) {
            find_fade(drawn, tev, vertex, frame, texMap, first, geometry);
        }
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
    find_surface(drawn, textureIndex, texture, shine, frame, geometry);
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
    geometry.flags = GeomAlphaTest | GeomVertexColor | GeomLeaf | source.wrapS << GeomWrapShiftS |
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

// How the game lights an object.
enum class Lighting { Character, RoomAmbient, Room };

Lighting lighting_of(const dKy_tevstr_c* settings) {
    return settings == nullptr    ? Lighting::Character :
           settings->Type >= 0x10 ? Lighting::Room :
           settings->Type == 8    ? Lighting::RoomAmbient :
                                    Lighting::Character;
}

// ---- hand-drawn objects ------------------------------------------------------------------------

// Chains, cloth and ropes, which the game draws outside the model lists.

// Many copies of one model.
void add_links(J3DModelData* data, uint16_t materialId, const std::vector<Matrix34>& links,
    Lighting lighting, FrameData& frame, SceneStats& stats) {
    if (data == nullptr || links.empty()) {
        return;
    }
    const CachedMesh& mesh = get_mesh(data, frame);
    J3DMaterial* material = data->getMaterialNodePointer(materialId);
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
    if (lighting == Lighting::RoomAmbient) {
        frame.geometries.back().flags |= GeomRoomAmbient;
    }
    for (const Matrix34& link : links) {
        frame.instances.push_back(
            {mesh.id, geometry, 1, static_cast<uint32_t>(frame.matrices.size()), 1,
                lighting != Lighting::Room, Layer::Solid, reinterpret_cast<uintptr_t>(data)});
        frame.matrices.push_back(link);
        stats.triangles += mesh.shapes[index].indexCount / 3;
    }
    ++stats.models;
}

// The links of a chain. Runs twice: in the game tick, to record each point for frame interpolation,
// and in the frame, where the recorded points come back at the moment that is being drawn.
struct Chain {
    bool record = false;
    std::vector<Matrix34> links;

    // Replaces the matrix on the stack.
    void interpolate(const void* key) const {
        InterpMtx matrix;
        if (svc_interp == nullptr) {
            return;
        }
        if (record) {
            std::memcpy(matrix, mDoMtx_stack_c::get(), sizeof(matrix));
            svc_interp->record_mtx_keyed(mod_ctx, matrix, key);
        } else if (svc_interp->lookup_replacement_mtx(key, matrix)) {
            mDoMtx_stack_c::copy(matrix);
        }
    }

    cXyz point(const cXyz& pos) const {
        mDoMtx_stack_c::transS(pos);
        interpolate(&pos);
        cXyz out;
        mDoMtx_stack_c::multVecZero(&out);
        return out;
    }

    void push() {
        Matrix34 out;
        std::memcpy(out.m, mDoMtx_stack_c::get(), sizeof(out.m));
        links.push_back(out);
    }
};

// Same placement as daObjFchain_shape_c::draw.
void build_floor_chain(daObjFchain_c* object, Chain& chain) {
    const int count = dComIfGs_isEventBit(0x510) ? 17 : 22;
    for (int i = 0; i < count; ++i) {
        const cXyz& pos = object->getPos()[i];
        mDoMtx_stack_c::transS(pos);
        mDoMtx_stack_c::ZXYrotM(object->getAngle()[i]);
        chain.interpolate(&pos);
        chain.push();
    }
}

// Same placement as daObjWchain_shape_c::draw.
void build_hanging_chain(daObjWchain_c* object, Chain& chain) {
    const cXyz* positions = object->getChainPos();
    const csXyz* angles = object->getChainAngle();
    cXyz pos;
    for (int i = 0; i < 16; ++i) {
        mDoMtx_stack_c::transS(positions[i]);
        mDoMtx_stack_c::ZrotM(object->getChainAngleZ()[i]);
        mDoMtx_stack_c::ZXYrotM(angles[i].x, object->shape_angle.y, angles[i].z);
        chain.interpolate(&positions[i]);
        if (i == 0) {
            mDoMtx_stack_c::multVecZero(&pos);
        }
        mDoMtx_stack_c::transM(0.0f, 0.0f, -8.75f);
        chain.push();
    }
    // The rest runs straight up to the ceiling.
    constexpr float kLink = 17.5f;
    cXyz delta(object->getRoofPos().x - pos.x, object->getRealRoofY() - pos.y,
        object->getRoofPos().z - pos.z);
    const float length = delta.abs();
    if (length <= kLink || length > 10000.0f) {
        return;
    }
    csXyz angle(delta.atan2sY_XZ(), angles[0].y, angles[0].z + 0x3000);
    delta *= kLink / length;
    for (float left = length; left > kLink; left -= kLink) {
        mDoMtx_stack_c::transS(pos);
        mDoMtx_stack_c::ZXYrotM(angle);
        mDoMtx_stack_c::transM(0.0f, 0.0f, 8.75f);
        chain.push();
        pos += delta;
        angle.z += 0x3000;
    }
}

// The ball and chain, with the placement of daAlink_c::hsChainShape_c::draw.
void build_ball_chain(daAlink_c* player, Chain& chain) {
    constexpr int kLinks = 101;
    constexpr float kStep = 10.0f;
    const cXyz* positions = player->getIronBallChainPos();
    const csXyz* angles = player->getIronBallChainAngle();
    if (positions == nullptr || angles == nullptr) {
        return;
    }
    const int held = std::clamp<int>(player->getIronBallHandChainNum(), 0, kLinks);
    const cXyz ball = chain.point(positions[0]);
    const cXyz hand = chain.point(player->getIronBallChainHandRootPos());
    cXyz heldLink = ball;
    cXyz firstTail = ball;
    for (int i = 1; i <= kLinks; ++i) {
        mDoMtx_stack_c::transS(positions[i]);
        mDoMtx_stack_c::ZXYrotM(angles[i]);
        chain.interpolate(&positions[i]);
        if (i == 1) {
            const Vec tail{0.0f, 0.0f, kStep};
            mDoMtx_stack_c::multVec(&tail, &firstTail);
        }
        if (i == held) {
            mDoMtx_stack_c::multVecZero(&heldLink);
        }
        mDoMtx_stack_c::scaleM(2.0f, 2.0f, 2.0f);
        chain.push();
    }
    // Fills the gaps at both ends: from the held link to the hand, from the ball to the first link.
    const auto fill = [&](cXyz pos, const cXyz& end, const csXyz& angle, s16 twist) {
        cXyz delta = end - pos;
        const float length = delta.abs();
        if (length > 1000.0f) {
            return;
        }
        const s16 y = delta.absXZ() >= 1.0f ? delta.atan2sX_Z() : angle.y;
        const s16 x = delta.atan2sY_XZ();
        s16 z = static_cast<s16>(angle.z + twist);
        delta *= kStep / std::max(length, 1.0f);
        for (float left = length; left > kStep / 2; left -= kStep) {
            mDoMtx_stack_c::transS(pos);
            mDoMtx_stack_c::ZXYrotM(x, y, z);
            mDoMtx_stack_c::scaleM(2.0f, 2.0f, 2.0f);
            chain.push();
            pos += delta;
            z = static_cast<s16>(z + twist);
        }
    };
    fill(heldLink, hand, angles[held], 0x3000);
    fill(ball, firstTail, angles[1], -0x3000);
}

// Both clawshots, with the placement of daAlink_c::hsChainShape_c::draw.
void build_clawshot_chains(daAlink_c* player, Chain& chain) {
    constexpr float kStep = 5.0f;
    constexpr size_t kMaxLinks = 600;
    const cXyz top = chain.point(player->getHsChainTopPos());
    cXyz delta = chain.point(player->getHsChainRootPos()) - top;
    if (const float length = delta.abs(); length > 1.0f) {
        // Shakes sideways for a moment when it stops.
        const s16 stop = player->getHookshotStopTime();
        const float sway = (stop & 1) != 0 ? -2.5f * stop : 2.5f * stop;
        const csXyz base(delta.atan2sY_XZ(), delta.atan2sX_Z(), 0);
        csXyz angle = base;
        cXyz pos = top;
        float last = 0.0f;
        for (float done = 0.0f; done < length && chain.links.size() < kMaxLinks;) {
            const float offset = sway * cM_fsin(static_cast<float>(M_PI) / length * done);
            const s16 bend = cM_atan2s(offset - last, kStep);
            angle.x = static_cast<s16>(base.x + bend);
            mDoMtx_stack_c::transS(pos);
            mDoMtx_stack_c::ZXYrotM(angle);
            const Vec step{0.0f, 0.0f, kStep};
            mDoMtx_stack_c::multVec(&step, &pos);
            chain.push();
            angle.z = static_cast<s16>(angle.z + 0x3000);
            last = offset;
            done += std::max(std::abs(cM_scos(bend)) * kStep, 0.1f);
        }
    }
    cXyz pos = chain.point(player->getHsSubChainTopPos());
    delta = chain.point(player->getHsSubChainRootPos()) - pos;
    if (const float length = delta.abs(); length > 1.0f) {
        csXyz angle(delta.atan2sY_XZ(), delta.atan2sX_Z(), 0);
        delta *= kStep / length;
        const size_t limit = chain.links.size() + kMaxLinks;
        for (float done = 0.0f; done < length && chain.links.size() < limit; done += kStep) {
            mDoMtx_stack_c::transS(pos);
            mDoMtx_stack_c::ZXYrotM(angle);
            chain.push();
            pos += delta;
            angle.z = static_cast<s16>(angle.z + 0x3000);
        }
    }
}

// Builds the links when the packet is a chain. Returns the model of a link and the settings that
// light it.
std::pair<J3DModelData*, const dKy_tevstr_c*> build_chain(J3DPacket* packet, Chain& chain) {
    if (auto* floor = dynamic_cast<daObjFchain_shape_c*>(packet)) {
        auto* object = static_cast<daObjFchain_c*>(floor->getUserArea());
        build_floor_chain(object, chain);
        return {object->getModelData(), &object->tevStr};
    }
    if (auto* hanging = dynamic_cast<daObjWchain_shape_c*>(packet)) {
        auto* object = static_cast<daObjWchain_c*>(hanging->getUserArea());
        build_hanging_chain(object, chain);
        return {object->getChainModelData(), &object->tevStr};
    }
    if (auto* item = dynamic_cast<daAlink_c::hsChainShape_c*>(packet)) {
        auto* player = static_cast<daAlink_c*>(item->getUserArea());
        player->checkIronBallEquip() ? build_ball_chain(player, chain) :
                                       build_clawshot_chains(player, chain);
        return {player->getItemModelData(), &player->tevStr};
    }
    return {};
}

// One model that many objects share (dMdl_mng_c).
void add_shared_model(const dMdl_c* model, FrameData& frame, SceneStats& stats) {
    std::vector<Matrix34> links;
    for (dMdl_obj_c* obj = model->mpModelObj; obj != nullptr && links.size() < 4096;
        obj = obj->mpObj)
    {
        Matrix34 out;
        std::memcpy(out.m, obj->getMtx(), sizeof(out.m));
        links.push_back(out);
    }
    add_links(
        model->mpModelData, model->mMaterialId, links, lighting_of(model->mpTevstr), frame, stats);
}

// Finds the mesh of an object made of points, or has it built when its layout changed.
template <typename Build>
const SoftMesh& get_soft_mesh(const void* key, uint64_t signature, FrameData& frame, Build build) {
    SoftMesh& mesh = g_softMeshes[key];
    if (mesh.id == 0 || mesh.signature != signature) {
        if (mesh.id != 0) {
            frame.removedMeshes.push_back(mesh.id);
        }
        MeshUpload upload;
        upload.id = g_nextMeshId++;
        build(upload);
        mesh.id = upload.id;
        mesh.signature = signature;
        mesh.indexCount = static_cast<uint32_t>(upload.indices.size());
        frame.meshes.push_back(std::move(upload));
    }
    mesh.lastUsed = g_frame;
    return mesh;
}

void add_soft_mesh(const SoftMesh& mesh, Geometry geometry, std::span<const Matrix34> points,
    Lighting lighting, FrameData& frame, SceneStats& stats) {
    // One matrix alone would count as a rigid model.
    if (mesh.indexCount == 0 || points.size() < 2) {
        return;
    }
    geometry.indexCount = mesh.indexCount;
    if (lighting == Lighting::RoomAmbient) {
        geometry.flags |= GeomRoomAmbient;
    }
    frame.instances.push_back({mesh.id, static_cast<uint32_t>(frame.geometries.size()), 1,
        static_cast<uint32_t>(frame.matrices.size()), static_cast<uint32_t>(points.size()),
        lighting != Lighting::Room, Layer::Solid, mesh.id});
    frame.geometries.push_back(geometry);
    frame.matrices.insert(frame.matrices.end(), points.begin(), points.end());
    stats.triangles += mesh.indexCount / 3;
    ++stats.models;
    ++stats.skinned;
}

// Puts the vertex of a cloth at a point, its normal along the matrix's z axis.
Matrix34 cloth_point(const Vec& pos, const Vec& normal) {
    return {{{0, 0, normal.x, pos.x}, {0, 0, normal.y, pos.y}, {0, 0, normal.z, pos.z}}};
}

Vertex cloth_vertex(uint32_t point, const float* uv) {
    constexpr float kNormal[3] = {0, 0, 1};
    Vertex vertex{};
    vertex.nrm = pack_normal(kNormal);
    vertex.uv[0] = uv[0];
    vertex.uv[1] = uv[1];
    vertex.color = 0xFFFFFFFF;
    vertex.mtx = point;
    return vertex;
}

Geometry textured(const GXTexObj* source, FrameData& frame) {
    Geometry geometry{};
    geometry.matColor = 0xFFFFFFFF;
    if (source == nullptr) {
        return geometry;
    }
    const CachedTexture* texture =
        get_image(static_cast<const uint8_t*>(GXGetTexObjData(source)), GXGetTexObjFmt(source),
            GXGetTexObjWidth(source), GXGetTexObjHeight(source), 0, nullptr, frame);
    if (texture != nullptr) {
        geometry.texture = texture->id;
        geometry.flags |= GXGetTexObjWrapS(source) << GeomWrapShiftS | GXGetTexObjWrapT(source)
                                                                           << GeomWrapShiftT;
        if (texture->hasAlpha) {
            geometry.flags |= GeomAlphaTest;
        }
    }
    return geometry;
}

// A flag: points in rows, each row one longer or as long as the last.
template <typename Flag>
void add_flag(Flag* flag, std::span<const uint8_t> rows, const float* texCoords, FrameData& frame,
    SceneStats& stats) {
    uint32_t count = 0;
    for (const uint8_t row : rows) {
        count += row;
    }
    const uint64_t signature =
        hash_bytes(14695981039346656037ull, texCoords, count * 2 * sizeof(float));
    const SoftMesh& mesh = get_soft_mesh(flag, signature, frame, [&](MeshUpload& upload) {
        for (uint32_t i = 0; i < count; ++i) {
            upload.vertices.push_back(cloth_vertex(i, &texCoords[i * 2]));
        }
        uint32_t first = 0;
        for (size_t r = 0; r + 1 < rows.size(); ++r) {
            const uint32_t next = first + rows[r];
            const uint32_t shift = rows[r + 1] - rows[r];  // 1 in a triangle, 0 in a rectangle
            for (uint32_t i = 0; i + 1 < rows[r + 1]; ++i) {
                if (i + 1 < rows[r]) {
                    upload.indices.insert(
                        upload.indices.end(), {first + i, next + i + 1, first + i + 1});
                }
                if (i < rows[r] - (shift != 0 ? 0u : 1u)) {
                    upload.indices.insert(
                        upload.indices.end(), {first + i, next + i, next + i + 1});
                }
            }
            first = next;
        }
    });
    std::vector<Matrix34> points;
    for (uint32_t i = 0; i < count; ++i) {
        Vec pos;
        Vec normal;
        MTXMultVec(flag->mModelMtx, &flag->getPos()[i], &pos);
        MTXMultVecSR(flag->mModelMtx, &flag->getNormal()[i], &normal);
        points.push_back(cloth_point(pos, normal));
    }
    add_soft_mesh(
        mesh, textured(flag->getImageTexObj(), frame), points, Lighting::Room, frame, stats);
}

// Ganondorf's cape.
void add_cape(daMant_packet_c* cape, FrameData& frame, SceneStats& stats) {
    constexpr uint32_t kPoints = 169;
    const daMant_packet_c::Shape shape = daMant_packet_c::getShape();
    const SoftMesh& mesh = get_soft_mesh(cape, kPoints, frame, [&](MeshUpload& upload) {
        constexpr GXVtxDescList kDesc[] = {{GX_VA_POS, GX_INDEX8}, {GX_VA_NRM, GX_INDEX8},
            {GX_VA_TEX0, GX_INDEX8}, {GX_VA_NULL, GX_NONE}};
        DlReader reader{shape.displayList, shape.displayListSize, kDesc};
        while (const auto draw = reader.next()) {
            const auto base = static_cast<uint32_t>(upload.vertices.size());
            for (uint32_t v = 0; v < draw->vtxCount; ++v) {
                const uint32_t uv = std::min(reader.attr_index(*draw, v, GX_VA_TEX0), kPoints - 1);
                Vertex vertex =
                    cloth_vertex(std::min(reader.attr_index(*draw, v, GX_VA_POS), kPoints - 1),
                        &shape.texCoords[uv * 2]);
                vertex.nrm =
                    0;  // the game gives all of it one normal; the triangle's own is better
                upload.vertices.push_back(vertex);
            }
            aurora::gx::dl::expand_triangles(draw->prim, static_cast<u16>(draw->vtxCount),
                [&](uint32_t a, uint32_t b, uint32_t c) {
                    upload.indices.insert(upload.indices.end(), {base + a, base + b, base + c});
                });
        }
        if (reader.failed()) {
            ++g_unreadableLists;
        }
    });
    std::vector<Matrix34> points;
    const Vec none{};
    const cXyz* drawn = cape->mNrm[0];  // where draw() leaves the points it has just used
    for (uint32_t i = 0; i < kPoints; ++i) {
        points.push_back(cloth_point(drawn[i], none));
    }
    Geometry geometry{};
    geometry.matColor = 0xFFFFFFFF;
    if (const CachedTexture* texture =
            get_image(shape.texture, GX_TF_C8, 128, 128, GX_TL_RGB5A3, shape.palette, frame))
    {
        geometry.texture = texture->id;
        geometry.flags = texture->hasAlpha ? GeomAlphaTest : 0;
    }
    add_soft_mesh(mesh, geometry, points, lighting_of(cape->mTevStr), frame, stats);
}

// Ropes, reins and strings: flat ribbons that turn to the camera.
void add_ribbons(
    const void* key, const mDoExt_3DlineShape_c& shape, FrameData& frame, SceneStats& stats) {
    if (shape.lines == nullptr || shape.pointNum < 2) {
        return;
    }
    const float density = shape.pointWidths || shape.width < 8.0f ? 0.1f : 0.16f / shape.width;
    uint64_t signature = hash_value(14695981039346656037ull, shape.lineNum);
    signature = hash_value(signature, shape.pointNum);
    const SoftMesh& mesh = get_soft_mesh(key, signature, frame, [&](MeshUpload& upload) {
        float along = 0.0f;
        for (uint32_t line = 0; line < shape.lineNum; ++line) {
            const cXyz* points = shape.lines[line].field_0x0;
            for (uint32_t i = 0; i < shape.pointNum; ++i) {
                const uint32_t point = line * shape.pointNum + i;
                for (int side = 0; side < 2; ++side) {
                    Vertex vertex{};
                    vertex.pos[0] = side == 0 ? 1.0f : -1.0f;
                    vertex.uv[0] = static_cast<float>(side);
                    vertex.uv[1] = along;
                    vertex.color = 0xFFFFFFFF;
                    vertex.mtx = point;
                    upload.vertices.push_back(vertex);
                }
                if (i + 1 < shape.pointNum) {
                    const uint32_t v = point * 2;
                    upload.indices.insert(
                        upload.indices.end(), {v, v + 1, v + 2, v + 2, v + 1, v + 3});
                    along += (points[i + 1] - points[i]).abs() * density;
                }
            }
        }
    });

    const cXyz eye = dComIfGd_getView()->lookat.eye;
    std::vector<Matrix34> matrices;
    for (uint32_t line = 0; line < shape.lineNum; ++line) {
        const cXyz* points = shape.lines[line].field_0x0;
        const f32* widths = shape.pointWidths ? shape.lines[line].field_0x4 : nullptr;
        for (uint32_t i = 0; i < shape.pointNum; ++i) {
            const uint32_t left = shape.pointNum - 1u - i;
            float width = shape.width;
            if (shape.pointWidths) {
                width = widths != nullptr ? widths[i] : 0.0f;
            } else if (left < shape.taper) {
                width *= static_cast<float>(left) / static_cast<float>(shape.taper);
            }
            cXyz along = points[left == 0 ? i : i + 1] - points[i == 0 ? 0 : i - 1];
            cXyz side = along.outprod(points[i] - eye);
            side.normalizeZP();
            side *= width;
            const cXyz& p = points[i];
            matrices.push_back({{{side.x, 0, 0, p.x}, {side.y, 0, 0, p.y}, {side.z, 0, 0, p.z}}});
        }
    }
    Geometry geometry = textured(shape.texture, frame);
    geometry.flags &= ~GeomAlphaTest;  // drawn solid
    if (shape.texture == nullptr) {
        const GXColor c = shape.color;
        geometry.matColor = c.r | c.g << 8 | c.b << 16 | 0xFF000000u;
    }
    add_soft_mesh(mesh, geometry, matrices, lighting_of(shape.tevStr), frame, stats);
}

// Returns false for a kind of object it doesn't know.
bool add_hand_drawn(J3DPacket* packet, FrameData& frame, SceneStats& stats) {
    Chain chain;
    if (const auto [link, settings] = build_chain(packet, chain); settings != nullptr) {
        add_links(link, 0, chain.links, lighting_of(settings), frame, stats);
    } else if (auto* shared = dynamic_cast<dMdl_c*>(packet)) {
        add_shared_model(shared, frame, stats);
    } else if (auto* pennant = dynamic_cast<FlagCloth_c*>(packet)) {
        constexpr uint8_t kRows[] = {1, 2, 3, 4, 5, 6};
        add_flag(pennant, kRows, static_cast<const float*>(pennant->mpTexCoord), frame, stats);
    } else if (auto* banner = dynamic_cast<FlagCloth2_c*>(packet)) {
        constexpr uint8_t kRows[] = {6, 6, 6, 6, 6, 6};
        add_flag(banner, kRows, &banner->mTexCoord[0][0], frame, stats);
    } else if (auto* cape = dynamic_cast<daMant_packet_c*>(packet)) {
        add_cape(cape, frame, stats);
    } else if (auto* lines = dynamic_cast<mDoExt_3DlineMatSortPacket*>(packet)) {
        for (mDoExt_3DlineMat_c* line = lines->getFirstMat(); line != nullptr;
            line = line->field_0x4)
        {
            add_ribbons(line,
                line->getMaterialID() == 0 ? static_cast<mDoExt_3DlineMat0_c*>(line)->getShape() :
                                             static_cast<mDoExt_3DlineMat1_c*>(line)->getShape(),
                frame, stats);
        }
    } else {
        return false;
    }
    return true;
}

// ---- models ------------------------------------------------------------------------------------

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
    return lighting_of(settings);
}

// ---- fur ---------------------------------------------------------------------------------------

// The model at rest: where the space of each joint is, by the numbers in drawMatrices.
std::vector<Matrix34> rest_matrices(J3DModelData* data, const std::vector<uint16_t>& drawMatrices) {
    std::vector<std::array<float, 12>> joints(data->getJointNum());
    const auto visit = [&](const auto& self, J3DJoint* joint, MtxP parent) -> void {
        for (; joint != nullptr; joint = joint->getYounger()) {
            const J3DTransformInfo& info = joint->getTransformInfo();
            Mtx own;
            J3DGetTranslateRotateMtx(info, own);
            MTXConcat(parent, own, own);
            Mtx scaled;
            MTXScale(scaled, info.mScale.x, info.mScale.y, info.mScale.z);
            MTXConcat(own, scaled, own);
            if (joint->getJntNo() < joints.size()) {
                std::memcpy(joints[joint->getJntNo()].data(), own, sizeof(Mtx));
            }
            self(self, joint->getChild(), own);
        }
    };
    Mtx identity;
    MTXIdentity(identity);
    visit(visit, data->getJointTree().getRootNode(), identity);

    std::vector<Matrix34> rest;
    for (const uint16_t drawMtx : drawMatrices) {
        // What several joints move is stored where it is at rest already.
        Matrix34 m{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
        if (drawMtx < data->getDrawMtxNum() && data->getDrawMtxFlag(drawMtx) == 0) {
            const uint16_t joint = data->getDrawMtxIndex(drawMtx);
            if (joint < joints.size()) {
                std::memcpy(m.m, joints[joint].data(), sizeof(m.m));
            }
        }
        rest.push_back(m);
    }
    return rest;
}

void start_fur(const DrawnShape& drawn, const Geometry& geometry, const TextureShift& shift,
    const FurRule& rule, std::future<std::shared_ptr<Fur>>& growing) {
    const ResTIMG* timg = drawn.texture->getResTIMG(geometry.modelTexture);
    const uint8_t* image = drawn.texture->getImgDataPtr(geometry.modelTexture);
    J3DModelData* data = drawn.model->getModelData();
    const uint8_t* header = image - static_cast<int32_t>(timg->imageOffset);
    std::vector<uint8_t> rgba = decode_gx_texture(timg->format, timg->width, timg->height, image,
        timg->colorFormat,
        timg->indexTexture != 0 ? header + static_cast<int32_t>(timg->paletteOffset) : nullptr);
    CachedMesh mesh;
    MeshUpload upload;
    build_mesh(data, mesh, upload);
    std::vector<Matrix34> rest = rest_matrices(data, mesh.drawMatrices);
    const CachedShape shape = mesh.shapes[drawn.shape->getIndex()];
    FurSource source{};
    source.width = timg->width;
    source.height = timg->height;
    source.wrapS = timg->wrapS;
    source.wrapT = timg->wrapT;
    source.shift = {static_cast<float>(shift[0]) / 64.0f, static_cast<float>(shift[1]) / 64.0f};
    source.vertexColor = (geometry.flags & GeomVertexColor) != 0;
    for (uint32_t c = 0; c < 3; ++c) {
        source.color[c] = geometry.tint[c] *
                          (source.vertexColor ?
                                  1.0f :
                                  static_cast<float>(geometry.matColor >> (c * 8) & 255) / 255.0f);
    }
    growing = std::async(std::launch::async,
        [=, rule = rule, upload = std::move(upload), rest = std::move(rest),
            rgba = std::move(rgba)]() mutable {
            std::array<double, 3> sum{};
            for (const Vertex& v : upload.vertices) {
                const auto& m = rest[v.mtx].m;
                for (int r = 0; r < 3; ++r) {
                    sum[r] += m[r][0] * v.pos[0] + m[r][1] * v.pos[1] + m[r][2] * v.pos[2] + m[r][3];
                }
            }
            for (int r = 0; r < 3; ++r) {
                source.middle[r] =
                    static_cast<float>(sum[r] / static_cast<double>(upload.vertices.size()));
            }
            source.vertices = upload.vertices;
            source.indices = std::span{upload.indices}.subspan(shape.firstIndex, shape.indexCount);
            source.rest = rest;
            source.rgba = rgba;
            return grow_fur(rule, source);
        });
}

void add_fur(const DrawnShape& drawn, const CachedMesh& mesh, const Instance& instance,
    FrameData& frame) {
    const Geometry& geometry = frame.geometries[drawn.geometry];
    J3DModelData* data = drawn.model->getModelData();
    if (!g_useFur || drawn.packetHidden || drawn.material == nullptr || geometry.modelTexture == ~0u ||
        geometry.modelTexture >= drawn.texture->getNum())
    {
        return;
    }
    JUTNameTab* textures = drawn.texture == data->getTexture() ? data->getTextureName() : nullptr;
    JUTNameTab* materials = data->getMaterialName();
    const FurRule* rule =
        find_fur(textures != nullptr ? textures->getName(geometry.modelTexture) : nullptr,
            materials != nullptr ? materials->getName(drawn.material->getIndex()) : nullptr);
    if (rule == nullptr) {
        return;
    }
    const uint16_t index = drawn.shape->getIndex();
    g_furry.insert(data);
    const auto known = g_shifts.find({drawn.model, drawn.material});
    if (known == g_shifts.end()) {
        return;
    }
    known->second.lastUsed = g_frame;
    const TextureShift& shift = known->second.shift;
    CachedFur& cached = g_furs[{mesh.id, index, shift}];
    cached.lastUsed = g_frame;
    if (cached.fur == nullptr) {
        if (!cached.growing.valid()) {
            start_fur(drawn, geometry, shift, *rule, cached.growing);
        } else if (cached.growing.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            cached.fur = cached.growing.get();
        }
        if (cached.fur == nullptr) {
            return;
        }
    }
    float nearest = 1e9f;
    float scale = 1.0f;
    for (const Vertex& v : mesh.shapes[index].samples) {
        const auto& m = frame.matrices[instance.firstMatrix + v.mtx].m;
        float square = 0.0f;
        for (int r = 0; r < 3; ++r) {
            const float d = m[r][0] * v.pos[0] + m[r][1] * v.pos[1] + m[r][2] * v.pos[2] + m[r][3] -
                            frame.constants.eye[r];
            square += d * d;
        }
        nearest = std::min(nearest, std::sqrt(square));
        scale = std::sqrt(m[0][0] * m[0][0] + m[1][0] * m[1][0] + m[2][0] * m[2][0]);
    }
    // There are only a few samples.
    frame.furs.push_back(
        {cached.fur, instance.firstMatrix, instance.matrixCount, nearest * 0.5f, scale});
}

// ---- grass on the ground -----------------------------------------------------------------------

std::shared_ptr<const LawnImage> lawn_image(J3DTexture* texture, uint32_t index) {
    if (texture == nullptr || index >= texture->getNum()) {
        return nullptr;
    }
    const ResTIMG* timg = texture->getResTIMG(static_cast<uint16_t>(index));
    const uint8_t* image = texture->getImgDataPtr(static_cast<uint16_t>(index));
    if (timg == nullptr || image == nullptr) {
        return nullptr;
    }
    // Most are used by several shapes.
    std::weak_ptr<const LawnImage>& known = g_lawnImages[image];
    if (auto found = known.lock(); found != nullptr && found->width == timg->width && found->height == timg->height) {
        return found;
    }
    const uint8_t* header = image - static_cast<int32_t>(timg->imageOffset);
    auto made = std::make_shared<LawnImage>();
    made->width = timg->width;
    made->height = timg->height;
    made->wrapS = timg->wrapS;
    made->wrapT = timg->wrapT;
    made->rgba = decode_gx_texture(timg->format, timg->width, timg->height, image, timg->colorFormat,
        timg->indexTexture != 0 ? header + static_cast<int32_t>(timg->paletteOffset) : nullptr);
    if (made->rgba.size() < static_cast<size_t>(made->width) * made->height * 4) {
        return nullptr;
    }
    known = made;
    return made;
}

void add_lawn(std::span<const DrawnShape> drawn, const CachedMesh& mesh, const Instance& instance, FrameData& frame) {
    std::optional<std::pair<CachedMesh, MeshUpload>> read;
    for (const DrawnShape& d : drawn) {
        if (d.geometry < static_cast<int>(instance.firstGeometry) ||
            lawn_knows(mesh.id, d.shape->getIndex(), instance.layer))
        {
            continue;
        }
        const Geometry& geometry = frame.geometries[d.geometry];
        J3DModelData* data = d.model->getModelData();
        LawnGround ground;
        ground.mesh = mesh.id;
        ground.shape = d.shape->getIndex();
        ground.layer = instance.layer;
        ground.geometry = geometry;
        JUTNameTab* names = data->getMaterialName();
        const bool leaves = (geometry.flags & (GeomAlphaTest | GeomLeaf)) != 0;
        ground.bare = (geometry.flags & GeomSelfLit) != 0 ||
                      lawn_leaves_out(geometry.modelTexture != ~0u ? texture_name(data, geometry.modelTexture) : nullptr,
                          names != nullptr && d.material != nullptr ? names->getName(d.material->getIndex()) : nullptr);
        if (!leaves) {
            if (!read) {
                read.emplace();
                build_mesh(data, read->first, read->second);
            }
            ground.image = lawn_image(d.texture, geometry.modelTexture);
            ground.fade = lawn_image(d.texture, geometry.fadeModelTexture);
            const CachedShape& shape = read->first.shapes[ground.shape];
            ground.vertices.reserve(shape.indexCount);
            for (uint32_t i = 0; i < shape.indexCount; ++i) {
                Vertex v = read->second.vertices[read->second.indices[shape.firstIndex + i]];
                const auto& m = frame.matrices[instance.firstMatrix + std::min(v.mtx, instance.matrixCount - 1)].m;
                const float n[3]{static_cast<float>(static_cast<int32_t>(v.nrm << 22) >> 22),
                    static_cast<float>(static_cast<int32_t>(v.nrm << 12) >> 22),
                    static_cast<float>(static_cast<int32_t>(v.nrm << 2) >> 22)};
                float pos[3];
                float normal[3];
                for (int r = 0; r < 3; ++r) {
                    pos[r] = m[r][0] * v.pos[0] + m[r][1] * v.pos[1] + m[r][2] * v.pos[2] + m[r][3];
                    normal[r] = m[r][0] * n[0] + m[r][1] * n[1] + m[r][2] * n[2];
                }
                std::copy(std::begin(pos), std::end(pos), v.pos);
                v.nrm = pack_normal(normal);
                ground.vertices.push_back(v);
            }
        }
        add_lawn_ground(std::move(ground));
    }
}

void add_models(std::vector<DrawnShape>& drawn, Layer layer, FrameData& frame, SceneStats& stats) {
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
        instance.layer = layer;
        if (instance.actor && layer == Layer::Solid) {
            instance.key = reinterpret_cast<uintptr_t>(model);
        }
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
            if (layer != Layer::Water && is_decal(drawn[k].material) != (layer == Layer::Paint)) {
                continue;
            }
            drawn[k].geometry = static_cast<int>(frame.geometries.size());
            frame.geometries.push_back(layer == Layer::Water ?
                                           Geometry{shape.firstIndex, shape.indexCount} :
                                           make_geometry(drawn[k], shape, frame));
            if (lighting == Lighting::RoomAmbient) {
                frame.geometries.back().flags |= GeomRoomAmbient;
            }
            stats.triangles += shape.indexCount / 3;
            ++stats.shapes;
            stats.decals += layer == Layer::Paint ? 1 : 0;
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
        for (size_t k = begin; k < end && layer != Layer::Water; ++k) {
            const uint16_t index = drawn[k].shape->getIndex();
            if (drawn[k].geometry < static_cast<int>(instance.firstGeometry) || index >= mesh.shapes.size() ||
                mesh.shapes[index].panes.empty())
            {
                continue;
            }
            const Geometry& geometry = frame.geometries[drawn[k].geometry];
            const WindowRule* rule = window_rule(texture_name(data, geometry.modelTexture));
            for (const Pane& pane : mesh.shapes[index].panes) {
                if (rule != nullptr && pane.mtx < instance.matrixCount) {
                    const bool front = (geometry.flags & GeomCullBack) != 0;
                    const bool back = (geometry.flags & GeomCullFront) != 0;
                    add_window(pane, frame.matrices[instance.firstMatrix + pane.mtx], *rule, geometry,
                        front ? -1.0f : back ? 1.0f : 0.0f, frame.constants.eye);
                }
            }
        }
        for (size_t k = begin; k < end && layer == Layer::Solid; ++k) {
            if (drawn[k].geometry >= static_cast<int>(instance.firstGeometry)) {
                add_fur(drawn[k], mesh, instance, frame);
            }
        }
        if (g_useLawn && !instance.actor) {
            add_lawn(std::span{drawn}.subspan(begin, end - begin), mesh, instance, frame);
        }
        frame.hasWater |= layer == Layer::Water;
        frame.constants.hasPaint |= layer == Layer::Paint ? 1 : 0;
        ++stats.models;
        if (instance.matrixCount > 1) {
            ++stats.skinned;
        }
    }
}

void evict_unused(FrameData& frame) {
    std::erase_if(g_shifts, [](const auto& entry) {
        return g_frame - entry.second.lastUsed > kEvictAfterFrames;
    });
    std::erase_if(g_furs, [](const auto& entry) {
        return g_frame - entry.second.lastUsed > kEvictAfterFrames;
    });
    for (auto it = g_meshes.begin(); it != g_meshes.end();) {
        if (g_frame - it->second.lastUsed > kEvictAfterFrames) {
            frame.removedMeshes.push_back(it->second.id);
            forget_lawn_mesh(it->second.id);
            g_furry.erase(it->first);
            it = g_meshes.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_softMeshes.begin(); it != g_softMeshes.end();) {
        if (g_frame - it->second.lastUsed > kEvictAfterFrames) {
            frame.removedMeshes.push_back(it->second.id);
            it = g_softMeshes.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_textures.begin(); it != g_textures.end();) {
        if (g_frame - it->second.lastUsed > kEvictAfterFrames) {
            remove_texture(it->second, frame);
            it = g_textures.erase(it);
        } else {
            ++it;
        }
    }
}

}  // namespace

void use_materials(bool on) {
    g_useMaterials = on;
}

void model_entered(const J3DModel* model) {
    J3DModelData* data = model != nullptr ? model->mModelData : nullptr;
    if (!g_furry.contains(data)) {
        return;
    }
    for (u16 i = 0; i < data->getMaterialNum(); ++i) {
        J3DMaterial* material = data->getMaterialNodePointer(i);
        J3DTexGenBlock* gen = material->getTexGenBlock();
        const J3DTexCoord* coord = gen != nullptr && gen->getTexGenNum() > 0 ? gen->getTexCoord(0) : nullptr;
        TextureShift shift{};
        if (coord != nullptr && coord->mTexGenSrc == GX_TG_TEX0 && coord->mTexGenMtx < GX_IDENTITY) {
            if (J3DTexMtx* matrix = gen->getTexMtx((coord->mTexGenMtx - GX_TEXMTX0) / 3)) {
                const Mtx& m = matrix->getMtx();
                for (int k = 0; k < 2; ++k) {
                    const float moved = m[k][2] + m[k][3];
                    shift[k] = static_cast<int>(std::lround((moved - std::floor(moved)) * 64.0f)) & 63;
                }
            }
        }
        g_shifts[{model, material}] = {shift, g_frame};
    }
}

void use_fur(bool on) {
    g_useFur = on;
}

void use_lawn(bool on) {
    g_useLawn = on;
}

void forget_fur() {
    g_furs.clear();
}

void reset_scene() {
    forget_lawn();
    g_lawnImages.clear();
    g_furs.clear();
    g_furry.clear();
    g_shifts.clear();
    g_fileMaps.clear();
    g_meshes.clear();
    g_textures.clear();
    g_drawn.clear();
    g_drawnWater.clear();
    g_softMeshes.clear();
    g_handDrawn.clear();
    g_plants = {};
}

void draw_ground_layers() {
    const auto draw = [](J3DPacket* first) {
        for (J3DPacket* packet = first; packet != nullptr; packet = packet->getNextPacket()) {
            auto* mat = dynamic_cast<J3DMatPacket*>(packet);
            J3DShapePacket* sp = mat != nullptr ? mat->getShapePacket() : nullptr;
            if (sp == nullptr || sp->getModel() == nullptr || sp->getShape() == nullptr ||
                !is_ground_layer({sp->getModel(), sp->getShape(), mat->getMaterial()}))
            {
                continue;
            }
            mat->draw();
            g_layersDrawn.insert(mat);
        }
    };
    // Same order and state as dDlst_list_c::drawXluDrawList.
    for (const int list : kGroundLayerLists) {
        const J3DDrawBuffer* buffer = g_dComIfG_gameInfo.drawlist.mDrawBuffers[list];
        if (buffer == nullptr || buffer->mpBuffer == nullptr) {
            continue;
        }
        J3DShape::resetVcdVatCache();
        j3dSys.setDrawModeXlu();
        const u32 size = buffer->mEntryTableSize;
        for (u32 i = 0; i < size; ++i) {
            draw(buffer->mpBuffer[buffer->mDrawMode == J3DDrawBufDrawMode_Tail ? size - 1 - i : i]);
        }
    }
}

bool is_layer_drawn(const J3DMatPacket* packet) {
    return g_layersDrawn.contains(packet);
}

void forget_ground_layers() {
    g_layersDrawn.clear();
}

void capture_scene(FrameData& frame, SceneStats& stats) {
    ++g_frame;
    begin_windows();
    g_drawn.clear();
    g_handDrawn.clear();
    for (LoadedImage& image : take_material_files()) {
        // Its texture may be gone by now, or the file may be broken.
        const auto user = std::find_if(g_textures.begin(), g_textures.end(),
            [&](const auto& entry) {
                return entry.second.id == image.id || entry.second.map == image.id ||
                       entry.second.height == image.id;
            });
        if (user != g_textures.end() && !image.rgba.empty()) {
            const bool isMap = user->second.map == image.id;
            if (isMap) {
                g_fileMaps.insert(image.id);
            }
            frame.textures.push_back(
                {image.id, image.width, image.height, std::move(image.rgba), isMap,
                    user->second.height == image.id});
        }
    }
    auto& lists = g_dComIfG_gameInfo.drawlist;
    for (const int room : {dDlst_list_c::DB_OPA_LIST_BG, dDlst_list_c::DB_OPA_LIST_DARK_BG}) {
        collect_buffer(lists.mDrawBuffers[room], false, g_drawn);
    }
    for (const int actor : {dDlst_list_c::DB_LIST_MIDDLE, dDlst_list_c::DB_OPA_LIST,
             dDlst_list_c::DB_OPA_LIST_DARK, dDlst_list_c::DB_OPA_LIST_PACKET})
    {
        collect_buffer(lists.mDrawBuffers[actor], true, g_drawn);
    }
    add_models(g_drawn, Layer::Solid, frame, stats);
    add_models(g_drawn, Layer::Paint, frame, stats);

    std::vector<DrawnShape> layers;
    for (const int list : kGroundLayerLists) {
        collect_buffer(lists.mDrawBuffers[list], false, layers);
    }
    std::erase_if(layers, [](const DrawnShape& d) { return !is_ground_layer(d); });
    add_models(layers, Layer::Paint, frame, stats);

    g_drawnWater.clear();
    for (const int list : kTranslucentLists) {
        collect_buffer(lists.mDrawBuffers[list], false, g_drawnWater);
    }
    std::erase_if(g_drawnWater, [](const DrawnShape& d) { return !is_water(d); });
    add_models(g_drawnWater, Layer::Water, frame, stats);

    capture_plants(frame, stats);
    evict_unused(frame);
    stats.meshesCached = static_cast<uint32_t>(g_meshes.size());
    stats.texturesCached = static_cast<uint32_t>(g_textures.size());
    stats.unreadableLists = g_unreadableLists;
}

void for_each_translucent(
    FrameData& frame, const std::function<void(const TranslucentShape&)>& visit) {
    std::vector<DrawnShape> drawn;
    for (const int list : kTranslucentLists) {
        const size_t first = drawn.size();
        collect_buffer(g_dComIfG_gameInfo.drawlist.mDrawBuffers[list], false, drawn);
        const bool room =
            list == dDlst_list_c::DB_XLU_LIST_BG || list == dDlst_list_c::DB_XLU_LIST_DARK_BG;
        for (size_t i = first; i < drawn.size(); ++i) {
            drawn[i].actor = !room;
        }
    }
    for (const DrawnShape& d : drawn) {
        J3DModelData* data = d.model->getModelData();
        if (d.packetHidden || d.material == nullptr || d.material->getTevBlock() == nullptr ||
            data == nullptr || d.model->getMtxBuffer() == nullptr || d.model->isCpuSkinningOn() ||
            is_water(d) || (!d.actor && is_ground_layer(d)))
        {
            continue;
        }
        Mtx base;
        const Mtx* basePtr = nullptr;
        const u32 calcMode = d.model->getMtxCalcMode();
        if (calcMode == 2) {
            Mtx identity;
            MTXIdentity(identity);
            J3DCalcViewBaseMtx(identity, *d.model->getBaseScale(), d.model->getBaseTRMtx(), base);
            basePtr = &base;
        } else if (calcMode != 0) {
            continue;
        }
        const CachedMesh& mesh = get_mesh(data, frame);
        const uint16_t index = d.shape->getIndex();
        if (index >= mesh.shapes.size() || mesh.shapes[index].indexCount == 0) {
            continue;
        }
        TranslucentShape out{d.model, d.shape, d.material, material_name(d), !d.actor,
            uses_light(d.material->getTevBlock()),
            neutral_light(d.material->getTevBlock()).value_or(1.0f)};
        bool valid = true;
        for (uint32_t i = 0; i < kSamplePoints && valid; ++i) {
            const Vertex& vertex = mesh.shapes[index].samples[i];
            Matrix34 m{};
            valid = model_matrix(d.model, mesh.drawMatrices[vertex.mtx], basePtr, m);
            float normal[3];
            float length = 0.0f;
            for (int r = 0; r < 3; ++r) {
                normal[r] = 0.0f;
                for (int c = 0; c < 3; ++c) {
                    const auto n = static_cast<int32_t>(vertex.nrm << (22 - c * 10)) >> 22;
                    normal[r] += m.m[r][c] * static_cast<float>(n);
                }
                length += normal[r] * normal[r];
                out.points[i][r] = m.m[r][0] * vertex.pos[0] + m.m[r][1] * vertex.pos[1] +
                                   m.m[r][2] * vertex.pos[2] + m.m[r][3];
            }
            length = std::sqrt(length);
            for (int r = 0; r < 3; ++r) {
                constexpr float kLift = 25.0f;
                out.points[i][r] += length > 1e-3f ? normal[r] / length * kLift :
                                    r == 1         ? kLift :
                                                     0.0f;
            }
        }
        if (valid) {
            visit(out);
        }
    }
}

void capture_hand_drawn(FrameData& frame, SceneStats& stats) {
    for (J3DPacket* packet : g_handDrawn) {
        add_hand_drawn(packet, frame, stats);
    }
}

void record_hand_drawn(J3DPacket* packet) {
    Chain chain{.record = true};
    build_chain(packet, chain);
}

// Writes a texture as a picture and notes its names in a list, for tools/redraw_textures.py. Gives
// the name that files replacing it have.
std::string save_texture(
    const DrawnShape& drawn, uint16_t number, const std::filesystem::path& folder) {
    const ResTIMG* timg = drawn.texture->getResTIMG(number);
    const uint8_t* image = drawn.texture->getImgDataPtr(number);
    if (timg == nullptr || image == nullptr) {
        return {};
    }
    const uint8_t* header = image - static_cast<int32_t>(timg->imageOffset);
    const uint8_t* palette =
        timg->indexTexture != 0 ? header + static_cast<int32_t>(timg->paletteOffset) : nullptr;
    const uint32_t w = timg->width;
    const uint32_t h = timg->height;
    const std::string name =
        file_name(image, timg->format, w, h, gx_texture_size(timg->format, w, h), palette);
    const std::filesystem::path path = folder / (name + ".tga");
    std::error_code error;
    if (folder.empty() || name.empty() || std::filesystem::exists(path, error)) {
        return name;
    }
    const std::vector<uint8_t> rgba =
        decode_gx_texture(timg->format, w, h, image, timg->colorFormat, palette);
    if (rgba.size() != static_cast<size_t>(w) * h * 4) {
        return name;
    }
    std::string file(18, '\0');
    file[2] = 2;  // plain color
    file[12] = static_cast<char>(w & 255);
    file[13] = static_cast<char>(w >> 8);
    file[14] = static_cast<char>(h & 255);
    file[15] = static_cast<char>(h >> 8);
    file[16] = 32;
    file[17] = 0x28;  // top row first
    for (size_t i = 0; i < rgba.size(); i += 4) {
        for (const size_t c : {2, 1, 0, 3}) {
            file += static_cast<char>(rgba[i + c]);
        }
    }
    std::filesystem::create_directories(folder, error);
    std::ofstream{path, std::ios::binary}.write(
        file.data(), static_cast<std::streamsize>(file.size()));
    J3DModelData* data = drawn.model->getModelData();
    JUTNameTab* textures = data->getTextureName();
    JUTNameTab* materials = data->getMaterialName();
    const auto text = [](const char* s) { return s != nullptr ? s : ""; };
    std::ofstream{folder / "textures.tsv", std::ios::app}
        << name << '\t' << text(textures != nullptr ? textures->getName(number) : nullptr) << '\t'
        << text(materials != nullptr ? materials->getName(drawn.material->getIndex()) : nullptr)
        << '\t' << static_cast<int>(timg->wrapS) << '\t' << static_cast<int>(timg->wrapT) << '\n';
    return name;
}

void dump_scene(const float eye[3], const std::filesystem::path& textureFolder,
    void (*print)(const std::string&)) {
    std::map<std::string, int> handDrawn;
    for (J3DPacket* packet : g_handDrawn) {
        ++handDrawn[typeid(*packet).name()];
    }
    for (const auto& [name, count] : handDrawn) {
        print(fmt::format("hand-drawn {} x{}", name, count));
    }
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
            for (u32 k = 0; k < 4; ++k) {
                if (J3DColorChan* c = m->getColorChan(k)) {
                    line +=
                        fmt::format(" ch{}:en{}attn{}diff{}", k, static_cast<int>(c->getEnable()),
                            static_cast<int>(c->getAttnFn()), static_cast<int>(c->getDiffuseFn()));
                }
            }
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
                for (u32 k = 0; k < 4; ++k) {
                    if (const J3DGXColor* c = t->getTevKColor(k)) {
                        line += fmt::format(" K{}:{},{},{},{}", k, c->r, c->g, c->b, c->a);
                    }
                    if (const J3DGXColorS10* c = k < 3 ? t->getTevColor(k) : nullptr) {
                        line += fmt::format(" C{}:{},{},{},{}", k, static_cast<int>(c->r),
                            static_cast<int>(c->g), static_cast<int>(c->b), static_cast<int>(c->a));
                    }
                }
                for (u32 s = 0; s < t->getTevStageNum(); ++s) {
                    if (const J3DTevStage* v = t->getTevStage(s)) {
                        line += fmt::format(" cop{:x} kcsel{:x}", static_cast<int>(v->mTevColorOp),
                            static_cast<int>(t->getTevKColorSel(s)));
                    }
                }
                FrameData unused;
                if (const auto c = average_color(d, t, {1.0f, 1.0f, 1.0f, 1.0f}, unused)) {
                    line += fmt::format(" average {:.2f},{:.2f},{:.2f}", (*c)[0], (*c)[1], (*c)[2]);
                }
                line += fmt::format(" mirror {:x} shine {:.2f}", mirror_coords(m),
                    shine_of(d, t, {1.0f, 1.0f, 1.0f, 1.0f}, unused));
                if (d.texture == d.model->getModelData()->getTexture()) {
                    for (u32 s = 0; s < 8; ++s) {
                        const u16 number = t->getTexNo(s);
                        JUTNameTab* names = d.model->getModelData()->getTextureName();
                        if (number < d.texture->getNum() && names != nullptr && names->getName(number)) {
                            line += fmt::format(" tex{}:{}", s, names->getName(number));
                            const std::string file = save_texture(d, number, textureFolder);
                            if (s == 0) {
                                line += " file:" + file;
                            }
                        }
                    }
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
