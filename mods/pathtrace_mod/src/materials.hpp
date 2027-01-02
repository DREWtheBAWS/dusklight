#pragma once

// What surfaces are made of: rules by name (res/materials.txt), maps worked out from the game's own
// textures, and maps loaded from files.

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace pt {

struct Material {
    float roughness = 1.0f;
    float metal = 0.0f;
    float bump = 0.0f;       // depth of the relief, 1 = as worked out
    float variation = 0.0f;  // of the roughness across the texture
    float mirror = 0.04f;    // reflected when looking straight at it, unless it is metal
    bool flesh = false;      // light goes into it and comes out nearby
    bool reflects = false;
};

// Problems with the rules go into error, one per line; the rest of them still counts.
void load_material_rules(const std::string& text, std::string& error);

enum class DefaultMaterial { Room, Object, Plant };
Material default_material(DefaultMaterial kind);
// Null when no rule fits. The result is valid until the rules are loaded again.
const Material* find_material(const char* texture, const char* material);

// Whether a name has a pattern with * for anything. The pattern has to be in lower case.
bool name_fits(const char* pattern, const char* name);

// For Geometry::surface, see materialAt in res/material.hlsli.
constexpr uint32_t kNoSurface = 255;
uint32_t pack_surface(const Material& material);

// Relief and roughness from the brightness of a texture. RGBA8: slope across and down, roughness
// around the middle, metal. Edges are taken to repeat.
std::vector<uint8_t> make_material_map(
    const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height);

// ---- files -------------------------------------------------------------------------------------
//
// <name>_color.png     color, in place of the game's texture
// <name>_material.png  red and green: normal map with green pointing down; blue: roughness; alpha:
//                      metal
// <name>_height.png    how far the surface lies above the deepest point; white is 5 % of the longer side higher
//                      than black
// where <name> is that of a texture replacement: tex1_256x256_0123456789abcdef_14

enum class MaterialFile { Color, Map, Height };
struct LoadedImage {
    uint32_t id = 0;  // as requested; empty when the file is broken
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

// Notes what the folder and those in it hold, and starts the thread that reads them.
size_t open_material_files(const std::filesystem::path& folder);
void close_material_files();
bool has_material_files();
bool request_material_file(const std::string& name, MaterialFile file, uint32_t id);
std::vector<LoadedImage> take_material_files();

}  // namespace pt
