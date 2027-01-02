#include "materials.hpp"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace pt {
namespace {

// ---- rules -------------------------------------------------------------------------------------

struct Rule {
    std::string pattern;
    Material material;
};

std::map<std::string, Material> g_kinds;
std::vector<Rule> g_rules;
// Results by names: every shape asks in every frame.
std::unordered_map<uint64_t, const Material*> g_found;

char lower(char c) {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](char c) { return lower(c); });
    return text;
}

// The pattern is in lower case.
bool fits(const char* pattern, const char* text) {
    const char* star = nullptr;
    const char* retry = nullptr;
    while (*text != 0) {
        if (*pattern == '*') {
            star = pattern++;
            retry = text;
        } else if (*pattern == lower(*text)) {
            ++pattern;
            ++text;
        } else if (star != nullptr) {
            pattern = star + 1;
            text = ++retry;
        } else {
            return false;
        }
    }
    while (*pattern == '*') {
        ++pattern;
    }
    return *pattern == 0;
}

uint64_t hash_name(uint64_t hash, const char* text) {
    for (; *text != 0; ++text) {
        hash = (hash ^ static_cast<uint8_t>(*text)) * 1099511628211ull;
    }
    return (hash ^ 0xFF) * 1099511628211ull;
}

// ---- files -------------------------------------------------------------------------------------

struct Request {
    std::filesystem::path path;
    uint32_t id;
};

std::unordered_map<std::string, std::filesystem::path> g_files;
std::mutex g_mutex;
std::condition_variable g_wake;
std::deque<Request> g_requests;
std::vector<LoadedImage> g_loaded;
std::thread g_thread;
bool g_stop = false;

LoadedImage read_image(IWICImagingFactory* factory, const Request& request) {
    using Microsoft::WRL::ComPtr;
    LoadedImage image;
    image.id = request.id;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter> converter;
    UINT width = 0;
    UINT height = 0;
    if (FAILED(factory->CreateDecoderFromFilename(request.path.c_str(), nullptr, GENERIC_READ,
            WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)) ||
        FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA,
            WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom)) ||
        FAILED(converter->GetSize(&width, &height)) || width == 0 || height == 0 || width > 8192 ||
        height > 8192)
    {
        return image;
    }
    image.rgba.resize(static_cast<size_t>(width) * height * 4);
    if (FAILED(converter->CopyPixels(
            nullptr, width * 4, static_cast<UINT>(image.rgba.size()), image.rgba.data())))
    {
        image.rgba.clear();
        return image;
    }
    image.width = width;
    image.height = height;
    return image;
}

void read_files() {
    const bool initialized = SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
    {
        Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
        CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
            IID_PPV_ARGS(&factory));
        std::unique_lock lock{g_mutex};
        while (true) {
            g_wake.wait(lock, [] { return g_stop || !g_requests.empty(); });
            if (g_stop) {
                break;
            }
            const Request request = std::move(g_requests.front());
            g_requests.pop_front();
            lock.unlock();
            LoadedImage image{.id = request.id};
            if (factory) {
                image = read_image(factory.Get(), request);
            }
            lock.lock();
            g_loaded.push_back(std::move(image));
        }
    }
    if (initialized) {
        CoUninitialize();
    }
}

const char* suffix(MaterialFile file) {
    return file == MaterialFile::Color ? "_color" : file == MaterialFile::Map ? "_material" : "_height";
}

}  // namespace

void load_material_rules(const std::string& text, std::string& error) {
    g_kinds.clear();
    g_rules.clear();
    g_found.clear();
    std::istringstream lines{text};
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
        std::istringstream in{line.substr(0, line.find('#'))};
        std::string first;
        std::string second;
        if (!(in >> first)) {
            continue;
        }
        in >> second;
        if (first == "kind") {
            Material material;
            material.reflects = true;
            if (in >> material.roughness >> material.metal >> material.bump >> material.variation) {
                if (!(in >> material.mirror)) {
                    material.mirror = Material{}.mirror;
                }
                std::string more;
                in.clear();
                material.flesh = in >> more && more == "flesh";
                g_kinds[second] = material;
            } else {
                error += fmt::format("materials.txt:{}: needs four numbers\n", number);
            }
        } else if (const auto kind = g_kinds.find(second); kind != g_kinds.end()) {
            g_rules.push_back({lower(first), kind->second});
        } else {
            error += fmt::format("materials.txt:{}: no kind \"{}\"\n", number, second);
        }
    }
}

Material default_material(DefaultMaterial kind) {
    const auto it = g_kinds.find(kind == DefaultMaterial::Room   ? "room" :
                                 kind == DefaultMaterial::Object ? "object" :
                                                                   "plant");
    return it != g_kinds.end() ? it->second : Material{};
}

const Material* find_material(const char* texture, const char* material) {
    texture = texture != nullptr ? texture : "";
    material = material != nullptr ? material : "";
    const uint64_t key = hash_name(hash_name(14695981039346656037ull, texture), material);
    if (const auto it = g_found.find(key); it != g_found.end()) {
        return it->second;
    }
    const Material* found = nullptr;
    for (const char* name : {texture, material}) {
        for (size_t i = 0; i < g_rules.size() && found == nullptr && *name != 0; ++i) {
            found = fits(g_rules[i].pattern.c_str(), name) ? &g_rules[i].material : nullptr;
        }
    }
    return g_found[key] = found;
}

bool name_fits(const char* pattern, const char* name) {
    return fits(pattern, name);
}

uint32_t pack_surface(const Material& material) {
    if (!material.reflects && material.bump <= 0.0f) {
        return kNoSurface;
    }
    const auto pack = [](float value, float most) {
        return static_cast<uint32_t>(std::lround(std::clamp(value / most, 0.0f, 1.0f) * 255.0f));
    };
    // 255 without metal stands for no reflection at all.
    const uint32_t roughness =
        material.reflects ? std::min(pack(material.roughness, 1.0f), 254u) : 255u;
    const uint32_t mirror =
        material.metal > 0.0f ?
            64 + static_cast<uint32_t>(std::lround(std::min(material.metal, 1.0f) * 191.0f)) :
            static_cast<uint32_t>(std::lround(std::clamp(material.mirror * 250.0f, 0.0f, 63.0f)));
    return roughness | mirror << 8 | pack(material.bump, 2.0f) << 16 |
           pack(material.variation, 1.0f) << 24;
}

std::vector<uint8_t> make_material_map(
    const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height) {
    const int w = static_cast<int>(width);
    const int h = static_cast<int>(height);
    const auto at = [&](int x, int y) {
        return static_cast<size_t>((y % h + h) % h) * w + static_cast<size_t>((x % w + w) % w);
    };
    std::vector<float> level(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < level.size(); ++i) {
        level[i] =
            (0.3f * rgba[i * 4] + 0.59f * rgba[i * 4 + 1] + 0.11f * rgba[i * 4 + 2]) / 255.0f;
    }
    // A box blur both ways, done twice, is close to a soft one.
    const auto blur = [&](std::vector<float> in, int radius) {
        std::vector<float> out(in.size());
        const int span = radius * 2 + 1;
        for (int pass = 0; pass < 4; ++pass) {
            const bool across = (pass & 1) == 0;
            const int lines = across ? h : w;
            const int length = across ? w : h;
            for (int line = 0; line < lines; ++line) {
                const auto index = [&](int i) { return across ? at(i, line) : at(line, i); };
                float sum = 0.0f;
                for (int i = -radius; i <= radius; ++i) {
                    sum += in[index(i)];
                }
                for (int i = 0; i < length; ++i) {
                    out[index(i)] = sum / static_cast<float>(span);
                    sum += in[index(i + radius + 1)] - in[index(i - radius)];
                }
            }
            std::swap(in, out);
        }
        return in;
    };
    // Broad changes are color, not shape. The compressed textures have noise in blocks of four, which
    // the small blur takes the edge off.
    const std::vector<float> broad = blur(level, std::max(3, std::min(w, h) / 12));
    std::vector<float> shape = blur(level, 1);
    for (size_t i = 0; i < shape.size(); ++i) {
        shape[i] = 0.35f * level[i] + 0.65f * shape[i] - 0.85f * broad[i];
    }
    constexpr float kDepth = 11.0f;  // texels, for the step from black to white
    std::vector<uint8_t> out(rgba.size());
    const auto pack = [](float value) {
        return static_cast<uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
    };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float across = (shape[at(x - 1, y)] - shape[at(x + 1, y)]) * 0.5f * kDepth;
            float down = (shape[at(x, y - 1)] - shape[at(x, y + 1)]) * 0.5f * kDepth;
            const float scale = 1.0f / std::sqrt(across * across + down * down + 1.0f);
            const size_t i = at(x, y);
            out[i * 4] = pack(across * scale * 0.5f + 0.5f);
            out[i * 4 + 1] = pack(down * scale * 0.5f + 0.5f);
            out[i * 4 + 2] = pack(0.5f + (broad[i] - level[i]) * 2.0f);
            out[i * 4 + 3] = 255;
        }
    }
    return out;
}

size_t open_material_files(const std::filesystem::path& folder) {
    close_material_files();
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator it{folder, error}, end; !error && it != end;
         it.increment(error))
    {
        if (it->is_regular_file(error) && lower(it->path().extension().string()) == ".png") {
            g_files[lower(it->path().stem().string())] = it->path();
        }
    }
    if (!g_files.empty()) {
        g_stop = false;
        g_thread = std::thread{read_files};
    }
    return g_files.size();
}

void close_material_files() {
    if (g_thread.joinable()) {
        {
            std::lock_guard lock{g_mutex};
            g_stop = true;
        }
        g_wake.notify_one();
        g_thread.join();
    }
    g_files.clear();
    g_requests.clear();
    g_loaded.clear();
}

bool has_material_files() {
    return !g_files.empty();
}

bool request_material_file(const std::string& name, MaterialFile file, uint32_t id) {
    const auto it = g_files.find(name + suffix(file));
    if (it == g_files.end()) {
        return false;
    }
    {
        std::lock_guard lock{g_mutex};
        g_requests.push_back({it->second, id});
    }
    g_wake.notify_one();
    return true;
}

std::vector<LoadedImage> take_material_files() {
    std::lock_guard lock{g_mutex};
    return std::exchange(g_loaded, {});
}

}  // namespace pt
