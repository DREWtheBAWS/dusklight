#include "global.h"

#include "dev.hpp"

#include "d/d_com_inf_game.h"

#include <dolphin/pad.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace pt::dev {
namespace {

std::map<std::string, long long> g_overrides;
std::filesystem::file_time_type g_lastWrite;
std::string g_stage;
uint32_t g_frame = 0;
float g_time = -1.0f;
int g_stick[4]{};

const char* env(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != 0 ? value : nullptr;
}

}  // namespace

bool enabled() {
    static const bool on = env("PT_DEV_FILE") != nullptr;
    return on;
}

bool poll() {
    if (!enabled()) {
        return false;
    }
    if (g_time >= 0.0f) {
        dComIfGs_setTime(g_time);
    }
    if (++g_frame % 10 != 0) {
        return false;
    }
    std::error_code error;
    const auto time = std::filesystem::last_write_time(env("PT_DEV_FILE"), error);
    if (error || time == g_lastWrite) {
        return false;
    }
    g_lastWrite = time;
    g_overrides.clear();
    std::fill(std::begin(g_stick), std::end(g_stick), 0);
    g_time = -1.0f;
    bool reload = false;
    std::ifstream file{env("PT_DEV_FILE")};
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream in{line};
        std::string key;
        in >> key;
        if (key == "reload") {
            reload = true;
        } else if (key == "time") {
            in >> g_time;
        } else if (key == "stick") {
            in >> g_stick[0] >> g_stick[1];
        } else if (key == "cstick") {
            in >> g_stick[2] >> g_stick[3];
        } else if (key == "wolf") {
            // Takes effect with the next stage.
            int wolf = 0;
            in >> wolf;
            dComIfGs_onEventBit(0x0D04);  // transforming unlocked
            dComIfGs_setTransformStatus(wolf != 0 ? 1 : 0);
        } else if (key == "stage") {
            std::string name;
            int point = 0;
            int room = 0;
            int layer = -1;
            in >> name >> point >> room >> layer;
            if (!name.empty() && line != g_stage) {
                g_stage = line;
                // The game keeps the pointer until the change happens.
                static char stage[16];
                std::snprintf(stage, sizeof(stage), "%s", name.c_str());
                dComIfGp_setNextStage(
                    stage, static_cast<s16>(point), static_cast<s8>(room), static_cast<s8>(layer));
            }
        } else if (long long value = 0; in >> value) {
            g_overrides[key] = value;
        }
    }
    return reload;
}

void override_option(const char* name, long long& value) {
    if (const auto it = g_overrides.find(name); it != g_overrides.end()) {
        value = it->second;
    }
}

void override_pad(void* raw) {
    if (std::all_of(std::begin(g_stick), std::end(g_stick), [](int v) { return v == 0; })) {
        return;
    }
    auto& status = *static_cast<PADStatus*>(raw);
    status.err = PAD_ERR_NONE;
    status.stickX = static_cast<s8>(g_stick[0]);
    status.stickY = static_cast<s8>(g_stick[1]);
    status.substickX = static_cast<s8>(g_stick[2]);
    status.substickY = static_cast<s8>(g_stick[3]);
}

bool load_shader(const std::string& name, std::string& out) {
    const char* dir = env("PT_DEV_SHADERS");
    if (dir == nullptr) {
        return false;
    }
    std::ifstream file{std::filesystem::path{dir} / name, std::ios::binary};
    if (!file) {
        return false;
    }
    std::ostringstream text;
    text << file.rdbuf();
    out = text.str();
    return true;
}

}  // namespace pt::dev
