#include "air.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <sstream>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "d/actor/d_a_player.h"
#include "d/d_com_inf_game.h"
#include "d/d_kankyo.h"
#include "dev.hpp"
#include "f_op/f_op_actor.h"
#include "f_op/f_op_actor_iter.h"

namespace pt {
namespace {

constexpr float kCell = 10.0f;     // as in mist.hlsli
constexpr float kReach = 2300.0f;  // movers farther away don't count
constexpr float kTicks = 30.0f;    // the game's steps per second

struct Air {
    float fog = 1.0f;
    std::array<float, 3> tint{1.0f, 1.0f, 1.0f};
    float ground = 0.0f;
    float thick = 1.0f;
    std::array<float, 2> wind{6.0f, 2.0f};
    std::array<float, 5> motes{0.6f, 0.0f, 0.0f, 0.0f, 0.0f};
    float wet = 0.0f;
    float fill = 1.0f;
    float windows = 1.0f;
    float shade = 1.0f;
    float sun = 1.0f;
    float clouds = 0.0f;
    float hidden = 1.0f;
    float lamps = 1.0f;
    float bounce = 1.0f;
    float rim = 1.0f;
};
constexpr std::array<std::string_view, 5> kMotes{"dust", "pollen", "embers", "fireflies", "ash"};

struct Rule {
    std::string stage;
    int room = -1;  // all
    bool night = false;
    Air air;
};

std::vector<Rule> g_rules;
Air g_now;  // fades from one area's air to the next one's
float g_lastTime = -1.0f;
std::array<int32_t, 2> g_lastCell{1 << 20, 1 << 20};
cXyz g_lastSword;

bool fits(std::string_view pattern, std::string_view name) {
    if (pattern.ends_with('*')) {
        return name.starts_with(pattern.substr(0, pattern.size() - 1));
    }
    return pattern == name;
}

Air air_here() {
    const char* stage = dComIfGp_getStartStageName();
    const int room = dComIfGp_roomControl_getStayNo();
    const float hour = dComIfGs_getTime() / 15.0f;
    const bool night = hour >= 19.0f || hour < 5.5f;
    Air air;
    if (stage != nullptr) {
        const auto rule = std::ranges::find_if(g_rules, [&](const Rule& r) {
            return fits(r.stage, stage) && (r.room < 0 || r.room == room) && (!r.night || night);
        });
        if (rule != g_rules.end()) {
            air = rule->air;
        }
    }
    long long number = 0;
    const auto override_percent = [&](const char* name, float& value, float scale) {
        number = -1;
        dev::override_option(name, number);
        if (number >= 0) {
            value = static_cast<float>(number) * scale;
        }
    };
    override_percent("ground", air.ground, 1.0f);
    override_percent("thick", air.thick, 0.01f);
    override_percent("wet", air.wet, 0.01f);
    override_percent("fill", air.fill, 0.01f);
    override_percent("windows", air.windows, 0.01f);
    override_percent("shade", air.shade, 0.01f);
    override_percent("sunlight", air.sun, 0.01f);
    override_percent("clouds", air.clouds, 0.01f);
    override_percent("hidden", air.hidden, 0.01f);
    override_percent("lamps", air.lamps, 0.01f);
    override_percent("bounce", air.bounce, 0.01f);
    override_percent("rim", air.rim, 0.01f);
    for (size_t i = 0; i < kMotes.size(); ++i) {
        override_percent(kMotes[i].data(), air.motes[i], 0.01f);
    }
    return air;
}

struct Mover {
    cXyz pos;
    cXyz speed;
    float radius;
    float height;
    float distance;
};

struct Search {
    cXyz center;
    std::vector<Mover> found;
};

int add_mover(void* ptr, void* data) {
    auto* actor = static_cast<fopAc_ac_c*>(ptr);
    auto& search = *static_cast<Search*>(data);
    if (actor == nullptr) {
        return 1;
    }
    const cXyz& pos = actor->current.pos;
    const float x = pos.x - search.center.x;
    const float z = pos.z - search.center.z;
    const float distance = std::sqrt(x * x + z * z);
    if (!(distance < kReach)) {
        return 1;
    }
    const cXyz speed = (pos - actor->old.pos) * kTicks;
    const float fast = std::sqrt(speed.x * speed.x + speed.y * speed.y + speed.z * speed.z);
    const bool alive = actor->group == fopAc_PLAYER_e || actor->group == fopAc_ENEMY_e ||
                       actor->group == fopAc_NPC_e;
    // Whatever else moves and can be seen. Anything faster was put somewhere else.
    if (fast > 4000.0f || (!alive && (actor->model == nullptr || fast < 60.0f))) {
        return 1;
    }
    const float height = alive ? std::clamp(actor->eyePos.y - pos.y, 40.0f, 500.0f) : 60.0f;
    search.found.push_back(
        {pos, speed, std::clamp(height * 0.28f, 22.0f, 130.0f), height * 1.1f, distance});
    return 1;
}

void fill_movers(FrameConstants& c, const daPy_py_c* player) {
    Search search{player->current.pos, {}};
    fopAcIt_Executor(add_mover, &search);
    // The sword cuts through it.
    const cXyz sword = player->getSwordTopPos();
    const cXyz swing = (sword - g_lastSword) * kTicks;
    const float fast = std::sqrt(swing.x * swing.x + swing.y * swing.y + swing.z * swing.z);
    const cXyz away = sword - player->current.pos;
    if (fast > 300.0f && fast < 9000.0f &&
        away.x * away.x + away.y * away.y + away.z * away.z < 300.0f * 300.0f)
    {
        search.found.push_back({sword, swing * 0.4f, 22.0f, 20.0f, 0.0f});
    }
    g_lastSword = sword;
    std::ranges::sort(search.found, {}, &Mover::distance);
    c.mistMovers = static_cast<uint32_t>(std::min<size_t>(search.found.size(), kMaxMistMovers));
    for (uint32_t i = 0; i < c.mistMovers; ++i) {
        const Mover& m = search.found[i];
        const float values[8]{
            m.pos.x, m.pos.y, m.pos.z, m.radius, m.speed.x, m.speed.y, m.speed.z, m.height};
        std::ranges::copy(values, c.movers[2 * i]);
    }
}

}  // namespace

void load_air_rules(const std::string& text, std::string& error) {
    g_rules.clear();
    std::istringstream lines{text};
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
        std::istringstream in{line.substr(0, line.find('#'))};
        Rule rule;
        std::string room;
        if (!(in >> rule.stage)) {
            continue;
        }
        const auto wrong = [&](std::string_view what) {
            error += fmt::format("air.txt:{}: {}\n", number, what);
        };
        if (!(in >> room) ||
            (room != "*" && room.find_first_not_of("0123456789") != std::string::npos) ||
            room.size() > 3)
        {
            wrong("needs a room number or *");
            continue;
        }
        rule.room = room == "*" ? -1 : std::stoi(room);
        std::string word;
        bool good = true;
        while (good && in >> word) {
            Air& air = rule.air;
            if (word == "night") {
                rule.night = true;
            } else if (word == "fog") {
                good = static_cast<bool>(in >> air.fog);
                air.fog = std::clamp(air.fog, 0.0f, 1000.0f) * 0.01f;
            } else if (word == "thick") {
                good = static_cast<bool>(in >> air.thick);
                air.thick = std::clamp(air.thick, 0.0f, 1000.0f) * 0.01f;
            } else if (word == "ground") {
                good = static_cast<bool>(in >> air.ground);
                air.ground = std::clamp(air.ground, 0.0f, 400.0f);
            } else if (word == "tint") {
                good = static_cast<bool>(in >> air.tint[0] >> air.tint[1] >> air.tint[2]);
            } else if (word == "fill") {
                good = static_cast<bool>(in >> air.fill);
                air.fill = std::clamp(air.fill, 0.0f, 1000.0f) * 0.01f;
            } else if (word == "windows") {
                good = static_cast<bool>(in >> air.windows);
                air.windows = std::clamp(air.windows, 0.0f, 1000.0f) * 0.01f;
            } else if (word == "shade") {
                good = static_cast<bool>(in >> air.shade);
                air.shade = std::clamp(air.shade, 0.0f, 300.0f) * 0.01f;
            } else if (word == "sunlight") {
                good = static_cast<bool>(in >> air.sun);
                air.sun = std::clamp(air.sun, 0.0f, 400.0f) * 0.01f;
            } else if (word == "clouds") {
                good = static_cast<bool>(in >> air.clouds);
                air.clouds = std::clamp(air.clouds, 0.0f, 100.0f) * 0.01f;
            } else if (word == "hidden") {
                good = static_cast<bool>(in >> air.hidden);
                air.hidden = std::clamp(air.hidden, 0.0f, 400.0f) * 0.01f;
            } else if (word == "lamps") {
                good = static_cast<bool>(in >> air.lamps);
                air.lamps = std::clamp(air.lamps, 0.0f, 1000.0f) * 0.01f;
            } else if (word == "bounce") {
                good = static_cast<bool>(in >> air.bounce);
                air.bounce = std::clamp(air.bounce, 0.0f, 400.0f) * 0.01f;
            } else if (word == "rim") {
                good = static_cast<bool>(in >> air.rim);
                air.rim = std::clamp(air.rim, 0.0f, 400.0f) * 0.01f;
            } else if (word == "wet") {
                good = static_cast<bool>(in >> air.wet);
                air.wet = std::clamp(air.wet, 0.0f, 100.0f) * 0.01f;
            } else if (const auto mote = std::ranges::find(kMotes, word); mote != kMotes.end()) {
                float& amount = air.motes[mote - kMotes.begin()];
                good = static_cast<bool>(in >> amount);
                amount = std::clamp(amount, 0.0f, 1000.0f) * 0.01f;
            } else if (word == "wind") {
                good = static_cast<bool>(in >> air.wind[0] >> air.wind[1]);
            } else {
                good = false;
            }
        }
        if (good) {
            g_rules.push_back(rule);
        } else {
            wrong(fmt::format("doesn't understand \"{}\"", word));
        }
    }
}

float air_fill() {
    return g_now.fill;
}

float air_shade() {
    return g_now.shade;
}

float air_sun() {
    return g_now.sun;
}

bool open_air() {
    const auto* stage = dComIfGp_getStage();
    return dKy_Outdoor_check() ||
           (stage != nullptr && dStage_stagInfo_GetSTType(dComIfGp_getStage()->getStagInfo()) == ST_CASTLE_TOWN);
}

float air_hidden() {
    return g_now.hidden;
}

float air_lamps() {
    return g_now.lamps;
}

std::array<float, 3> air_window_light() {
    const char* stage = dComIfGp_getStartStageName();
    std::array<float, 3> color{1.0f, 0.95f, 0.86f};
    if (stage != nullptr && !std::string_view{stage}.starts_with("D_")) {
        // Time passes here. In dungeons it stands still.
        const float hour = dComIfGs_getTime() / 15.0f;
        const float day = std::clamp(std::min(hour - 5.0f, 19.0f - hour), 0.0f, 1.0f);
        const float low = 1.0f - std::clamp(std::min(hour - 6.0f, 18.0f - hour) / 2.0f, 0.0f, 1.0f);
        const std::array<float, 3> moon{0.05f, 0.07f, 0.11f};
        color[1] *= 1.0f - 0.25f * low;
        color[2] *= 1.0f - 0.5f * low;
        for (size_t i = 0; i < 3; ++i) {
            color[i] = moon[i] + (color[i] - moon[i]) * day;
        }
    }
    const float amount = g_now.windows * (dKy_darkworld_check() ? 0.25f : 1.0f);
    for (float& v : color) {
        v *= amount;
    }
    return color;
}

void fill_air(FrameConstants& c, float groundFog, float motes) {
    const float before = std::exchange(g_lastTime, c.time);
    const float step = std::clamp(c.time - before, 0.0f, 0.05f);
    const Air wanted = air_here();
    const auto* player = static_cast<const daPy_py_c*>(dComIfGp_getPlayer(0));

    const std::array<int32_t, 2> cell =
        player == nullptr ? g_lastCell :
                            std::array{static_cast<int32_t>(std::floor(player->current.pos.x / kCell)),
                                static_cast<int32_t>(std::floor(player->current.pos.z / kCell))};
    // Somewhere else altogether: no fading.
    const bool arrived = std::abs(cell[0] - g_lastCell[0]) > 200 || std::abs(cell[1] - g_lastCell[1]) > 200;
    const float part = arrived ? 1.0f : 1.0f - std::exp(-step * 0.8f);
    const auto fade = [&](float& now, float to) { now += (to - now) * part; };
    fade(g_now.fog, wanted.fog);
    fade(g_now.ground, wanted.ground);
    fade(g_now.thick, wanted.thick);
    for (int i = 0; i < 3; ++i) {
        fade(g_now.tint[i], wanted.tint[i]);
    }
    g_now.wind = wanted.wind;
    fade(g_now.wet, wanted.wet);
    fade(g_now.fill, wanted.fill);
    fade(g_now.windows, wanted.windows);
    fade(g_now.shade, wanted.shade);
    fade(g_now.sun, wanted.sun);
    fade(g_now.clouds, wanted.clouds);
    fade(g_now.hidden, wanted.hidden);
    fade(g_now.lamps, wanted.lamps);
    fade(g_now.bounce, wanted.bounce);
    fade(g_now.rim, wanted.rim);
    c.clouds = open_air() && !dKy_darkworld_check() ? g_now.clouds : 0.0f;
    c.bounce = g_now.bounce;
    c.rim = g_now.rim;
    c.lift = 0.9f * std::min(g_now.fill, 2.5f);
    for (size_t i = 0; i < kMotes.size(); ++i) {
        fade(g_now.motes[i], wanted.motes[i]);
        c.motes[i] = g_now.motes[i] * motes;
    }
    c.damp = g_now.wet;
    if (player != nullptr) {
        c.mistCenter[0] = player->current.pos.x;
        c.mistCenter[1] = player->current.pos.y;
        c.mistCenter[2] = player->current.pos.z;
    } else {
        c.motes[3] = 0.0f;  // fireflies need to know where the ground is
    }

    c.fog *= g_now.fog;
    std::ranges::copy(g_now.tint, c.fogTint);
    c.mistThickness = g_now.thick * groundFog;
    c.mistHeight = player != nullptr && c.mistThickness > 0.0f && g_now.ground > 2.0f ? g_now.ground : 0.0f;
    if (player != nullptr) {
        fill_movers(c, player);  // grass bends too
    }
    if (c.mistHeight <= 0.0f) {
        g_lastCell = {1 << 20, 1 << 20};  // the grid is stale when it starts again
        return;
    }
    c.mistStep = step;
    std::ranges::copy(g_now.wind, c.mistWind);
    std::ranges::copy(cell, c.mistCell);
    std::ranges::copy(g_lastCell, c.mistCellBefore);
    g_lastCell = cell;
}

}  // namespace pt
