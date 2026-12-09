// R11/R12: read-only current alarm query for the native voice service.
#include "alarm.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using edge_alarm::Json;

bool asks_current_alarms(std::string text) {
    for (const std::string_view punctuation : {" ", "\t", "\r", "\n", "　", "？", "。", "！", "，", "、", "?", "!", ".", ","}) {
        for (auto index = text.find(punctuation); index != std::string::npos; index = text.find(punctuation, index)) {
            text.erase(index, punctuation.size());
        }
    }
    for (const std::string_view pair : {"报警", "警报"}) {
        for (auto index = text.find(pair); index != std::string::npos; index = text.find(pair, index + std::string_view("告警").size())) {
            text.replace(index, pair.size(), "告警");
        }
    }
    for (const std::string_view prefix : {"请问", "麻烦", "帮我"}) {
        if (text.compare(0, prefix.size(), prefix) == 0) {
            text.erase(0, prefix.size());
        }
    }
    for (const std::string_view prefix : {"现在", "当前", "目前", "系统"}) {
        if (text.compare(0, prefix.size(), prefix) == 0) {
            text.erase(0, prefix.size());
        }
    }
    constexpr std::string_view allowed[] = {
        "有什么告警", "有哪些告警", "有没有告警", "有告警吗", "还有告警吗", "还有什么告警",
        "还有哪些告警", "查询告警", "查看告警", "查一下告警", "查告警", "播报当前告警",
        "查询当前告警", "查看当前告警", "有什么活动告警", "有哪些活动告警", "有没有活动告警",
        "告警", "活动告警", "查询活动告警", "看一下当前告警", "有几条告警", "有多少条告警"
    };
    return std::find(std::begin(allowed), std::end(allowed), text) != std::end(allowed);
}

struct Alarm {
    int level;
    std::string rule;
    std::string object;
};

std::string answer_current_alarms(const Json& request) {
    const auto databases = request.array("$.databases");
    if (databases.empty()) {
        throw std::runtime_error("no alarm databases configured");
    }
    const auto titles = request.object("$.rule_titles");
    std::vector<Alarm> alarms;
    std::size_t failed = 0;
    constexpr int query_limit = 10000;
    bool count_limited = false;
    for (const auto& entry : databases) {
        const auto path = entry.string("$");
        try {
            edge_alarm::Store store(path);
            const auto rows = Json(store.query("events", "active", "", query_limit, 0, false)).array("$");
            count_limited = count_limited || rows.size() == query_limit;
            for (const auto& row : rows) {
                alarms.push_back({static_cast<int>(row.number("$.level")), row.string("$.rule_id"), row.string("$.object_id")});
            }
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "alarm source unavailable " << path << " (" << error.what() << ")\n";
        }
    }
    if (failed == databases.size()) {
        return "当前告警状态暂时无法确认";
    }
    const std::string coverage = failed ? "部分告警状态暂时无法确认。" : "";
    if (alarms.empty()) {
        return failed ? coverage : "当前无活动告警";
    }
    std::stable_sort(alarms.begin(), alarms.end(), [](const Alarm& a, const Alarm& b) {
        return a.level > b.level;
    });
    const std::string count_prefix = count_limited ? "当前至少有" : "当前有";
    std::string reply = coverage + count_prefix + std::to_string(alarms.size()) + "条活动告警。";
    for (const auto& alarm : alarms) {
        // Configured titles use literal rule IDs, including IDs that contain dots.
        const auto title = titles.string("$." + edge_alarm::json_string(alarm.rule), alarm.rule);
        const std::string_view level = alarm.level >= 3 ? "告警" : alarm.level == 2 ? "预警" : "提示";
        reply += std::string(level) + "，" + title;
        if (!alarm.object.empty() && alarm.object != title) {
            reply += "，对象" + alarm.object;
        }
        reply += "。";
    }
    return reply;
}
}

int main(int argc, char** argv) {
    try {
        const bool json_output = argc == 2 && std::string_view(argv[1]) == "--json";
        if (argc != 1 && !json_output) {
            throw std::runtime_error("usage: edge-voice-dialog [--json]");
        }
        std::string line;
        if (!std::getline(std::cin, line) || line.size() > 65536) {
            throw std::runtime_error("expected a voice request JSON line");
        }
        const Json request(std::move(line));
        const bool current_alarms = asks_current_alarms(request.string("$.text"));
        const auto reply = current_alarms ? answer_current_alarms(request) : "未知";
        if (json_output) {
            const char* intent = current_alarms ? "current_alarms" : "unknown";
            std::cout << "{\"schema_version\":1,\"intent\":\"" << intent << "\",\"reply\":"
                      << edge_alarm::json_string(reply) << "}\n";
        } else {
            std::cout << reply << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "edge-voice-dialog: " << error.what() << '\n';
        return 1;
    }
}
