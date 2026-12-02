#include "engine_detect.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

#include "fetcher.h"
#include "text.h"

namespace gitm {

const char* engine_name(Engine engine) { return engine == Engine::Vllm ? "vllm" : "sglang"; }

std::string attach_announcement(const std::string& host_name, const Attachment& attachment) {
    return nlohmann::json{{"host_name", host_name},
                          {"engine", engine_name(attachment.engine)},
                          {"metrics_url", attachment.url}}
        .dump();
}

std::optional<Engine> identify_engine(std::string_view body) {
    bool vllm = false;
    bool sglang = false;
    while (!body.empty() && !(vllm && sglang)) {
        const auto eol = body.find('\n');
        std::string_view line = body.substr(0, eol);
        body = eol == std::string_view::npos ? std::string_view{} : body.substr(eol + 1);

        // "# HELP <name> ..." and "# TYPE <name> ..." carry the family name too.
        if (starts_with(line, "# HELP ") || starts_with(line, "# TYPE ")) line.remove_prefix(7);
        if (in_engine_family(line, "vllm")) vllm = true;
        else if (in_engine_family(line, "sglang")) sglang = true;
    }
    if (vllm == sglang) return std::nullopt;
    return vllm ? Engine::Vllm : Engine::Sglang;
}

std::optional<Attachment> attach(const std::string& url, std::chrono::milliseconds timeout, std::string& error) {
    std::vector<std::string> candidates;
    if (url.empty()) candidates.assign(std::begin(kProbeUrls), std::end(kProbeUrls));
    else candidates.push_back(url);

    error.clear();
    std::string body;
    for (const auto& candidate : candidates) {
        HttpFetcher fetcher(candidate, timeout);
        std::string why;
        if (!fetcher.fetch(body)) {
            why = fetcher.last_error();
        } else if (const auto engine = identify_engine(body)) {
            return Attachment{candidate, *engine};
        } else {
            why = "answered, but no single vllm or sglang metric family was found";
        }
        error += "  " + candidate + ": " + why + "\n";
    }
    return std::nullopt;
}

EngineInfo parse_server_info(const std::string& body) {
    const auto json = nlohmann::json::parse(body);
    EngineInfo info;
    if (!json.is_object()) return info;
    for (const auto& kv : json.items()) {
        const auto& v = kv.value();
        if (kv.key() == "version") {
            if (v.is_string()) info.version = v.get<std::string>();
        } else if (v.is_string()) {
            info.config[kv.key()] = v.get<std::string>();
        } else if (v.is_primitive()) {
            info.config[kv.key()] = v.dump();
        }
    }
    const auto text = [](const nlohmann::json& v) { return v.is_string() ? v.get<std::string>() : v.dump(); };

    // Resolved values: e.g. max_running_requests is null at the top level, 2048 here (SGLang 0.5.23).
    if (const auto it = json.find("internal_states"); it != json.end()) {
        const nlohmann::json* state = it->is_array() && !it->empty() ? &(*it)[0] : it->is_object() ? &*it : nullptr;
        if (state && state->is_object())
            for (const auto& kv : state->items()) {
                if (!kv.value().is_primitive() || kv.key().rfind("last_", 0) == 0) continue;
                const auto top = info.config.find(kv.key());
                const auto value = text(kv.value());
                if (top == info.config.end() || top->second != value) info.config["internal." + kv.key()] = value;
            }
    }
    // CUDA-graph setup per phase (backend, max_bs, the captured sizes); 0.5.23 has no top-level max_bs.
    if (const auto it = json.find("cuda_graph_config"); it != json.end() && it->is_object())
        for (const auto& phase : it->items())
            if (phase.value().is_object())
                for (const auto& kv : phase.value().items())
                    info.config["cuda_graph_config." + phase.key() + "." + kv.key()] = text(kv.value());
    return info;
}

std::map<std::string, std::string> read_engine_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read --engine-config " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(ss.str());
    } catch (const std::exception& e) {
        throw std::runtime_error("--engine-config " + path + " is not JSON: " + e.what());
    }
    if (!json.is_object()) throw std::runtime_error("--engine-config " + path + " is not a JSON object");
    std::map<std::string, std::string> config;
    for (const auto& kv : json.items())
        config[kv.key()] = kv.value().is_string() ? kv.value().get<std::string>() : kv.value().dump();
    return config;
}

EngineInfo probe_version(Engine engine, const std::string& metrics_url, std::chrono::milliseconds timeout,
                         std::string& note) {
    // The metrics URL's scheme://host:port, with the path replaced by each candidate endpoint.
    const auto scheme_end = metrics_url.find("://");
    const auto path = scheme_end == std::string::npos ? std::string::npos : metrics_url.find('/', scheme_end + 3);
    const std::string base = path == std::string::npos ? metrics_url : metrics_url.substr(0, path);

    std::vector<std::string> paths;
    if (engine == Engine::Vllm) paths = {"/version"};
    else paths = {"/get_server_info", "/server_info"};

    note.clear();
    std::string body;
    for (const auto& p : paths) {
        HttpFetcher fetcher(base + p, timeout);
        if (!fetcher.fetch(body)) {
            note += "  " + p + ": " + fetcher.last_error() + "\n";
            continue;
        }
        try {
            const auto json = nlohmann::json::parse(body);
            if (json.is_object() && json.contains("version") && json["version"].is_string()) {
                EngineInfo info;
                if (engine == Engine::Sglang) info = parse_server_info(body);
                else info.version = json["version"].get<std::string>();
                note += "  " + p + ": version " + info.version;
                if (!info.config.empty()) note += ", " + std::to_string(info.config.size()) + " server args";
                note += "\n";
                return info;
            }
            std::string keys;
            if (json.is_object())
                for (const auto& kv : json.items()) keys += (keys.empty() ? "" : ", ") + kv.key();
            note += "  " + p + ": answered, no top-level \"version\" string; keys: " + keys + "\n";
        } catch (const std::exception&) {
            note += "  " + p + ": answered, but not JSON\n";
        }
    }
    return {};
}

}  // namespace gitm
