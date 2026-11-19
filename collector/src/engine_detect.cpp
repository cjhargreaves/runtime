#include "engine_detect.h"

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

std::string probe_version(Engine engine, const std::string& metrics_url, std::chrono::milliseconds timeout,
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
                note += "  " + p + ": version " + json["version"].get<std::string>() + "\n";
                return json["version"].get<std::string>();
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
