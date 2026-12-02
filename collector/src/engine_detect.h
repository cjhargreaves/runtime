#pragma once

#include <chrono>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace gitm {

enum class Engine { Vllm, Sglang };

// "vllm" / "sglang": the same names the alias tables carry in their "engine" field.
const char* engine_name(Engine engine);

// Identifies the engine from the metric-family prefix on a /metrics page (vllm: or vllm_,
// sglang: or sglang_). nullopt when neither appears, or when both do (ambiguous).
std::optional<Engine> identify_engine(std::string_view metrics_body);

struct Attachment {
    std::string url;
    Engine engine;
};

// The default metrics URLs probed, in order, when no --url is given.
inline constexpr const char* kProbeUrls[] = {"http://localhost:8000/metrics",   // vLLM
                                             "http://localhost:30000/metrics"};  // SGLang

// Finds the engine. With `url` set, fetches only that URL; otherwise tries kProbeUrls in order.
// A URL counts as a hit when it answers 200 and its page names exactly one known engine.
// On failure returns nullopt and puts one line per URL tried, with the reason, in `error`.
std::optional<Attachment> attach(const std::string& url, std::chrono::milliseconds timeout, std::string& error);

// The one JSON line --mode loop prints on stdout once attached, so the loop that started the
// collector learns which host label its rows carry: {"host_name":...,"engine":...,"metrics_url":...}.
std::string attach_announcement(const std::string& host_name, const Attachment& attachment);

// What the engine says about itself: its version, and for SGLang its server args.
struct EngineInfo {
    std::string version;                        // "" when unknown
    std::map<std::string, std::string> config;  // SGLang server args; empty for vLLM, which has no such endpoint
};

// Reads an SGLang /get_server_info reply: the top-level "version" string, and every other top-level
// scalar as text (strings as is, the rest as JSON: true, 8, null). Two nested objects carry config SGLang
// resolves at startup and are kept too: from internal_states[0], each scalar that is missing at the top level
// or differs from it, as internal.<name> (e.g. internal.effective_max_running_requests_per_dp; last_* runtime
// stats are skipped), and cuda_graph_config, flattened to cuda_graph_config.<phase>.<key> (lists as JSON
// text). Other nested objects are skipped. Throws on a reply that is not JSON.
EngineInfo parse_server_info(const std::string& body);

// Reads --engine-config: a JSON object whose top-level values become the config, strings as is and the
// rest as compact JSON (nested objects such as vLLM's compilation_config are kept, as JSON text).
// Throws, with the path in the message, on a file that cannot be read or is not a JSON object.
std::map<std::string, std::string> read_engine_config(const std::string& path);

// Asks the engine for its version. vLLM answers /version; for SGLang the endpoint is not yet verified,
// so /get_server_info is tried first and /server_info second. The version is read from a top-level
// "version" string in the JSON reply; SGLang's reply also gives `config`. Returns an empty version when
// nothing answered with one. `note` gets one line per endpoint tried (status, or the reply's top-level
// keys when there was no "version"), so a first run against a real engine shows exactly what it said.
EngineInfo probe_version(Engine engine, const std::string& metrics_url, std::chrono::milliseconds timeout,
                         std::string& note);

}  // namespace gitm
