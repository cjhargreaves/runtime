#pragma once

#include <chrono>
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

// Asks the engine for its version. vLLM answers /version; for SGLang the endpoint is not yet verified,
// so /get_server_info is tried first and /server_info second. The version is read from a top-level
// "version" string in the JSON reply. Returns "" when nothing answered with one. `note` gets one
// line per endpoint tried (status, or the reply's top-level keys when there was no "version"),
// so a first run against a real engine shows exactly what it said.
std::string probe_version(Engine engine, const std::string& metrics_url, std::chrono::milliseconds timeout,
                          std::string& note);

}  // namespace gitm
