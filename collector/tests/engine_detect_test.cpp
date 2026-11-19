#include <catch2/catch_test_macros.hpp>

#include <fstream>
#include <sstream>

#include "engine_detect.h"

using gitm::Engine;
using gitm::identify_engine;

namespace {

std::string fixture(const char* name) {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/" + name);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

TEST_CASE("a vLLM page is identified from its prefix") {
    REQUIRE(identify_engine(fixture("vllm_kimi_k26_live.txt")) == Engine::Vllm);
    REQUIRE(identify_engine(fixture("vllm_metrics_sample.txt")) == Engine::Vllm);
    REQUIRE(identify_engine("vllm_num_requests_running 1\n") == Engine::Vllm);
}

TEST_CASE("an SGLang page is identified from its prefix") {
    REQUIRE(identify_engine("# HELP sglang:num_running_reqs The number of running requests\n"
                            "sglang:num_running_reqs{tp_rank=\"0\"} 3\n") == Engine::Sglang);
    REQUIRE(identify_engine("sglang_num_queue_reqs 0\n") == Engine::Sglang);
}

TEST_CASE("a page with neither prefix, or both, is not identified") {
    REQUIRE_FALSE(identify_engine("").has_value());
    REQUIRE_FALSE(identify_engine("process_cpu_seconds_total 1\n").has_value());
    REQUIRE_FALSE(identify_engine("vllm:num_requests_running 1\nsglang:num_running_reqs 1\n").has_value());
}

TEST_CASE("the prefix must start the line, not appear inside a label") {
    REQUIRE_FALSE(identify_engine("other_metric{note=\"vllm:x\"} 1\n").has_value());
}

TEST_CASE("an unreachable --url is reported with the URL and the reason") {
    std::string error;
    const auto a = gitm::attach("http://127.0.0.1:1/metrics", std::chrono::milliseconds(500), error);
    REQUIRE_FALSE(a.has_value());
    REQUIRE(error.find("http://127.0.0.1:1/metrics") != std::string::npos);
}

TEST_CASE("a version probe against a dead endpoint returns empty and says why for each path") {
    std::string note;
    REQUIRE(gitm::probe_version(Engine::Sglang, "http://127.0.0.1:1/metrics", std::chrono::milliseconds(300), note)
                .empty());
    REQUIRE(note.find("/get_server_info") != std::string::npos);
    REQUIRE(note.find("/server_info") != std::string::npos);

    REQUIRE(gitm::probe_version(Engine::Vllm, "http://127.0.0.1:1/metrics", std::chrono::milliseconds(300), note)
                .empty());
    REQUIRE(note.find("/version") != std::string::npos);
}

TEST_CASE("the loop mode announces its host label, engine and URL as one JSON line") {
    const gitm::Attachment a{"http://localhost:8000/metrics", Engine::Vllm};
    REQUIRE(gitm::attach_announcement("h200-node", a) ==
            R"({"engine":"vllm","host_name":"h200-node","metrics_url":"http://localhost:8000/metrics"})");
}
