#include <catch2/catch_test_macros.hpp>

#include <filesystem>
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
    REQUIRE(gitm::probe_version(Engine::Sglang, "http://127.0.0.1:1/metrics", std::chrono::milliseconds(300), note).version
                .empty());
    REQUIRE(note.find("/get_server_info") != std::string::npos);
    REQUIRE(note.find("/server_info") != std::string::npos);

    REQUIRE(gitm::probe_version(Engine::Vllm, "http://127.0.0.1:1/metrics", std::chrono::milliseconds(300), note).version
                .empty());
    REQUIRE(note.find("/version") != std::string::npos);
}

TEST_CASE("an SGLang server-info reply gives the version and every top-level scalar arg, not nested stats") {
    // (No cuda_graph_config here, and internal_states holds only a last_* runtime stat.)
    const auto info = gitm::parse_server_info(
        R"({"version":"0.5.23","tp_size":8,"disable_custom_all_reduce":false,"attention_backend":"fa3",)"
        R"("cuda_graph_max_bs":null,"mem_fraction_static":0.9,"internal_states":[{"last_gen_throughput":12.5}],)"
        R"("speculative_config":{"k":1}})");
    REQUIRE(info.version == "0.5.23");
    REQUIRE(info.config.size() == 5);
    REQUIRE(info.config.at("tp_size") == "8");
    REQUIRE(info.config.at("disable_custom_all_reduce") == "false");
    REQUIRE(info.config.at("attention_backend") == "fa3");
    REQUIRE(info.config.at("cuda_graph_max_bs") == "null");
    REQUIRE(info.config.at("mem_fraction_static") == "0.9");
    REQUIRE(info.config.count("version") == 0);
    REQUIRE(info.config.count("internal_states") == 0);
    REQUIRE_THROWS(gitm::parse_server_info("not json"));
}

TEST_CASE("an engine config file keeps every top-level value, nested ones as JSON text") {
    const auto path = std::filesystem::temp_directory_path() / "gitm_engine_config_test.json";
    {
        std::ofstream out(path);
        out << R"({"vllm.parallel.tensor_parallel_size":8,"vllm.model.enforce_eager":false,"vllm.attention.backend":"FLASH_ATTN_MLA",)"
               R"("vllm.compilation.cudagraph_capture_sizes":[1,2,4]})";
    }
    const auto config = gitm::read_engine_config(path.string());
    REQUIRE(config.size() == 4);
    REQUIRE(config.at("vllm.parallel.tensor_parallel_size") == "8");
    REQUIRE(config.at("vllm.model.enforce_eager") == "false");
    REQUIRE(config.at("vllm.attention.backend") == "FLASH_ATTN_MLA");
    REQUIRE(config.at("vllm.compilation.cudagraph_capture_sizes") == "[1,2,4]");

    { std::ofstream(path) << "[1, 2]"; }
    REQUIRE_THROWS(gitm::read_engine_config(path.string()));
    { std::ofstream(path) << "not json"; }
    REQUIRE_THROWS(gitm::read_engine_config(path.string()));
    std::filesystem::remove(path);
    REQUIRE_THROWS(gitm::read_engine_config(path.string()));
}

TEST_CASE("the loop mode announces its host label, engine and URL as one JSON line") {
    const gitm::Attachment a{"http://localhost:8000/metrics", Engine::Vllm};
    REQUIRE(gitm::attach_announcement("h200-node", a) ==
            R"({"engine":"vllm","host_name":"h200-node","metrics_url":"http://localhost:8000/metrics"})");
}

TEST_CASE("SGLang's resolved config is kept: internal_states scalars that are new or differ, and cuda_graph_config") {
    const auto info = gitm::parse_server_info(
        R"({"version":"0.5.23","tp_size":8,"max_running_requests":null,"pp_max_micro_batch_size":null,)"
        R"("cuda_graph_config":{"decode":{"backend":"full","max_bs":512,"bs":[1,2,4]},"prefill":{"backend":"breakable","max_bs":8192}},)"
        R"("internal_states":[{"tp_size":8,"pp_max_micro_batch_size":2048,"effective_max_running_requests_per_dp":2048,)"
        R"("world_size":8,"last_gen_throughput":137.5,"memory_usage":{"weight":72.2}}]})");
    REQUIRE(info.config.at("internal.effective_max_running_requests_per_dp") == "2048");
    REQUIRE(info.config.at("internal.world_size") == "8");
    REQUIRE(info.config.at("internal.pp_max_micro_batch_size") == "2048");  // resolved from null
    REQUIRE(info.config.at("pp_max_micro_batch_size") == "null");          // the top-level arg is kept as is
    REQUIRE(info.config.count("internal.tp_size") == 0);                    // same as the top level
    REQUIRE(info.config.count("internal.last_gen_throughput") == 0);        // a runtime stat
    REQUIRE(info.config.count("internal.memory_usage") == 0);               // nested, and on /metrics already
    REQUIRE(info.config.at("cuda_graph_config.decode.backend") == "full");
    REQUIRE(info.config.at("cuda_graph_config.decode.max_bs") == "512");
    REQUIRE(info.config.at("cuda_graph_config.decode.bs") == "[1,2,4]");
    REQUIRE(info.config.at("cuda_graph_config.prefill.max_bs") == "8192");
}

TEST_CASE("job 809's real SGLang server info gives the resolved max running requests and CUDA-graph sizes") {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/sglang_server_info.json");  // SGLang 0.5.23
    REQUIRE(in);
    std::stringstream ss;
    ss << in.rdbuf();
    const auto info = gitm::parse_server_info(ss.str());
    REQUIRE(info.version == "0.5.23");
    REQUIRE(info.config.at("max_running_requests") == "null");
    REQUIRE(info.config.at("internal.effective_max_running_requests_per_dp") == "2048");
    REQUIRE(info.config.at("cuda_graph_config.decode.max_bs") == "512");
    REQUIRE(info.config.at("cuda_graph_config.prefill.backend") == "breakable");
    REQUIRE(info.config.count("internal.last_gen_throughput") == 0);
}
