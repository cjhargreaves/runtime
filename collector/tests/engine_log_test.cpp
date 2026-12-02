#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include "engine_log.h"

using Catch::Matchers::WithinAbs;
using gitm::EngineLogParser;
using gitm::EngineLogTable;
using gitm::LogRecord;

namespace {

EngineLogTable shipped() {
    return EngineLogTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_engine_log.json");
}

// The lines of a real vLLM 0.31.0 log (job 791: Kimi-K2.6, TP 8, one 64-token request), parsed.
std::vector<LogRecord> parse_fixture(EngineLogParser& parser) {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/vllm_engine_log.txt");
    REQUIRE(in);
    std::vector<LogRecord> out;
    for (std::string line; std::getline(in, line);) parser.parse(line, out);
    return out;
}

std::vector<const LogRecord*> with_key(const std::vector<LogRecord>& records, const std::string& key) {
    std::vector<const LogRecord*> out;
    for (const auto& r : records)
        if (r.key == key) out.push_back(&r);
    return out;
}

std::filesystem::path write_temp(const std::string& name, const std::string& body) {
    const auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream(p) << body;
    return p;
}

}  // namespace

TEST_CASE("every engine step in a real vLLM log becomes a row per phase, with its counts and time") {
    const auto t = shipped();
    EngineLogParser parser(t);
    const auto records = parse_fixture(parser);

    // Step 0 is the prompt: one prefill row. The other 63 each decode one token: one decode row each.
    const auto prefill = with_key(records, "vllm.step.prefill");
    const auto decode = with_key(records, "vllm.step.decode");
    REQUIRE(prefill.size() == 1);
    REQUIRE(decode.size() == 63);
    REQUIRE_THAT(prefill[0]->value, WithinAbs(17.93, 1e-9));
    REQUIRE(prefill[0]->attributes.at("iteration") == "0");
    REQUIRE(prefill[0]->attributes.at("context_requests") == "1");
    REQUIRE(prefill[0]->attributes.at("context_tokens") == "1");
    REQUIRE(prefill[0]->attributes.count("generation_tokens") == 0);  // the decode row's field
    REQUIRE(prefill[0]->attributes.at("engine") == "000");
    REQUIRE(prefill[0]->attributes.at("kv_cache_usage") == "0");  // 0.0 percent, as a fraction
    REQUIRE(prefill[0]->attributes.at("mixed") == "false");
    for (std::size_t i = 0; i < decode.size(); ++i) {
        REQUIRE(decode[i]->attributes.at("iteration") == std::to_string(i + 1));
        REQUIRE(decode[i]->attributes.at("generation_tokens") == "1");
    }
    double total = prefill[0]->value;
    for (const auto* r : decode) total += r->value;
    REQUIRE_THAT(total, WithinAbs(521.96, 1e-6));

    REQUIRE(parser.unparsed() == 0);
    REQUIRE(parser.missed() == 0);
}

TEST_CASE("the CUDA-graph table rows become dispatch rows, and its config lines are ignored") {
    const auto t = shipped();
    EngineLogParser parser(t);
    const auto records = parse_fixture(parser);
    const auto rows = with_key(records, "vllm.cudagraph_dispatch");
    REQUIRE(rows.size() == 2);
    REQUIRE(rows[0]->attributes.at("runtime_mode") == "FULL");
    REQUIRE(rows[0]->value == 63);
    REQUIRE(rows[0]->attributes.at("unpadded_tokens") == "1");
    REQUIRE(rows[0]->attributes.at("padded_tokens") == "1");
    REQUIRE(rows[0]->attributes.at("num_paddings") == "0");
    REQUIRE(rows[1]->attributes.at("runtime_mode") == "PIECEWISE");
    REQUIRE(rows[1]->value == 1);
}

TEST_CASE("the MFU line becomes one TF/s and one GB/s row") {
    const auto t = shipped();
    EngineLogParser parser(t);
    const auto records = parse_fixture(parser);
    const auto tflops = with_key(records, "vllm.mfu.tflops_per_device");
    const auto gbytes = with_key(records, "vllm.mfu.gbytes_per_device");
    REQUIRE(tflops.size() == 1);
    REQUIRE(gbytes.size() == 1);
    REQUIRE_THAT(tflops[0]->value, WithinAbs(0.1, 1e-9));
    REQUIRE_THAT(gbytes[0]->value, WithinAbs(14.3, 1e-9));
    REQUIRE(tflops[0]->attributes.at("engine") == "000");
}

TEST_CASE("a mixed step is a prefill and a decode row, both with the step time; an idle step makes none") {
    const auto t = shipped();
    EngineLogParser parser(t);
    std::vector<LogRecord> out;
    parser.parse("INFO [loggers.py:191] Engine 000: Iteration(5): 2 context requests, 300 context tokens, 6 generation "
                 "requests, 6 generation tokens, iteration elapsed time: 21.50 ms, GPU KV cache usage: 3.1%",
                 out);
    parser.parse("INFO [loggers.py:191] Engine 000: Iteration(6): 0 context requests, 0 context tokens, 0 generation "
                 "requests, 0 generation tokens, iteration elapsed time: 0.40 ms, GPU KV cache usage: 3.1%",
                 out);
    REQUIRE(out.size() == 2);  // step 5 only
    REQUIRE(out[0].key == "vllm.step.prefill");
    REQUIRE(out[0].attributes.at("context_tokens") == "300");
    REQUIRE(out[1].key == "vllm.step.decode");
    REQUIRE(out[1].attributes.at("generation_tokens") == "6");
    for (const auto& r : out) {
        REQUIRE(r.value == 21.5);
        REQUIRE(r.attributes.at("mixed") == "true");
        REQUIRE_THAT(std::stod(r.attributes.at("kv_cache_usage")), WithinAbs(0.031, 1e-12));
    }
}

TEST_CASE("a step line in a format the table does not know is counted, not stored") {
    const auto t = shipped();
    EngineLogParser parser(t);
    std::vector<LogRecord> out;
    parser.parse("INFO Engine 000: Iteration(0): 1 context requests, iteration elapsed time: 2 ms", out);
    parser.parse("INFO [launcher.py:69] Route: /metrics, Methods: GET", out);  // not ours at all
    REQUIRE(out.empty());
    REQUIRE(parser.unparsed() == 1);
}

TEST_CASE("steps the log skipped are counted as missed, and an engine restart is not a gap") {
    const auto t = shipped();
    EngineLogParser parser(t);
    std::vector<LogRecord> out;
    const auto step = [&](int i) {
        parser.parse("Engine 000: Iteration(" + std::to_string(i) +
                         "): 0 context requests, 0 context tokens, 1 generation requests, 1 generation tokens, "
                         "iteration elapsed time: 8.00 ms, GPU KV cache usage: 0.0%",
                     out);
    };
    step(0);
    step(1);
    step(4);  // 2 and 3 never appeared
    REQUIRE(parser.missed() == 2);
    step(0);  // the engine restarted and counts from 0 again
    step(1);
    REQUIRE(parser.missed() == 2);
    REQUIRE(out.size() == 5);
}

TEST_CASE("a bad line table is a load error, not a silent miss") {
    const auto load = [](const std::string& body) {
        return EngineLogTable::load(write_temp("gitm_engine_log_test.json", body));
    };
    // Two regex groups, one field.
    REQUIRE_THROWS_AS(load(R"j({"engine":"vllm","lines":[{"name":"a","contains":"x","regex":"(\\d+) (\\d+)",)j"
                           R"j("fields":["n"],"rows":[{"key":"k","value":"n"}]}]})j"),
                      std::runtime_error);
    // A row whose value names no field.
    REQUIRE_THROWS_AS(load(R"j({"engine":"vllm","lines":[{"name":"a","contains":"x","regex":"(\\d+)",)j"
                           R"j("fields":["n"],"rows":[{"key":"k","value":"m"}]}]})j"),
                      std::runtime_error);
    // A line that makes no rows.
    REQUIRE_THROWS_AS(load(R"j({"engine":"vllm","lines":[{"name":"a","contains":"x","regex":"(\\d+)",)j"
                           R"j("fields":["n"],"rows":[]}]})j"),
                      std::runtime_error);
    REQUIRE_THROWS_AS(EngineLogTable::load("/nonexistent/vllm_engine_log.json"), std::runtime_error);
}

TEST_CASE("SGLang's prefill and decode batch lines become one step row each, with no time") {
    const auto t = EngineLogTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "sglang_engine_log.json");
    REQUIRE(t.engine() == "sglang");
    EngineLogParser parser(t);
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/sglang_engine_log.txt");  // SGLang 0.5.23, job 420
    REQUIRE(in);
    std::vector<LogRecord> records;
    for (std::string line; std::getline(in, line);) parser.parse(line, records);

    const auto prefill = with_key(records, "sglang.step.prefill");
    REQUIRE(prefill.size() == 16);
    REQUIRE(std::isnan(prefill[0]->value));  // SGLang logs no step time
    REQUIRE(prefill[0]->attributes.at("new_token") == "378");  // new prompt tokens in the batch
    REQUIRE(prefill[0]->attributes.at("rank") == "TP0");
    REQUIRE(prefill[0]->attributes.at("new_seq") == "1");
    REQUIRE(prefill[0]->attributes.at("cached_token") == "0");
    REQUIRE(prefill[0]->attributes.at("cuda_graph") == "True");
    REQUIRE(prefill[0]->attributes.count("phase") == 0);  // the key says the phase
    double new_tokens = 0;
    for (const auto* r : prefill) new_tokens += std::stod(r->attributes.at("new_token"));
    REQUIRE(new_tokens == 11702);

    const auto decode = with_key(records, "sglang.step.decode");
    REQUIRE(decode.size() == 3);
    REQUIRE(std::isnan(decode[0]->value));
    REQUIRE(decode[0]->attributes.at("running_req") == "7");
    REQUIRE(decode[0]->attributes.at("decode_tokens") == "7");  // one token per running request
    REQUIRE(decode[0]->attributes.at("token") == "6191");
    REQUIRE(decode[1]->attributes.at("running_req") == "15");
    REQUIRE(decode[2]->attributes.at("running_req") == "24");
    REQUIRE(records.size() == 19);
    REQUIRE(parser.unparsed() == 0);
}

TEST_CASE("each finished SGLang request is one row with its latencies, and health checks are skipped") {
    const auto t = EngineLogTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "sglang_engine_log.json");
    EngineLogParser parser(t);
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/sglang_request_log.txt");  // SGLang 0.5.23, job 809
    REQUIRE(in);
    std::vector<LogRecord> records;
    for (std::string line; std::getline(in, line);) parser.parse(line, records);

    // A health check, a received line and a ReqTimeStats line make no rows; three finished requests do.
    const auto reqs = with_key(records, "sglang.request");
    REQUIRE(reqs.size() == 3);
    REQUIRE(records.size() == 3);
    REQUIRE_THAT(reqs[0]->value, WithinAbs(8.418055155314505, 1e-12));  // e2e latency, s
    REQUIRE(reqs[0]->attributes.at("rid") == "bbf65b56243e44509f13092a80af8d96");
    REQUIRE(reqs[0]->attributes.at("finish_reason") == "length");
    REQUIRE(reqs[0]->attributes.at("prompt_tokens") == "758");
    REQUIRE(reqs[0]->attributes.at("completion_tokens") == "256");
    REQUIRE(reqs[0]->attributes.at("cached_tokens") == "3");
    REQUIRE(reqs[0]->attributes.at("num_retractions") == "0");
    REQUIRE(reqs[0]->attributes.at("first_token_latency") == "0.0796097838319838");
    REQUIRE(reqs[0]->attributes.at("queue_time") == "0.000506359152495861");
    REQUIRE(reqs[0]->attributes.at("request_received_ts") == "1795217737.6716933");
    REQUIRE(reqs[1]->attributes.at("cached_tokens") == "4");
    // Derived: prefill = prefill finished - forward entry, decode = finished - prefill finished, inference = both.
    REQUIRE_THAT(std::stod(reqs[0]->attributes.at("prefill_time")), WithinAbs(0.074524, 1e-5));
    REQUIRE_THAT(std::stod(reqs[0]->attributes.at("decode_time")), WithinAbs(8.3384456, 1e-5));
    REQUIRE_THAT(std::stod(reqs[0]->attributes.at("inference_time")), WithinAbs(8.4129696, 1e-5));
    REQUIRE(parser.unparsed() == 0);
}

TEST_CASE("a derived field from an unknown field is a load error") {
    const auto p = std::filesystem::temp_directory_path() / "gitm_engine_log_derive.json";
    std::ofstream(p) << R"j({"engine":"x","lines":[{"name":"a","contains":"a","regex":"a([0-9]+)","fields":["n"],)j"
                        R"j("derive":[{"name":"d","from":"n","minus":"m"}],"rows":[{"key":"x.a","value":"d"}]}]})j";
    REQUIRE_THROWS_AS(EngineLogTable::load(p), std::runtime_error);
}

TEST_CASE("each request vLLM receives is one row, for arrivals per window") {
    const auto t = shipped();
    EngineLogParser parser(t);
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/vllm_request_log.txt");  // vLLM 0.31.0, job 811
    REQUIRE(in);
    std::vector<LogRecord> records;
    for (std::string line; std::getline(in, line);) parser.parse(line, records);

    // Three "Received request" lines; the "Added request" lines and the log-level notice make no rows.
    const auto received = with_key(records, "vllm.request_received");
    REQUIRE(received.size() == 3);
    REQUIRE(records.size() == 3);
    REQUIRE(received[0]->attributes.at("request_id") == "chatcmpl-967d95d3e37dc3f2");
    REQUIRE(received[0]->attributes.at("n") == "1");
    REQUIRE(received[0]->value == 256);  // max_tokens
    REQUIRE(parser.unparsed() == 0);
}
