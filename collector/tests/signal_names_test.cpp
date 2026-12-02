#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <vector>
#include <set>
#include <sstream>
#include <stdexcept>

#include "aggregator.h"
#include "engine_detect.h"
#include "alias_table.h"
#include "prometheus_parser.h"
#include "signal_names.h"

using namespace std::chrono_literals;
using gitm::AliasTable;
using gitm::SignalNames;

namespace {

const std::filesystem::path kData = COLLECTOR_DATA_DIR;

AliasTable aliases(const std::string& engine) { return AliasTable::load(kData / (engine + "_aliases.json")); }

std::filesystem::path write_temp(const std::string& name, const std::string& body) {
    const auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream(p) << body;
    return p;
}

// The keys of every row one scrape of a saved live page produces (its gauges), then a second scrape a
// window later (the closing batch: counter and histogram deltas), with the shipped dictionary.
std::set<std::string> stored_keys(const std::string& engine, const std::string& fixture) {
    const auto table = aliases(engine);
    const auto names = SignalNames::load(kData / "signal_names.json", table);
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/" + fixture);
    REQUIRE(in);
    std::stringstream ss;
    ss << in.rdbuf();
    const auto samples = gitm::parse_exposition(ss.str()).samples;
    gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
    std::set<std::string> keys;
    for (const auto& b : agg.on_scrape(samples, gitm::TimePoint{}))
        for (const auto& r : b.rows) keys.insert(r.key);
    for (const auto& b : agg.on_scrape(samples, gitm::TimePoint{} + 30s))
        for (const auto& r : b.rows) keys.insert(r.key);
    return keys;
}

}  // namespace

TEST_CASE("the shipped signal names load against both engines' alias tables") {
    const auto vllm = SignalNames::load(kData / "signal_names.json", aliases("vllm"));
    const auto sglang = SignalNames::load(kData / "signal_names.json", aliases("sglang"));
    REQUIRE(vllm.size() == 43);    // 18 shared one-to-one, 3 shared reshaped, 16 vLLM-only, 6 log rows
    REQUIRE(sglang.size() == 46);  // 18, 8 (preemptions, tokens by source, prefill/decode/inference time), 1 (uncached prompt tokens), 16, 3
    REQUIRE(vllm.stored_key("vllm.num_requests_running") == "gen_ai.server.requests.running");
    REQUIRE(sglang.stored_key("sglang.num_running_reqs") == "gen_ai.server.requests.running");
    REQUIRE(vllm.stored_key("vllm.e2e_request_latency") == "gen_ai.server.request.duration");
    REQUIRE(sglang.stored_key("sglang.time_to_first_token") == "gen_ai.server.time_to_first_token");
    REQUIRE(vllm.stored_key("gen_ai.server.time_to_first_token") == "gen_ai.server.time_to_first_token");  // unchanged
    REQUIRE(vllm.stored_key("vllm.num_preemptions") == "gen_ai.server.preemptions");  // vLLM only
    REQUIRE(sglang.stored_key("sglang.num_retracted_reqs") == "gen_ai.server.requests.retracted");  // SGLang only
}

TEST_CASE("every engine key in the shipped tables has a name, so none reaches the store under the engine's") {
    for (const std::string engine : {"vllm", "sglang"}) {
        INFO(engine);
        const auto table = aliases(engine);
        const auto log = gitm::EngineLogTable::load(kData / (engine + "_engine_log.json"));
        const auto names = SignalNames::load(kData / "signal_names.json", table, &log);
        REQUIRE(names.unnamed(table, &log).empty());
        REQUIRE(names.log_name(engine + ".step.prefill")->key == "gen_ai.server.step.prefill");
        REQUIRE(names.log_name(engine + ".step.decode")->key == "gen_ai.server.step.decode");
    }
    // An entry missing is reported.
    const auto table = aliases("vllm");
    const auto names = SignalNames::load(
        write_temp("gitm_signal_names_unnamed.json",
                   R"({"signals":[{"key":"a","shape":"gauge","unit":"x","vllm":"vllm.num_requests_running"}]})"),
        table);
    const auto missing = names.unnamed(table, nullptr);
    REQUIRE(missing.size() == table.entries().size() - 5);  // 4 vLLM core keys are OTel names already, 1 named
}

TEST_CASE("log sides are checked against the engine's log table") {
    const auto t = aliases("sglang");
    const auto log = gitm::EngineLogTable::load(kData / "sglang_engine_log.json");
    const auto load = [&](const std::string& side, const std::string& shape) {
        return SignalNames::load(write_temp("gitm_signal_names_log.json", R"({"signals":[{"key":"a","shape":")" + shape +
                                                                              R"(","unit":"x","sglang":)" + side + "}]}"),
                                 t, &log);
    };
    REQUIRE_THROWS_AS(load(R"({"rows":"sglang.requests","value":"num_retractions"})", "counter"), std::runtime_error);
    REQUIRE_THROWS_AS(load(R"({"rows":"sglang.request","value":"num_retraction"})", "counter"), std::runtime_error);
    REQUIRE_THROWS_AS(load(R"({"log":"sglang.requests"})", "log"), std::runtime_error);
    REQUIRE(load(R"({"rows":"sglang.request","value":"count"})", "counter").size() == 1);
    REQUIRE(load(R"({"log":"sglang.request","labels":{"rid":"gen_ai.response.id"}})", "log").size() == 1);
}

TEST_CASE("a bad signal-names file is a load error") {
    const auto t = aliases("vllm");
    const auto load = [&](const std::string& body) {
        return SignalNames::load(write_temp("gitm_signal_names_test.json", body), t);
    };
    // An engine key the alias table doesn't have.
    REQUIRE_THROWS_AS(load(R"({"signals":[{"key":"a","shape":"gauge","unit":"x","vllm":"vllm.nope"}]})"),
                      std::runtime_error);
    // A shape that differs from the alias table's.
    REQUIRE_THROWS_AS(
        load(R"({"signals":[{"key":"a","shape":"counter","unit":"x","vllm":"vllm.num_requests_running"}]})"),
        std::runtime_error);
    // A generic key listed twice.
    REQUIRE_THROWS_AS(load(R"({"signals":[{"key":"a","shape":"gauge","unit":"x","vllm":"vllm.num_requests_running"},)"
                           R"({"key":"a","shape":"gauge","unit":"x","vllm":"vllm.num_requests_waiting"}]})"),
                      std::runtime_error);
    REQUIRE_THROWS_AS(SignalNames::load("/nonexistent/signal_names.json", t), std::runtime_error);
    // An entry with no key for this engine is skipped, not an error.
    REQUIRE(load(R"({"signals":[{"key":"a","shape":"gauge","unit":"x","sglang":"sglang.num_running_reqs"}]})").size() ==
            0);
}

TEST_CASE("live vLLM and SGLang pages are stored under the same keys for the one-to-one signals") {
    const auto vllm = stored_keys("vllm", "vllm_kimi_k26_live.txt");      // vLLM 0.31.0, job 810
    const auto sglang = stored_keys("sglang", "sglang_kimi_k26_live.txt");  // SGLang 0.5.23, job 809
    for (const char* k : {"gen_ai.server.requests.running", "gen_ai.server.requests.waiting",
                          "gen_ai.server.kv_cache.usage", "gen_ai.client.token.usage", "gen_ai.server.request.count",
                          "gen_ai.server.time_to_first_token", "gen_ai.server.time_per_output_token",
                          "gen_ai.server.request.duration", "gen_ai.server.inter_token_latency",
                          "gen_ai.server.request.queue_time", "gen_ai.server.request.prompt_tokens",
                          "gen_ai.server.request.generation_tokens", "gen_ai.server.prompt_tokens.cached",
                          "gen_ai.server.estimated_flops_per_gpu", "gen_ai.server.estimated_read_bytes_per_gpu",
                          "gen_ai.server.estimated_write_bytes_per_gpu"}) {
        INFO(k);
        REQUIRE(vllm.count(k) == 1);
        REQUIRE(sglang.count(k) == 1);
    }
    // The engine keys they replace are gone.
    for (const char* k : {"vllm.num_requests_running", "vllm.e2e_request_latency", "vllm.kv_cache_usage_perc"})
        REQUIRE(vllm.count(k) == 0);
    for (const char* k : {"sglang.num_running_reqs", "sglang.time_to_first_token", "sglang.token_usage"})
        REQUIRE(sglang.count(k) == 0);
    // No key is stored under an engine's name; one-engine signals have their own shared-style keys.
    for (const auto& k : vllm)  // unmapped names keep the engine's, on purpose
        if (k.rfind("vllm.unmapped.", 0) != 0) REQUIRE(k.rfind("vllm.", 0) != 0);
    for (const auto& k : sglang)
        if (k.rfind("sglang.unmapped.", 0) != 0) REQUIRE(k.rfind("sglang.", 0) != 0);
    REQUIRE(vllm.count("gen_ai.server.preemptions") == 1);
    REQUIRE(sglang.count("gen_ai.server.requests.retracted") == 1);
    REQUIRE(vllm.count("http.server.response.count") == 1);
    REQUIRE(sglang.count("http.server.response.count") == 1);
    REQUIRE(sglang.count("gen_ai.server.request.arrivals") == 1);
}

namespace {

// Every row of two scrapes of a saved page, with the shipped dictionary and, optionally, server args.
std::vector<gitm::MetricRow> rows_of(const std::string& engine, const std::string& fixture,
                                     std::optional<std::map<std::string, std::string>> args = std::nullopt) {
    const auto table = aliases(engine);
    const auto names = SignalNames::load(kData / "signal_names.json", table);
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/" + fixture);
    REQUIRE(in);
    std::stringstream ss;
    ss << in.rdbuf();
    const auto samples = gitm::parse_exposition(ss.str()).samples;
    gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
    if (args) agg.set_engine_config(*args);
    std::vector<gitm::MetricRow> rows;
    for (const auto t : {0s, 30s})
        for (const auto& b : agg.on_scrape(samples, gitm::TimePoint{} + t))
            for (const auto& r : b.rows) rows.push_back(r);
    return rows;
}

std::vector<const gitm::MetricRow*> with_key(const std::vector<gitm::MetricRow>& rows, const std::string& key) {
    std::vector<const gitm::MetricRow*> out;
    for (const auto& r : rows)
        if (r.key == key) out.push_back(&r);
    return out;
}

}  // namespace

TEST_CASE("vLLM's cache info gives the KV capacity row and the shared block size and KV dtype") {
    const auto rows = rows_of("vllm", "vllm_kimi_k26_live.txt");  // job 810, no --engine-config
    const auto capacity = with_key(rows, "gen_ai.server.kv_cache.capacity");
    REQUIRE(capacity.size() == 1);  // the info row is seen once
    REQUIRE(capacity[0]->value == 782096);
    const auto args = with_key(rows, "gen_ai.server.args");
    REQUIRE(args.size() == 1);
    REQUIRE(args[0]->attributes.at("cache.block_size") == "16");
    REQUIRE(args[0]->attributes.at("cache.cache_dtype") == "auto");
    REQUIRE(with_key(rows, "vllm.server_args").empty());
}

TEST_CASE("vLLM's launch args are stored under the shared row and names, and its max length as a value row") {
    const auto rows = rows_of("vllm", "vllm_kimi_k26_live.txt",
                              std::map<std::string, std::string>{{"vllm.parallel.tensor_parallel_size", "8"},
                                                                 {"vllm.model.max_model_len", "65536"},
                                                                 {"vllm.compilation.mode", "3"}});
    const auto args = with_key(rows, "gen_ai.server.args");
    REQUIRE(args.size() == 1);  // one row: the launch args and the cache info together
    REQUIRE(args[0]->attributes.at("parallel.tensor_parallel_size") == "8");
    REQUIRE(args[0]->attributes.at("cache.block_size") == "16");
    REQUIRE(args[0]->attributes.at("compilation.mode") == "3");  // unpaired: the engine prefix dropped
    REQUIRE(args[0]->attributes.count("vllm.parallel.tensor_parallel_size") == 0);
    const auto length = with_key(rows, "gen_ai.server.context_length");
    REQUIRE(length.size() == 1);
    REQUIRE(length[0]->value == 65536);
}

TEST_CASE("SGLang's server args and capacity gauges are stored under the same shared keys and names") {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/sglang_server_info.json");  // job 809
    REQUIRE(in);
    std::stringstream ss;
    ss << in.rdbuf();
    const auto info = gitm::parse_server_info(ss.str());
    const auto rows = rows_of("sglang", "sglang_kimi_k26_live.txt", info.config);
    const auto args = with_key(rows, "gen_ai.server.args");
    REQUIRE(args.size() == 1);
    REQUIRE(args[0]->attributes.at("parallel.tensor_parallel_size") == "8");
    REQUIRE(args[0]->attributes.at("parallel.world_size") == "8");
    REQUIRE(args[0]->attributes.at("scheduler.max_num_seqs") == "2048");
    REQUIRE(args[0]->attributes.at("cache.block_size") == "1");
    REQUIRE(args[0]->attributes.at("scheduler.policy") == "fcfs");
    REQUIRE(args[0]->attributes.at("attention.backend") == "fa3");  // the engine's own value
    REQUIRE(args[0]->attributes.at("enable_mixed_chunk") == "false");  // unpaired: its engine name
    REQUIRE(args[0]->attributes.count("tp_size") == 0);
    REQUIRE(with_key(rows, "sglang.server_args").empty());
    REQUIRE(with_key(rows, "gen_ai.server.kv_cache.capacity").size() == 8);  // one per TP rank, stored once
    REQUIRE(with_key(rows, "gen_ai.server.kv_cache.capacity")[0]->value == 593800);
    REQUIRE(with_key(rows, "gen_ai.server.context_length").size() == 8);
    REQUIRE(with_key(rows, "sglang.max_total_num_tokens").empty());
}

TEST_CASE("an info side that names no info entry, or an args name listed twice, is a load error") {
    const auto t = aliases("vllm");
    const auto load = [&](const std::string& body) {
        return SignalNames::load(write_temp("gitm_signal_names_test2.json", body), t);
    };
    REQUIRE_THROWS_AS(load(R"({"signals":[{"key":"a","shape":"gauge_on_change","unit":"x",)"
                           R"("vllm":{"info":"vllm.num_requests_running","label":"x"}}]})"),
                      std::runtime_error);
    REQUIRE_THROWS_AS(load(R"({"signals":[],"args":[{"name":"a","vllm":"x"},{"name":"a","vllm":"y"}]})"),
                      std::runtime_error);
}

namespace {

// Every row of two scrapes (0 s, then 30 s, which closes the first window) with a test dictionary, plus any
// engine-log records fed in between.
std::vector<gitm::MetricRow> run_ops(const std::string& engine, const std::string& dictionary, const std::string& page0,
                                     const std::string& page1, const std::vector<gitm::LogRecord>& log = {}) {
    const auto table = aliases(engine);
    const auto names = SignalNames::load(write_temp("gitm_signal_ops_test.json", dictionary), table);
    gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
    std::vector<gitm::MetricRow> rows;
    const auto keep = [&](const std::vector<gitm::Batch>& bs) {
        for (const auto& b : bs)
            for (const auto& r : b.rows) rows.push_back(r);
    };
    keep(agg.on_scrape(gitm::parse_exposition(page0).samples, gitm::TimePoint{}));
    if (const auto b = agg.log_rows(log, gitm::TimePoint{} + 1s)) keep({*b});
    keep(agg.on_scrape(gitm::parse_exposition(page1).samples, gitm::TimePoint{} + 30s));
    return rows;
}

}  // namespace

TEST_CASE("ops: buckets dropped, values and bucket bounds scaled, bucket counts left alone") {
    const std::string dict =
        R"({"signals":[{"key":"p","shape":"histogram_sum_count","unit":"x",)"
        R"("vllm":{"core":"vllm.request_num_preemptions","drop_buckets":true}},)"
        R"({"key":"d","shape":"histogram","unit":"ms","vllm":{"core":"vllm.e2e_request_latency","scale":1000}},)"
        R"({"key":"r","shape":"gauge","unit":"x","vllm":{"core":"vllm.num_requests_running","scale":2}}]})";
    const auto page = [](int n) {
        const auto v = std::to_string(n);
        return "vllm:request_num_preemptions_bucket{le=\"1.0\"} " + v + "\nvllm:request_num_preemptions_sum " + v +
               "\nvllm:request_num_preemptions_count " + v + "\nvllm:e2e_request_latency_seconds_bucket{le=\"0.5\"} " +
               v + "\nvllm:e2e_request_latency_seconds_sum " + v + "\nvllm:e2e_request_latency_seconds_count " + v +
               "\nvllm:num_requests_running 3\n";
    };
    const auto rows = run_ops("vllm", dict, page(0), page(4));
    const auto p = with_key(rows, "p");
    REQUIRE(p.size() == 1);  // the sum/count row only
    REQUIRE(p[0]->value == 4);
    REQUIRE(p[0]->sample_count == 4);
    const auto d = with_key(rows, "d");
    REQUIRE(d.size() == 2);
    for (const auto* r : d) {
        if (r->attributes.count("le")) {
            REQUIRE(r->attributes.at("le") == "500");
            REQUIRE(r->value == 4);  // a count, unscaled
        } else {
            REQUIRE(r->value == 4000);
            REQUIRE(r->sample_count == 4);
        }
    }
    REQUIRE(with_key(rows, "r")[0]->value == 6);
}

TEST_CASE("ops: label values coarsened, labels summed over and renamed, matching rows added up") {
    const std::string dict =
        R"({"signals":[{"key":"h","shape":"counter","unit":"x","sglang":{"core":"sglang.http_responses",)"
        R"("coarsen":{"status_code":"status_class"},"labels":{"endpoint":"http.route","status_code":"http.response.status_code"}}},)"
        R"({"key":"u","shape":"gauge","unit":"x","sglang":{"core":"sglang.kv_used_tokens","sum_over":["tp_rank"]}}]})";
    const auto page = [](int n) {
        const auto v = std::to_string(n);
        return "sglang:http_responses_total{endpoint=\"/v1/chat\",status_code=\"200\"} " + v +
               "\nsglang:http_responses_total{endpoint=\"/v1/chat\",status_code=\"201\"} " + v +
               "\nsglang:http_responses_total{endpoint=\"/v1/chat\",status_code=\"500\"} 1" +
               "\nsglang:kv_used_tokens{tp_rank=\"0\"} 10\nsglang:kv_used_tokens{tp_rank=\"1\"} 5\n";
    };
    const auto rows = run_ops("sglang", dict, page(0), page(3));
    const auto h = with_key(rows, "h");
    REQUIRE(h.size() == 2);  // 2xx (200 and 201 added) and 5xx
    for (const auto* r : h) {
        REQUIRE(r->attributes.at("http.route") == "/v1/chat");
        REQUIRE(r->attributes.count("endpoint") == 0);
        REQUIRE(r->value == (r->attributes.at("http.response.status_code") == "2xx" ? 6 : 0));
    }
    const auto u = with_key(rows, "u");
    REQUIRE(u.size() == 2);  // one per scrape, ranks added
    REQUIRE(u[0]->value == 15);
    REQUIRE(u[0]->attributes.count("tp_rank") == 0);
}

TEST_CASE("ops: an engine-log field is summed per window into a counter or a sum/count") {
    const std::string dict =
        R"({"signals":[{"key":"c","shape":"counter","unit":"x","sglang":{"rows":"sglang.request","value":"num_retractions"}},)"
        R"({"key":"s","shape":"histogram_sum_count","unit":"x","sglang":{"rows":"sglang.request","value":"num_retractions"}},)"
        R"({"key":"e","shape":"counter","unit":"s","sglang":{"rows":"sglang.request","value":"value"}},)"
        R"({"key":"n","shape":"counter","unit":"requests","sglang":{"rows":"sglang.request","value":"count"}}]})";
    const std::string page = "sglang:num_running_reqs 0\n";
    const std::vector<gitm::LogRecord> log = {{"sglang.request", 1.5, {{"num_retractions", "2"}}},
                                              {"sglang.request", 0.5, {{"num_retractions", "1"}}},
                                              {"sglang.prefill_batch", 9, {{"num_retractions", "7"}}}};
    const auto rows = run_ops("sglang", dict, page, page, log);
    REQUIRE(with_key(rows, "c").size() == 1);
    REQUIRE(with_key(rows, "c")[0]->value == 3);
    REQUIRE(with_key(rows, "s")[0]->value == 3);
    REQUIRE(with_key(rows, "s")[0]->sample_count == 2);
    REQUIRE(with_key(rows, "e")[0]->value == 2);
    REQUIRE(with_key(rows, "n")[0]->value == 2);
    REQUIRE(with_key(rows, "sglang.request").size() == 2);  // the per-request rows are still stored
}

TEST_CASE("ops a key's shape can't take are load errors") {
    const auto t = aliases("sglang");
    const auto load = [&](const std::string& side, const std::string& shape) {
        return SignalNames::load(write_temp("gitm_signal_ops_bad.json", R"({"signals":[{"key":"a","shape":")" + shape +
                                                                            R"(","unit":"x","sglang":)" + side + "}]}"),
                                 t);
    };
    REQUIRE_THROWS_AS(load(R"({"core":"sglang.num_running_reqs","drop_buckets":true})", "histogram_sum_count"),
                      std::runtime_error);  // not a histogram
    REQUIRE_THROWS_AS(load(R"({"core":"sglang.http_responses","coarsen":{"status_code":"first_digit"}})", "counter"),
                      std::runtime_error);  // unknown coarsening
    REQUIRE_THROWS_AS(load(R"({"core":"sglang.context_len","sum_over":["tp_rank"]})", "gauge_on_change"),
                      std::runtime_error);  // an on-change value can't be summed
    REQUIRE_THROWS_AS(load(R"({"rows":"sglang.request","value":"e2e_latency"})", "gauge"), std::runtime_error);
    REQUIRE(load(R"({"core":"sglang.num_running_reqs","scale":2})", "gauge").size() == 1);
}

TEST_CASE("log rows are stored under shared-style keys, unmapped names under the engine's, with the shipped dictionary") {
    const auto table = aliases("vllm");
    const auto names = SignalNames::load(kData / "signal_names.json", table);
    gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
    const auto first = agg.on_scrape(gitm::parse_exposition("vllm:brand_new_metric 7\n").samples, gitm::TimePoint{});
    REQUIRE(first.size() == 1);
    REQUIRE(first[0].rows.size() == 1);
    REQUIRE(first[0].rows[0].key == "vllm.unmapped.brand_new_metric");  // the one engine-named key, on purpose
    const auto logged = agg.log_rows({{"vllm.step.prefill", 17.9, {{"context_tokens", "1"}, {"engine", "000"}}}},
                                     gitm::TimePoint{} + 1s);
    REQUIRE(logged);
    REQUIRE(logged->rows[0].key == "gen_ai.server.step.prefill");
    REQUIRE(logged->rows[0].attributes == std::map<std::string, std::string>{{"gen_ai.server.step.tokens", "1"},
                                                                             {"gen_ai.server.dp_rank", "000"}});
}

TEST_CASE("ops: keep stores only the listed label values, before the other ops") {
    const std::string dict =
        R"({"signals":[{"key":"a","shape":"counter","unit":"requests","sglang":{"core":"sglang.http_requests",)"
        R"("keep":{"endpoint":["/v1/chat/completions","/generate"]},"sum_over":["endpoint","method"]}}]})";
    const auto page = [](int n) {
        const auto v = std::to_string(n);
        return "sglang:http_requests_total{endpoint=\"/v1/chat/completions\",method=\"POST\"} " + v +
               "\nsglang:http_requests_total{endpoint=\"/generate\",method=\"POST\"} " + v +
               "\nsglang:http_requests_total{endpoint=\"/metrics\",method=\"GET\"} " + std::to_string(n * 10) + "\n";
    };
    const auto rows = run_ops("sglang", dict, page(0), page(3));
    const auto a = with_key(rows, "a");
    REQUIRE(a.size() == 1);  // the two kept routes added up; /metrics dropped
    REQUIRE(a[0]->value == 6);
    REQUIRE(a[0]->attributes.empty());
}

TEST_CASE("arrivals: vLLM's request rows and SGLang's generation routes are one counter") {
    const auto table = aliases("vllm");
    const auto log = gitm::EngineLogTable::load(kData / "vllm_engine_log.json");
    const auto names = SignalNames::load(kData / "signal_names.json", table, &log);
    gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
    const auto page = gitm::parse_exposition("vllm:num_requests_running 0\n").samples;
    agg.on_scrape(page, gitm::TimePoint{});
    agg.log_rows({{"vllm.request_received", 256, {{"request_id", "a"}}}, {"vllm.request_received", 64, {{"request_id", "b"}}}},
                 gitm::TimePoint{} + 1s);
    std::vector<gitm::MetricRow> rows;
    for (const auto& b : agg.on_scrape(page, gitm::TimePoint{} + 30s))
        for (const auto& r : b.rows) rows.push_back(r);
    const auto arrivals = with_key(rows, "gen_ai.server.request.arrivals");
    REQUIRE(arrivals.size() == 1);
    REQUIRE(arrivals[0]->value == 2);
}

TEST_CASE("ops: an engine-log field counted into histogram buckets, as Prometheus's, plus the sum/count row") {
    const std::string dict =
        R"({"signals":[{"key":"p","shape":"histogram","unit":"preemptions","sglang":{"rows":"sglang.request",)"
        R"("value":"num_retractions","buckets":["1.0","2.0","5.0","+Inf"]}}]})";
    const std::string page = "sglang:num_running_reqs 0\n";
    std::vector<gitm::LogRecord> log;
    for (const char* n : {"0", "0", "1", "3", "7"}) log.push_back({"sglang.request", 1, {{"num_retractions", n}}});
    const auto rows = run_ops("sglang", dict, page, page, log);
    std::map<std::string, double> buckets;
    const gitm::MetricRow* total = nullptr;
    for (const auto* r : with_key(rows, "p")) {
        if (r->attributes.count("le")) buckets[r->attributes.at("le")] = r->value;
        else total = r;
    }
    REQUIRE(buckets == std::map<std::string, double>{{"1.0", 3}, {"2.0", 3}, {"5.0", 4}, {"+Inf", 5}});
    REQUIRE(total);
    REQUIRE(total->value == 11);
    REQUIRE(total->sample_count == 5);

    const auto t = aliases("sglang");
    const auto load = [&](const std::string& buckets_json, const std::string& shape) {
        return SignalNames::load(write_temp("gitm_signal_buckets.json",
                                            R"({"signals":[{"key":"p","shape":")" + shape +
                                                R"(","unit":"x","sglang":{"rows":"sglang.request","value":"count",)" +
                                                buckets_json + "}}]}"),
                                 t);
    };
    REQUIRE_THROWS_AS(load(R"("buckets":["1.0","2.0"])", "histogram"), std::runtime_error);         // no +Inf
    REQUIRE_THROWS_AS(load(R"("buckets":["2.0","1.0","+Inf"])", "histogram"), std::runtime_error);  // not rising
    REQUIRE_THROWS_AS(load(R"("buckets":["1.0","+Inf"])", "counter"), std::runtime_error);          // not a histogram
    REQUIRE_THROWS_AS(load(R"("x":0)", "histogram"), std::runtime_error);                           // no buckets
}

TEST_CASE("prompt tokens by source: both engines' sources under one attribute, with shared values") {
    const auto vllm = rows_of("vllm", "vllm_kimi_k26_live.txt");
    const auto sglang = rows_of("sglang", "sglang_kimi_k26_live.txt");
    std::set<std::string> v, g;
    for (const auto* r : with_key(vllm, "gen_ai.server.prompt_tokens.by_source")) v.insert(r->attributes.at("gen_ai.token.source"));
    for (const auto* r : with_key(sglang, "gen_ai.server.prompt_tokens.by_source")) {
        g.insert(r->attributes.at("gen_ai.token.source"));
        REQUIRE(r->attributes.count("tp_rank") == 0);  // ranks added up
    }
    REQUIRE(v == std::set<std::string>{"computed", "device_cache_hit", "external_kv_transfer"});
    REQUIRE(g == std::set<std::string>{"computed", "device_cache_hit", "host_cache_hit", "storage_cache_hit"});
    REQUIRE(with_key(sglang, "gen_ai.server.prompt_tokens.by_source").size() == 4);  // one row per source
}

TEST_CASE("ops: values maps listed label values and leaves the rest") {
    const std::string dict =
        R"({"signals":[{"key":"t","shape":"counter","unit":"tokens","sglang":{"core":"sglang.prefill_effective_tokens",)"
        R"("values":{"mode":{"input":"computed"}},"labels":{"mode":"gen_ai.token.source"}}}]})";
    const auto page = [](int n) {
        const auto v = std::to_string(n);
        return "sglang:prefill_effective_tokens_total{mode=\"input\"} " + v +
               "\nsglang:prefill_effective_tokens_total{mode=\"device_hit\"} " + v + "\n";
    };
    std::set<std::string> sources;
    const auto rows = run_ops("sglang", dict, page(0), page(2));
    for (const auto* r : with_key(rows, "t")) sources.insert(r->attributes.at("gen_ai.token.source"));
    REQUIRE(sources == std::set<std::string>{"computed", "device_hit"});
}

TEST_CASE("engine attribute names are renamed on every stored row, and engine_type and pid dropped") {
    const auto vllm = rows_of("vllm", "vllm_kimi_k26_live.txt");
    const auto sglang = rows_of("sglang", "sglang_kimi_k26_live.txt");
    for (const auto& r : vllm) {
        if (r.key.rfind("vllm.unmapped.", 0) == 0 || r.key == "gen_ai.server.args") continue;
        for (const char* a : {"engine", "finished_reason"}) REQUIRE(r.attributes.count(a) == 0);
    }
    for (const auto& r : sglang) {
        if (r.key.rfind("sglang.unmapped.", 0) == 0 || r.key == "gen_ai.server.args") continue;
        for (const char* a : {"tp_rank", "pp_rank", "moe_ep_rank", "dp_rank", "engine_type", "pid", "is_streaming"}) {
            INFO(r.key << " " << a);
            REQUIRE(r.attributes.count(a) == 0);
        }
    }
    REQUIRE(with_key(vllm, "gen_ai.server.request.count")[0]->attributes.count("gen_ai.response.finish_reasons") == 1);
    REQUIRE(with_key(sglang, "gen_ai.server.request.count")[0]->attributes.count("gen_ai.request.stream") == 1);
    REQUIRE(with_key(sglang, "gen_ai.server.requests.running")[0]->attributes.count("gen_ai.server.tp_rank") == 1);

    // Log rows too: SGLang's request row gets the OTel names.
    const auto table = aliases("sglang");
    const auto names = SignalNames::load(kData / "signal_names.json", table);
    gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
    agg.on_scrape(gitm::parse_exposition("sglang:num_running_reqs 0\n").samples, gitm::TimePoint{});
    const auto b = agg.log_rows({{"sglang.request", 1.5, {{"rid", "x"}, {"prompt_tokens", "7"}, {"completion_tokens", "3"},
                                                           {"finish_reason", "length"}, {"num_retractions", "0"}}}},
                                gitm::TimePoint{} + 1s);
    REQUIRE(b);
    const auto& a = b->rows[0].attributes;
    REQUIRE(a == std::map<std::string, std::string>{{"gen_ai.response.id", "x"}, {"gen_ai.usage.input_tokens", "7"},
                                                    {"gen_ai.usage.output_tokens", "3"},
                                                    {"gen_ai.response.finish_reasons", "length"}, {"num_retractions", "0"}});
}

TEST_CASE("both engines' step rows land on the same per-phase keys with the same attribute names") {
    const auto run = [](const std::string& engine, const gitm::LogRecord& record) {
        const auto table = aliases(engine);
        const auto names = SignalNames::load(kData / "signal_names.json", table);
        gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
        agg.on_scrape({}, gitm::TimePoint{});
        return agg.log_rows({record}, gitm::TimePoint{} + 1s)->rows[0];
    };
    const auto v = run("vllm", {"vllm.step.decode", 8.1,
                                {{"engine", "000"}, {"iteration", "7"}, {"generation_requests", "6"},
                                 {"generation_tokens", "6"}, {"kv_cache_usage", "0.031"}, {"mixed", "false"}}});
    const auto s = run("sglang", gitm::LogRecord{"sglang.step.decode", std::nan(""),
                                                 {{"rank", "TP0"}, {"running_req", "6"}, {"decode_tokens", "6"},
                                                  {"token_usage", "0.03"}, {"queue_req", "0"}}});
    REQUIRE(v.key == "gen_ai.server.step.decode");
    REQUIRE(s.key == "gen_ai.server.step.decode");
    REQUIRE(v.value == 8.1);
    REQUIRE(std::isnan(s.value));  // SGLang has no step time
    for (const char* a : {"gen_ai.server.step.tokens", "gen_ai.server.step.requests", "gen_ai.server.kv_cache.usage"}) {
        INFO(a);
        REQUIRE(v.attributes.count(a) == 1);
        REQUIRE(s.attributes.count(a) == 1);
    }
    REQUIRE(v.attributes.at("gen_ai.server.step.index") == "7");
    REQUIRE(v.attributes.at("gen_ai.server.dp_rank") == "000");
    REQUIRE(s.attributes.at("gen_ai.server.tp_rank") == "TP0");
    REQUIRE(s.attributes.at("queue_req") == "0");  // SGLang-only fields keep their names
}

TEST_CASE("only allowed server args are stored: credentials from the engine or the launch file never are") {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/sglang_server_info.json");  // job 809
    REQUIRE(in);
    std::stringstream ss;
    ss << in.rdbuf();
    auto info = gitm::parse_server_info(ss.str());
    info.config["api_key"] = "sk-sglang-secret";
    info.config["admin_api_key"] = "sk-admin-secret";
    info.config["ssl_keyfile_password"] = "pw-secret";
    const auto sglang = rows_of("sglang", "sglang_kimi_k26_live.txt", info.config);
    const auto vllm = rows_of("vllm", "vllm_kimi_k26_live.txt",
                              std::map<std::string, std::string>{{"vllm.parallel.tensor_parallel_size", "8"},
                                                                 {"vllm.model.hf_token", "hf_secret"},
                                                                 {"vllm.static_config.hidden_size", "7168"}});
    for (const auto* rows : {&sglang, &vllm})
        for (const auto& r : *rows)
            for (const auto& [k, v] : r.attributes) {
                INFO(r.key << " " << k);
                REQUIRE(v.find("secret") == std::string::npos);
            }
    const auto s = with_key(sglang, "gen_ai.server.args")[0]->attributes;
    for (const char* k : {"api_key", "admin_api_key", "ssl_keyfile_password", "host", "watermark_key"})
        REQUIRE(s.count(k) == 0);
    REQUIRE(s.at("parallel.tensor_parallel_size") == "8");      // allowed and shared
    REQUIRE(s.at("cuda_graph_config.decode.max_bs") == "512");  // allowed by prefix
    const auto v = with_key(vllm, "gen_ai.server.args")[0]->attributes;
    REQUIRE(v.count("model.hf_token") == 0);
    REQUIRE(v.at("static_config.hidden_size") == "7168");

    // The config is stored again after a restart, still filtered.
    const auto table = aliases("sglang");
    const auto names = SignalNames::load(kData / "signal_names.json", table);
    gitm::WindowAggregator agg(table, "host", 30s, 1s, nullptr, &names);
    agg.set_engine_config({{"tp_size", "4"}, {"api_key", "sk-secret"}});
    std::vector<gitm::MetricRow> rows;
    for (const auto& b : agg.on_scrape({}, gitm::TimePoint{}))
        for (const auto& r : b.rows) rows.push_back(r);
    const auto restarted = with_key(rows, "gen_ai.server.args");
    REQUIRE(restarted.size() == 1);
    REQUIRE(restarted[0]->attributes == std::map<std::string, std::string>{{"parallel.tensor_parallel_size", "4"}});
}

TEST_CASE("a shared server arg that allowed_args doesn't allow is a load error") {
    const auto t = aliases("sglang");
    REQUIRE_THROWS_AS(SignalNames::load(write_temp("gitm_signal_allowed.json",
                                                   R"({"signals":[],"allowed_args":{"sglang":["dp_size"]},)"
                                                   R"("args":[{"name":"parallel.tensor_parallel_size","sglang":"tp_size"}]})"),
                                        t),
                      std::runtime_error);
}

TEST_CASE("a rollback A -> B -> A stores A's cache config again, so the latest capacity and args are A's") {
    const auto table = aliases("vllm");
    const auto names = SignalNames::load(kData / "signal_names.json", table);
    gitm::WindowAggregator agg(table, "host", 120s, 1s, nullptr, &names);
    const auto page = [](int start, int block, const char* dtype, int capacity) {
        return gitm::parse_exposition(
                   "process_start_time_seconds " + std::to_string(start) + "\n" +
                   "vllm:cache_config_info{block_size=\"" + std::to_string(block) + "\",cache_dtype=\"" + dtype +
                   "\",engine=\"0\",kv_cache_size_tokens=\"" + std::to_string(capacity) + "\"} 1\n")
            .samples;
    };
    // Each scrape's rows; the capacity and args are read from the newest ones that carry them.
    std::vector<gitm::MetricRow> rows;
    int tick = 0;
    for (const auto& samples : {page(1000, 16, "auto", 1000), page(2000, 32, "fp8", 2000), page(3000, 16, "auto", 1000)})
        for (const auto& b : agg.on_scrape(samples, gitm::TimePoint{} + std::chrono::seconds(tick++)))
            for (const auto& r : b.rows) rows.push_back(r);

    const auto capacity = with_key(rows, "gen_ai.server.kv_cache.capacity");
    REQUIRE(capacity.size() == 3);  // one per engine start, the third equal to the first
    REQUIRE(capacity.back()->value == 1000);
    const auto args = with_key(rows, "gen_ai.server.args");
    REQUIRE(args.size() == 3);
    REQUIRE(args.back()->attributes.at("cache.block_size") == "16");
    REQUIRE(args.back()->attributes.at("cache.cache_dtype") == "auto");
    REQUIRE(args[1]->attributes.at("cache.block_size") == "32");  // B's in between
}
