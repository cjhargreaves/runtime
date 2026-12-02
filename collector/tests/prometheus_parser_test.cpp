#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <fstream>
#include <set>
#include <sstream>

#include "alias_table.h"
#include "prometheus_parser.h"

using gitm::parse_exposition;

TEST_CASE("a plain sample with no labels") {
    const auto r = parse_exposition("up 1\n");
    REQUIRE(r.samples.size() == 1);
    REQUIRE(r.samples[0].name == "up");
    REQUIRE(r.samples[0].labels.empty());
    REQUIRE(r.samples[0].value == 1.0);
}

TEST_CASE("labels are kept, including le and engine") {
    const auto r = parse_exposition("vllm:x_bucket{engine=\"1\",le=\"0.5\"} 7\n");
    REQUIRE(r.samples.size() == 1);
    REQUIRE(r.samples[0].labels.at("engine") == "1");
    REQUIRE(r.samples[0].labels.at("le") == "0.5");
}

TEST_CASE("comments and blank lines are ignored") {
    const auto r = parse_exposition("# HELP a b\n# TYPE a gauge\n\n  \na 2\n");
    REQUIRE(r.samples.size() == 1);
    REQUIRE(r.skipped == 0);
}

TEST_CASE("a label value may contain braces, spaces, escaped quotes and commas") {
    const auto r = parse_exposition("m{a=\"x } y\",b=\"q\\\"z\",c=\"1,2\"} 3\n");
    REQUIRE(r.samples.size() == 1);
    REQUIRE(r.samples[0].labels.at("a") == "x } y");
    REQUIRE(r.samples[0].labels.at("b") == "q\"z");
    REQUIRE(r.samples[0].labels.at("c") == "1,2");
    REQUIRE(r.samples[0].value == 3.0);
}

TEST_CASE("special float values and an optional timestamp") {
    const auto r = parse_exposition("a +Inf\nb -Inf\nc NaN\nd 1.5e+03 1700000000000\n");
    REQUIRE(r.samples.size() == 4);
    REQUIRE(std::isinf(r.samples[0].value));
    REQUIRE(r.samples[1].value < 0);
    REQUIRE(std::isnan(r.samples[2].value));
    REQUIRE(r.samples[3].value == 1500.0);
}

TEST_CASE("CRLF line endings and a trailing comma in labels") {
    const auto r = parse_exposition("a{x=\"1\",} 2\r\nb 3\r\n");
    REQUIRE(r.samples.size() == 2);
    REQUIRE(r.samples[0].labels.at("x") == "1");
}

TEST_CASE("malformed lines are skipped and counted, the rest still parse") {
    const auto r = parse_exposition("good 1\nno_value\nbad{x=1} 2\nunterminated{x=\"a} 3\nalso_good 4\n");
    REQUIRE(r.samples.size() == 2);
    REQUIRE(r.skipped == 3);
}

TEST_CASE("the vLLM sample parses fully and every sample resolves except the known extras") {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/vllm_metrics_sample.txt");
    REQUIRE(in);
    std::stringstream buf;
    buf << in.rdbuf();

    const auto parsed = parse_exposition(buf.str());
    REQUIRE(parsed.skipped == 0);

    const auto table = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    std::set<std::string> unmapped;
    std::size_t ttft_buckets_engine0 = 0;
    for (const auto& s : parsed.samples) {
        if (!table.resolve(s.name)) unmapped.insert(s.name);
        if (s.name == "vllm:time_to_first_token_seconds_bucket" && s.labels.at("engine") == "0") ++ttft_buckets_engine0;
    }
    // _created is prometheus_client bookkeeping, not a metric the design maps.
    REQUIRE(unmapped == std::set<std::string>{"python_gc_objects_collected_total", "vllm:prompt_tokens_created"});
    REQUIRE(ttft_buckets_engine0 == 4);
}

TEST_CASE("per-engine gauges stay separate series") {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/vllm_metrics_sample.txt");
    std::stringstream buf;
    buf << in.rdbuf();
    const auto parsed = parse_exposition(buf.str());

    std::map<std::string, double> kv;
    for (const auto& s : parsed.samples)
        if (s.name == "vllm:kv_cache_usage_perc") kv[s.labels.at("engine")] = s.value;
    REQUIRE(kv.size() == 2);
    REQUIRE(kv["0"] == 0.42);
    REQUIRE(kv["1"] == 0.37);
}

TEST_CASE("a real vLLM scrape parses cleanly and every alias entry matches something in it") {
    // Captured from a live vLLM 0.31.0 server (moonshotai/Kimi-K2.6, tensor parallel 8, on H200s; job 810, started
    // with the ceiling-run flags incl. --enable-mfu-metrics and --kv-cache-metrics) after a short mixed load, so
    // counters and histograms are non-zero and every family is present.
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/vllm_kimi_k26_live.txt");
    REQUIRE(in);
    std::stringstream buf;
    buf << in.rdbuf();

    const auto parsed = parse_exposition(buf.str());
    REQUIRE(parsed.skipped == 0);
    REQUIRE(parsed.samples.size() > 300);

    const auto table = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    std::set<std::size_t> matched;
    for (const auto& s : parsed.samples)
        if (const auto m = table.resolve(s.name)) matched.insert(m->entry_index);

    std::vector<std::string> missing;
    for (std::size_t i = 0; i < table.entries().size(); ++i)
        if (!matched.count(i)) missing.push_back(table.entries()[i].core_key);
    INFO("entries with no sample in the live scrape: " << missing.size());
    for (const auto& k : missing) INFO(k);
    REQUIRE(missing.empty());
}

TEST_CASE("a real SGLang scrape parses cleanly and every alias entry matches something in it") {
    // Captured from a live SGLang 0.5.23 server (moonshotai/Kimi-K2.6, TP 8, on H200s; job 809, started with
    // --enable-metrics --enable-mfu-metrics) after a short mixed load.
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/sglang_kimi_k26_live.txt");
    REQUIRE(in);
    std::stringstream buf;
    buf << in.rdbuf();

    const auto parsed = parse_exposition(buf.str());
    REQUIRE(parsed.skipped == 0);
    REQUIRE(parsed.samples.size() > 2000);

    const auto table = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "sglang_aliases.json");
    std::set<std::size_t> matched;
    for (const auto& s : parsed.samples)
        if (const auto m = table.resolve(s.name)) matched.insert(m->entry_index);

    std::vector<std::string> missing;
    for (std::size_t i = 0; i < table.entries().size(); ++i)
        if (!matched.count(i)) missing.push_back(table.entries()[i].core_key);
    INFO("entries with no sample in the live scrape: " << missing.size());
    for (const auto& k : missing) INFO(k);
    REQUIRE(missing.empty());
}
