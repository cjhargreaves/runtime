// Hidden by default (the "." tag). Run with:  collector_tests "[.bench]"
// Measures the CPU work of one scrape tick: parse the exposition text, resolve every
// sample, and build rows. The fetch and the database are not in this number.
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include <fstream>
#include <sstream>

#include "aggregator.h"
#include "alias_table.h"
#include "prometheus_parser.h"

namespace {

std::string fixture(const char* name = "vllm_metrics_sample.txt") {
    std::ifstream in(std::string(COLLECTOR_TEST_DIR) + "/fixtures/" + name);
    std::stringstream buf;
    buf << in.rdbuf();
    return buf.str();
}

}  // namespace

TEST_CASE("per-tick CPU cost on the sample exposition", "[.bench]") {
    const auto table = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    const auto text = fixture();
    const auto lines = std::count(text.begin(), text.end(), '\n');
    WARN("fixture is " << lines << " lines, " << text.size() << " bytes");

    BENCHMARK("parse") { return gitm::parse_exposition(text).samples.size(); };

    gitm::WindowAggregator agg(table, "bench", std::chrono::seconds(120));
    gitm::TimePoint now{};
    BENCHMARK("parse + aggregate (gauge tick)") {
        now += std::chrono::seconds(1);
        const auto parsed = gitm::parse_exposition(text);
        return agg.on_scrape(parsed.samples, now).size();
    };
}

TEST_CASE("per-tick CPU cost on a real Kimi-K2.6 scrape", "[.bench]") {
    const auto table = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    const auto text = fixture("vllm_kimi_k26_live.txt");
    const auto lines = std::count(text.begin(), text.end(), '\n');
    WARN("fixture is " << lines << " lines, " << text.size() << " bytes");

    BENCHMARK("parse") { return gitm::parse_exposition(text).samples.size(); };

    gitm::WindowAggregator agg(table, "bench", std::chrono::seconds(120));
    gitm::TimePoint now{};
    const auto parsed = gitm::parse_exposition(text);
    BENCHMARK("aggregate only (gauge tick)") {
        now += std::chrono::seconds(1);
        return agg.on_scrape(parsed.samples, now).size();
    };
}
