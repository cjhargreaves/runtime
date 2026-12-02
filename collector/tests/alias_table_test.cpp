#include <catch2/catch_test_macros.hpp>

#include <set>

#include "alias_table.h"

using gitm::AliasTable;
using gitm::Component;
using gitm::Shape;

static AliasTable load() {
    return AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
}

TEST_CASE("the shipped table has the 34 entries from the design note") {
    const auto t = load();
    REQUIRE(t.entries().size() == 34);

    std::set<std::string> keys;
    for (const auto& e : t.entries()) keys.insert(e.core_key);
    REQUIRE(keys.size() == 34);
}

TEST_CASE("both the colon and underscore prefixes resolve") {
    const auto t = load();
    const auto colon = t.resolve("vllm:num_requests_running");
    const auto under = t.resolve("vllm_num_requests_running");
    REQUIRE(colon.has_value());
    REQUIRE(under.has_value());
    REQUIRE(colon->entry_index == under->entry_index);
    REQUIRE(t.entries()[colon->entry_index].core_key == "vllm.num_requests_running");
}

TEST_CASE("an older spelling resolves to the same core key as the new one") {
    const auto t = load();
    const auto old_name = t.resolve("vllm:gpu_cache_usage_perc");
    const auto new_name = t.resolve("vllm:kv_cache_usage_perc");
    REQUIRE(old_name.has_value());
    REQUIRE(new_name.has_value());
    REQUIRE(old_name->entry_index == new_name->entry_index);
}

TEST_CASE("histogram components resolve by suffix") {
    const auto t = load();
    const auto bucket = t.resolve("vllm:time_to_first_token_seconds_bucket");
    const auto sum = t.resolve("vllm:time_to_first_token_seconds_sum");
    const auto count = t.resolve("vllm:time_to_first_token_seconds_count");
    REQUIRE(bucket.has_value());
    REQUIRE(bucket->component == Component::Bucket);
    REQUIRE(sum->component == Component::Sum);
    REQUIRE(count->component == Component::Count);
    REQUIRE(t.entries()[bucket->entry_index].shape == Shape::Histogram);
}

TEST_CASE("sum/count histograms still recognize their bucket lines") {
    // Recognized so they are not reported as unmapped; the writer drops them by shape.
    const auto t = load();
    const auto bucket = t.resolve("vllm:request_prefill_time_seconds_bucket");
    REQUIRE(bucket.has_value());
    REQUIRE(bucket->component == Component::Bucket);
    REQUIRE(t.entries()[bucket->entry_index].shape == Shape::HistogramSumCount);
    REQUIRE(t.resolve("vllm:request_prefill_time_seconds_sum").has_value());
}

TEST_CASE("token usage carries its token_type attribute") {
    const auto t = load();
    const auto prompt = t.resolve("vllm:prompt_tokens_total");
    const auto gen = t.resolve("vllm:generation_tokens_total");
    REQUIRE(prompt.has_value());
    REQUIRE(gen.has_value());
    REQUIRE(prompt->entry_index == gen->entry_index);
    REQUIRE(prompt->attributes.at("token_type") == "prompt");
    REQUIRE(gen->attributes.at("token_type") == "generation");
}

TEST_CASE("an unknown family does not resolve") {
    const auto t = load();
    REQUIRE_FALSE(t.resolve("vllm:something_new_in_a_future_release").has_value());
}

TEST_CASE("a missing file throws") {
    REQUIRE_THROWS(AliasTable::load("/nonexistent/aliases.json"));
}

TEST_CASE("the shipped table names its engine") {
    REQUIRE(gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json").engine() == "vllm");
}

TEST_CASE("an unprefixed entry resolves its bare name only, and gauge_on_change loads") {
    const auto t = load();
    const auto start = t.resolve("process_start_time_seconds");
    REQUIRE(start.has_value());
    REQUIRE(t.entries()[start->entry_index].core_key == "vllm.process_start_time");
    REQUIRE(t.entries()[start->entry_index].shape == Shape::GaugeOnChange);
    REQUIRE(t.entries()[start->entry_index].unprefixed);
    REQUIRE_FALSE(t.resolve("vllm:process_start_time_seconds").has_value());
    REQUIRE(t.resolve("http_requests_total").has_value());
    REQUIRE(t.resolve("process_cpu_seconds_total").has_value());
    REQUIRE_FALSE(t.resolve("python_gc_objects_collected_total").has_value());  // not ours

    // Prefixed entries are unchanged: their bare name still resolves to nothing.
    REQUIRE_FALSE(t.resolve("num_requests_running").has_value());
}
