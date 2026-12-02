#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <sstream>

#include "aggregator.h"
#include "alias_table.h"
#include "prometheus_parser.h"

using namespace std::chrono_literals;
using gitm::AliasTable;
using gitm::Batch;
using gitm::MetricRow;
using gitm::TimePoint;
using gitm::WindowAggregator;

namespace {

AliasTable table() {
    return AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
}

struct V {
    double prompt = 100, stop = 10;
    double b01 = 1, binf = 10, tsum = 5, tcount = 10;
    double prefill_sum = 20, prefill_count = 10;
    double kv0 = 0.4, kv1 = 0.3;
};

std::string text(const V& v) {
    std::ostringstream o;
    o << "vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} " << v.kv0 << "\n"
      << "vllm:kv_cache_usage_perc{engine=\"1\",model_name=\"m\"} " << v.kv1 << "\n"
      << "vllm:prompt_tokens_total{engine=\"0\",model_name=\"m\"} " << v.prompt << "\n"
      << "vllm:prompt_tokens_created{engine=\"0\",model_name=\"m\"} 1.7e+09\n"
      << "vllm:request_success_total{engine=\"0\",finished_reason=\"stop\",model_name=\"m\"} " << v.stop << "\n"
      << "vllm:time_to_first_token_seconds_bucket{engine=\"0\",le=\"0.1\",model_name=\"m\"} " << v.b01 << "\n"
      << "vllm:time_to_first_token_seconds_bucket{engine=\"0\",le=\"+Inf\",model_name=\"m\"} " << v.binf << "\n"
      << "vllm:time_to_first_token_seconds_sum{engine=\"0\",model_name=\"m\"} " << v.tsum << "\n"
      << "vllm:time_to_first_token_seconds_count{engine=\"0\",model_name=\"m\"} " << v.tcount << "\n"
      << "vllm:request_prefill_time_seconds_bucket{engine=\"0\",le=\"+Inf\",model_name=\"m\"} " << v.prefill_count << "\n"
      << "vllm:request_prefill_time_seconds_sum{engine=\"0\",model_name=\"m\"} " << v.prefill_sum << "\n"
      << "vllm:request_prefill_time_seconds_count{engine=\"0\",model_name=\"m\"} " << v.prefill_count << "\n"
      << "vllm:cache_config_info{block_size=\"16\",engine=\"0\"} 1\n"
      << "vllm:mm_cache_hits_total{engine=\"0\",model_name=\"m\"} 5\n"
      << "python_gc_objects_collected_total{generation=\"0\"} 4821\n";
    return o.str();
}

std::vector<gitm::Sample> scrape(const V& v) { return gitm::parse_exposition(text(v)).samples; }

const TimePoint t0{};

std::vector<const MetricRow*> rows_for(const Batch& b, const std::string& key) {
    std::vector<const MetricRow*> out;
    for (const auto& r : b.rows)
        if (r.key == key) out.push_back(&r);
    return out;
}

}  // namespace

TEST_CASE("the first scrape opens a window and emits gauges only") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    const auto batches = agg.on_scrape(scrape({}), t0);

    REQUIRE(batches.size() == 1);
    const auto& b = batches[0];
    REQUIRE(b.window_seq == 1);
    REQUIRE(b.window_start == t0);
    REQUIRE(b.window_planned_end == t0 + 120s);
    REQUIRE_FALSE(b.closed_at.has_value());

    const auto kv = rows_for(b, "vllm.kv_cache_usage_perc");
    REQUIRE(kv.size() == 2);  // per engine, never summed
    REQUIRE(kv[0]->attributes.at("engine") == "0");
    REQUIRE(kv[1]->attributes.at("engine") == "1");
    REQUIRE(kv[0]->attributes.count("model_name") == 0);
    REQUIRE(kv[0]->host_name == "host");
    REQUIRE(rows_for(b, "gen_ai.client.token.usage").empty());
}

TEST_CASE("scrapes before the planned end add gauge rows to the same window") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    agg.on_scrape(scrape({}), t0);
    const auto batches = agg.on_scrape(scrape({}), t0 + 1s);
    REQUIRE(batches.size() == 1);
    REQUIRE(batches[0].window_seq == 1);
    REQUIRE_FALSE(batches[0].closed_at.has_value());
}

TEST_CASE("the boundary scrape closes the window with deltas and opens the next") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    agg.on_scrape(scrape({}), t0);

    V later;
    later.prompt = 350;
    later.stop = 14;
    later.b01 = 3;
    later.binf = 25;
    later.tsum = 12.5;
    later.tcount = 25;
    later.prefill_sum = 61;
    later.prefill_count = 30;
    const auto batches = agg.on_scrape(scrape(later), t0 + 121s);

    REQUIRE(batches.size() == 2);
    const auto& close = batches[0];
    REQUIRE(close.window_seq == 1);
    REQUIRE(close.closed_at == t0 + 121s);

    const auto prompt = rows_for(close, "gen_ai.client.token.usage");
    REQUIRE(prompt.size() == 1);
    REQUIRE(prompt[0]->value == 250);
    REQUIRE(prompt[0]->attributes.at("token_type") == "prompt");
    REQUIRE(prompt[0]->sample_ts == t0 + 121s);

    const auto success = rows_for(close, "gen_ai.server.request.count");
    REQUIRE(success.size() == 1);
    REQUIRE(success[0]->value == 4);
    REQUIRE(success[0]->attributes.at("finished_reason") == "stop");

    // Histogram: per-bucket deltas keep their bound, sum and count share one row.
    std::map<std::string, double> buckets;
    const MetricRow* sum_row = nullptr;
    for (const auto* r : rows_for(close, "gen_ai.server.time_to_first_token")) {
        if (r->attributes.count("le")) buckets[r->attributes.at("le")] = r->value;
        else sum_row = r;
    }
    REQUIRE(buckets.size() == 2);
    REQUIRE(buckets.at("0.1") == 2);
    REQUIRE(buckets.at("+Inf") == 15);
    REQUIRE(sum_row != nullptr);
    REQUIRE(sum_row->value == 7.5);
    REQUIRE(sum_row->sample_count == 15);

    // Sum/count-only histograms keep sum and count and drop the bucket lines.
    const auto prefill = rows_for(close, "vllm.request_prefill_time");
    REQUIRE(prefill.size() == 1);
    REQUIRE(prefill[0]->value == 41);
    REQUIRE(prefill[0]->sample_count == 20);
    REQUIRE(prefill[0]->attributes.count("le") == 0);

    // Unmapped names are recorded once, at first sight, never in a closing batch.
    for (const auto& r : close.rows) REQUIRE(r.key.rfind("vllm.unmapped.", 0) != 0);
    for (const auto& r : close.rows) REQUIRE(r.key.find("python_gc") == std::string::npos);

    // The new window starts at the boundary and carries this scrape's gauges.
    const auto& next = batches[1];
    REQUIRE(next.window_seq == 2);
    REQUIRE(next.window_start == t0 + 121s);
    REQUIRE_FALSE(next.closed_at.has_value());
    REQUIRE(rows_for(next, "vllm.kv_cache_usage_perc").size() == 2);
}

TEST_CASE("a boundary scrape a few ms early still closes the window, so 1 s windows stay 1 s") {
    const auto t = table();
    WindowAggregator agg(t, "host", 1s, 1s);
    agg.on_scrape(scrape({}), t0 + 5ms);
    const auto early = agg.on_scrape(scrape({}), t0 + 1001ms);  // 996 ms after the open
    REQUIRE(early.size() == 2);
    REQUIRE(early[0].closed_at.has_value());
    REQUIRE(early[0].coverage->ticks_expected == 1);
    REQUIRE(early[1].window_seq == 2);
}

TEST_CASE("the next window's deltas are measured from the boundary scrape") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    agg.on_scrape(scrape({}), t0);
    V a;
    a.prompt = 300;
    agg.on_scrape(scrape(a), t0 + 120s);
    V b;
    b.prompt = 340;
    const auto batches = agg.on_scrape(scrape(b), t0 + 240s);
    const auto prompt = rows_for(batches[0], "gen_ai.client.token.usage");
    REQUIRE(prompt.size() == 1);
    REQUIRE(prompt[0]->value == 40);
}

TEST_CASE("a counter that goes down means a restart: the window closes with the deltas up to the last scrape and the next one starts fresh") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    V before;
    before.prompt = 1000;
    agg.on_scrape(scrape(before), t0);
    V after;
    after.prompt = 30;
    const auto batches = agg.on_scrape(scrape(after), t0 + 120s);
    REQUIRE(batches.size() == 2);  // the closing batch, then the new window's gauges
    REQUIRE(agg.resets_detected() == 1);
    REQUIRE(batches[0].closed_at.has_value());
    REQUIRE(batches[0].coverage.has_value());                           // coverage is still recorded
    const auto tokens = rows_for(batches[0], "gen_ai.client.token.usage");
    REQUIRE(tokens.size() == 1);
    REQUIRE(tokens[0]->value == 0);  // measured to the last scrape, before the restart: nothing moved since the opening one
    REQUIRE_FALSE(batches[1].closed_at.has_value());

    // The new window measures from the post-restart values.
    V later;
    later.prompt = 130;
    const auto closed = agg.on_scrape(scrape(later), t0 + 240s);
    REQUIRE(rows_for(closed[0], "gen_ai.client.token.usage")[0]->value == 100);
}

TEST_CASE("a restart in the middle of a window is seen at the scrape where it happens, whatever the later values are") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    // Prompt tokens 100, 150, then the engine restarts: 5, then 120. Comparing only with the
    // window's opening value would report 20 and lose the work on both sides of the restart.
    V v;
    v.prompt = 100;
    agg.on_scrape(scrape(v), t0);
    v.prompt = 150;
    agg.on_scrape(scrape(v), t0 + 10s);
    v.prompt = 5;
    const auto at_restart = agg.on_scrape(scrape(v), t0 + 20s);
    REQUIRE(agg.resets_detected() == 1);
    REQUIRE(at_restart[0].closed_at.has_value());
    const auto before_restart = rows_for(at_restart[0], "gen_ai.client.token.usage");
    REQUIRE(before_restart.size() == 1);
    REQUIRE(before_restart[0]->value == 50);  // 100 to 150, all before the restart; the 5 afterwards is not mixed in
    v.prompt = 120;
    agg.on_scrape(scrape(v), t0 + 30s);
    REQUIRE(agg.resets_detected() == 1);  // a rise after a restart is not another one
    v.prompt = 125;
    const auto closed = agg.on_scrape(scrape(v), t0 + 140s);
    REQUIRE(rows_for(closed[0], "gen_ai.client.token.usage")[0]->value == 120);  // 125 - 5, the new window's own
}

TEST_CASE("a restart that outlasts failed scrapes is seen at the first good scrape after it") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    V v;
    v.prompt = 1000;
    agg.on_scrape(scrape(v), t0);
    agg.note_scrape_failure();  // the engine is down; scrapes fail for a while
    agg.note_scrape_failure();
    v.prompt = 40;  // it came back with counters at zero and has served a little since
    const auto back = agg.on_scrape(scrape(v), t0 + 90s);
    REQUIRE(agg.resets_detected() == 1);
    REQUIRE(rows_for(back[0], "gen_ai.client.token.usage")[0]->value == 0);  // the last good scrape was the opening one
    REQUIRE(back[0].coverage.has_value());
}

TEST_CASE("a restart seen only by the final scrape closes the window with the deltas up to the last one") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    V v;
    v.prompt = 100;
    agg.on_scrape(scrape(v), t0);
    v.prompt = 150;
    agg.on_scrape(scrape(v), t0 + 10s);
    v.prompt = 4;  // the engine restarted just before the collector was stopped
    const auto final_samples = scrape(v);
    const auto closing = agg.close(&final_samples, t0 + 20s);
    REQUIRE(closing.has_value());
    REQUIRE(agg.resets_detected() == 1);
    REQUIRE(closing->closed_at == t0 + 11s);  // one tick after the last scrape that was still the old lifetime
    REQUIRE(rows_for(*closing, "gen_ai.client.token.usage")[0]->value == 50);
}

TEST_CASE("a series first seen mid-window counts from zero") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    agg.on_scrape(gitm::parse_exposition("vllm:num_requests_running{engine=\"0\"} 1\n").samples, t0);
    const auto batches = agg.on_scrape(
        gitm::parse_exposition("vllm:request_success_total{finished_reason=\"abort\"} 3\n").samples, t0 + 120s);
    const auto success = rows_for(batches[0], "gen_ai.server.request.count");
    REQUIRE(success.size() == 1);
    REQUIRE(success[0]->value == 3);
}

TEST_CASE("an info series is emitted once, not every scrape") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    const auto first = agg.on_scrape(scrape({}), t0);
    const auto second = agg.on_scrape(scrape({}), t0 + 1s);
    REQUIRE(rows_for(first[0], "vllm.cache_config_info").size() == 1);
    REQUIRE(rows_for(first[0], "vllm.cache_config_info")[0]->attributes.at("block_size") == "16");
    REQUIRE(rows_for(second[0], "vllm.cache_config_info").empty());
}

TEST_CASE("a gauge_on_change series is stored when first seen and when its value changes") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    const auto page = [](double start, double cpu) {
        return gitm::parse_exposition("process_start_time_seconds " + std::to_string(start) + "\n" +
                                      "process_cpu_seconds_total " + std::to_string(cpu) + "\n")
            .samples;
    };
    const auto first = agg.on_scrape(page(1000, 5), t0);
    const auto same = agg.on_scrape(page(1000, 6), t0 + 1s);
    const auto restarted = agg.on_scrape(page(2000, 1), t0 + 2s);  // a new engine process
    const auto after = agg.on_scrape(page(2000, 2), t0 + 3s);

    // A scrape with no gauge rows returns no batch, so look through whatever came back.
    const auto starts = [](const std::vector<gitm::Batch>& bs) {
        std::vector<const MetricRow*> out;
        for (const auto& b : bs)
            for (const auto* r : rows_for(b, "vllm.process_start_time")) out.push_back(r);
        return out;
    };
    REQUIRE(starts(first).size() == 1);
    REQUIRE(starts(first)[0]->value == 1000);
    REQUIRE(starts(same).empty());
    REQUIRE(starts(restarted).size() == 1);
    REQUIRE(starts(restarted)[0]->value == 2000);
    REQUIRE(starts(after).empty());
    // The unprefixed counter is not a gauge row; it is a delta at window close.
    for (const auto& b : first) REQUIRE(rows_for(b, "vllm.process_cpu_seconds").empty());
}

TEST_CASE("an engine restart is flagged once: by a changed start time or by a counter going down") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    const auto page = [](int start, int prompt) {
        return gitm::parse_exposition("process_start_time_seconds " + std::to_string(start) + "\n" +
                                      "vllm:prompt_tokens_total{engine=\"0\"} " + std::to_string(prompt) + "\n")
            .samples;
    };
    agg.on_scrape(page(1000, 10), t0);
    REQUIRE_FALSE(agg.take_engine_restart());  // first sight is not a restart
    agg.on_scrape(page(1000, 20), t0 + 1s);
    REQUIRE_FALSE(agg.take_engine_restart());
    agg.on_scrape(page(2000, 30), t0 + 2s);  // new start time, counters still rising
    REQUIRE(agg.take_engine_restart());
    REQUIRE_FALSE(agg.take_engine_restart());  // taken once
    agg.on_scrape(page(2000, 5), t0 + 3s);  // a counter went down
    REQUIRE(agg.take_engine_restart());
}

TEST_CASE("a restart whose counters caught up is caught by the start time: no delta spans two engines") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    const auto page = [](int start, int prompt) {
        return gitm::parse_exposition("process_start_time_seconds " + std::to_string(start) + "\n" +
                                      "vllm:prompt_tokens_total{engine=\"0\"} " + std::to_string(prompt) + "\n")
            .samples;
    };
    agg.on_scrape(page(1000, 100), t0);
    agg.on_scrape(page(1000, 130), t0 + 1s);
    // The new engine has already counted past the old one's 130: no counter went down.
    const auto restart = agg.check_restart(page(2000, 500), nullptr);
    REQUIRE(restart);
    REQUIRE(restart->closed_at == t0 + 2s);  // one tick after the last good scrape
    const auto old = rows_for(*restart, "gen_ai.client.token.usage");
    REQUIRE(old.size() == 1);
    REQUIRE(old[0]->value == 30);  // 130 - 100, the old engine only (not 500 - 100)
    REQUIRE(agg.take_engine_restart());
    REQUIRE(agg.resets_detected() == 1);
    REQUIRE_FALSE(agg.check_restart(page(2000, 500), nullptr));  // the same scrape again finds nothing

    // The loop refreshes the version in between: the next window carries the new engine's.
    agg.set_engine_version("0.32.0");
    const auto next = agg.on_scrape(page(2000, 500), t0 + 3s);
    REQUIRE(next.back().source->engine_version == "0.32.0");
    const auto final_page = page(2000, 520);
    const auto closing = agg.close(&final_page, t0 + 30s);
    REQUIRE(rows_for(*closing, "gen_ai.client.token.usage")[0]->value == 20);  // the new window starts at 500
}

TEST_CASE("at shutdown a restart is checked before the last log records are assigned") {
    const auto t = table();
    const auto page = [](int start, int prompt) {
        return gitm::parse_exposition("process_start_time_seconds " + std::to_string(start) + "\n" +
                                      "vllm:prompt_tokens_total{engine=\"0\"} " + std::to_string(prompt) + "\n")
            .samples;
    };
    const std::vector<gitm::LogRecord> log = {{"vllm.step.decode", 8.1, {{"iteration", "0"}}}};
    {
        WindowAggregator agg(t, "host", 120s);
        agg.on_scrape(page(1000, 100), t0);
        const auto restarted = page(2000, 5);
        const auto out = agg.close_final(&restarted, t0 + 10s, nullptr, log);
        REQUIRE(out.size() == 1);  // the old window, closed at its last good scrape; the new engine's lines dropped
        REQUIRE(out[0].closed_at == t0 + 1s);
        REQUIRE(rows_for(out[0], "vllm.step.decode").empty());
    }
    {
        WindowAggregator agg(t, "host", 120s);
        agg.on_scrape(page(1000, 100), t0);
        const auto same = page(1000, 110);
        const auto out = agg.close_final(&same, t0 + 10s, nullptr, log);
        REQUIRE(out.size() == 1);  // one batch: the log rows ride with the closing deltas, so a retry counts them together
        REQUIRE(out[0].closed_at == t0 + 10s);
        REQUIRE(rows_for(out[0], "vllm.step.decode").size() == 1);
        REQUIRE(rows_for(out[0], "vllm.prompt_tokens").size() + rows_for(out[0], "gen_ai.client.token.usage").size() >= 1);
    }
}

TEST_CASE("gauge_on_change keeps one value per label set") {
    const auto t = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "sglang_aliases.json");
    WindowAggregator agg(t, "host", 120s);
    const std::string page = "sglang:graph_memory_usage_gb{phase=\"decode\",tp_rank=\"0\"} 3.1\n"
                             "sglang:graph_memory_usage_gb{phase=\"decode\",tp_rank=\"1\"} 3.1\n";
    const auto first = agg.on_scrape(gitm::parse_exposition(page).samples, t0);
    const auto second = agg.on_scrape(gitm::parse_exposition(page).samples, t0 + 1s);
    REQUIRE(first.size() == 1);
    REQUIRE(rows_for(first[0], "sglang.graph_memory_gb").size() == 2);
    REQUIRE(second.empty());  // nothing changed, so no gauge batch at all
}

TEST_CASE("sglang uncached prompt tokens are stored as a sum/count delta, with no bucket rows") {
    const auto t = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "sglang_aliases.json");
    WindowAggregator agg(t, "host", 120s);
    const auto page = [](int sum, int count) {
        const std::string n = "sglang:uncached_prompt_tokens_histogram";
        return gitm::parse_exposition(n + "_bucket{le=\"100.0\"} " + std::to_string(count) + "\n" + n +
                                      "_bucket{le=\"+Inf\"} " + std::to_string(count) + "\n" + n + "_sum " +
                                      std::to_string(sum) + "\n" + n + "_count " + std::to_string(count) + "\n")
            .samples;
    };
    agg.on_scrape(page(1000, 10), t0);
    const auto final_samples = page(1600, 14);
    const auto closed = agg.close(&final_samples, t0 + 1s);
    REQUIRE(closed.has_value());
    const auto rows = rows_for(*closed, "sglang.uncached_prompt_tokens");
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0]->value == 600);
    REQUIRE(rows[0]->sample_count == 4);
}

TEST_CASE("close ends the open window, with or without a final scrape") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    REQUIRE_FALSE(agg.close(nullptr, t0).has_value());  // nothing open yet

    agg.on_scrape(scrape({}), t0);
    V later;
    later.prompt = 130;
    const auto final_samples = scrape(later);
    const auto with = agg.close(&final_samples, t0 + 30s);
    REQUIRE(with.has_value());
    REQUIRE(with->closed_at == t0 + 30s);
    REQUIRE(rows_for(*with, "gen_ai.client.token.usage")[0]->value == 30);
    REQUIRE_FALSE(agg.close(nullptr, t0 + 31s).has_value());  // already closed

    agg.on_scrape(scrape({}), t0 + 40s);
    const auto without = agg.close(nullptr, t0 + 50s);
    REQUIRE(without.has_value());
    // No final scrape means no rows at all, but the window's coverage is still recorded.
    REQUIRE(without->rows.empty());
    REQUIRE(without->coverage.has_value());
}

namespace {

double coverage(const Batch& b, const std::string& name) {
    REQUIRE(b.coverage.has_value());
    const auto& c = *b.coverage;
    if (name == "ticks_expected") return static_cast<double>(c.ticks_expected);
    if (name == "ticks_taken") return static_cast<double>(c.ticks_taken);
    if (name == "ticks_skipped") return static_cast<double>(c.ticks_skipped);
    if (name == "scrape_failures") return static_cast<double>(c.scrape_failures);
    if (name == "batches_dropped") return static_cast<double>(c.batches_dropped);
    FAIL("unknown coverage field " << name);
    return 0;
}

}  // namespace

TEST_CASE("a closing batch carries the window's coverage, and only a closing batch does") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    agg.on_scrape(scrape({}), t0);
    agg.on_scrape(scrape({}), t0 + 1s);
    agg.on_scrape(scrape({}), t0 + 2s);
    const auto batches = agg.on_scrape(scrape({}), t0 + 3s);  // boundary

    const auto& close = batches[0];
    REQUIRE(coverage(close, "ticks_expected") == 3);
    REQUIRE(coverage(close, "ticks_taken") == 3);  // the closing scrape belongs to the next window
    REQUIRE(coverage(close, "ticks_skipped") == 0);
    REQUIRE(coverage(close, "scrape_failures") == 0);
    REQUIRE(coverage(close, "batches_dropped") == 0);

    // Coverage lives on the window record, not in the metrics rows.
    for (const auto& r : close.rows) REQUIRE(r.key.rfind("gitm.collector.window.", 0) != 0);
    REQUIRE_FALSE(batches[1].coverage.has_value());  // the new window is still open
    REQUIRE_FALSE(agg.on_scrape(scrape({}), t0 + 4s)[0].coverage.has_value());
}

TEST_CASE("skips, failures and drops reported by the loop show up in the window and then reset") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    agg.on_scrape(scrape({}), t0);
    agg.note_scrape_failure();
    agg.note_scrape_failure();
    agg.note_skipped_ticks(4);
    agg.note_dropped_batch();
    agg.on_scrape(scrape({}), t0 + 1s);
    const auto first = agg.on_scrape(scrape({}), t0 + 3s);

    REQUIRE(coverage(first[0], "scrape_failures") == 2);
    REQUIRE(coverage(first[0], "ticks_skipped") == 4);
    REQUIRE(coverage(first[0], "batches_dropped") == 1);
    REQUIRE(coverage(first[0], "ticks_taken") == 2);

    // Expected is 3 but only 2 were taken: that gap is exactly what the counts explain.
    REQUIRE(coverage(first[0], "ticks_expected") == 3);

    const auto second = agg.on_scrape(scrape({}), t0 + 6s);
    REQUIRE(coverage(second[0], "scrape_failures") == 0);
    REQUIRE(coverage(second[0], "ticks_skipped") == 0);
    REQUIRE(coverage(second[0], "ticks_taken") == 1);
}

TEST_CASE("failures and skips before the first successful scrape belong to no window") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    agg.note_scrape_failure();
    agg.note_scrape_failure();
    agg.note_scrape_failure();
    agg.note_skipped_ticks(4);
    agg.on_scrape(scrape({}), t0);
    const auto batches = agg.on_scrape(scrape({}), t0 + 3s);
    REQUIRE(coverage(batches[0], "scrape_failures") == 0);
    REQUIRE(coverage(batches[0], "ticks_skipped") == 0);
    REQUIRE(coverage(batches[0], "ticks_taken") == 1);
}

TEST_CASE("failures after the first window opens still count toward it") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    agg.on_scrape(scrape({}), t0);
    agg.note_scrape_failure();
    agg.note_skipped_ticks(2);
    const auto batches = agg.on_scrape(scrape({}), t0 + 3s);
    REQUIRE(coverage(batches[0], "scrape_failures") == 1);
    REQUIRE(coverage(batches[0], "ticks_skipped") == 2);
}

TEST_CASE("every batch of a window says where it came from, so a lost first batch cannot leave the window without it") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    agg.set_engine_version("0.31.0");

    const auto first = agg.on_scrape(scrape({}), t0);
    REQUIRE(first.size() == 1);
    REQUIRE(first[0].source.has_value());
    REQUIRE(first[0].source->model_name == "m");  // the model_name label on the scraped samples
    REQUIRE(first[0].source->engine_name == "vllm");  // the alias table's engine
    REQUIRE(first[0].source->engine_version == "0.31.0");

    const auto second = agg.on_scrape(scrape({}), t0 + 1s);
    REQUIRE(second.size() == 1);
    REQUIRE(second[0].source.has_value());  // the writer may never have seen the first batch
    REQUIRE(second[0].source->model_name == "m");
    REQUIRE(second[0].source->engine_version == "0.31.0");

    // The next window is stamped with the version as it is then; the closing batch of the old
    // window still carries the old one.
    agg.set_engine_version("0.32.0");
    const auto boundary = agg.on_scrape(scrape({}), t0 + 3s);
    REQUIRE(boundary.size() == 2);
    REQUIRE(boundary[0].source.has_value());
    REQUIRE(boundary[0].source->engine_version == "0.31.0");
    REQUIRE(boundary[1].source.has_value());
    REQUIRE(boundary[1].source->engine_version == "0.32.0");
}

TEST_CASE("an unknown engine version is left empty, not invented") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    const auto first = agg.on_scrape(scrape({}), t0);
    REQUIRE(first[0].source.has_value());
    REQUIRE(first[0].source->engine_version.empty());
}

TEST_CASE("a pause closes the window one tick after its last scrape, with coverage and the deltas up to it, and the next scrape starts fresh") {
    const auto t = table();
    WindowAggregator agg(t, "host", 60s, 1s);
    V v;
    agg.on_scrape(scrape(v), t0);
    v.prompt = 130;
    agg.on_scrape(scrape(v), t0 + 1s);  // the last good scrape

    const auto closing = agg.close_at_last_scrape();
    REQUIRE(closing.has_value());
    REQUIRE(closing->closed_at == t0 + 2s);                // one tick past the last scrape
    REQUIRE(coverage(*closing, "ticks_taken") == 2);
    REQUIRE(coverage(*closing, "ticks_expected") == 2);     // as many as it took: no inflated gap
    const auto paused = rows_for(*closing, "gen_ai.client.token.usage");  // the deltas up to the last scrape
    REQUIRE(paused.size() == 1);
    REQUIRE(paused[0]->value == 30);  // 100 at the opening scrape, 130 at the last

    REQUIRE_FALSE(agg.close_at_last_scrape().has_value());  // nothing is open now

    // A scrape long after the pause opens a new window. Its baseline is that scrape, so what the
    // counters grew by during the pause is not recorded anywhere.
    v.prompt = 5000;
    const auto after = agg.on_scrape(scrape(v), t0 + 300s);
    REQUIRE(after.size() == 1);
    REQUIRE_FALSE(after[0].closed_at.has_value());
    REQUIRE(after[0].window_seq != closing->window_seq);
    REQUIRE(after[0].window_start == t0 + 300s);

    v.prompt = 5010;
    const auto next_window = agg.on_scrape(scrape(v), t0 + 360s);
    const auto tokens = rows_for(next_window[0], "gen_ai.client.token.usage");
    REQUIRE(tokens.size() == 1);        // the fixture only has prompt tokens
    REQUIRE(tokens[0]->value == 10);    // 5010 - 5000: measured from the first scrape after the pause
}

TEST_CASE("expected ticks follow the real window length, including a window that ran long") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    agg.on_scrape(scrape({}), t0);
    const auto batches = agg.on_scrape(scrape({}), t0 + 5s);  // the scrape that should have closed it was missed
    REQUIRE(coverage(batches[0], "ticks_expected") == 5);
    REQUIRE(coverage(batches[0], "ticks_taken") == 1);
}

TEST_CASE("an unmapped vllm family is recorded once per start, at first sight") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);

    const auto first = agg.on_scrape(scrape({}), t0);
    const auto mm = rows_for(first[0], "vllm.unmapped.mm_cache_hits_total");
    REQUIRE(mm.size() == 1);
    REQUIRE(mm[0]->value == 5);
    REQUIRE(mm[0]->attributes.at("engine") == "0");
    REQUIRE(mm[0]->attributes.count("model_name") == 0);
    REQUIRE(mm[0]->sample_ts == t0);

    // Not again on later scrapes, at the window boundary, or in the next window.
    const auto second = agg.on_scrape(scrape({}), t0 + 1s);
    REQUIRE(rows_for(second[0], "vllm.unmapped.mm_cache_hits_total").empty());
    const auto boundary = agg.on_scrape(scrape({}), t0 + 3s);
    for (const auto& b : boundary)
        for (const auto& r : b.rows) REQUIRE(r.key.rfind("vllm.unmapped.", 0) != 0);
}

TEST_CASE("an unmapped sglang name is recorded once per start as sglang.unmapped.<name>") {
    const auto t = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "sglang_aliases.json");
    WindowAggregator agg(t, "host", 3s, 1s);
    const auto page = gitm::parse_exposition("sglang:brand_new_metric{tp_rank=\"0\"} 7\nsglang:brand_new_metric_created 1\nprocess_cpu_seconds_total 3\n").samples;
    const auto first = agg.on_scrape(page, t0);
    const auto row = rows_for(first[0], "sglang.unmapped.brand_new_metric");
    REQUIRE(row.size() == 1);
    REQUIRE(row[0]->value == 7);
    REQUIRE(row[0]->attributes.at("tp_rank") == "0");
    REQUIRE(rows_for(first[0], "sglang.unmapped.brand_new_metric_created").empty());
    for (const auto& b : agg.on_scrape(page, t0 + 1s)) REQUIRE(rows_for(b, "sglang.unmapped.brand_new_metric").empty());
}

TEST_CASE("created lines and non-vllm lines are never recorded") {
    const auto t = table();
    WindowAggregator agg(t, "host", 3s, 1s);
    const auto batches = agg.on_scrape(scrape({}), t0);  // the text has vllm:prompt_tokens_created and python_gc_*
    for (const auto& r : batches[0].rows) {
        REQUIRE(r.key.find("_created") == std::string::npos);
        REQUIRE(r.key.find("python_gc") == std::string::npos);
    }
}

TEST_CASE("a family that first appears in a later scrape is recorded then, once") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s, 1s);
    agg.on_scrape(scrape({}), t0);

    auto later = scrape({});
    for (auto& s : gitm::parse_exposition("vllm:engine_sleep_state{engine=\"0\",sleep_state=\"awake\"} 1\n").samples)
        later.push_back(std::move(s));
    const auto at = agg.on_scrape(later, t0 + 1s);
    const auto row = rows_for(at[0], "vllm.unmapped.engine_sleep_state");
    REQUIRE(row.size() == 1);
    REQUIRE(row[0]->attributes.at("sleep_state") == "awake");
    REQUIRE(rows_for(agg.on_scrape(later, t0 + 2s)[0], "vllm.unmapped.engine_sleep_state").empty());
}

TEST_CASE("without signal names there is no allowlist, so no server args are stored") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    agg.set_engine_config({{"tp_size", "8"}, {"api_key", "sk-secret"}});
    for (const auto& b : agg.on_scrape(scrape({}), t0))
        for (const auto& r : b.rows) {
            REQUIRE(r.key != "vllm.server_args");
            REQUIRE(r.key != "gen_ai.server.args");
        }
}


TEST_CASE("engine-log rows go in a batch of their own for the open window, stamped when they were read") {
    const auto t = table();
    WindowAggregator agg(t, "host", 120s);
    const std::vector<gitm::LogRecord> steps = {{"vllm.iteration", 17.93, {{"iteration", "0"}, {"phase", "prefill"}}},
                                                {"vllm.iteration", 8.1, {{"iteration", "1"}, {"phase", "decode"}}}};
    REQUIRE_FALSE(agg.log_rows(steps, t0).has_value());  // no window yet: the first scrape opens one

    const auto first = agg.on_scrape(scrape({}), t0);
    const auto b = agg.log_rows(steps, t0 + 500ms);
    REQUIRE(b.has_value());
    REQUIRE(b->window_seq == first.back().window_seq);
    REQUIRE_FALSE(b->closed_at.has_value());  // never on a closing batch
    REQUIRE(b->source.has_value());
    REQUIRE(b->rows.size() == 2);
    REQUIRE(b->rows[0].key == "vllm.iteration");
    REQUIRE(b->rows[0].value == 17.93);
    REQUIRE(b->rows[0].sample_ts == t0 + 500ms);
    REQUIRE(b->rows[0].host_name == "host");
    REQUIRE(b->rows[1].attributes.at("phase") == "decode");

    REQUIRE_FALSE(agg.log_rows({}, t0 + 1s).has_value());  // nothing new, no batch
}
