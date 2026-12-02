#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <functional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "alias_table.h"
#include "db.h"
#include "engine_log.h"
#include "gpu_rows.h"
#include "prometheus_parser.h"
#include "signal_names.h"
#include "window.h"

namespace gitm {

// Rows destined for one window. The scrape thread has no database access, so it tags
// rows with a local window_seq and leaves MetricRow::window_id empty; the writer opens
// the windows row on first sight of a seq and fills in the uuid the database generates.
struct Batch {
    std::uint64_t window_seq = 0;
    TimePoint window_start;
    TimePoint window_planned_end;
    std::optional<TimePoint> closed_at;  // set on the batch that ends the window
    std::optional<WindowCoverage> coverage;  // set together with closed_at
    std::optional<WindowSource> source;  // on every batch of a window: what the writer stores when it opens the row
    std::optional<WindowSelfCost> self_cost;  // on the closing batch: the collector's own cost over the window
    std::vector<MetricRow> rows;
};

// Pure scrape-to-rows logic, driven by the caller's clock so it is testable without
// threads, sockets, or sleeping.
//
//   gauges      one row per series on every scrape (1 Hz in the loop)
//   counters    one delta row per series when the window closes
//   histograms  per-bucket delta rows plus one sum/count row per series at close;
//               sum/count-only shapes drop their bucket lines
//   info        one row the first time a label set is seen
//   on change   (gauge_on_change) one row the first time a series is seen and whenever its value changes
//   engine log  one row per parsed line (e.g. one per engine step), in a batch of its own for the open window;
//               a field the dictionary sums ({"rows": ...}) is also one row per window at close, 0 once seen
//   unmapped    a vllm:* sample name the alias table doesn't know is recorded once per
//               collector start, under vllm.unmapped.<name>, in the scrape where it first
//               appears (first sample's value and labels), so a new vLLM release is
//               visible without costing rows every window. *_created lines are never recorded.
//   coverage    a WindowCoverage on the closing batch, stored on the windows record, so a
//               window with few gauge rows can be told apart from an idle engine
//
// A window ends on the first successful scrape at or after its planned end, and the
// next window starts at that same instant, so no counter increment falls between two
// windows. The exceptions are a pause (close_at_last_scrape) and a counter reset: there the
// window closes one tick after its last good scrape, with the deltas up to that scrape (all of it
// one lifetime of the counters), and the next one starts at the first good scrape afterwards, so
// what moved in between belongs to no window.
// `model_name` is dropped from attributes (it is constant per server).
class WindowAggregator {
public:
    // `tick` is the scrape interval; it only sets how many gauge ticks a window should have had.
    // `gpu_fields`, when given, adds GPU rows to the same windows; it must outlive the aggregator.
    // `signal_names`, when given, stores the one-to-one signals under their engine-agnostic key instead of the
    // engine's core key; it is only read here.
    WindowAggregator(const AliasTable& table, std::string host_name, std::chrono::milliseconds window_length,
                     std::chrono::milliseconds tick = std::chrono::milliseconds(1000),
                     const FieldTable* gpu_fields = nullptr, const SignalNames* signal_names = nullptr);

    // The loop reports what it saw here. Each is counted toward the window that is open
    // when it is noticed; counts made before the first window opens go to that first window.
    void note_scrape_failure() { ++health_.scrape_failures; }
    void note_skipped_ticks(std::uint64_t n) { health_.ticks_skipped += n; }
    void note_dropped_batch() { ++health_.batches_dropped; }

    // The engine version for windows that open from now on (the loop learns it from /version).
    void set_engine_version(std::string version) { engine_version_ = std::move(version); }
    // The engine's config (SGLang server args): stored once, as one gen_ai.server.args row with the allowed args
    // as attributes (none without signal names), in the next scrape's gauge batch. Set again after a restart, it is stored again.
    void set_engine_config(std::map<std::string, std::string> config) { pending_config_ = std::move(config); }

    // Feed one successful scrape. Returns 0..2 batches: the closing batch of the window
    // that just ended (if any), then this scrape's gauge rows for the current window.
    // Windows are driven by vLLM scrapes; `gpu` rides along on the same tick and is null when
    // the GPU poll failed (or there is no GPU source), which leaves that window without GPU
    // counter deltas.
    std::vector<Batch> on_scrape(const std::vector<Sample>& samples, TimePoint now,
                                 const std::vector<GpuReading>* gpu = nullptr);

    // Checks a scrape for a restart before anything is assigned to a window: an engine counter went down, a
    // gauge_on_change value changed (e.g. vLLM's process_start_time_seconds, so a restart whose counters caught up
    // is still caught), or a GPU counter reset. Then the open window closes at its last good scrape, with the deltas
    // up to it, and is returned; the next on_scrape opens a fresh one. Call it first, so the loop can refresh the
    // engine's version and config in between (take_engine_restart). on_scrape and close call it too; a second
    // call on the same scrape finds nothing.
    std::optional<Batch> check_restart(const std::vector<Sample>& samples, const std::vector<GpuReading>* gpu);

    // Rows parsed from the engine log, for the open window, stamped `now`: when the collector read them,
    // since the log's own timestamps are whole seconds. Never on a closing batch (its rows must share its
    // close time). Empty when no window is open or there is nothing to store.
    std::optional<Batch> log_rows(const std::vector<LogRecord>& records, TimePoint now);

    // Windows closed early because a counter went down between two scrapes (the engine or a GPU
    // driver restarted): the deltas of such a window would mix two lifetimes, so it has none.
    std::uint64_t resets_detected() const { return resets_; }

    // True once after a scrape that suggests the engine restarted: an engine counter went down, or a
    // gauge_on_change value changed (e.g. vLLM's process_start_time_seconds). The loop then asks the engine
    // for its version and config again, since a restart need not fail a scrape.
    bool take_engine_restart() { return std::exchange(engine_restart_, false); }

    // The machine was paused or its clock stepped: ends the open window one tick after its last
    // good scrape, with its coverage and the deltas up to that scrape (what the counters did during
    // the gap is not recorded). The next scrape opens a fresh window. Empty if no window is open.
    std::optional<Batch> close_at_last_scrape();

    // Ends the open window at `now`. `final_samples` may be null when the last scrape
    // failed; the window is then closed without delta rows. If the final scrape shows a counter
    // reset, the window closes as it does for a reset during the run (at the last good scrape, with
    // the deltas up to it). Empty if no window is open.
    std::optional<Batch> close(const std::vector<Sample>* final_samples, TimePoint now,
                               const std::vector<GpuReading>* final_gpu = nullptr);

    // Shutdown: checks the final scrape for a restart before assigning the last log records. After a restart the
    // old window closes at its last good scrape and the records, which belong to the new engine, are dropped
    // (it has no window); otherwise they go to the open window, which then closes at `now`.
    std::vector<Batch> close_final(const std::vector<Sample>* final_samples, TimePoint now,
                                   const std::vector<GpuReading>* final_gpu, const std::vector<LogRecord>& records);

private:
    struct WindowHealth {
        std::uint64_t ticks_taken = 0;  // successful scrapes whose gauge rows belong to the window
        std::uint64_t ticks_skipped = 0;
        std::uint64_t scrape_failures = 0;
        std::uint64_t batches_dropped = 0;
    };

    Batch header() const;
    std::optional<WindowSource> pending_source_;
    std::string engine_version_;
    std::optional<std::map<std::string, std::string>> pending_config_;
    TimePoint last_scrape_{};
    // The previous scrape's counter and histogram samples and GPU readings: what a window closed by a
    // restart or a pause is measured against, since the scrape that shows it is already the next lifetime.
    std::vector<Sample> prev_samples_;
    std::vector<GpuReading> prev_gpu_;
    bool prev_gpu_ok_ = false;
    Batch close_rows(const std::vector<Sample>* samples, const std::vector<GpuReading>* gpu, TimePoint now);
    void open_window(TimePoint now);
    void begin_window(TimePoint now, const std::vector<Sample>& samples, const std::vector<GpuReading>* gpu);
    void note_source(const std::vector<Sample>& samples);  // what the window just opened will be stamped with
    void attach_source(Batch& b);                           // puts it on every batch the window emits
    void capture_baseline(const std::vector<Sample>& samples);
    void remember(const std::vector<Sample>& samples, const std::vector<GpuReading>* gpu);  // for close_at_last_scrape
    bool counters_reset(const std::vector<Sample>& samples);  // any counter lower than at the previous scrape
    bool restart_markers_moved(const std::vector<Sample>& samples);  // a gauge_on_change value changed
    void collect_gauges(const std::vector<Sample>& samples, TimePoint now, std::vector<MetricRow>& out);
    void record_unmapped(const Sample& s, TimePoint now, std::vector<MetricRow>& out);
    void info_to_shared(const std::string& info_key, const Sample& s, TimePoint now, std::vector<MetricRow>& out);
    void emit_args(TimePoint now, std::vector<MetricRow>& out);  // the server-args row (and its value rows)
    double delta(const std::string& series_key, double current) const;
    MetricRow make_row(const std::string& key, double value, TimePoint ts) const;

    const AliasTable& table_;
    std::vector<std::string> stored_key_;  // per alias entry: the key its rows are stored under
    std::vector<const SignalNames::Ops*> ops_;  // per alias entry: how its rows are reshaped, if at all
    // Rows for one alias entry, reshaped by its ops; rows the ops make identical are added up.
    void push_row(std::vector<MetricRow>& out, std::size_t entry, const Sample& s,
                  const std::map<std::string, std::string>& extra, double value, TimePoint now,
                  bool scale = true) const;
    struct RowSum {
        const SignalNames::RowSource* src;
        double sum = 0;
        std::int64_t count = 0;
        std::vector<std::int64_t> buckets;  // per bound: values at or below it (cumulative)
    };
    std::map<std::string, RowSum> row_sums_;  // engine-log fields summed into shared keys, this window
    const SignalNames* names_ = nullptr;
    std::map<std::string, std::string> last_config_;  // the engine's server args, as last set
    std::map<std::string, std::string> info_args_;    // shared server-args attributes read from info rows
    bool args_dirty_ = false;                         // the server-args row is due on this scrape
    std::string host_name_;
    std::chrono::milliseconds length_;
    std::chrono::milliseconds tick_;
    WindowHealth health_;  // cleared each time a window closes

    bool open_ = false;
    std::uint64_t seq_ = 0;
    TimePoint start_{};
    TimePoint planned_end_{};
    std::unordered_map<std::string, double> baseline_;  // counter/histogram values when the window opened
    std::unordered_map<std::string, double> last_counters_;  // counter and histogram-count values at the previous scrape
    std::uint64_t resets_ = 0;
    bool engine_restart_ = false;
    std::set<std::string> info_seen_;
    std::unordered_map<std::string, double> on_change_last_;  // gauge_on_change: last stored value per series
    std::unordered_map<std::string, double> marker_last_;     // gauge_on_change: last value checked for a restart
    std::optional<GpuRowBuilder> gpu_;

    // Transparent hashing keeps the per-sample "seen before?" check allocation-free.
    struct NameHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    std::unordered_set<std::string, NameHash, std::equal_to<>> unmapped_seen_;
};

}  // namespace gitm
