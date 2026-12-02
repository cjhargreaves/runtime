#include "aggregator.h"

#include <cmath>
#include <cstdlib>
#include <map>
#include <optional>

#include "text.h"

namespace gitm {

namespace {

std::map<std::string, std::string> attributes_for(const Sample& s, const std::map<std::string, std::string>& extra) {
    std::map<std::string, std::string> a;
    for (const auto& [k, v] : s.labels)
        if (k != "model_name") a.emplace(k, v);
    for (const auto& [k, v] : extra) a[k] = v;
    return a;
}

std::string series_key(const Sample& s) {
    std::string k = s.name;
    for (const auto& [a, b] : s.labels) {
        k += '\x1f';
        k += a;
        k += '=';
        k += b;
    }
    return k;
}

// A label or server-arg value as a number, if it is one ("782096", "65536"; not "None" or "auto").
std::optional<double> number(const std::string& text) {
    if (text.empty()) return std::nullopt;
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || std::isnan(v)) return std::nullopt;
    return v;
}

}  // namespace

WindowAggregator::WindowAggregator(const AliasTable& table, std::string host_name, std::chrono::milliseconds window_length,
                                   std::chrono::milliseconds tick, const FieldTable* gpu_fields,
                                   const SignalNames* signal_names)
    : table_(table), host_name_(std::move(host_name)), length_(window_length), tick_(tick) {
    if (gpu_fields) gpu_.emplace(*gpu_fields, host_name_);
    names_ = signal_names;
    for (const auto& e : table_.entries()) {
        stored_key_.push_back(signal_names ? signal_names->stored_key(e.core_key) : e.core_key);
        ops_.push_back(signal_names ? signal_names->ops(e.core_key) : nullptr);
    }
}

void WindowAggregator::push_row(std::vector<MetricRow>& out, std::size_t entry, const Sample& s,
                                const std::map<std::string, std::string>& extra, double value, TimePoint now,
                                bool scale) const {
    const auto* ops = ops_[entry];
    if (ops && !ops->kept(s.labels)) return;
    auto row = make_row(stored_key_[entry], ops && scale ? ops->value(value) : value, now);
    row.attributes = ops ? ops->attributes(attributes_for(s, extra)) : attributes_for(s, extra);
    if (names_) names_->shared_attributes(row.attributes);
    if (ops && ops->merges())
        for (auto& r : out)
            if (r.key == row.key && r.attributes == row.attributes) {
                r.value += row.value;
                return;
            }
    out.push_back(std::move(row));
}

Batch WindowAggregator::header() const {
    Batch b;
    b.window_seq = seq_;
    b.window_start = start_;
    b.window_planned_end = planned_end_;
    return b;
}

void WindowAggregator::open_window(TimePoint now) {
    ++seq_;
    start_ = now;
    planned_end_ = now + length_;
    open_ = true;
}

void WindowAggregator::note_source(const std::vector<Sample>& samples) {
    WindowSource s;
    s.engine_name = table_.engine();
    s.engine_version = engine_version_;
    for (const auto& sample : samples) {
        const auto it = sample.labels.find("model_name");
        if (it != sample.labels.end()) {
            s.model_name = it->second;
            break;
        }
    }
    pending_source_ = std::move(s);
}

void WindowAggregator::attach_source(Batch& b) {
    // Every batch of the window carries it, not only the first: if that one is dropped or its
    // write fails, a later batch still opens the window row with its source.
    if (pending_source_) b.source = pending_source_;
}

MetricRow WindowAggregator::make_row(const std::string& key, double value, TimePoint ts) const {
    MetricRow r;
    r.host_name = host_name_;
    r.sample_ts = ts;
    r.key = key;
    r.value = value;
    return r;
}

double WindowAggregator::delta(const std::string& series_key, double current) const {
    const auto it = baseline_.find(series_key);
    const double base = it == baseline_.end() ? 0.0 : it->second;  // a series born mid-window starts at 0
    return current >= base ? current - base : current;             // value went down: the server restarted
}

// A counter only goes down when the process that owns it restarted, and then every counter does,
// so the plain counters and the histogram counts are enough to watch. Compared with the previous
// scrape, not the window's opening one, so a restart is seen at once and a window that holds
// work from both sides of it is never reported as a small, plausible number.
bool WindowAggregator::counters_reset(const std::vector<Sample>& samples) {
    bool reset = false;
    for (const auto& s : samples) {
        const auto m = table_.resolve(s.name);
        if (!m) continue;
        const auto& e = table_.entries()[m->entry_index];
        const bool watched = e.shape == Shape::Counter ||
                             ((e.shape == Shape::Histogram || e.shape == Shape::HistogramSumCount) &&
                              m->component == Component::Count);
        if (!watched) continue;
        const auto [it, inserted] = last_counters_.try_emplace(series_key(s), s.value);
        if (inserted) continue;
        if (s.value < it->second) reset = true;
        it->second = s.value;
    }
    return reset;
}

void WindowAggregator::remember(const std::vector<Sample>& samples, const std::vector<GpuReading>* gpu) {
    prev_samples_.clear();
    for (const auto& s : samples) {
        const auto m = table_.resolve(s.name);
        if (!m) continue;
        if (has_deltas(table_.entries()[m->entry_index].shape))
            prev_samples_.push_back(s);  // only these produce delta rows at close
    }
    prev_gpu_ok_ = gpu != nullptr;
    if (gpu) prev_gpu_ = *gpu;
}

// Opens a window at this scrape: its source and its counter baselines are this scrape's.
void WindowAggregator::begin_window(TimePoint now, const std::vector<Sample>& samples,
                                    const std::vector<GpuReading>* gpu) {
    open_window(now);
    note_source(samples);
    capture_baseline(samples);
    if (gpu_) gpu_->capture_baseline(gpu);
}

void WindowAggregator::capture_baseline(const std::vector<Sample>& samples) {
    baseline_.clear();
    for (const auto& s : samples) {
        const auto m = table_.resolve(s.name);
        if (!m) continue;
        if (has_deltas(table_.entries()[m->entry_index].shape)) baseline_[series_key(s)] = s.value;
    }
}

void WindowAggregator::record_unmapped(const Sample& s, TimePoint now, std::vector<MetricRow>& out) {
    // *_created is prometheus_client's bookkeeping timestamp, not a metric. Lines outside the engine's family
    // (python_*, process_*) are not ours to triage; with no engine (gpu-only) there is nothing to triage.
    const auto& engine = table_.engine();
    if (engine.empty() || !in_engine_family(s.name, engine) || ends_with(s.name, "_created")) return;
    if (unmapped_seen_.find(s.name) != unmapped_seen_.end()) return;
    unmapped_seen_.insert(s.name);
    // Kept under the engine's name, even with signal names: the key alone says what the new metric is.
    auto row = make_row(engine + ".unmapped." + s.name.substr(engine.size() + 1), s.value, now);  // +1: the ':' or '_'
    row.attributes = attributes_for(s, {});
    out.push_back(std::move(row));
}

void WindowAggregator::collect_gauges(const std::vector<Sample>& samples, TimePoint now, std::vector<MetricRow>& out) {
    for (const auto& s : samples) {
        const auto m = table_.resolve(s.name);
        if (!m) {
            record_unmapped(s, now, out);
            continue;
        }
        const auto& e = table_.entries()[m->entry_index];
        if (e.shape == Shape::Info && !info_seen_.insert(series_key(s)).second) continue;
        if (e.shape == Shape::GaugeOnChange) {
            const auto [it, first] = on_change_last_.try_emplace(series_key(s), s.value);
            if (!first) {
                if (it->second == s.value || (std::isnan(it->second) && std::isnan(s.value))) continue;
                it->second = s.value;  // the restart it means was caught by check_restart
            }
        } else if (e.shape != Shape::Gauge && e.shape != Shape::Info) {
            continue;
        }
        push_row(out, m->entry_index, s, m->attributes, s.value, now);
        if (e.shape == Shape::Info && names_) info_to_shared(e.core_key, s, now, out);
    }
}

void WindowAggregator::info_to_shared(const std::string& info_key, const Sample& s, TimePoint now,
                                      std::vector<MetricRow>& out) {
    // An info row seen for the first time: its mapped labels become value rows under their shared keys, and
    // shared server-args attributes (stored with the next gen_ai.server.args row).
    for (const auto& v : names_->info_values(info_key)) {
        const auto it = s.labels.find(v.label);
        if (it == s.labels.end()) continue;
        if (const auto n = number(it->second)) out.push_back(make_row(v.to, *n, now));
    }
    for (const auto& a : names_->info_args(info_key)) {
        const auto it = s.labels.find(a.label);
        if (it == s.labels.end()) continue;
        info_args_[a.to] = it->second;
        args_dirty_ = true;
    }
}

void WindowAggregator::emit_args(TimePoint now, std::vector<MetricRow>& out) {
    // One row for every engine: paired attributes under their shared names, the rest under the engine's.
    auto row = make_row(SignalNames::args_key(), 1.0, now);
    for (const auto& [k, v] : last_config_) row.attributes[names_->arg_name(k)] = v;
    for (const auto& [k, v] : info_args_) row.attributes[k] = v;
    out.push_back(std::move(row));
    for (const auto& [k, v] : last_config_)
        if (const auto key = names_->arg_value(k))
            if (const auto n = number(v)) out.push_back(make_row(*key, *n, now));
}

Batch WindowAggregator::close_rows(const std::vector<Sample>* samples, const std::vector<GpuReading>* gpu,
                                   TimePoint now) {
    Batch b = header();
    attach_source(b);  // a window that never emitted a batch still gets its source from its closing one
    b.closed_at = now;

    // Coverage is recorded even when the final scrape failed: that is when it matters most.
    WindowCoverage coverage;
    coverage.ticks_expected = static_cast<std::uint64_t>(std::round(std::chrono::duration<double>(now - start_) / tick_));
    coverage.ticks_taken = health_.ticks_taken;
    coverage.ticks_skipped = health_.ticks_skipped;
    coverage.scrape_failures = health_.scrape_failures;
    coverage.batches_dropped = health_.batches_dropped;
    b.coverage = coverage;
    health_ = {};

    if (gpu_) gpu_->deltas(gpu, now, b.rows);
    for (auto& [key, sum] : row_sums_) {
        for (std::size_t i = 0; i < sum.buckets.size(); ++i) {
            auto bucket = make_row(key, static_cast<double>(sum.buckets[i]), now);
            bucket.attributes["le"] = sum.src->buckets[i].second;
            b.rows.push_back(std::move(bucket));
            sum.buckets[i] = 0;
        }
        auto row = make_row(key, sum.sum, now);
        if (sum.src->shape != Shape::Counter) row.sample_count = sum.count;
        b.rows.push_back(std::move(row));
        sum.sum = 0;
        sum.count = 0;
    }
    if (!samples) return b;

    // A histogram series is a family of lines (buckets, sum, count) that share labels.
    // Sum and count become one row: value = sum, sample_count = count.
    struct Pending {
        std::string core_key;
        std::map<std::string, std::string> attrs;
        std::optional<double> sum;
        std::optional<double> count;
    };
    std::map<std::string, Pending> histograms;

    for (const auto& s : *samples) {
        const auto m = table_.resolve(s.name);
        if (!m) continue;  // unmapped names are recorded once, at first sight (record_unmapped)
        const auto& e = table_.entries()[m->entry_index];
        const auto* ops = ops_[m->entry_index];
        if (e.shape == Shape::Counter) {
            push_row(b.rows, m->entry_index, s, m->attributes, delta(series_key(s), s.value), now);
        } else if (e.shape == Shape::Histogram || e.shape == Shape::HistogramSumCount) {
            const double d = delta(series_key(s), s.value);
            if (m->component == Component::Bucket) {
                // sum/count-only: buckets are recognized, then dropped. Bucket counts are not scaled.
                if (e.shape != Shape::Histogram || (ops && ops->drop_buckets)) continue;
                push_row(b.rows, m->entry_index, s, m->attributes, d, now, false);
                continue;
            }
            if (ops && !ops->kept(s.labels)) continue;
            auto attrs = ops ? ops->attributes(attributes_for(s, m->attributes)) : attributes_for(s, m->attributes);
            if (names_) names_->shared_attributes(attrs);
            std::string id = e.core_key;
            for (const auto& [k, v] : attrs) id += '\x1f' + k + '=' + v;
            auto& p = histograms[id];
            p.core_key = stored_key_[m->entry_index];
            p.attrs = std::move(attrs);
            auto& slot = m->component == Component::Sum ? p.sum : p.count;  // added up: ops may merge series
            slot = slot.value_or(0) + (m->component == Component::Sum && ops ? ops->value(d) : d);
        }
    }

    for (auto& [id, p] : histograms) {
        if (!p.sum) continue;
        auto row = make_row(p.core_key, *p.sum, now);
        if (p.count) row.sample_count = static_cast<std::int64_t>(*p.count);
        row.attributes = std::move(p.attrs);
        b.rows.push_back(std::move(row));
    }
    return b;
}

std::vector<Batch> WindowAggregator::on_scrape(const std::vector<Sample>& samples, TimePoint now,
                                               const std::vector<GpuReading>* gpu) {
    std::vector<Batch> out;
    if (auto closing = check_restart(samples, gpu)) out.push_back(std::move(*closing));  // deltas up to the last scrape
    if (!open_) {
        health_ = {};  // failures and skips before the first successful scrape belong to no window
        begin_window(now, samples, gpu);
    } else if (now + tick_ / 2 >= planned_end_) {  // nearest tick: one a few ms early must not cost a whole tick
        out.push_back(close_rows(&samples, gpu, now));
        begin_window(now, samples, gpu);
    }

    last_scrape_ = now;
    remember(samples, gpu);
    ++health_.ticks_taken;  // after the boundary handling: this scrape's gauges belong to the current window
    Batch gauges = header();
    collect_gauges(samples, now, gauges.rows);
    if (pending_config_) {
        // Only allowed settings are kept, so a credential in the engine's reply or the launch file is never
        // stored; without signal names there is no allowlist, and no server args are stored at all.
        last_config_.clear();
        if (names_)
            for (auto& [k, v] : *pending_config_)
                if (names_->arg_allowed(k)) last_config_.emplace(k, std::move(v));
        pending_config_.reset();
        args_dirty_ = names_ != nullptr;
    }
    if (args_dirty_ && !table_.engine().empty()) emit_args(now, gauges.rows);
    args_dirty_ = false;
    if (gpu_ && gpu) gpu_->gauges(*gpu, now, gauges.rows);
    if (!gauges.rows.empty()) {
        attach_source(gauges);
        out.push_back(std::move(gauges));
    }
    return out;
}

std::optional<Batch> WindowAggregator::log_rows(const std::vector<LogRecord>& records, TimePoint now) {
    if (!open_ || records.empty()) return std::nullopt;
    Batch b = header();
    b.rows.reserve(records.size());
    for (const auto& r : records) {
        if (names_)
            for (const auto& src : names_->row_sources(r.key)) {
                std::optional<double> v = src.value == "count" ? 1.0 : r.value;
                if (src.value != "value" && src.value != "count") {
                    const auto it = r.attributes.find(src.value);
                    v = it == r.attributes.end() ? std::nullopt : number(it->second);
                }
                if (!v) continue;
                auto& sum = row_sums_.try_emplace(src.key, RowSum{&src, 0, 0, std::vector<std::int64_t>(src.buckets.size())})
                                .first->second;
                sum.sum += *v;
                ++sum.count;
                for (std::size_t i = 0; i < src.buckets.size(); ++i)
                    if (*v <= src.buckets[i].first) ++sum.buckets[i];
            }
        const auto* renamed = names_ ? names_->log_name(r.key) : nullptr;
        auto row = make_row(renamed ? renamed->key : r.key, r.value, now);
        row.attributes = r.attributes;
        if (renamed && !renamed->labels.empty()) {
            row.attributes.clear();
            for (const auto& [k, v] : r.attributes) {
                const auto it = renamed->labels.find(k);
                row.attributes[it == renamed->labels.end() ? k : it->second] = v;
            }
        }
        if (names_) names_->shared_attributes(row.attributes);
        b.rows.push_back(std::move(row));
    }
    attach_source(b);
    return b;
}

std::optional<Batch> WindowAggregator::close_at_last_scrape() {
    if (!open_) return std::nullopt;
    open_ = false;
    // One tick past the last scrape, so the window holds as many ticks as it took. The window ends
    // before the restart or the pause, so the previous scrape's values give its deltas.
    return close_rows(&prev_samples_, prev_gpu_ok_ ? &prev_gpu_ : nullptr, last_scrape_ + tick_);
}

std::optional<Batch> WindowAggregator::close(const std::vector<Sample>* final_samples, TimePoint now,
                                             const std::vector<GpuReading>* final_gpu) {
    if (!open_) return std::nullopt;
    // The engine or a GPU restarted after the last tick: close at the last good scrape, as on_scrape does. A GPU
    // reset counts even when the final engine scrape failed.
    static const std::vector<Sample> kNone;
    if (auto closing = check_restart(final_samples ? *final_samples : kNone, final_gpu)) return closing;
    open_ = false;
    return close_rows(final_samples, final_gpu, now);
}

std::vector<Batch> WindowAggregator::close_final(const std::vector<Sample>* final_samples, TimePoint now,
                                                 const std::vector<GpuReading>* final_gpu,
                                                 const std::vector<LogRecord>& records) {
    std::vector<Batch> out;
    static const std::vector<Sample> kNone;
    if (auto closing = check_restart(final_samples ? *final_samples : kNone, final_gpu)) {
        out.push_back(std::move(*closing));
        return out;
    }
    // The last log rows ride in the closing batch: both are stamped `now`, so as two batches a retry counting the
    // closing time's rows would take the log rows for the deltas and skip them.
    auto rows = log_rows(records, now);
    auto closing = close(final_samples, now, final_gpu);
    if (closing && rows) {
        for (auto& r : rows->rows) closing->rows.push_back(std::move(r));
    } else if (rows) {
        out.push_back(std::move(*rows));
    }
    if (closing) out.push_back(std::move(*closing));
    return out;
}

bool WindowAggregator::restart_markers_moved(const std::vector<Sample>& samples) {
    bool moved = false;
    for (const auto& s : samples) {
        const auto m = table_.resolve(s.name);
        if (!m || table_.entries()[m->entry_index].shape != Shape::GaugeOnChange) continue;
        const auto [it, first] = marker_last_.try_emplace(series_key(s), s.value);
        if (first || it->second == s.value || (std::isnan(it->second) && std::isnan(s.value))) continue;
        it->second = s.value;
        moved = true;
    }
    return moved;
}

std::optional<Batch> WindowAggregator::check_restart(const std::vector<Sample>& samples,
                                                     const std::vector<GpuReading>* gpu) {
    // Every check runs, so each scrape's values are remembered for the next one.
    const bool counter_down = counters_reset(samples);
    const bool marker_moved = restart_markers_moved(samples);
    const bool gpu_reset = gpu_ && gpu && gpu_->counters_reset(*gpu);
    if (counter_down || marker_moved) {
        engine_restart_ = true;
        // The new engine's info lines (its cache config) are stored again, even when they equal an earlier
        // engine's: a rollback A -> B -> A must not keep B's capacity, block size and dtype.
        info_seen_.clear();
        info_args_.clear();
    }
    if (!open_ || !(counter_down || marker_moved || gpu_reset)) return std::nullopt;
    ++resets_;
    return close_at_last_scrape();
}

}  // namespace gitm
