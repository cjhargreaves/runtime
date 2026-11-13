#include "aggregator.h"

#include <cmath>
#include <map>

#include "text.h"

namespace gitm {

namespace {

bool is_vllm(std::string_view name) { return in_engine_family(name, "vllm"); }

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

}  // namespace

WindowAggregator::WindowAggregator(const AliasTable& table, std::string host_name, std::chrono::milliseconds window_length,
                                   std::chrono::milliseconds tick, const FieldTable* gpu_fields)
    : table_(table), host_name_(std::move(host_name)), length_(window_length), tick_(tick) {
    if (gpu_fields) gpu_.emplace(*gpu_fields, host_name_);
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
    // *_created is prometheus_client's bookkeeping timestamp, not a metric. Non-vLLM
    // lines (python_*, process_*) are not ours to triage.
    if (!is_vllm(s.name) || ends_with(s.name, "_created")) return;
    if (unmapped_seen_.find(s.name) != unmapped_seen_.end()) return;
    unmapped_seen_.insert(s.name);
    auto row = make_row("vllm.unmapped." + s.name.substr(5), s.value, now);  // 5 = len("vllm:")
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
        if (e.shape != Shape::Gauge && e.shape != Shape::Info) continue;
        auto row = make_row(e.core_key, s.value, now);
        row.attributes = attributes_for(s, m->attributes);
        out.push_back(std::move(row));
    }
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
        if (e.shape == Shape::Counter) {
            auto row = make_row(e.core_key, delta(series_key(s), s.value), now);
            row.attributes = attributes_for(s, m->attributes);
            b.rows.push_back(std::move(row));
        } else if (e.shape == Shape::Histogram || e.shape == Shape::HistogramSumCount) {
            const double d = delta(series_key(s), s.value);
            if (m->component == Component::Bucket) {
                if (e.shape != Shape::Histogram) continue;  // sum/count-only: buckets are recognized, then dropped
                auto row = make_row(e.core_key, d, now);
                row.attributes = attributes_for(s, m->attributes);
                b.rows.push_back(std::move(row));
                continue;
            }
            auto attrs = attributes_for(s, m->attributes);
            std::string id = e.core_key;
            for (const auto& [k, v] : attrs) id += '\x1f' + k + '=' + v;
            auto& p = histograms[id];
            p.core_key = e.core_key;
            p.attrs = std::move(attrs);
            (m->component == Component::Sum ? p.sum : p.count) = d;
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
    // Both checks always run, so each scrape's values are remembered for the next one.
    const bool vllm_reset = counters_reset(samples);
    const bool gpu_reset = gpu_ && gpu && gpu_->counters_reset(*gpu);
    if (open_ && (vllm_reset || gpu_reset)) {
        ++resets_;
        if (auto closing = close_at_last_scrape()) out.push_back(std::move(*closing));  // deltas up to the last scrape
    }
    if (!open_) {
        health_ = {};  // failures and skips before the first successful scrape belong to no window
        begin_window(now, samples, gpu);
    } else if (now >= planned_end_) {
        out.push_back(close_rows(&samples, gpu, now));
        begin_window(now, samples, gpu);
    }

    last_scrape_ = now;
    remember(samples, gpu);
    ++health_.ticks_taken;  // after the boundary handling: this scrape's gauges belong to the current window
    Batch gauges = header();
    collect_gauges(samples, now, gauges.rows);
    if (gpu_ && gpu) gpu_->gauges(*gpu, now, gauges.rows);
    if (!gauges.rows.empty()) {
        attach_source(gauges);
        out.push_back(std::move(gauges));
    }
    return out;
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
    // The engine or a GPU restarted after the last tick: close at the last good scrape, as on_scrape does.
    // Both checks run, so each scrape's values are remembered, and a GPU reset counts even when the
    // final engine scrape failed.
    const bool engine_reset = final_samples && counters_reset(*final_samples);
    const bool gpu_reset = gpu_ && final_gpu && gpu_->counters_reset(*final_gpu);
    if (engine_reset || gpu_reset) {
        ++resets_;
        return close_at_last_scrape();
    }
    open_ = false;
    return close_rows(final_samples, final_gpu, now);
}

}  // namespace gitm
