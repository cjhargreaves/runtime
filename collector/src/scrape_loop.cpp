#include "scrape_loop.h"


#include <algorithm>
#include <cstdio>
#include <unordered_set>

#include "prometheus_parser.h"

namespace gitm {

namespace {

using Clock = std::chrono::steady_clock;

const std::vector<Sample> kNoSamples;  // a gpu-only tick's engine samples

std::uint64_t micros_since(Clock::time_point t0) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
}

}  // namespace

ScrapeLoop::ScrapeLoop(LoopConfig config, const AliasTable& table, std::unique_ptr<Fetcher> fetcher, DbFactory db_factory,
                       std::unique_ptr<GpuSource> gpu, const FieldTable* gpu_fields)
    : config_(std::move(config)),
      table_(table),
      fetcher_(std::move(fetcher)),
      db_factory_(std::move(db_factory)),
      gpu_(std::move(gpu)),
      gpu_fields_(gpu_fields) {}

ScrapeLoop::~ScrapeLoop() { stop(); }

void ScrapeLoop::start() {
    if (started_) return;
    started_ = true;
    writer_ = std::thread(&ScrapeLoop::writer_thread, this);
    scrape_ = std::thread(&ScrapeLoop::scrape_thread, this);
}

void ScrapeLoop::stop() {
    if (!started_) return;
    started_ = false;
    {
        std::lock_guard<std::mutex> lock(stop_mu_);
        stop_ = true;
    }
    stop_cv_.notify_all();
    scrape_.join();  // its last act is to enqueue the closing batch
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        scrape_done_ = true;
    }
    queue_cv_.notify_all();
    writer_.join();
}

void ScrapeLoop::abort() {
    if (!started_) return;
    aborted_ = true;
    stop();
}

bool ScrapeLoop::enqueue(Batch batch) {
    // Every closing batch passes here (boundary, reset, pause, stop), so each window takes the cost of
    // the ticks since the previous one closed.
    if (batch.closed_at && self_cost_) batch.self_cost = self_cost_->take_window();
    const auto rows = batch.rows.size();
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        // A closing batch is never shed: losing it loses the window's deltas and coverage. There is
        // at most one per window, so memory stays bounded.
        if (!batch.closed_at && queue_.size() >= config_.max_queued_batches) {
            ++stats_.batches_dropped;
            return false;
        }
        queue_.push_back(std::move(batch));
        queued_rows_ += rows;
    }
    queue_cv_.notify_one();
    return true;
}

void ScrapeLoop::scrape_thread() {
    WindowAggregator aggregator(table_, config_.host_name, config_.window, config_.tick, gpu_fields_, signal_names_);
    std::string body;
    body.reserve(1 << 16);  // reused every tick
    std::vector<GpuReading> gpu_readings;
    gpu_readings.reserve(1024);  // reused every tick
    bool failing = false;
    bool gpu_failing = false;
    bool gpu_reconnect_logged = false;  // one line per outage, not one per attempt
    Clock::time_point next_gpu_reconnect{};
    const auto refresh_version = [&] {
        if (!version_probe_) return;
        try {
            auto info = version_probe_();
            if (!info.version.empty()) aggregator.set_engine_version(std::move(info.version));
            if (!info.config.empty()) aggregator.set_engine_config(std::move(info.config));
        } catch (...) {  // the version is a label, not worth a failed tick
        }
    };
    refresh_version();

    std::optional<SelfCost> self_cost;
    if (config_.self_cost) self_cost.emplace();
    self_cost_ = self_cost ? &*self_cost : nullptr;
    auto ms_since = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };

    // One GPU poll: the readings, or null when it failed (counted, logged once per outage, and the source
    // asked to reconnect now and then). Null too when there is no GPU source.
    const auto read_gpu = [&](TickCost& cost) -> const std::vector<GpuReading>* {
        if (!gpu_) return nullptr;
        const auto tg = Clock::now();
        const std::vector<GpuReading>* gpu = nullptr;
        if (gpu_->read(gpu_readings)) {
            gpu = &gpu_readings;
            if (gpu_failing) std::fprintf(stderr, "collector: GPU reads recovered\n");
            gpu_failing = false;
            gpu_reconnect_logged = false;
        } else {
            ++stats_.gpu_read_failures;
            if (!gpu_failing) std::fprintf(stderr, "collector: GPU read failed: %s\n", gpu_->last_error().c_str());
            gpu_failing = true;
            // The host engine behind the source may have restarted: ask it to reconnect and
            // restore its watches, not on every tick, so a host engine that is down costs little.
            if (tg >= next_gpu_reconnect) {
                next_gpu_reconnect = tg + config_.gpu_reconnect_interval;
                if (gpu_->reconnect()) {
                    std::fprintf(stderr, "collector: GPU source reconnected\n");
                } else if (!gpu_reconnect_logged) {
                    gpu_reconnect_logged = true;
                    std::fprintf(stderr, "collector: GPU reconnect failed (retrying every %lld s): %s\n",
                                 static_cast<long long>(config_.gpu_reconnect_interval.count() / 1000),
                                 gpu_->last_error().c_str());
                }
            }
        }
        cost.gpu_poll_ms = ms_since(tg);
        return gpu;
    };

    // The engine log's new lines, parsed; empty when there is no log or nothing new. A failed read is counted
    // and logged once per outage, and tried again on the next tick (the file may not exist yet).
    std::optional<EngineLogParser> log_parser;
    if (log_ && log_lines_) log_parser.emplace(*log_lines_);
    std::vector<std::string> log_text;
    std::vector<LogRecord> log_records;
    bool log_failing = false;
    const auto read_log = [&](TickCost& cost) -> const std::vector<LogRecord>& {
        log_records.clear();
        if (!log_parser) return log_records;
        const auto tl = Clock::now();
        log_text.clear();
        if (log_->read(log_text)) {
            if (log_failing) std::fprintf(stderr, "collector: engine log readable again\n");
            log_failing = false;
        } else {
            ++stats_.log_read_failures;
            if (!log_failing)
                std::fprintf(stderr, "collector: engine log: %s (trying again every tick)\n", log_->last_error().c_str());
            log_failing = true;
        }
        for (const auto& line : log_text) log_parser->parse(line, log_records);
        stats_.log_lines_unparsed = log_parser->unparsed();
        stats_.log_lines_missed = log_parser->missed();
        cost.log_read_ms += ms_since(tl);
        return log_records;
    };

    const auto wall = [this] { return config_.wall_clock ? config_.wall_clock() : std::chrono::system_clock::now(); };
    const auto pause_threshold = config_.pause_threshold.count() > 0
                                     ? config_.pause_threshold
                                     : std::max(std::chrono::milliseconds(5000), 5 * config_.tick);
    std::optional<Clock::time_point> prev_steady;
    TimePoint prev_wall{};
    // Compares how far the wall clock and the loop's own clock moved between two instants. Over the
    // threshold, the open window is closed at its last good tick, with the deltas up to it, so no window ever
    // spans the gap. Returns whether it did.
    const auto check_clock = [&](TimePoint wall_a, Clock::time_point steady_a, TimePoint wall_b,
                                 Clock::time_point steady_b) {
        const auto drift = std::chrono::duration_cast<std::chrono::milliseconds>(wall_b - wall_a) -
                           std::chrono::duration_cast<std::chrono::milliseconds>(steady_b - steady_a);
        if (drift <= pause_threshold && -drift <= pause_threshold) return false;
        ++stats_.pauses_detected;
        std::fprintf(stderr,
                     "collector: the wall clock moved %lld s against the loop's clock (a pause or a clock step); "
                     "closing the open window at its last good tick, with its deltas up to it\n",
                     static_cast<long long>(drift.count() / 1000));
        if (auto closing = aggregator.close_at_last_scrape())
            if (!enqueue(std::move(*closing))) aggregator.note_dropped_batch();
        return true;
    };

    auto next = Clock::now();
    while (true) {
        const auto t0 = Clock::now();
        // A suspended machine or a stepped clock moves the wall clock but not the loop's own: the
        // window open across the gap is closed at its last good tick, and a new one starts after.
        const auto wall_now = wall();
        if (prev_steady) check_clock(prev_wall, *prev_steady, wall_now, t0);
        prev_steady = t0;
        prev_wall = wall_now;
        TickCost cost;
        // Feeds one good tick to the aggregator and queues what it returns.
        // The engine log is read here, on good ticks only: on a failed one its lines wait in the file.
        const auto aggregate = [&](const std::vector<Sample>& samples, const std::vector<GpuReading>* gpu) {
            const auto& logged = read_log(cost);
            const auto ta = Clock::now();
            // The clock can step during the fetch or the GPU read; check again so that scrape
            // cannot close a window across the jump with deltas.
            const auto wall_scrape = wall();
            const auto steady_scrape = Clock::now();
            if (check_clock(wall_now, t0, wall_scrape, steady_scrape)) {
                prev_steady = steady_scrape;  // the jump is dealt with; the next tick must not count it again
                prev_wall = wall_scrape;
            }
            const auto resets_before = aggregator.resets_detected();
            // A restart closes the old window first; the version and config are read again before the next
            // window opens, so it is stamped with the new engine's.
            std::vector<Batch> batches;
            if (auto closing = aggregator.check_restart(samples, gpu)) batches.push_back(std::move(*closing));
            const bool engine_restarted = aggregator.take_engine_restart();
            if (engine_restarted) refresh_version();
            for (auto& b : aggregator.on_scrape(samples, wall_scrape, gpu)) batches.push_back(std::move(b));
            // On a restart tick the lines just read may be the old engine's last ones; they are dropped rather than
            // counted under the new engine's window.
            if (!engine_restarted)
                if (auto rows = aggregator.log_rows(logged, wall_scrape)) batches.push_back(std::move(*rows));
            if (aggregator.resets_detected() != resets_before) {
                ++stats_.counter_resets_detected;
                std::fprintf(stderr,
                             "collector: the engine or a GPU restarted (a counter went down or its start time "
                             "changed); closed the open "
                             "window at its last good tick, with its deltas up to it\n");
            }
            cost.merge_ms += ms_since(ta);
            const auto te = Clock::now();
            for (auto& batch : batches)
                if (!enqueue(std::move(batch))) aggregator.note_dropped_batch();
            cost.emit_ms = ms_since(te);
        };

        if (!fetcher_) {
            // No engine (--mode gpu-only): the GPU read takes the scrape's place and drives the windows,
            // and a failed read is the tick's failure.
            if (const auto* gpu = read_gpu(cost)) {
                aggregate(kNoSamples, gpu);
            } else {
                ++stats_.scrape_failures;
                aggregator.note_scrape_failure();
            }
        } else if (!fetcher_->fetch(body)) {
            cost.prom_scrape_ms = ms_since(t0);
            ++stats_.scrape_failures;
            aggregator.note_scrape_failure();
            if (!failing) std::fprintf(stderr, "collector: scrape failed: %s\n", fetcher_->last_error().c_str());
            failing = true;
        } else {
            cost.prom_scrape_ms = ms_since(t0);
            if (failing) {
                std::fprintf(stderr, "collector: scrape recovered\n");
                refresh_version();
            }
            failing = false;
            const auto tp = Clock::now();
            const auto parsed = parse_exposition(body);
            cost.merge_ms += ms_since(tp);
            stats_.skipped_lines += parsed.skipped;
            if (parsed.samples.empty()) {
                ++stats_.scrape_failures;  // a 200 with no samples is the wrong endpoint, not an idle server
                aggregator.note_scrape_failure();
            } else {
                aggregate(parsed.samples, read_gpu(cost));
            }
        }
        ++stats_.ticks;
        const auto us = micros_since(t0);
        stats_.last_tick_us = us;
        if (us > stats_.max_tick_us) stats_.max_tick_us = us;
        if (self_cost) {
            cost.tick_ms = static_cast<double>(us) / 1000.0;
            cost.backlog_rows = queued_rows_.load();
            self_cost->record(cost, Clock::now());
        }

        // Absolute deadlines: a slow tick does not push every later tick back. If a tick
        // ran past the next deadline, skip the missed ones rather than burst to catch up.
        next += config_.tick;
        const auto now = Clock::now();
        if (now > next) {
            const auto skipped = static_cast<std::uint64_t>((now - next) / config_.tick) + 1;
            stats_.tick_overruns += skipped;
            aggregator.note_skipped_ticks(skipped);
            next = now + config_.tick;
        }
        std::unique_lock<std::mutex> lock(stop_mu_);
        if (stop_cv_.wait_until(lock, next, [this] { return stop_; })) break;
    }

    if (aborted_) {  // no longer the host's collector: nothing more to scrape or write
        self_cost_ = nullptr;
        return;
    }
    // Close the open window, using one last scrape if the endpoint still answers (with no engine, the
    // GPU read alone gives the closing deltas).
    const auto last_wall = prev_wall;
    const auto last_steady = prev_steady.value_or(Clock::now());
    const std::vector<GpuReading>* final_gpu = gpu_ && gpu_->read(gpu_readings) ? &gpu_readings : nullptr;
    const bool fetched = fetcher_ && fetcher_->fetch(body);
    // Stamped after the final reads, so the window's end covers what its last counters include.
    const auto now = wall();
    if (prev_steady) check_clock(last_wall, last_steady, now, Clock::now());
    TickCost final_cost;  // not recorded: the window's cost was taken at its last tick
    // A restart is checked before the last log records are assigned (close_final), so they never land in the
    // old engine's window.
    const auto& final_log = read_log(final_cost);
    std::vector<Batch> final_batches;
    if (fetched) {
        const auto parsed = parse_exposition(body);
        final_batches = aggregator.close_final(parsed.samples.empty() ? nullptr : &parsed.samples, now, final_gpu, final_log);
    } else {
        final_batches = aggregator.close_final(nullptr, now, final_gpu, final_log);
    }
    for (auto& b : final_batches) enqueue(std::move(b));
    self_cost_ = nullptr;
}

// Closing batches that failed to write wait here, oldest first, and are retried before every new
// batch, so an outage shorter than kMaxOutage loses no deltas. The queue holds that many windows, so it
// follows the window length. Past it the oldest is given up on; its window stays open in the database
// and the next sweep closes it.
constexpr std::chrono::minutes kMaxOutage{10};

std::size_t max_pending_closing(std::chrono::milliseconds window) {
    const auto n = (kMaxOutage + window - std::chrono::milliseconds(1)) / window;  // rounded up
    return static_cast<std::size_t>(std::max<std::int64_t>(n, 1));
}

struct ScrapeLoop::WriterState {
    std::unique_ptr<Database> db;
    std::unordered_map<std::uint64_t, std::string> ids;     // window_seq -> generated window_id, open in the database
    std::unordered_map<std::uint64_t, std::uint64_t> lost;  // window_seq -> batches that failed to write
    std::deque<Batch> pending;                               // closing batches that failed to write
    // Closing batches whose insert failed with the outcome unknown: the commit may have landed
    // before the reply was lost, so a retry counts the window's rows before inserting again.
    std::unordered_set<std::uint64_t> uncertain;
    bool need_sweep = false;                                 // the current connection has not swept yet
};

void ScrapeLoop::sweep(WriterState& w) {
    // Windows this process has open (including ones whose closing batch is waiting for a retry) are
    // not stale. Anything else with NULL coverage is: an earlier run's, or one this process gave up on.
    std::vector<std::string> live;
    for (const auto& [seq, id] : w.ids)
        if (!id.empty()) live.push_back(id);
    try {
        const auto closed = w.db->close_stale_windows(config_.host_name, live);
        w.need_sweep = false;
        stats_.stale_windows_closed += closed;
        if (closed > 0)
            std::fprintf(stderr, "collector: closed %zu window(s) left open by an earlier run or a lost connection\n",
                         closed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "collector: could not close stale windows (will retry on the next batch): %s\n", e.what());
    }
}

bool ScrapeLoop::try_write(Batch& batch, WriterState& w) {
    if (aborted_) return true;  // no connecting, sweeping or inserting once the host's lock is gone
    bool inserting = false;  // true while an insert's outcome is not yet known
    try {
        if (!w.db) {
            w.db = db_factory_();
            w.need_sweep = true;  // every new connection looks for windows left open
        }
        if (w.need_sweep) sweep(w);
        auto& id = w.ids[batch.window_seq];
        if (id.empty()) id = w.db->open_window(config_.host_name, batch.window_start, batch.window_planned_end, batch.source);
        if (!batch.rows.empty()) {
            for (auto& row : batch.rows) row.window_id = id;
            // Every row of a closing batch carries its close time, so the rows already there at that time
            // are this batch's: an earlier attempt that failed with the outcome unknown did commit.
            const auto already = w.uncertain.count(batch.window_seq) ? w.db->count_rows(id, *batch.closed_at) : std::size_t{0};
            if (already > 0) {
                if (already != batch.rows.size())
                    std::fprintf(stderr, "collector: window %llu has %zu of this batch's %zu rows already; not inserting again\n",
                                 static_cast<unsigned long long>(batch.window_seq), already, batch.rows.size());
                stats_.rows_written += already;
            } else {
                inserting = true;
                w.db->insert_metrics(batch.rows);
                inserting = false;
                stats_.rows_written += batch.rows.size();
            }
            // Committed: a retry of this batch must not insert them again.
            batch.rows.clear();
        }
        if (batch.closed_at) {
            // Batches this window lost to write errors count with the ones the queue shed, so its
            // coverage does not claim rows it never received. Counted once, here, even if the close
            // below fails and is retried.
            if (const auto it = w.lost.find(batch.window_seq); it != w.lost.end()) {
                if (batch.coverage) batch.coverage->batches_dropped += it->second;
                w.lost.erase(it);
            }
            w.db->close_window(id, *batch.closed_at, batch.coverage, batch.self_cost);
            w.ids.erase(batch.window_seq);
            w.uncertain.erase(batch.window_seq);
        }
        return true;
    } catch (const std::exception& e) {
        ++stats_.write_errors;
        std::fprintf(stderr, "collector: write failed: %s\n", e.what());
        // No connection (or none made): park the batch and reconnect on the next attempt.
        const bool outage = !w.db || !w.db->connected();
        // The connection died while the insert was in flight: the commit may have landed before the
        // reply was lost, so the retry counts the window's rows first.
        if (outage && inserting && batch.closed_at) w.uncertain.insert(batch.window_seq);
        if (outage) w.db.reset();
        if (const auto it = w.ids.find(batch.window_seq); it != w.ids.end() && it->second.empty()) w.ids.erase(it);
        if (w.db && w.db->connected()) {
            // Rejected on a live connection (a constraint, a bad row): a retry would fail the same
            // way, so give the batch up now rather than parking every later write behind it.
            if (batch.closed_at) {
                ++stats_.batches_dropped;
                w.ids.erase(batch.window_seq);  // left open with NULL coverage; the sweep closes it
                w.lost.erase(batch.window_seq);
                w.uncertain.erase(batch.window_seq);
                w.need_sweep = true;
            } else {
                ++w.lost[batch.window_seq];
            }
            return true;  // finished with this batch: not retried
        }
        w.db.reset();  // connection lost: reconnect on the next attempt
        return false;
    }
}

bool ScrapeLoop::retry_pending(WriterState& w) {
    while (!w.pending.empty()) {
        if (!try_write(w.pending.front(), w)) return false;  // still down: keep the rest for later
        w.pending.pop_front();
    }
    return true;
}

void ScrapeLoop::keep_or_lose(Batch&& batch, WriterState& w) {
    if (!batch.closed_at) {
        // Gauges are read again on the next tick, so a lost gauge batch costs one sample, not a window.
        ++w.lost[batch.window_seq];
        return;
    }
    if (w.pending.size() >= max_pending_closing(config_.window)) {
        const auto seq = w.pending.front().window_seq;
        std::fprintf(stderr,
                     "collector: giving up on the closing batch of window %llu after %zu waiting; "
                     "the next sweep closes it\n",
                     static_cast<unsigned long long>(seq), w.pending.size());
        ++stats_.batches_dropped;
        w.ids.erase(seq);  // no longer ours: the sweep may close its row
        w.uncertain.erase(seq);
        w.lost.erase(seq);
        w.pending.pop_front();
    }
    w.pending.push_back(std::move(batch));
}

void ScrapeLoop::write_batch(Batch& batch, WriterState& w, bool draining) {
    // While shutting down with no connection, a gauge batch is not worth a connect attempt; this and
    // the connect timeout bound the drain to the closing batches times the timeout.
    if (draining && !w.db && !batch.closed_at) {
        ++w.lost[batch.window_seq];
        return;
    }
    // Earlier closing batches go first. If one still fails the database is still down: skip this
    // batch's own attempt so a call never waits out two connect timeouts.
    if (!retry_pending(w) || !try_write(batch, w)) keep_or_lose(std::move(batch), w);
}

void ScrapeLoop::writer_thread() {
    WriterState w;
    while (true) {
        Batch batch;
        bool draining = false;
        {
            std::unique_lock<std::mutex> lock(queue_mu_);
            queue_cv_.wait(lock, [this] { return !queue_.empty() || scrape_done_; });
            if (queue_.empty() || aborted_) break;  // scrape_done_ and drained, or dropped on abort
            draining = scrape_done_;
            batch = std::move(queue_.front());
            queue_.pop_front();
            queued_rows_ -= batch.rows.size();
        }
        write_batch(batch, w, draining);
    }
    // One last try for closing batches still waiting; the first failure ends it, since the rest would
    // wait out the same timeout. Their windows stay open in the database for the next start's sweep.
    if (!aborted_ && !retry_pending(w))
        std::fprintf(stderr, "collector: %zu window(s) could not be closed before exit; the next start closes them\n",
                     w.pending.size());
}

}  // namespace gitm
