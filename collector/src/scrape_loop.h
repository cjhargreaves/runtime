#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "aggregator.h"
#include "alias_table.h"
#include "db.h"
#include "engine_detect.h"
#include "engine_log.h"
#include "fetcher.h"
#include "gpu_fields.h"
#include "gpu_source.h"
#include "log_tail.h"
#include "self_cost.h"

namespace gitm {

struct LoopConfig {
    std::string host_name;
    std::chrono::milliseconds tick{1000};
    std::chrono::milliseconds window{120000};
    // Batches waiting for the writer. When full, new batches are dropped and counted;
    // the scrape thread never waits on the database.
    std::size_t max_queued_batches = 1024;
    // The collector's own CPU, memory and timings, stored on each window's row when it closes.
    bool self_cost = false;
    // The wall clock, replaceable so a test can make it jump. Empty means system_clock::now().
    std::function<TimePoint()> wall_clock;
    // How far the wall clock may run ahead of (or behind) the loop's own clock between two ticks
    // before it counts as a pause or a clock step. 0 means the larger of 5 s and 5 ticks.
    std::chrono::milliseconds pause_threshold{0};
    // After a failed GPU read the loop asks the source to reconnect, at most this often.
    std::chrono::milliseconds gpu_reconnect_interval{10000};
};

// Counters the loop keeps about itself. Plain atomics so reading them never blocks it.
struct Stats {
    std::atomic<std::uint64_t> ticks{0};
    std::atomic<std::uint64_t> scrape_failures{0};
    std::atomic<std::uint64_t> tick_overruns{0};     // ticks skipped because a tick ran long
    std::atomic<std::uint64_t> skipped_lines{0};     // malformed exposition lines
    std::atomic<std::uint64_t> gpu_read_failures{0};  // GPU polls that failed (the tick still ran)
    std::atomic<std::uint64_t> log_read_failures{0};  // engine-log reads that failed (missing or unreadable file)
    std::atomic<std::uint64_t> log_lines_unparsed{0};  // engine-log lines that looked like ours but did not match
    std::atomic<std::uint64_t> log_lines_missed{0};    // gaps in a counted sequence (engine steps never seen)
    std::atomic<std::uint64_t> batches_dropped{0};   // queue full
    std::atomic<std::uint64_t> rows_written{0};
    std::atomic<std::uint64_t> write_errors{0};
    std::atomic<std::uint64_t> counter_resets_detected{0};  // engine or GPU restarts that closed a window early
    std::atomic<std::uint64_t> pauses_detected{0};       // wall-clock jumps that closed a window early
    std::atomic<std::uint64_t> stale_windows_closed{0};  // windows an earlier run left open, closed at startup
    std::atomic<std::uint64_t> last_tick_us{0};      // scrape+parse+aggregate time of the latest tick
    std::atomic<std::uint64_t> max_tick_us{0};
};

// Two threads. The scrape thread ticks on absolute deadlines: fetch, parse, aggregate,
// enqueue. The writer thread owns the database: it opens each window row, fills in the
// generated window_id, and inserts. Nothing on the scrape thread can block on Postgres.
class ScrapeLoop {
public:
    using DbFactory = std::function<std::unique_ptr<Database>()>;
    // Asks the engine for its version ("" when unknown) and config (SGLang server args). Runs on the
    // scrape thread, at startup and whenever a failed scrape recovers, so a restarted server with a new
    // version or new args is picked up.
    using VersionProbe = std::function<EngineInfo()>;

    // `gpu` and `gpu_fields` go together: the source is polled on every tick that the vLLM
    // scrape succeeds, and its rows join the same windows. `gpu_fields` must outlive the loop.
    // A null `fetcher` means no engine (--mode gpu-only): the GPU poll alone drives each tick.
    ScrapeLoop(LoopConfig config, const AliasTable& table, std::unique_ptr<Fetcher> fetcher, DbFactory db_factory,
               std::unique_ptr<GpuSource> gpu = nullptr, const FieldTable* gpu_fields = nullptr);
    // Optional; call before start().
    void set_version_probe(VersionProbe probe) { version_probe_ = std::move(probe); }
    // Optional; call before start(). The engine's log, read on every good tick; each parsed line is a row in the
    // open window. `lines` must outlive the loop.
    void set_engine_log(std::unique_ptr<LogSource> source, const EngineLogTable& lines) {
        log_ = std::move(source);
        log_lines_ = &lines;
    }
    // Optional; call before start(). Stores the one-to-one signals under their engine-agnostic key. `names`
    // must outlive the loop.
    void set_signal_names(const SignalNames& names) { signal_names_ = &names; }

    ~ScrapeLoop();

    void start();
    // Closes the open window (one last scrape if the endpoint answers), drains the
    // queue to the database, and joins both threads.
    void stop();
    // Stops without writing anything more: no final scrape, no closing batch, the queue and the batches waiting to
    // be retried are dropped, and the writer neither reconnects nor sweeps. For a collector that lost its host lock:
    // another one owns the host now, and flushing here would overlap its rows and shorten its open window. A write
    // already under way finishes; the windows left open are closed by the next start's sweep.
    void abort();

    const Stats& stats() const { return stats_; }

private:
    void scrape_thread();
    void writer_thread();
    bool enqueue(Batch batch);  // false when the queue was full and the batch was dropped
    SelfCost* self_cost_ = nullptr;  // the scrape thread's meter while it runs; enqueue puts its total on closing batches
    VersionProbe version_probe_;
    const SignalNames* signal_names_ = nullptr;
    // Writer-thread state: the connection, the windows this process has open in the database, and
    // the closing batches that still have to reach it.
    struct WriterState;
    void write_batch(Batch& batch, WriterState& w, bool draining);
    bool try_write(Batch& batch, WriterState& w);       // false when the connection failed (retry later); true when written or given up
    bool retry_pending(WriterState& w);                 // true when no closing batch is left waiting
    void keep_or_lose(Batch&& batch, WriterState& w);   // a failed closing batch waits; a failed gauge batch is counted lost
    void sweep(WriterState& w);                         // close windows nobody in this process has open

    LoopConfig config_;
    const AliasTable& table_;
    std::unique_ptr<Fetcher> fetcher_;
    DbFactory db_factory_;
    std::unique_ptr<GpuSource> gpu_;
    const FieldTable* gpu_fields_;
    std::unique_ptr<LogSource> log_;
    const EngineLogTable* log_lines_ = nullptr;
    Stats stats_;
    std::atomic<std::uint64_t> queued_rows_{0};

    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool stop_ = false;
    std::atomic<bool> aborted_{false};

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<Batch> queue_;
    bool scrape_done_ = false;

    std::thread scrape_;
    std::thread writer_;
    bool started_ = false;
};

// How many closing batches wait out a database outage: 10 minutes of windows, at least one.
std::size_t max_pending_closing(std::chrono::milliseconds window);

}  // namespace gitm
