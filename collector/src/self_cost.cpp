#include "self_cost.h"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace gitm {

namespace {

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

double process_cpu_seconds() {
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
    return static_cast<double>(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) +
           1e-6 * static_cast<double>(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}

}  // namespace

ProcessSample read_process_sample() {
    ProcessSample s;
    s.cpu_seconds = process_cpu_seconds();
#if defined(__linux__)
    // /proc/self/statm: size resident shared ... in pages.
    if (std::ifstream statm("/proc/self/statm"); statm) {
        unsigned long long size = 0, resident = 0;
        statm >> size >> resident;
        s.rss_bytes = resident * static_cast<unsigned long long>(sysconf(_SC_PAGESIZE));
    }
    if (std::ifstream status("/proc/self/status"); status) {
        std::string line;
        while (std::getline(status, line)) {
            if (line.rfind("Threads:", 0) == 0) {
                s.threads = std::atoi(line.c_str() + 8);
                break;
            }
        }
    }
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
        s.rss_bytes = info.resident_size;
    thread_act_array_t threads = nullptr;
    mach_msg_type_number_t n = 0;
    if (task_threads(mach_task_self(), &threads, &n) == KERN_SUCCESS) {
        s.threads = static_cast<int>(n);
        for (mach_msg_type_number_t i = 0; i < n; ++i) mach_port_deallocate(mach_task_self(), threads[i]);
        vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads), n * sizeof(thread_t));
    }
#endif
    return s;
}

SelfCost::SelfCost(std::string host_name, long pid, std::chrono::seconds log_interval, Sink sink, Reader reader,
                   Clock::time_point start)
    : host_name_(std::move(host_name)),
      pid_(pid),
      interval_(log_interval),
      sink_(std::move(sink)),
      reader_(std::move(reader)),
      start_(start),
      last_record_(start),
      interval_start_(start),
      last_cpu_seconds_(reader_().cpu_seconds) {}

void SelfCost::add(Acc& a, const TickCost& t, double cpu_percent, const ProcessSample& s) {
    ++a.n;
    a.tick_sum += t.tick_ms;
    a.tick_max = std::max(a.tick_max, t.tick_ms);
    a.scrape_sum += t.prom_scrape_ms;
    a.gpu_sum += t.gpu_poll_ms;
    a.merge_sum += t.merge_ms;
    a.emit_sum += t.emit_ms;
    a.cpu_sum += cpu_percent;
    a.cpu_max = std::max(a.cpu_max, cpu_percent);
    a.rss_last = s.rss_bytes;
    a.rss_max = std::max(a.rss_max, s.rss_bytes);
    a.threads_last = s.threads;
    a.threads_max = std::max(a.threads_max, s.threads);
    a.backlog_max = std::max(a.backlog_max, t.backlog_rows);
    a.dropped_sum += t.dropped;
}

void SelfCost::record(const TickCost& tick, Clock::time_point now) {
    const auto sample = reader_();
    const double wall = std::chrono::duration<double>(now - last_record_).count();
    // CPU % of one core since the previous tick; a pause or a clock hiccup must not give nonsense.
    const double cpu_percent =
        wall > 0 ? std::max(0.0, 100.0 * (sample.cpu_seconds - last_cpu_seconds_) / wall) : 0.0;
    last_cpu_seconds_ = sample.cpu_seconds;
    last_record_ = now;

    add(interval_acc_, tick, cpu_percent, sample);
    add(run_acc_, tick, cpu_percent, sample);
    ++tick_hist_[tick_bucket(tick.tick_ms)];

    if (interval_.count() > 0 && now - interval_start_ >= interval_) {
        sink_(json(interval_acc_, std::chrono::duration<double>(now - interval_start_).count(), false));
        interval_acc_ = Acc{};
        interval_start_ = now;
    }
}

// The smallest bucket whose upper bound is at least the value, so a percentile read back from the
// buckets is never below the true one and is at most one bucket (5%) above it.
std::size_t SelfCost::tick_bucket(double ms) {
    if (!(ms > kTickMinMs)) return 0;
    const auto i = static_cast<std::size_t>(std::ceil(std::log(ms / kTickMinMs) / std::log(kTickStep)));
    return std::min(i, kTickBuckets - 1);
}

double SelfCost::tick_percentile(double fraction) const {
    const auto rank = static_cast<std::uint64_t>(fraction * static_cast<double>(run_acc_.n - 1));  // 0-based
    std::uint64_t seen = 0;
    for (std::size_t i = 0; i < kTickBuckets; ++i) {
        seen += tick_hist_[i];
        if (seen > rank) return std::min(kTickMinMs * std::pow(kTickStep, static_cast<double>(i)), run_acc_.tick_max);
    }
    return run_acc_.tick_max;
}

std::string SelfCost::json(const Acc& a, double seconds, bool with_p95) const {
    nlohmann::json j;
    j["host.name"] = host_name_;
    j["service.instance.id"] = host_name_ + ":" + std::to_string(pid_);
    j["seconds"] = round3(seconds);
    j["ticks"] = a.n;
    const double n = a.n ? static_cast<double>(a.n) : 1.0;

    j["gitm.collector.process.cpu_percent"] = {{"mean", round3(a.cpu_sum / n)}, {"max", round3(a.cpu_max)}};
    j["gitm.collector.process.rss_bytes"] = {{"last", a.rss_last}, {"max", a.rss_max}};
    j["gitm.collector.process.thread_count"] = {{"last", a.threads_last}, {"max", a.threads_max}};

    nlohmann::json tick = {{"mean", round3(a.tick_sum / n)}, {"max", round3(a.tick_max)}};
    if (with_p95 && a.n > 0) tick["p95"] = round3(tick_percentile(0.95));
    j["gitm.collector.tick.duration_ms"] = tick;
    j["gitm.collector.stage.duration_ms"] = {{"prom_scrape", round3(a.scrape_sum / n)},
                                             {"gpu_poll", round3(a.gpu_sum / n)},
                                             {"merge", round3(a.merge_sum / n)},
                                             {"emit", round3(a.emit_sum / n)}};
    j["gitm.collector.backlog_depth"] = {{"max", a.backlog_max}};
    j["gitm.collector.dropped_count"] = a.dropped_sum;
    return j.dump();
}

std::string SelfCost::summary(Clock::time_point now) const {
    return json(run_acc_, std::chrono::duration<double>(now - start_).count(), true);
}

}  // namespace gitm
