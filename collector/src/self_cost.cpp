#include "self_cost.h"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>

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

SelfCost::SelfCost(Reader reader, Clock::time_point start)
    : reader_(std::move(reader)), last_record_(start), last_cpu_seconds_(reader_().cpu_seconds) {}

void SelfCost::record(const TickCost& t, Clock::time_point now) {
    const auto sample = reader_();
    const double wall = std::chrono::duration<double>(now - last_record_).count();
    // CPU % of one core since the previous tick; a pause or a clock hiccup must not give nonsense.
    const double cpu_percent =
        wall > 0 ? std::max(0.0, 100.0 * (sample.cpu_seconds - last_cpu_seconds_) / wall) : 0.0;
    last_cpu_seconds_ = sample.cpu_seconds;
    last_record_ = now;

    auto& a = acc_;
    ++a.n;
    a.tick_sum += t.tick_ms;
    a.tick_max = std::max(a.tick_max, t.tick_ms);
    a.scrape_sum += t.prom_scrape_ms;
    a.gpu_sum += t.gpu_poll_ms;
    a.log_sum += t.log_read_ms;
    a.merge_sum += t.merge_ms;
    a.emit_sum += t.emit_ms;
    a.cpu_sum += cpu_percent;
    a.cpu_max = std::max(a.cpu_max, cpu_percent);
    a.rss_last = sample.rss_bytes;
    a.rss_max = std::max(a.rss_max, sample.rss_bytes);
    a.threads_last = sample.threads;
    a.threads_max = std::max(a.threads_max, sample.threads);
    a.backlog_max = std::max(a.backlog_max, t.backlog_rows);
}

std::optional<WindowSelfCost> SelfCost::take_window() {
    const Acc a = acc_;
    acc_ = Acc{};
    if (a.n == 0) return std::nullopt;
    const double n = static_cast<double>(a.n);
    WindowSelfCost w;
    w.cpu_percent_mean = round3(a.cpu_sum / n);
    w.cpu_percent_max = round3(a.cpu_max);
    w.rss_bytes_last = a.rss_last;
    w.rss_bytes_max = a.rss_max;
    w.threads_last = a.threads_last;
    w.threads_max = a.threads_max;
    w.tick_ms_mean = round3(a.tick_sum / n);
    w.tick_ms_max = round3(a.tick_max);
    w.prom_scrape_ms_mean = round3(a.scrape_sum / n);
    w.gpu_poll_ms_mean = round3(a.gpu_sum / n);
    w.log_read_ms_mean = round3(a.log_sum / n);
    w.merge_ms_mean = round3(a.merge_sum / n);
    w.emit_ms_mean = round3(a.emit_sum / n);
    w.backlog_rows_max = a.backlog_max;
    return w;
}

}  // namespace gitm
