#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace gitm {

struct Options {
    std::string url;  // full metrics URL, e.g. http://localhost:8000/metrics
    std::string host_name;
    std::string db_url;
    std::string aliases_path;
    std::string gpu_source = "none";  // none | fake | dcgm (dcgm only in a build with -DGITM_WITH_DCGM=ON)
    std::string gpu_fields_path;
    std::string dcgm_host = "localhost";  // nv-hostengine to connect to, "host" or "host:port" (dcgm source only)
    std::chrono::milliseconds tick{1000};
    std::chrono::milliseconds window{120000};
    std::chrono::milliseconds fetch_timeout{0};  // 0 = derive from tick
    std::size_t max_queue = 1024;
    std::chrono::seconds stats_interval{0};  // 0 = print only the final summary
    std::chrono::seconds self_cost_interval{10};  // 0 = no periodic self-cost lines, final summary only
    bool help = false;
};

// Parses `args` (argv without the program name). On failure returns nullopt and puts a
// message in `error`. `env_db_url` is the fallback for --db (the caller passes GITM_PG_URL),
// and `default_host` / `default_aliases` fill the other two optional settings.
std::optional<Options> parse_options(const std::vector<std::string>& args, const std::string& env_db_url,
                                     const std::string& default_host, const std::string& default_aliases,
                                     const std::string& default_gpu_fields, std::string& error);

std::string usage();

// Bounds every Postgres connect attempt to 5 s (libpq reads PGCONNECT_TIMEOUT), so a host that drops
// packets cannot hold the writer for the kernel's TCP timeout. An operator's own value is kept, and a
// connect_timeout inside the connection string still wins. Call it once at startup.
void default_connect_timeout();

}  // namespace gitm
