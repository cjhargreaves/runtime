#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace gitm {

struct Options {
    // default: attach to an engine, exit if none. loop: the same, run by a loop, so it says on stdout
    // what it attached to. gpu-only: no engine, GPU readings only.
    std::string mode = "default";
    std::string url;  // full metrics URL, e.g. http://localhost:8000/metrics
    std::string host_name;
    std::string db_url;
    std::string aliases_path;
    std::string gpu_source = "none";  // none | fake | dcgm (dcgm only in a build with -DGITM_WITH_DCGM=ON)
    std::string gpu_fields_path;
    std::string engine_config_path;  // JSON object of the engine's launch args, stored in the server-args row
    std::string engine_log_path;     // the engine's log file; its per-step lines become rows
    std::string dcgm_host = "localhost";  // nv-hostengine to connect to, "host" or "host:port" (dcgm source only)
    std::chrono::milliseconds tick{1000};
    std::chrono::milliseconds window{1000};
    std::chrono::milliseconds fetch_timeout{0};  // 0 = derive from tick
    std::size_t max_queue = 1024;
    std::chrono::seconds stats_interval{60};  // 0 = print only the final summary
    bool help = false;
    std::vector<std::string> ignored;  // flags the mode does not use, cleared; main says so
};

// Parses `args` (argv without the program name). On failure returns nullopt and puts a
// message in `error`. `env_db_url` is the fallback for --db (the caller passes GITM_PG_URL),
// and `default_host` / `default_aliases` fill the other two optional settings.
std::optional<Options> parse_options(const std::vector<std::string>& args, const std::string& env_db_url,
                                     const std::string& default_host, const std::string& default_aliases,
                                     const std::string& default_gpu_fields, std::string& error);

// The database the collector writes to when neither --db nor GITM_PG_URL is given: the node's own
// Postgres over its unix socket, as the OS user (no user= so libpq picks it; peer authentication
// only accepts the role named like the OS user).
inline constexpr const char* kDefaultDbUrl = "host=/var/run/postgresql dbname=gitm";

// Bounds every Postgres connect attempt to 5 s (libpq reads PGCONNECT_TIMEOUT), so a host that drops
// packets cannot hold the writer for the kernel's TCP timeout. An operator's own value is kept, and a
// connect_timeout inside the connection string still wins. Call it once at startup.
void default_connect_timeout();

// Directory of the running executable, or "." if the OS will not say.
std::string executable_dir();

// <executable dir>/data/<name>: where the alias and field tables are found when no flag names them.
std::string default_data_file(const std::string& name);

std::string usage();

}  // namespace gitm
