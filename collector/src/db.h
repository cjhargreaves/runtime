#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "window.h"

struct pg_conn;  // libpq's PGconn

namespace gitm {

// One row of the `metrics` table. run_id is optional because the collector never
// knows about runs; it is attached later by the loop.
struct MetricRow {
    std::string window_id;  // uuid, as returned by Database::open_window
    std::string host_name;
    std::optional<std::string> run_id;
    TimePoint sample_ts;
    std::string key;  // core key, e.g. vllm.kv_cache_usage_perc
    std::optional<int> device_id;
    std::optional<int> link_id;
    double value;
    std::optional<std::int64_t> sample_count;
    std::map<std::string, std::string> attributes;  // stored as jsonb
};

// How long a statement may take, and whether this connection can still be used. A statement that times
// out may still be running on the server, so the connection is marked broken and never reused.
struct DbSession {
    int timeout_ms = 10000;
    bool broken = false;
};

// Thin libpq wrapper. Every method throws std::runtime_error with the server's
// message on failure; nothing is retried here.
class Database {
public:
    explicit Database(const std::string& conninfo, int statement_timeout_ms = 10000);
    virtual ~Database();
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    // False once libpq reports the connection lost or a statement timed out. A failed statement on a
    // live connection (a CHECK violation, a bad row) leaves this true.
    virtual bool connected() const;

    // Inserts a windows row and returns the uuid the database generated for it. A window is
    // identified by (host_name, window_start): opening one that already exists returns its id and
    // changes nothing, so a retry after a lost reply cannot create a second row for the same window.
    // window_end is the planned end; close_window records the actual one.
    // `source` says where the window's telemetry came from; its empty fields are stored as NULL.
    std::string open_window(std::string_view host_name, TimePoint start, TimePoint planned_end,
                            const std::optional<WindowSource>& source = std::nullopt);
    // Records the actual end and, when given, the window's coverage counts and the collector's own
    // cost over it. They are set only here: an open window has NULL rather than a misleading zero.
    void close_window(const std::string& window_id, TimePoint actual_end,
                      const std::optional<WindowCoverage>& coverage = std::nullopt,
                      const std::optional<WindowSelfCost>& self_cost = std::nullopt);

    // Closes the windows an earlier collector process left open for this host: the ones whose
    // coverage is still NULL. Their end becomes the newest sample they received, capped at the
    // planned end. The coverage stays NULL, which is how a window that was never closed cleanly
    // is told from one that was. Returns how many were closed. `exclude` lists window ids that are
    // not stale because this process still has them open, so the call is safe to repeat while the
    // process runs (on every new connection). One collector per host_name is enforced by try_lock_host.
    std::size_t close_stale_windows(std::string_view host_name, const std::vector<std::string>& exclude = {});

    // All rows go in one transaction: a bad row leaves nothing behind.
    virtual void insert_metrics(const std::vector<MetricRow>& rows);

    // How many rows the window already has at this sample time. The writer asks after an insert
    // that failed with the outcome unknown (the commit may have landed before the reply was lost),
    // to avoid inserting the same rows twice.
    std::size_t count_rows(const std::string& window_id, TimePoint sample_ts);

    // Takes a lock on this host_name for the life of this connection (a Postgres session advisory lock: the
    // server drops it when the connection ends, so a killed collector leaves none behind). False when
    // another connection holds it, i.e. another collector runs under the same label. Not through a
    // transaction-pooling proxy.
    bool try_lock_host(std::string_view host_name);
    // Whether this connection still holds that lock; false once the connection or its session is gone.
    bool holds_host_lock(std::string_view host_name);
    // This connection's server-side session id, and the id of the session holding the host's lock (none when
    // nobody does). The second reads pg_locks, so any connection can ask it.
    int backend_pid();
    std::optional<int> lock_holder(std::string_view host_name);
    // Ends another session of the same database role; true when the server accepted the request.
    bool terminate_backend(int pid);

private:
    std::unique_ptr<pg_conn, void (*)(pg_conn*)> conn_;
    DbSession session_;
};

}  // namespace gitm
