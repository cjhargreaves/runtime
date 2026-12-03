#include "db.h"

#include <libpq-fe.h>
#include <poll.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace gitm {

namespace {

// Postgres caps a statement at 65535 parameters; 10 per row leaves a wide margin.
constexpr std::size_t kRowsPerStatement = 1000;
constexpr int kParamsPerRow = 10;

struct ResultDeleter {
    void operator()(PGresult* r) const { PQclear(r); }
};
using Result = std::unique_ptr<PGresult, ResultDeleter>;

using Params = std::vector<std::optional<std::string>>;

[[noreturn]] void fail(PGconn* conn) {
    std::string msg = PQerrorMessage(conn);
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) msg.pop_back();
    throw std::runtime_error("db: " + msg);
}

// A server that accepts the connection and then stops answering (frozen host, dead network) would block
// PQexecParams forever; every statement therefore waits on the socket against a deadline. After a timeout
// the statement may still be running, so the session is marked broken and the connection is not reused.
Result next_result(PGconn* conn, DbSession& s, std::chrono::steady_clock::time_point deadline) {
    while (PQisBusy(conn)) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) {
            s.broken = true;
            throw std::runtime_error("db: statement timed out");
        }
        pollfd pfd{PQsocket(conn), POLLIN, 0};
        const int n = ::poll(&pfd, 1, static_cast<int>(left));
        if (n < 0 && errno != EINTR) {
            s.broken = true;
            throw std::runtime_error("db: poll failed");
        }
        if (n > 0 && !PQconsumeInput(conn)) fail(conn);
    }
    return Result(PQgetResult(conn));
}

Result exec(PGconn* conn, DbSession& s, const std::string& sql, const Params& params, ExecStatusType expect) {
    std::vector<const char*> values;
    values.reserve(params.size());
    for (const auto& p : params) values.push_back(p ? p->c_str() : nullptr);
    if (!PQsendQueryParams(conn, sql.c_str(), static_cast<int>(values.size()), nullptr, values.data(), nullptr,
                           nullptr, 0))
        fail(conn);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(s.timeout_ms);
    Result r = next_result(conn, s, deadline);
    while (auto extra = next_result(conn, s, deadline)) {}  // the connection must be idle before the next statement
    if (!r || PQresultStatus(r.get()) != expect) fail(conn);
    return r;
}

std::string epoch_seconds(TimePoint t) {
    const double s = std::chrono::duration<double>(t.time_since_epoch()).count();
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", s);
    return buf;
}

std::string number(double v) {
    // Postgres float8 input spells these NaN / Infinity; printf's "nan", "-nan", "inf" are not safe.
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

}  // namespace

Database::Database(const std::string& conninfo, int statement_timeout_ms)
    : conn_(nullptr, [](pg_conn* c) { PQfinish(c); }) {
    session_.timeout_ms = statement_timeout_ms;
    conn_.reset(PQconnectdb(conninfo.c_str()));
    if (!conn_ || PQstatus(conn_.get()) != CONNECTION_OK) {
        std::string msg = conn_ ? PQerrorMessage(conn_.get()) : "out of memory";
        throw std::runtime_error("db: cannot connect: " + msg);
    }
}

Database::~Database() = default;
bool Database::connected() const { return !session_.broken && conn_ && PQstatus(conn_.get()) == CONNECTION_OK; }

std::string Database::open_window(std::string_view host_name, TimePoint start, TimePoint planned_end,
                                  const std::optional<WindowSource>& source) {
    const WindowSource none;
    const auto& src = source ? *source : none;
    // Insert, or fall back to the row that is already there: (host_name, window_start) is unique.
    const auto r = exec(conn_.get(), session_,
                        "WITH ins AS (INSERT INTO windows (host_name, window_start, window_end, model_name, "
                        "engine_name, engine_version) VALUES ($1, to_timestamp($2::float8), to_timestamp($3::float8), "
                        "NULLIF($4, ''), NULLIF($5, ''), NULLIF($6, '')) "
                        "ON CONFLICT (host_name, window_start) DO NOTHING RETURNING window_id) "
                        "SELECT window_id FROM ins UNION ALL "
                        "SELECT window_id FROM windows WHERE host_name = $1 AND window_start = to_timestamp($2::float8) "
                        "LIMIT 1",
                        {std::string(host_name), epoch_seconds(start), epoch_seconds(planned_end), src.model_name,
                         src.engine_name, src.engine_version},
                        PGRES_TUPLES_OK);
    return PQgetvalue(r.get(), 0, 0);
}

void Database::close_window(const std::string& window_id, TimePoint actual_end,
                            const std::optional<WindowCoverage>& coverage,
                            const std::optional<WindowSelfCost>& self_cost) {
    std::string sql = "UPDATE windows SET window_end = to_timestamp($2::float8)";
    Params params{window_id, epoch_seconds(actual_end)};
    const auto set = [&](const char* column, const char* type, std::string value) {
        params.emplace_back(std::move(value));
        sql += std::string(", ") + column + " = $" + std::to_string(params.size()) + "::" + type;
    };
    if (coverage) {
        set("ticks_expected", "int", std::to_string(coverage->ticks_expected));
        set("ticks_taken", "int", std::to_string(coverage->ticks_taken));
        set("ticks_skipped", "int", std::to_string(coverage->ticks_skipped));
        set("scrape_failures", "int", std::to_string(coverage->scrape_failures));
        set("batches_dropped", "int", std::to_string(coverage->batches_dropped));
    }
    if (self_cost) {
        const auto& c = *self_cost;
        set("self_cpu_percent_mean", "float8", number(c.cpu_percent_mean));
        set("self_cpu_percent_max", "float8", number(c.cpu_percent_max));
        set("self_rss_bytes_last", "bigint", std::to_string(c.rss_bytes_last));
        set("self_rss_bytes_max", "bigint", std::to_string(c.rss_bytes_max));
        set("self_threads_last", "int", std::to_string(c.threads_last));
        set("self_threads_max", "int", std::to_string(c.threads_max));
        set("self_tick_ms_mean", "float8", number(c.tick_ms_mean));
        set("self_tick_ms_max", "float8", number(c.tick_ms_max));
        set("self_prom_scrape_ms_mean", "float8", number(c.prom_scrape_ms_mean));
        set("self_gpu_poll_ms_mean", "float8", number(c.gpu_poll_ms_mean));
        set("self_log_read_ms_mean", "float8", number(c.log_read_ms_mean));
        set("self_merge_ms_mean", "float8", number(c.merge_ms_mean));
        set("self_emit_ms_mean", "float8", number(c.emit_ms_mean));
        set("self_backlog_rows_max", "bigint", std::to_string(c.backlog_rows_max));
    }
    exec(conn_.get(), session_, sql + " WHERE window_id = $1::uuid", params, PGRES_COMMAND_OK);
}

std::size_t Database::close_stale_windows(std::string_view host_name, const std::vector<std::string>& exclude) {
    // A uuid[] literal; window ids come from the database, so they need no quoting.
    std::string excluded = "{";
    for (std::size_t i = 0; i < exclude.size(); ++i) excluded += (i ? "," : "") + exclude[i];
    excluded += "}";
    const auto r = exec(conn_.get(), session_,
                        "WITH closed AS ("
                        " UPDATE windows w SET window_end = GREATEST(w.window_start, LEAST(w.window_end,"
                        "  COALESCE((SELECT max(m.sample_ts) FROM metrics m WHERE m.window_id = w.window_id),"
                        "           w.window_start)))"
                        " WHERE w.host_name = $1 AND w.ticks_expected IS NULL"
                        "  AND NOT (w.window_id = ANY($2::uuid[])) RETURNING 1)"
                        " SELECT count(*) FROM closed",
                        {std::string(host_name), excluded}, PGRES_TUPLES_OK);
    return static_cast<std::size_t>(std::stoull(PQgetvalue(r.get(), 0, 0)));
}

namespace {
constexpr const char* kCollectorLockClass = "1734962285";  // 0x6769746d, "gitm"
}

bool Database::try_lock_host(std::string_view host_name) {
    const auto r = exec(conn_.get(), session_, "SELECT pg_try_advisory_lock($1::int4, hashtext($2))",
                        {kCollectorLockClass, std::string(host_name)}, PGRES_TUPLES_OK);
    return std::string(PQgetvalue(r.get(), 0, 0)) == "t";
}

bool Database::holds_host_lock(std::string_view host_name) {
    try {
        const auto r = exec(conn_.get(), session_,
                            "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND objsubid = 2"
                            " AND pid = pg_backend_pid() AND classid = $1::int4::oid AND objid = hashtext($2)::oid)",
                            {kCollectorLockClass, std::string(host_name)}, PGRES_TUPLES_OK);
        return std::string(PQgetvalue(r.get(), 0, 0)) == "t";
    } catch (const std::exception&) {
        return false;
    }
}

int Database::backend_pid() {
    const auto r = exec(conn_.get(), session_, "SELECT pg_backend_pid()", {}, PGRES_TUPLES_OK);
    return std::stoi(PQgetvalue(r.get(), 0, 0));
}

std::optional<int> Database::lock_holder(std::string_view host_name) {
    const auto r = exec(conn_.get(), session_,
                        "SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND objsubid = 2 AND granted"
                        " AND classid = $1::int4::oid AND objid = hashtext($2)::oid LIMIT 1",
                        {kCollectorLockClass, std::string(host_name)}, PGRES_TUPLES_OK);
    if (PQntuples(r.get()) == 0) return std::nullopt;
    return std::stoi(PQgetvalue(r.get(), 0, 0));
}

bool Database::terminate_backend(int pid) {
    const auto r = exec(conn_.get(), session_, "SELECT pg_terminate_backend($1::int)", {std::to_string(pid)},
                        PGRES_TUPLES_OK);
    return std::string(PQgetvalue(r.get(), 0, 0)) == "t";
}

std::size_t Database::count_rows(const std::string& window_id, TimePoint sample_ts) {
    const auto r = exec(conn_.get(), session_,
                        "SELECT count(*) FROM metrics WHERE window_id = $1::uuid AND sample_ts = to_timestamp($2::float8)",
                        {window_id, epoch_seconds(sample_ts)}, PGRES_TUPLES_OK);
    return static_cast<std::size_t>(std::stoull(PQgetvalue(r.get(), 0, 0)));
}

void Database::insert_metrics(const std::vector<MetricRow>& rows) {
    if (rows.empty()) return;
    PGconn* conn = conn_.get();
    exec(conn, session_, "BEGIN", {}, PGRES_COMMAND_OK);
    try {
        for (std::size_t first = 0; first < rows.size(); first += kRowsPerStatement) {
            const std::size_t last = std::min(first + kRowsPerStatement, rows.size());
            std::string sql =
                "INSERT INTO metrics (window_id, host_name, run_id, sample_ts, key, device_id, link_id, "
                "value, sample_count, attributes) VALUES ";
            Params params;
            params.reserve((last - first) * kParamsPerRow);
            for (std::size_t i = first; i < last; ++i) {
                const auto& row = rows[i];
                const int p = static_cast<int>((i - first) * kParamsPerRow);
                if (i != first) sql += ",";
                sql += "($" + std::to_string(p + 1) + "::uuid,$" + std::to_string(p + 2) + ",$" +
                       std::to_string(p + 3) + ",to_timestamp($" + std::to_string(p + 4) + "::float8),$" +
                       std::to_string(p + 5) + ",$" + std::to_string(p + 6) + "::int,$" +
                       std::to_string(p + 7) + "::int,$" + std::to_string(p + 8) + "::float8,$" +
                       std::to_string(p + 9) + "::bigint,$" + std::to_string(p + 10) + "::jsonb)";
                params.emplace_back(row.window_id);
                params.emplace_back(row.host_name);
                params.emplace_back(row.run_id);
                params.emplace_back(epoch_seconds(row.sample_ts));
                params.emplace_back(row.key);
                params.emplace_back(row.device_id ? std::optional<std::string>(std::to_string(*row.device_id))
                                                  : std::nullopt);
                params.emplace_back(row.link_id ? std::optional<std::string>(std::to_string(*row.link_id))
                                                : std::nullopt);
                params.emplace_back(number(row.value));
                params.emplace_back(row.sample_count ? std::optional<std::string>(std::to_string(*row.sample_count))
                                                     : std::nullopt);
                params.emplace_back(nlohmann::json(row.attributes).dump());
            }
            exec(conn, session_, sql, params, PGRES_COMMAND_OK);
        }
        exec(conn, session_, "COMMIT", {}, PGRES_COMMAND_OK);
    } catch (...) {
        // After a timeout the statement is still in flight; the writer drops this connection, so skip it.
        if (!session_.broken) {
            try {
                exec(conn, session_, "ROLLBACK", {}, PGRES_COMMAND_OK);
            } catch (...) {
            }
        }
        throw;
    }
}

}  // namespace gitm
