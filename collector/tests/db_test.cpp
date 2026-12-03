// These run against the local dev Postgres (deploy/collector/docker-compose.yml) and are
// skipped when it is not reachable. Rows are deleted before and after each test (db_probe.h).
#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <string>
#include <thread>

#include "db.h"
#include "db_probe.h"
#include "host_lock.h"

using namespace std::chrono_literals;
using gitm::Database;
using gitm::MetricRow;

namespace {

using dbtest::conninfo;
using dbtest::kTestHost;
using dbtest::Probe;

// The server frees a session's lock a moment after its client side closes, not at once.
bool take_within(Database& db, const std::string& host, std::chrono::milliseconds limit = 2000ms) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (!db.try_lock_host(host)) {
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(20ms);
    }
    return true;
}

struct DbFixture {
    Probe probe;
    std::unique_ptr<Database> db;
    DbFixture() {
        if (!probe.ok()) return;
        probe.clean();
        db = std::make_unique<Database>(conninfo());
    }
    ~DbFixture() {
        if (probe.ok()) probe.clean();
    }
};

MetricRow row(const std::string& window_id, const std::string& key, double value) {
    MetricRow r;
    r.window_id = window_id;
    r.host_name = kTestHost;
    r.sample_ts = std::chrono::system_clock::now();
    r.key = key;
    r.value = value;
    return r;
}

}  // namespace

TEST_CASE("open_window returns a generated uuid and stores the window") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");

    const auto start = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, start, start + 120s);
    REQUIRE(id.size() == 36);
    REQUIRE(f.probe.scalar("SELECT count(*) FROM windows WHERE window_id='" + id + "'") == "1");
    REQUIRE(f.probe.scalar("SELECT extract(epoch FROM window_end-window_start)::int FROM windows WHERE window_id='" +
                           id + "'") == "120");
}

TEST_CASE("two windows get different ids") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto t = std::chrono::system_clock::now();
    REQUIRE(f.db->open_window(kTestHost, t, t + 120s) != f.db->open_window(kTestHost, t + 120s, t + 240s));
}

TEST_CASE("close_window records the actual end and refreshes updated_at") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");

    const auto start = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, start, start + 120s);
    f.db->close_window(id, start + 90s);
    REQUIRE(f.probe.scalar("SELECT extract(epoch FROM window_end-window_start)::int FROM windows WHERE window_id='" +
                           id + "'") == "90");
    REQUIRE(f.probe.scalar("SELECT updated_at >= inserted_at FROM windows WHERE window_id='" + id + "'") == "t");
}

TEST_CASE("coverage is NULL while a window is open and stored when it closes") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");

    const auto start = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, start, start + 120s);
    const std::string where = " FROM windows WHERE window_id='" + id + "'";
    REQUIRE(f.probe.scalar("SELECT ticks_expected IS NULL AND ticks_taken IS NULL AND ticks_skipped IS NULL AND "
                           "scrape_failures IS NULL AND batches_dropped IS NULL" + where) == "t");

    gitm::WindowCoverage c;
    c.ticks_expected = 120;
    c.ticks_taken = 117;
    c.ticks_skipped = 2;
    c.scrape_failures = 1;
    c.batches_dropped = 4;
    f.db->close_window(id, start + 121s, c);
    REQUIRE(f.probe.scalar("SELECT ticks_expected||','||ticks_taken||','||ticks_skipped||','||scrape_failures||','||"
                           "batches_dropped" + where) == "120,117,2,1,4");
    REQUIRE(f.probe.scalar("SELECT extract(epoch FROM window_end-window_start)::int" + where) == "121");
}

TEST_CASE("close_window stores the collector's own cost, and leaves it NULL when there is none") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto start = std::chrono::system_clock::now();
    const auto of = [](const std::string& id) { return " FROM windows WHERE window_id='" + id + "'"; };

    gitm::WindowSelfCost sc;
    sc.cpu_percent_mean = 1.5;
    sc.cpu_percent_max = 9.25;
    sc.rss_bytes_last = 18'000'000;
    sc.rss_bytes_max = 20'000'000'000;  // past 32 bits: the column is bigint
    sc.threads_last = 5;
    sc.threads_max = 6;
    sc.tick_ms_mean = 0.4;
    sc.tick_ms_max = 12.5;
    sc.prom_scrape_ms_mean = 0.25;
    sc.gpu_poll_ms_mean = 0.05;
    sc.log_read_ms_mean = 0.02;
    sc.merge_ms_mean = 0.075;
    sc.emit_ms_mean = 0.001;
    sc.backlog_rows_max = 96;
    const auto id = f.db->open_window(kTestHost, start, start + 120s);
    f.db->close_window(id, start + 120s, gitm::WindowCoverage{}, sc);
    REQUIRE(f.probe.scalar("SELECT concat_ws(',', self_cpu_percent_mean, self_cpu_percent_max, self_rss_bytes_last,"
                           " self_rss_bytes_max, self_threads_last, self_threads_max, self_tick_ms_mean, self_tick_ms_max,"
                           " self_prom_scrape_ms_mean, self_gpu_poll_ms_mean, self_log_read_ms_mean, self_merge_ms_mean,"
                           " self_emit_ms_mean, self_backlog_rows_max)" + of(id)) ==
            "1.5,9.25,18000000,20000000000,5,6,0.4,12.5,0.25,0.05,0.02,0.075,0.001,96");

    const auto none = f.db->open_window(kTestHost, start + 1s, start + 121s);
    f.db->close_window(none, start + 121s, gitm::WindowCoverage{});
    REQUIRE(f.probe.scalar("SELECT self_tick_ms_mean IS NULL AND self_log_read_ms_mean IS NULL"
                           " AND self_backlog_rows_max IS NULL" + of(none)) == "t");
}

TEST_CASE("closing without coverage leaves the coverage columns untouched") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto start = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, start, start + 120s);
    f.db->close_window(id, start + 90s);
    REQUIRE(f.probe.scalar("SELECT ticks_expected IS NULL FROM windows WHERE window_id='" + id + "'") == "t");
}

TEST_CASE("metric rows round-trip, including nulls, attributes and bucket rows") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");

    const auto t = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, t, t + 120s);

    auto gauge = row(id, "vllm.kv_cache_usage_perc", 0.42);
    gauge.attributes = {{"engine", "0"}};

    auto bucket = row(id, "gen_ai.server.time_to_first_token", 140.0);
    bucket.attributes = {{"le", "0.1"}, {"engine", "0"}};

    auto gpu = row(id, "hw.gpu.utilization", 77.0);
    gpu.device_id = 3;
    gpu.link_id = 1;
    gpu.run_id = "run-1";
    gpu.sample_count = 432;

    f.db->insert_metrics({gauge, bucket, gpu});

    const std::string w = "window_id='" + id + "'";
    REQUIRE(f.probe.scalar("SELECT count(*) FROM metrics WHERE " + w) == "3");
    REQUIRE(f.probe.scalar("SELECT value FROM metrics WHERE " + w + " AND key='vllm.kv_cache_usage_perc'") == "0.42");
    REQUIRE(f.probe.scalar("SELECT attributes->>'engine' FROM metrics WHERE " + w +
                           " AND key='vllm.kv_cache_usage_perc'") == "0");
    REQUIRE(f.probe.scalar("SELECT attributes->>'le' FROM metrics WHERE " + w +
                           " AND key='gen_ai.server.time_to_first_token'") == "0.1");
    REQUIRE(f.probe.scalar("SELECT device_id IS NULL AND link_id IS NULL AND run_id IS NULL AND sample_count IS NULL "
                           "FROM metrics WHERE " + w + " AND key='vllm.kv_cache_usage_perc'") == "t");
    REQUIRE(f.probe.scalar("SELECT device_id||','||link_id||','||run_id||','||sample_count FROM metrics WHERE " + w +
                           " AND key='hw.gpu.utilization'") == "3,1,run-1,432");
}

TEST_CASE("a batch larger than one statement is inserted in full") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");

    const auto t = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, t, t + 120s);
    std::vector<MetricRow> rows;
    for (int i = 0; i < 2500; ++i) rows.push_back(row(id, "vllm.num_requests_running", i));
    f.db->insert_metrics(rows);
    REQUIRE(f.probe.scalar("SELECT count(*) FROM metrics WHERE window_id='" + id + "'") == "2500");
}

TEST_CASE("a bad row rolls the whole batch back") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");

    const auto t = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, t, t + 120s);
    auto bad = row("not-a-uuid", "vllm.num_requests_running", 1);
    REQUIRE_THROWS(f.db->insert_metrics({row(id, "vllm.num_requests_running", 1), bad}));
    REQUIRE(f.probe.scalar("SELECT count(*) FROM metrics WHERE host_name='" + kTestHost + "'") == "0");

    // The connection is still usable after the rollback.
    f.db->insert_metrics({row(id, "vllm.num_requests_running", 2)});
    REQUIRE(f.probe.scalar("SELECT count(*) FROM metrics WHERE host_name='" + kTestHost + "'") == "1");
}

TEST_CASE("connecting to a dead server throws") {
    REQUIRE_THROWS(Database("postgresql://gitm:x@localhost:1/gitm?connect_timeout=2"));
}

TEST_CASE("close_stale_windows closes this host's open windows at their newest sample and touches nothing else") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const std::string other = "catch2-other-host";
    const auto base = std::chrono::system_clock::now() - 1h;

    // Opened, got samples at +10 s and +30 s, never closed. Planned end is +120 s.
    const auto stale = f.db->open_window(kTestHost, base, base + 120s);
    auto a = row(stale, "k", 1);
    a.sample_ts = base + 10s;
    auto b = row(stale, "k", 2);
    b.sample_ts = base + 30s;
    f.db->insert_metrics({a, b});

    // Closed cleanly, with coverage.
    const auto done = f.db->open_window(kTestHost, base + 200s, base + 320s);
    gitm::WindowCoverage c;
    c.ticks_expected = 120;
    f.db->close_window(done, base + 321s, c);

    // Another host's window, still open.
    const auto foreign = f.db->open_window(other, base, base + 120s);

    const auto of = [](const std::string& id) { return " FROM windows WHERE window_id='" + id + "'"; };
    const std::string length = "SELECT extract(epoch FROM window_end-window_start)::int";

    REQUIRE(f.db->close_stale_windows(kTestHost) == 1);
    REQUIRE(f.probe.scalar(length + of(stale)) == "30");             // ends at its newest sample, not the planned end
    REQUIRE(f.probe.scalar("SELECT ticks_expected IS NULL" + of(stale)) == "t");  // coverage stays NULL: not closed cleanly
    REQUIRE(f.probe.scalar("SELECT ticks_expected" + of(done)) == "120");
    REQUIRE(f.probe.scalar(length + of(done)) == "121");
    REQUIRE(f.probe.scalar(length + of(foreign)) == "120");          // another host's window is left alone

    // Running it again changes nothing.
    REQUIRE(f.db->close_stale_windows(kTestHost) == 1);
    REQUIRE(f.probe.scalar(length + of(stale)) == "30");

    f.probe.run("DELETE FROM windows WHERE host_name='" + other + "'");
}

TEST_CASE("a stale window that never received a sample ends where it began") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto base = std::chrono::system_clock::now() - 1h;
    const auto id = f.db->open_window(kTestHost, base, base + 120s);
    REQUIRE(f.db->close_stale_windows(kTestHost) == 1);
    REQUIRE(f.probe.scalar("SELECT extract(epoch FROM window_end-window_start)::int FROM windows WHERE window_id='" +
                           id + "'") == "0");
}

TEST_CASE("a window stores where its telemetry came from, and NULL for what is unknown") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto start = std::chrono::system_clock::now();
    const auto of = [](const std::string& id) { return " FROM windows WHERE window_id='" + id + "'"; };

    const auto full = f.db->open_window(kTestHost, start, start + 120s,
                                        gitm::WindowSource{"moonshotai/Kimi-K2.6", "vllm", "0.31.0"});
    REQUIRE(f.probe.scalar("SELECT model_name||'|'||engine_name||'|'||engine_version" + of(full)) ==
            "moonshotai/Kimi-K2.6|vllm|0.31.0");

    const auto none = f.db->open_window(kTestHost, start + 1s, start + 121s);
    REQUIRE(f.probe.scalar("SELECT model_name IS NULL AND engine_name IS NULL AND engine_version IS NULL" + of(none)) == "t");

    const auto no_version = f.db->open_window(kTestHost, start + 2s, start + 122s, gitm::WindowSource{"m", "vllm", ""});
    REQUIRE(f.probe.scalar("SELECT engine_version IS NULL AND model_name = 'm'" + of(no_version)) == "t");
}


TEST_CASE("close_stale_windows spares the windows it is told this process still has open") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto base = std::chrono::system_clock::now() - 1h;
    const auto mine = f.db->open_window(kTestHost, base, base + 120s);
    const auto gone = f.db->open_window(kTestHost, base + 200s, base + 320s);
    const auto length = [&](const std::string& id) {
        return f.probe.scalar("SELECT extract(epoch FROM window_end-window_start)::int FROM windows WHERE window_id='" +
                              id + "'");
    };

    REQUIRE(f.db->close_stale_windows(kTestHost, {mine}) == 1);
    REQUIRE(length(mine) == "120");  // untouched, still open at its planned end
    REQUIRE(length(gone) == "0");    // no samples, so it ends where it began

    // Closing a stale window keeps its coverage NULL, so both match again without the exclusion.
    REQUIRE(f.db->close_stale_windows(kTestHost) == 2);
    REQUIRE(length(mine) == "0");
}

TEST_CASE("opening a window that already exists returns its id and adds no row") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto t = std::chrono::system_clock::now();
    const auto first = f.db->open_window(kTestHost, t, t + 120s);
    REQUIRE(f.db->open_window(kTestHost, t, t + 120s) == first);  // the retry of an insert whose reply was lost
    REQUIRE(f.probe.scalar("SELECT count(*) FROM windows WHERE host_name='" + kTestHost + "'") == "1");
}

TEST_CASE("a window's identity is its host and start: another start or another host is another window") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto t = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, t, t + 120s);
    REQUIRE(f.db->open_window(kTestHost, t + 120s, t + 240s) != id);
    REQUIRE(f.db->open_window(kTestHost + "-b", t, t + 120s) != id);
    f.probe.run("DELETE FROM windows WHERE host_name='" + kTestHost + "-b'");
}

TEST_CASE("count_rows counts a window's rows at one sample time") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    const auto t = std::chrono::system_clock::now();
    const auto id = f.db->open_window(kTestHost, t, t + 120s);
    REQUIRE(f.db->count_rows(id, t) == 0);
    std::vector<gitm::MetricRow> rows;
    for (int i = 0; i < 3; ++i) {
        gitm::MetricRow r;
        r.window_id = id;
        r.host_name = kTestHost;
        r.sample_ts = t;
        r.key = "k" + std::to_string(i);
        r.value = i;
        rows.push_back(r);
    }
    gitm::MetricRow later = rows[0];
    later.sample_ts = t + 1s;
    rows.push_back(later);
    f.db->insert_metrics(rows);
    REQUIRE(f.db->count_rows(id, t) == 3);
    REQUIRE(f.db->count_rows(id, t + 1s) == 1);
}

TEST_CASE("a statement the server does not answer in time fails, and the connection is reported lost") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    gitm::Database db(dbtest::conninfo(), 300);  // a short deadline for the test
    // Another session holds the windows table, so the open_window below waits on the lock.
    f.probe.run("BEGIN");
    f.probe.run("LOCK TABLE windows IN ACCESS EXCLUSIVE MODE");
    const auto t0 = std::chrono::steady_clock::now();
    const auto t = std::chrono::system_clock::now();
    bool timed_out = false;
    try {
        db.open_window(kTestHost, t, t + 120s);
    } catch (const std::runtime_error& e) {
        timed_out = std::string(e.what()).find("timed out") != std::string::npos;
    }
    const auto took = std::chrono::steady_clock::now() - t0;
    f.probe.run("ROLLBACK");
    REQUIRE(timed_out);
    REQUIRE(took < 2s);
    REQUIRE_FALSE(db.connected());  // the statement may still be running: the connection is not reused
}

TEST_CASE("one connection holds a host's lock; another is refused, a different host is not") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    Database second(conninfo());

    REQUIRE(f.db->try_lock_host(kTestHost));
    REQUIRE(f.db->holds_host_lock(kTestHost));
    REQUIRE_FALSE(second.try_lock_host(kTestHost));
    REQUIRE_FALSE(second.holds_host_lock(kTestHost));
    REQUIRE(second.try_lock_host(kTestHost + "-other"));
}

TEST_CASE("the lock is released when its connection ends, as after a kill -9") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    auto holder = std::make_unique<Database>(conninfo());
    REQUIRE(holder->try_lock_host(kTestHost));
    REQUIRE_FALSE(f.db->try_lock_host(kTestHost));

    holder.reset();  // the connection closes; a killed process's does too
    REQUIRE(take_within(*f.db, kTestHost));

    // Its session ended by the server (pg_terminate_backend): the holder no longer holds it, and a new one can take it.
    Database victim(conninfo());
    REQUIRE(victim.try_lock_host(kTestHost + "-victim"));
    REQUIRE(f.probe.scalar("SELECT count(pg_terminate_backend(pid)) FROM pg_locks WHERE locktype='advisory' AND "
                           "pid <> pg_backend_pid() AND objid = hashtext('" + kTestHost + "-victim')::oid") == "1");
    REQUIRE_FALSE(victim.holds_host_lock(kTestHost + "-victim"));
    Database next(conninfo());
    REQUIRE(take_within(next, kTestHost + "-victim"));
}

namespace {
std::unique_ptr<Database> open_db() { return std::make_unique<Database>(conninfo()); }
}  // namespace

TEST_CASE("the lock holder is found by its session id") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    REQUIRE_FALSE(f.db->lock_holder(kTestHost).has_value());
    REQUIRE(f.db->try_lock_host(kTestHost));
    Database other(conninfo());
    REQUIRE(other.lock_holder(kTestHost) == f.db->backend_pid());
}

TEST_CASE("a lost lock connection whose session still holds the lock is waited for, not reported as a takeover") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    gitm::HostLock lock(open_db(), kTestHost, open_db, 30s);
    REQUIRE(lock.take());
    REQUIRE(lock.poll() == gitm::HostLock::Poll::Held);

    // The client side is gone but the session lives on, as after a statement that got no answer in time.
    auto old_session = lock.detach_connection();
    REQUIRE(lock.poll() == gitm::HostLock::Poll::Waiting);
    REQUIRE(lock.poll() == gitm::HostLock::Poll::Waiting);

    old_session.reset();  // the server lets go
    auto result = lock.poll();
    for (int i = 0; i < 100 && result == gitm::HostLock::Poll::Waiting; ++i) {
        std::this_thread::sleep_for(20ms);
        result = lock.poll();
    }
    REQUIRE(result == gitm::HostLock::Poll::Retaken);
    REQUIRE(lock.poll() == gitm::HostLock::Poll::Held);
}

TEST_CASE("a start right after a kill -9 waits for the dead process's lock; a live holder still refuses it") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    // The predecessor's connection ends while the start is already asking.
    auto predecessor = std::make_unique<Database>(conninfo());
    REQUIRE(predecessor->try_lock_host(kTestHost));
    std::thread killer([&] {
        std::this_thread::sleep_for(300ms);
        predecessor.reset();
    });
    gitm::HostLock lock(open_db(), kTestHost, open_db);
    const bool took = lock.take(3s);
    killer.join();
    REQUIRE(took);

    // A holder that never lets go is refused once the wait is over.
    gitm::HostLock second(open_db(), kTestHost, open_db);
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE_FALSE(second.take(500ms));
    REQUIRE(std::chrono::steady_clock::now() - t0 >= 500ms);
    // And with no wait it is refused at once.
    gitm::HostLock third(open_db(), kTestHost, open_db);
    REQUIRE_FALSE(third.take());
}

TEST_CASE("an old session that outlasts the grace is ended, and the lock is taken again") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    gitm::HostLock lock(open_db(), kTestHost, open_db, 0s);  // no grace: end it at the first look
    REQUIRE(lock.take());
    auto old_session = lock.detach_connection();  // still alive; kept so the test does not release it
    auto result = lock.poll();
    for (int i = 0; i < 100 && result == gitm::HostLock::Poll::Waiting; ++i) {
        std::this_thread::sleep_for(20ms);
        result = lock.poll();
    }
    REQUIRE(result == gitm::HostLock::Poll::Retaken);
    REQUIRE_FALSE(old_session->holds_host_lock(kTestHost));
}

TEST_CASE("a different session holding the lock is a takeover") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    gitm::HostLock lock(open_db(), kTestHost, open_db, 30s);
    REQUIRE(lock.take());
    lock.detach_connection().reset();  // our session ends
    Database other(conninfo());
    REQUIRE(take_within(other, kTestHost));  // and another collector takes the host
    REQUIRE(lock.poll() == gitm::HostLock::Poll::Lost);
}

TEST_CASE("an unreachable database is waited out, not a takeover") {
    DbFixture f;
    if (!f.db) SKIP("local Postgres not reachable");
    bool down = false;
    gitm::HostLock lock(open_db(), kTestHost,
                        [&]() -> std::unique_ptr<Database> {
                            if (down) throw std::runtime_error("db down");
                            return open_db();
                        },
                        30s);
    REQUIRE(lock.take());
    lock.detach_connection().reset();
    down = true;
    REQUIRE(lock.poll() == gitm::HostLock::Poll::Waiting);
    down = false;
    auto result = lock.poll();
    for (int i = 0; i < 100 && result == gitm::HostLock::Poll::Waiting; ++i) {
        std::this_thread::sleep_for(20ms);
        result = lock.poll();
    }
    REQUIRE(result == gitm::HostLock::Poll::Retaken);
}
