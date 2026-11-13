#pragma once

// Shared helpers for tests that touch the local dev Postgres. Every row such a test
// writes carries kTestHost, and Probe::clean() removes it.
#include <libpq-fe.h>
#include <unistd.h>

#include <cstdlib>
#include <string>

namespace dbtest {

// One host per test process: ctest runs each test case in its own process, so with `ctest -j` they
// would otherwise share a host and one test's clean() would delete another's rows.
inline const std::string kHostPrefix = "catch2-test-host-";
inline const std::string kTestHost = kHostPrefix + std::to_string(::getpid());

inline std::string conninfo() {
    const char* env = std::getenv("GITM_PG_URL");
    return env ? env : "postgresql://gitm:gitm_dev@localhost:5432/gitm";
}

// Direct libpq access for assertions and cleanup, independent of the code under test.
struct Probe {
    PGconn* conn = PQconnectdb(conninfo().c_str());
    ~Probe() { PQfinish(conn); }
    bool ok() const { return PQstatus(conn) == CONNECTION_OK; }

    std::string scalar(const std::string& sql) const {
        PGresult* r = PQexec(conn, sql.c_str());
        std::string out = PQresultStatus(r) == PGRES_TUPLES_OK && PQntuples(r) ? PQgetvalue(r, 0, 0) : "<error>";
        PQclear(r);
        return out;
    }

    // Runs a statement whose result does not matter, for setup and cleanup.
    void run(const std::string& sql) const { PQclear(PQexec(conn, sql.c_str())); }

    void clean() const {
        PQclear(PQexec(conn, ("DELETE FROM metrics WHERE host_name='" + kTestHost + "'").c_str()));
        PQclear(PQexec(conn, ("DELETE FROM windows WHERE host_name='" + kTestHost + "'").c_str()));
        // What a killed or timed-out test run left behind, found by its prefix. A day old, so never a
        // test that is running now (the sweep test makes windows an hour old on purpose).
        for (const char* table : {"metrics", "windows"})
            PQclear(PQexec(conn, (std::string("DELETE FROM ") + table + " WHERE host_name LIKE '" + kHostPrefix +
                                  "%' AND " + (table == std::string("metrics") ? "sample_ts" : "window_start") +
                                  " < now() - interval '1 day'").c_str()));
    }
};

}  // namespace dbtest
