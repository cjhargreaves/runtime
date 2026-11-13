#include <catch2/catch_test_macros.hpp>

#include <cstdlib>

#include "options.h"

using namespace std::chrono_literals;

namespace {

std::optional<gitm::Options> parse(std::vector<std::string> args, std::string& error, const std::string& env_db = "") {
    return gitm::parse_options(args, env_db, "default-host", "/data/aliases.json", "/data/gpu.json", error);
}

}  // namespace

TEST_CASE("only a database is required; --url and the rest default") {
    std::string error;
    const auto o = parse({"--url", "http://x:8000/metrics", "--db", "postgresql://d"}, error);
    REQUIRE(o.has_value());
    REQUIRE(o->url == "http://x:8000/metrics");
    REQUIRE(o->host_name == "default-host");
    REQUIRE(o->aliases_path == "/data/aliases.json");
    REQUIRE(o->tick == 1000ms);
    REQUIRE(o->window == 120s);
    REQUIRE(o->fetch_timeout == 4000ms);  // 4 x tick
    REQUIRE(o->max_queue == 1024);
    REQUIRE(o->stats_interval == 0s);
}

TEST_CASE("every setting can be overridden") {
    std::string error;
    const auto o = parse({"--url", "u", "--db", "d", "--host", "h", "--aliases", "/a.json", "--window-s", "30",
                          "--tick-ms", "250", "--timeout-ms", "900", "--max-queue", "8", "--stats-interval-s", "10"},
                         error);
    REQUIRE(o.has_value());
    REQUIRE(o->host_name == "h");
    REQUIRE(o->aliases_path == "/a.json");
    REQUIRE(o->window == 30s);
    REQUIRE(o->tick == 250ms);
    REQUIRE(o->fetch_timeout == 900ms);
    REQUIRE(o->max_queue == 8);
    REQUIRE(o->stats_interval == 10s);
}

TEST_CASE("the default scrape timeout is capped at 10 s") {
    std::string error;
    const auto o = parse({"--url", "u", "--db", "d", "--tick-ms", "5000", "--window-s", "60"}, error);
    REQUIRE(o.has_value());
    REQUIRE(o->fetch_timeout == 10000ms);
}

TEST_CASE("the url is optional: empty means auto-detect") {
    std::string error;
    const auto o = parse({"--db", "d"}, error);
    REQUIRE(o.has_value());
    REQUIRE(o->url.empty());
}

TEST_CASE("the database falls back to the environment, and --db wins over it") {
    std::string error;
    REQUIRE(parse({"--url", "u"}, error, "postgresql://env")->db_url == "postgresql://env");
    REQUIRE(parse({"--url", "u", "--db", "postgresql://flag"}, error, "postgresql://env")->db_url == "postgresql://flag");
}

TEST_CASE("bad input is rejected with a message") {
    std::string error;
    REQUIRE_FALSE(parse({"--url", "u"}, error).has_value());
    REQUIRE(error.find("no database") != std::string::npos);

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--tick-ms", "fast"}, error).has_value());
    REQUIRE(error.find("--tick-ms") != std::string::npos);

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--tick-ms", "0"}, error).has_value());
    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--tick-ms", "-5"}, error).has_value());

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--bogus", "1"}, error).has_value());
    REQUIRE(error == "unknown option --bogus");

    REQUIRE_FALSE(parse({"--url"}, error).has_value());
    REQUIRE(error == "missing value for --url");

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--window-s", "1", "--tick-ms", "5000"}, error).has_value());
    REQUIRE(error.find("at least one tick") != std::string::npos);
}

TEST_CASE("--help short-circuits the other checks") {
    std::string error;
    const auto o = parse({"--help"}, error);
    REQUIRE(o.has_value());
    REQUIRE(o->help);
}

TEST_CASE("the GPU source defaults to none, accepts fake, and gates dcgm on the build") {
    std::string error;
    REQUIRE(parse({"--url", "u", "--db", "d"}, error)->gpu_source == "none");
    REQUIRE(parse({"--url", "u", "--db", "d"}, error)->gpu_fields_path == "/data/gpu.json");

    const auto fake = parse({"--url", "u", "--db", "d", "--gpu-source", "fake", "--gpu-fields", "/f.json"}, error);
    REQUIRE(fake.has_value());
    REQUIRE(fake->gpu_source == "fake");
    REQUIRE(fake->gpu_fields_path == "/f.json");

#ifdef GITM_WITH_DCGM
    REQUIRE(parse({"--url", "u", "--db", "d", "--gpu-source", "dcgm"}, error)->gpu_source == "dcgm");
#else
    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--gpu-source", "dcgm"}, error).has_value());
    REQUIRE(error.find("no DCGM support") != std::string::npos);
#endif
    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--gpu-source", "nvml"}, error).has_value());
    REQUIRE(error.find("unknown --gpu-source") != std::string::npos);
}

TEST_CASE("the DCGM host defaults to localhost and can point at another hostengine") {
    std::string error;
    REQUIRE(parse({"--url", "u", "--db", "d"}, error)->dcgm_host == "localhost");
    REQUIRE(parse({"--url", "u", "--db", "d", "--dcgm-host", "host.docker.internal:5555"}, error)->dcgm_host ==
            "host.docker.internal:5555");
}

TEST_CASE("the self-cost interval defaults to 10 s, and 0 turns the periodic lines off") {
    std::string error;
    REQUIRE(parse({"--url", "u", "--db", "d"}, error)->self_cost_interval == 10s);
    REQUIRE(parse({"--url", "u", "--db", "d", "--self-cost-interval-s", "30"}, error)->self_cost_interval == 30s);

    const auto off = parse({"--url", "u", "--db", "d", "--self-cost-interval-s", "0"}, error);
    REQUIRE(off.has_value());
    REQUIRE(off->self_cost_interval == 0s);

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--self-cost-interval-s", "soon"}, error).has_value());
    REQUIRE(error.find("--self-cost-interval-s") != std::string::npos);
}

TEST_CASE("the connect timeout defaults to 5 s and keeps an operator's value") {
    ::unsetenv("PGCONNECT_TIMEOUT");
    gitm::default_connect_timeout();
    REQUIRE(std::string(std::getenv("PGCONNECT_TIMEOUT")) == "5");
    ::setenv("PGCONNECT_TIMEOUT", "9", 1);
    gitm::default_connect_timeout();
    REQUIRE(std::string(std::getenv("PGCONNECT_TIMEOUT")) == "9");
    ::unsetenv("PGCONNECT_TIMEOUT");
}
