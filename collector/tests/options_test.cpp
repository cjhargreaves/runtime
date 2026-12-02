#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>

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
    REQUIRE(o->window == 1s);
    REQUIRE(o->fetch_timeout == 4000ms);  // 4 x tick
    REQUIRE(o->max_queue == 1024);
    REQUIRE(o->stats_interval == 60s);
    REQUIRE(parse({"--url", "u", "--db", "d", "--stats-interval-s", "0"}, error)->stats_interval == 0s);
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

TEST_CASE("the window can be given in milliseconds, below one second") {
    std::string error;
    const auto o = parse({"--url", "u", "--db", "d", "--tick-ms", "250", "--window-ms", "500"}, error);
    REQUIRE(o.has_value());
    REQUIRE(o->window == 500ms);
    REQUIRE(parse({"--url", "u", "--db", "d", "--window-s", "2"}, error)->window == 2000ms);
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

TEST_CASE("the defaults need no flags: local gitm database, tables beside the binary") {
    REQUIRE(std::string(gitm::kDefaultDbUrl) == "host=/var/run/postgresql dbname=gitm");
    const auto path = std::filesystem::path(gitm::default_data_file("vllm_aliases.json"));
    REQUIRE(path.filename() == "vllm_aliases.json");
    REQUIRE(path.parent_path().filename() == "data");
    REQUIRE(path.parent_path().parent_path() == std::filesystem::path(gitm::executable_dir()));
    // The build copies data/ next to the test binary too, so the default path is a real file.
    REQUIRE(std::filesystem::exists(path));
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

    // No window flag: a tick over the 1 s default sets the window; one under it leaves the default.
    auto slow = parse({"--url", "u", "--db", "d", "--tick-ms", "5000"}, error);
    REQUIRE(slow.has_value());
    REQUIRE(slow->window == std::chrono::milliseconds(5000));
    auto fast = parse({"--url", "u", "--db", "d", "--tick-ms", "200"}, error);
    REQUIRE(fast.has_value());
    REQUIRE(fast->window == std::chrono::milliseconds(1000));

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--window-s", "1", "--tick-ms", "5000"}, error).has_value());
    REQUIRE(error.find("at least one tick") != std::string::npos);

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--window-ms", "500"}, error).has_value());
    REQUIRE(error.find("at least one tick") != std::string::npos);

    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--window-s", "2", "--window-ms", "500"}, error).has_value());
    REQUIRE(error == "--window-s and --window-ms are the same setting; pass one");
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

TEST_CASE("the mode defaults to default and accepts loop and gpu-only") {
    std::string error;
    REQUIRE(parse({"--db", "d"}, error)->mode == "default");
    REQUIRE(parse({"--db", "d", "--mode", "loop"}, error)->mode == "loop");
    REQUIRE(parse({"--db", "d", "--mode", "gpu-only", "--gpu-source", "fake"}, error)->mode == "gpu-only");

    REQUIRE_FALSE(parse({"--db", "d", "--mode", "gpu"}, error).has_value());
    REQUIRE(error.find("unknown --mode") != std::string::npos);
}

TEST_CASE("gpu-only needs a GPU source, and ignores the engine flags with a note") {
    std::string error;
    REQUIRE_FALSE(parse({"--db", "d", "--mode", "gpu-only"}, error).has_value());
    REQUIRE(error.find("--gpu-source fake or dcgm") != std::string::npos);

    const auto o = parse({"--db", "d", "--mode", "gpu-only", "--gpu-source", "fake", "--url", "u", "--aliases",
                          "/a.json", "--engine-config", "/c.json", "--engine-log", "/out/vllm.log"}, error);
    REQUIRE(o.has_value());
    REQUIRE(o->url.empty());
    REQUIRE(o->aliases_path.empty());
    REQUIRE(o->engine_config_path.empty());
    REQUIRE(o->engine_log_path.empty());
    REQUIRE(o->ignored == std::vector<std::string>{"--url", "--aliases", "--engine-config", "--engine-log"});

    REQUIRE(parse({"--db", "d", "--mode", "gpu-only", "--gpu-source", "fake"}, error)->ignored.empty());
    REQUIRE(parse({"--db", "d", "--url", "u"}, error)->ignored.empty());  // the other modes use them
}

TEST_CASE("the engine config file is named by a flag, and is unset by default") {
    std::string error;
    REQUIRE(parse({"--url", "u", "--db", "d"}, error)->engine_config_path.empty());
    REQUIRE(parse({"--url", "u", "--db", "d", "--engine-config", "/run/args.json"}, error)->engine_config_path ==
            "/run/args.json");
}

TEST_CASE("the engine log file is named by a flag, and is unset by default") {
    std::string error;
    REQUIRE(parse({"--url", "u", "--db", "d"}, error)->engine_log_path.empty());
    REQUIRE(parse({"--url", "u", "--db", "d", "--engine-log", "/out/vllm.log"}, error)->engine_log_path ==
            "/out/vllm.log");
}

TEST_CASE("the DCGM host defaults to localhost and can point at another hostengine") {
    std::string error;
    REQUIRE(parse({"--url", "u", "--db", "d"}, error)->dcgm_host == "localhost");
    REQUIRE(parse({"--url", "u", "--db", "d", "--dcgm-host", "host.docker.internal:5555"}, error)->dcgm_host ==
            "host.docker.internal:5555");
}

TEST_CASE("self-cost goes to the windows table, so it has no log interval flag") {
    std::string error;
    REQUIRE_FALSE(parse({"--url", "u", "--db", "d", "--self-cost-interval-s", "10"}, error).has_value());
    REQUIRE(error == "unknown option --self-cost-interval-s");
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
