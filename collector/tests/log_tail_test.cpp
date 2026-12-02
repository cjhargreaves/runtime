#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "log_tail.h"

using gitm::LogTail;

namespace {

// A log file of this test's own, removed at the end.
struct TempLog {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("gitm_log_tail_test_" + std::to_string(::getpid()) + ".log");
    TempLog() { std::filesystem::remove(path); }
    ~TempLog() { std::filesystem::remove(path); }
    void append(const std::string& text) const { std::ofstream(path, std::ios::app) << text; }
    void replace(const std::string& text) const {
        const auto next = path.string() + ".new";
        std::ofstream(next) << text;
        std::filesystem::rename(next, path);  // a new file under the old name, as log rotation leaves it
    }
};

std::vector<std::string> read(LogTail& tail) {
    std::vector<std::string> lines;
    REQUIRE(tail.read(lines));
    return lines;
}

}  // namespace

TEST_CASE("a log that exists when the tail starts is read from its end") {
    TempLog log;
    log.append("an earlier engine's line\n");
    LogTail tail(log.path.string());
    REQUIRE(read(tail).empty());
    log.append("first\nsecond\n");
    REQUIRE(read(tail) == std::vector<std::string>{"first", "second"});
    REQUIRE(read(tail).empty());
}

TEST_CASE("a line with no newline yet waits for the rest") {
    TempLog log;
    log.append("");
    LogTail tail(log.path.string());
    log.append("half a li");
    REQUIRE(read(tail).empty());
    log.append("ne\r\nnext\n");
    REQUIRE(read(tail) == std::vector<std::string>{"half a line", "next"});
}

TEST_CASE("a missing log is an error until it appears, and then all of it is read") {
    TempLog log;
    LogTail tail(log.path.string());
    std::vector<std::string> lines;
    REQUIRE_FALSE(tail.read(lines));
    REQUIRE(tail.last_error().find(log.path.string()) != std::string::npos);
    log.append("written before the tail found it\n");
    REQUIRE(read(tail) == std::vector<std::string>{"written before the tail found it"});
}

TEST_CASE("a truncated log is read again from its start") {
    TempLog log;
    log.append("");
    LogTail tail(log.path.string());
    log.append("one line that is long enough\n");
    REQUIRE(read(tail).size() == 1);
    std::ofstream(log.path, std::ios::trunc) << "new\n";  // shorter than what was read
    REQUIRE(read(tail) == std::vector<std::string>{"new"});
}

TEST_CASE("a rotated log is finished, then the new file is read from its start") {
    TempLog log;
    log.append("");
    LogTail tail(log.path.string());
    log.append("old 1\n");
    REQUIRE(read(tail) == std::vector<std::string>{"old 1"});
    log.append("old 2\n");
    log.replace("new 1\n");
    REQUIRE(read(tail) == std::vector<std::string>{"old 2", "new 1"});
    log.append("new 2\n");
    REQUIRE(read(tail) == std::vector<std::string>{"new 2"});
}
