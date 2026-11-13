#include <catch2/catch_test_macros.hpp>
#include <curl/curl.h>
#include <libpq-fe.h>

TEST_CASE("libcurl links and reports a version") {
    REQUIRE(curl_version() != nullptr);
}

TEST_CASE("libpq links and reports a version") {
    REQUIRE(PQlibVersion() > 0);
}
