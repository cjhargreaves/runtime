cmake_minimum_required(VERSION 3.24)
project(gitm_collector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# A hot-path collector should not default to an unoptimized build.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Homebrew's libpq is keg-only; on macOS configure with
#   -DCMAKE_PREFIX_PATH=/opt/homebrew/opt/libpq
find_package(Threads REQUIRED)
find_package(CURL REQUIRED)
find_package(PostgreSQL REQUIRED)

include(FetchContent)
FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.8.1
)
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
)
FetchContent_MakeAvailable(Catch2 nlohmann_json)

# The real GPU source needs the DCGM headers (datacenter-gpu-manager-4-dev) and libdcgm, so it is opt-in:
#   cmake -DGITM_WITH_DCGM=ON [-DDCGM_INCLUDE_DIR=... -DDCGM_LIBRARY=...]
option(GITM_WITH_DCGM "Build the DCGM GPU source (--gpu-source dcgm)" OFF)

add_library(collector_core
    src/alias_table.cpp src/engine_detect.cpp src/prometheus_parser.cpp src/db.cpp src/host_lock.cpp
    src/aggregator.cpp src/fetcher.cpp src/scrape_loop.cpp src/options.cpp
    src/gpu_fields.cpp src/gpu_source.cpp src/gpu_rows.cpp src/self_cost.cpp src/engine_log.cpp src/log_tail.cpp src/signal_names.cpp)
target_compile_options(collector_core PRIVATE -Wall -Wextra)
target_include_directories(collector_core PUBLIC src)
target_link_libraries(collector_core PUBLIC nlohmann_json::nlohmann_json PostgreSQL::PostgreSQL CURL::libcurl Threads::Threads)

if(GITM_WITH_DCGM)
    find_path(DCGM_INCLUDE_DIR dcgm_agent.h PATH_SUFFIXES datacenter-gpu-manager-4 dcgm)
    find_library(DCGM_LIBRARY NAMES dcgm)
    if(NOT DCGM_INCLUDE_DIR OR NOT DCGM_LIBRARY)
        message(FATAL_ERROR "GITM_WITH_DCGM=ON but DCGM was not found; set DCGM_INCLUDE_DIR (dcgm_agent.h) and DCGM_LIBRARY (libdcgm.so)")
    endif()
    target_sources(collector_core PRIVATE src/dcgm_gpu_source.cpp)
    target_compile_definitions(collector_core PUBLIC GITM_WITH_DCGM)
    target_include_directories(collector_core PUBLIC ${DCGM_INCLUDE_DIR})
    target_link_libraries(collector_core PUBLIC ${DCGM_LIBRARY})
endif()

add_executable(gitm-collector src/main.cpp)
target_link_libraries(gitm-collector PRIVATE collector_core CURL::libcurl PostgreSQL::PostgreSQL)

# The alias and field tables are found at <binary dir>/data, so a table edit is a file copy and a
# restart, not a rebuild. Copy them next to the binary on every build.
add_custom_command(TARGET gitm-collector POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/data $<TARGET_FILE_DIR:gitm-collector>/data)

# Shared libraries that are not on the host (libdcgm, libpq) are looked up in <binary dir>/lib, so the
# binary needs no LD_LIBRARY_PATH. DT_RPATH rather than RUNPATH: it also applies to those libraries' own
# dependencies.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(gitm-collector PROPERTIES BUILD_RPATH "$ORIGIN/lib" INSTALL_RPATH "$ORIGIN/lib")
    target_link_options(gitm-collector PRIVATE LINKER:--disable-new-dtags)
endif()

enable_testing()
add_executable(collector_tests tests/smoke_test.cpp tests/alias_table_test.cpp tests/prometheus_parser_test.cpp
    tests/db_test.cpp tests/aggregator_test.cpp tests/fetcher_test.cpp
    tests/scrape_loop_test.cpp tests/bench_test.cpp tests/options_test.cpp
    tests/gpu_fields_test.cpp tests/gpu_rows_test.cpp tests/self_cost_test.cpp tests/engine_detect_test.cpp
    tests/engine_log_test.cpp tests/log_tail_test.cpp tests/signal_names_test.cpp)
target_compile_definitions(collector_tests PRIVATE
    COLLECTOR_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
    COLLECTOR_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_link_libraries(collector_tests PRIVATE collector_core Catch2::Catch2WithMain CURL::libcurl PostgreSQL::PostgreSQL)
add_custom_command(TARGET collector_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/data $<TARGET_FILE_DIR:collector_tests>/data)
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch)
catch_discover_tests(collector_tests)
