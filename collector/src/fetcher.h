#pragma once

#include <chrono>
#include <cstddef>
#include <string>

typedef void CURL;  // libcurl's easy handle

namespace gitm {

// One scrape of a metrics endpoint. The caller owns `body` and reuses it across calls,
// so steady-state scraping does not reallocate the response buffer.
class Fetcher {
public:
    virtual ~Fetcher() = default;
    virtual bool fetch(std::string& body) = 0;  // false on any failure; body is then unspecified
    virtual std::string last_error() const { return {}; }
};

// http/https only, no redirects, hard timeout, and a cap on the response size (a real vLLM page is
// about 60 KB; the default cap is far above that and far below memory trouble). One easy handle,
// reused, so the connection is kept alive between scrapes when the server allows it.
class HttpFetcher : public Fetcher {
public:
    static constexpr std::size_t kDefaultMaxBytes = 32u << 20;

    HttpFetcher(std::string url, std::chrono::milliseconds timeout, std::size_t max_bytes = kDefaultMaxBytes);
    ~HttpFetcher() override;
    HttpFetcher(const HttpFetcher&) = delete;
    HttpFetcher& operator=(const HttpFetcher&) = delete;

    bool fetch(std::string& body) override;
    std::string last_error() const override { return error_; }

    // Where the transfer callback writes; public only so that callback can see it.
    struct Sink {
        std::string* body = nullptr;
        std::size_t max_bytes = 0;
        bool too_large = false;
    };

private:
    CURL* curl_;
    Sink sink_;
    std::string error_;
};

}  // namespace gitm
