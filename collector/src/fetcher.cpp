#include "fetcher.h"

#include <curl/curl.h>

#include <stdexcept>

namespace gitm {

namespace {

std::size_t append(char* data, std::size_t size, std::size_t n, void* user) {
    auto* sink = static_cast<HttpFetcher::Sink*>(user);
    if (sink->body->size() + size * n > sink->max_bytes) {
        sink->too_large = true;
        return 0;  // anything but size * n makes libcurl abort the transfer
    }
    sink->body->append(data, size * n);
    return size * n;
}

}  // namespace

HttpFetcher::HttpFetcher(std::string url, std::chrono::milliseconds timeout, std::size_t max_bytes) {
    sink_.max_bytes = max_bytes;
    static const bool initialized = (curl_global_init(CURL_GLOBAL_DEFAULT), true);
    (void)initialized;

    curl_ = curl_easy_init();
    if (!curl_) throw std::runtime_error("fetcher: curl_easy_init failed");
    curl_easy_setopt(curl_, CURLOPT_URL, url.c_str());  // libcurl copies the string
    curl_easy_setopt(curl_, CURLOPT_WRITEFUNCTION, append);
    curl_easy_setopt(curl_, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout.count()));
    curl_easy_setopt(curl_, CURLOPT_CONNECTTIMEOUT_MS, static_cast<long>(timeout.count()));
    curl_easy_setopt(curl_, CURLOPT_NOSIGNAL, 1L);  // required when scraping from a non-main thread
    curl_easy_setopt(curl_, CURLOPT_FOLLOWLOCATION, 0L);
#if LIBCURL_VERSION_NUM >= 0x075500
    curl_easy_setopt(curl_, CURLOPT_PROTOCOLS_STR, "http,https");
#else
    curl_easy_setopt(curl_, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
}

HttpFetcher::~HttpFetcher() { curl_easy_cleanup(curl_); }

bool HttpFetcher::fetch(std::string& body) {
    body.clear();
    sink_.body = &body;
    sink_.too_large = false;
    curl_easy_setopt(curl_, CURLOPT_WRITEDATA, &sink_);
    const CURLcode rc = curl_easy_perform(curl_);
    if (sink_.too_large) {
        error_ = "response larger than " + std::to_string(sink_.max_bytes) + " bytes";
        body.clear();
        return false;
    }
    if (rc != CURLE_OK) {
        error_ = curl_easy_strerror(rc);
        return false;
    }
    long status = 0;
    curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &status);
    if (status != 200) {
        error_ = "HTTP " + std::to_string(status);
        return false;
    }
    error_.clear();
    return true;
}

}  // namespace gitm
