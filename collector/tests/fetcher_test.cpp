#include <catch2/catch_test_macros.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <functional>
#include <string>
#include <thread>

#include "fetcher.h"

using namespace std::chrono_literals;

namespace {

// A throwaway HTTP/1.1 server on 127.0.0.1: one request per connection, answered by `handler`.
class TestServer {
public:
    // handler(path) -> {status, body}; sleep_ms delays the reply to exercise timeouts.
    using Handler = std::function<std::pair<int, std::string>(const std::string& path)>;

    explicit TestServer(Handler handler, std::chrono::milliseconds delay = 0ms) : handler_(std::move(handler)), delay_(delay) {
        fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        ::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr);
        ::listen(fd_, 8);
        socklen_t len = sizeof addr;
        ::getsockname(fd_, reinterpret_cast<sockaddr*>(&addr), &len);
        port_ = ntohs(addr.sin_port);
        thread_ = std::thread([this] { serve(); });
    }

    ~TestServer() {
        stop_ = true;
        ::shutdown(fd_, SHUT_RDWR);
        ::close(fd_);
        thread_.join();
    }

    std::string url(const std::string& path = "/metrics") const { return "http://127.0.0.1:" + std::to_string(port_) + path; }

private:
    void serve() {
        while (!stop_) {
            const int c = ::accept(fd_, nullptr, nullptr);
            if (c < 0) return;
            std::string req;
            char buf[1024];
            while (req.find("\r\n\r\n") == std::string::npos) {
                const auto n = ::read(c, buf, sizeof buf);
                if (n <= 0) break;
                req.append(buf, static_cast<std::size_t>(n));
            }
            const auto sp1 = req.find(' ');
            const auto sp2 = req.find(' ', sp1 + 1);
            const std::string path = sp1 == std::string::npos ? "" : req.substr(sp1 + 1, sp2 - sp1 - 1);
            const auto [status, body] = handler_(path);
            std::this_thread::sleep_for(delay_);
            const std::string resp = "HTTP/1.1 " + std::to_string(status) + " X\r\nContent-Length: " +
                                     std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            if (::write(c, resp.data(), resp.size()) < 0) { /* the client hung up; nothing to do in a test server */ }
            ::close(c);
        }
    }

    Handler handler_;
    std::chrono::milliseconds delay_;
    int fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace

TEST_CASE("HttpFetcher returns the body on 200") {
    TestServer server([](const std::string&) { return std::pair{200, std::string("up 1\n")}; });
    gitm::HttpFetcher f(server.url(), 2000ms);
    std::string body = "stale";
    REQUIRE(f.fetch(body));
    REQUIRE(body == "up 1\n");
}

TEST_CASE("the same fetcher can scrape repeatedly and the buffer is reused") {
    int n = 0;
    TestServer server([&n](const std::string&) { return std::pair{200, "n " + std::to_string(++n) + "\n"}; });
    gitm::HttpFetcher f(server.url(), 2000ms);
    std::string body;
    REQUIRE(f.fetch(body));
    REQUIRE(body == "n 1\n");
    REQUIRE(f.fetch(body));
    REQUIRE(body == "n 2\n");  // cleared between calls, not appended
}

TEST_CASE("a response over the size cap is a failure, and the buffer does not keep it") {
    TestServer server([](const std::string&) { return std::pair{200, std::string(5000, 'x')}; });
    gitm::HttpFetcher capped(server.url(), 2000ms, 1000);
    std::string body;
    REQUIRE_FALSE(capped.fetch(body));
    REQUIRE(capped.last_error().find("larger than 1000") != std::string::npos);
    REQUIRE(body.empty());

    gitm::HttpFetcher roomy(server.url(), 2000ms, 5000);  // exactly the size is allowed
    REQUIRE(roomy.fetch(body));
    REQUIRE(body.size() == 5000);
}
TEST_CASE("a non-200 status is a failure") {
    TestServer server([](const std::string&) { return std::pair{404, std::string("nope")}; });
    gitm::HttpFetcher f(server.url(), 2000ms);
    std::string body;
    REQUIRE_FALSE(f.fetch(body));
    REQUIRE(f.last_error() == "HTTP 404");
}

TEST_CASE("a closed port is a failure, not a hang") {
    gitm::HttpFetcher f("http://127.0.0.1:1/metrics", 1000ms);
    std::string body;
    REQUIRE_FALSE(f.fetch(body));
    REQUIRE_FALSE(f.last_error().empty());
}

TEST_CASE("a slow server hits the timeout") {
    TestServer server([](const std::string&) { return std::pair{200, std::string("up 1\n")}; }, 1500ms);
    gitm::HttpFetcher f(server.url(), 200ms);
    std::string body;
    const auto t = std::chrono::steady_clock::now();
    REQUIRE_FALSE(f.fetch(body));
    REQUIRE(std::chrono::steady_clock::now() - t < 1200ms);
}

TEST_CASE("non-http schemes are refused") {
    gitm::HttpFetcher f("file:///etc/hosts", 1000ms);
    std::string body;
    REQUIRE_FALSE(f.fetch(body));
}
