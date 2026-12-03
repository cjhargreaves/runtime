#include "host_lock.h"

#include <thread>
#include <utility>

namespace gitm {

HostLock::HostLock(std::unique_ptr<Database> conn, std::string host_name,
                   std::function<std::unique_ptr<Database>()> connect, std::chrono::seconds grace)
    : conn_(std::move(conn)), host_name_(std::move(host_name)), connect_(std::move(connect)), grace_(grace) {}

bool HostLock::take(std::chrono::milliseconds wait) {
    const auto end = std::chrono::steady_clock::now() + wait;
    while (!conn_->try_lock_host(host_name_)) {
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    session_pid_ = conn_->backend_pid();
    return true;
}

std::unique_ptr<Database> HostLock::detach_connection() { return std::move(conn_); }

HostLock::Poll HostLock::poll(std::chrono::steady_clock::time_point now) {
    if (conn_ && conn_->connected() && conn_->holds_host_lock(host_name_)) {
        waiting_since_.reset();
        return Poll::Held;
    }
    // Not held, not answering or gone: this connection is not used again, but its session may still have the lock.
    conn_.reset();
    try {
        auto fresh = connect_();
        if (fresh->try_lock_host(host_name_)) {
            session_pid_ = fresh->backend_pid();
            conn_ = std::move(fresh);
            waiting_since_.reset();
            return Poll::Retaken;
        }
        const auto holder = fresh->lock_holder(host_name_);
        if (!holder) return Poll::Waiting;  // released between the refusal and the look: the next poll takes it
        if (holder != session_pid_) return Poll::Lost;
        // Our own old session, still releasing. Past the grace the server is asked to end it.
        if (!waiting_since_) waiting_since_ = now;
        if (now - *waiting_since_ >= grace_) fresh->terminate_backend(*holder);
        return Poll::Waiting;
    } catch (const std::exception&) {
        return Poll::Waiting;  // the database is unreachable; try again on the next poll
    }
}

}  // namespace gitm
