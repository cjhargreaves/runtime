#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "db.h"

namespace gitm {

// The collector's lock on its host_name, kept for the life of the process. It sits on one connection, and that
// connection can be lost while the server still holds the lock: a statement that got no answer in time marks the
// connection unusable, but its session lives on until the server notices. A new connection then asks for the same
// lock and is refused by our own old session. So a refusal is read before it is believed: the holder is looked up,
// and only another session counts as a takeover.
class HostLock {
public:
    enum class Poll {
        Held,      // this connection holds it
        Retaken,   // the connection was lost and a new one took it
        Waiting,   // our own old session still holds it; try again on the next poll
        Lost,      // another collector holds it
    };

    // `connect` opens a connection to the database. Our own old session gets `grace` to release the lock before it
    // is ended from the new connection.
    HostLock(std::unique_ptr<Database> conn, std::string host_name, std::function<std::unique_ptr<Database>()> connect,
             std::chrono::seconds grace = std::chrono::seconds(30));

    // The first take, on the connection given at construction. A refusal is retried for `wait`: after a kill -9 the
    // server frees the dead process's lock a moment after its socket closes, while a running collector never does.
    // False when another collector still holds the host after that.
    bool take(std::chrono::milliseconds wait = std::chrono::milliseconds(0));

    // Call about once a second. Throws nothing: an unreachable database is Waiting.
    Poll poll(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());

    // For tests: lets go of the client side of the connection without ending its session, as a timed-out statement
    // does, and returns it.
    std::unique_ptr<Database> detach_connection();

private:
    std::unique_ptr<Database> conn_;
    std::string host_name_;
    std::function<std::unique_ptr<Database>()> connect_;
    std::chrono::seconds grace_;
    std::optional<int> session_pid_;  // the session that took the lock; the one to expect as holder after a loss
    std::optional<std::chrono::steady_clock::time_point> waiting_since_;
};

}  // namespace gitm
