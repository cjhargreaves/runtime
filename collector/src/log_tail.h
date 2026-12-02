#pragma once

#include <string>
#include <sys/types.h>
#include <vector>

namespace gitm {

// Where engine-log lines come from. LogTail reads a file; tests use a fake.
class LogSource {
public:
    virtual ~LogSource() = default;
    // Appends the complete lines written since the last call. False when the log cannot be read; `lines`
    // keeps whatever was appended before the failure.
    virtual bool read(std::vector<std::string>& lines) = 0;
    virtual std::string last_error() const { return {}; }
};

// Follows a log file the engine appends to (e.g. `vllm serve ... | tee vllm.log`). A file that exists
// when the tail is made is read from its end, so an earlier engine's lines are not taken as new; a file
// that appears later, or replaces it (rotation), is read from its start. A file that shrinks (truncated)
// is read again from its start. A last line with no newline yet waits for the next read.
class LogTail : public LogSource {
public:
    explicit LogTail(std::string path);
    ~LogTail() override;
    LogTail(const LogTail&) = delete;
    LogTail& operator=(const LogTail&) = delete;

    bool read(std::vector<std::string>& lines) override;
    std::string last_error() const override { return error_; }

    // Bytes read in one call, at most, so a large backlog cannot stall a tick; the rest waits for the next.
    static constexpr std::size_t kMaxBytesPerRead = 4 << 20;
    // A partial line longer than this is not a log line the collector reads; it is dropped.
    static constexpr std::size_t kMaxLineBytes = 1 << 20;

private:
    bool open(bool from_end);
    void close();
    // Reads what is left of the open file, at most `budget` bytes. False on a read error.
    bool drain(std::vector<std::string>& lines, std::size_t& budget);
    void split(const char* data, std::size_t n, std::vector<std::string>& lines);

    std::string path_;
    int fd_ = -1;
    off_t offset_ = 0;
    dev_t dev_ = 0;
    ino_t inode_ = 0;
    std::string partial_;
    std::string error_;
};

}  // namespace gitm
