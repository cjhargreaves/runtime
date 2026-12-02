#include "log_tail.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gitm {

LogTail::LogTail(std::string path) : path_(std::move(path)) { open(true); }

LogTail::~LogTail() { close(); }

bool LogTail::open(bool from_end) {
    fd_ = ::open(path_.c_str(), O_RDONLY);
    if (fd_ < 0) {
        error_ = path_ + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
        error_ = path_ + ": " + std::strerror(errno);
        close();
        return false;
    }
    dev_ = st.st_dev;
    inode_ = st.st_ino;
    offset_ = from_end ? st.st_size : 0;
    partial_.clear();
    error_.clear();
    return true;
}

void LogTail::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

void LogTail::split(const char* data, std::size_t n, std::vector<std::string>& lines) {
    std::size_t start = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (data[i] != '\n') continue;
        partial_.append(data + start, i - start);
        if (!partial_.empty() && partial_.back() == '\r') partial_.pop_back();
        lines.push_back(std::move(partial_));
        partial_.clear();
        start = i + 1;
    }
    partial_.append(data + start, n - start);
    if (partial_.size() > kMaxLineBytes) partial_.clear();
}

bool LogTail::drain(std::vector<std::string>& lines, std::size_t& budget) {
    char buf[1 << 16];
    while (budget > 0) {
        const auto want = budget < sizeof buf ? budget : sizeof buf;
        const auto got = ::pread(fd_, buf, want, offset_);
        if (got < 0) {
            if (errno == EINTR) continue;
            error_ = path_ + ": " + std::strerror(errno);
            return false;
        }
        if (got == 0) return true;
        offset_ += got;
        budget -= static_cast<std::size_t>(got);
        split(buf, static_cast<std::size_t>(got), lines);
    }
    return true;
}

bool LogTail::read(std::vector<std::string>& lines) {
    std::size_t budget = kMaxBytesPerRead;
    if (fd_ < 0 && !open(false)) return false;  // it appeared after the tail was made: all of it is new

    struct stat open_st {};
    if (::fstat(fd_, &open_st) != 0) {
        error_ = path_ + ": " + std::strerror(errno);
        close();
        return false;
    }
    if (open_st.st_size < offset_) {  // truncated: what is there now was written since
        offset_ = 0;
        partial_.clear();
    }

    // Another file now has the name (rotation): finish the old one, then follow the new one from its start.
    struct stat named {};
    const bool replaced = ::stat(path_.c_str(), &named) == 0 && (named.st_dev != dev_ || named.st_ino != inode_);
    if (!drain(lines, budget)) return false;
    if (replaced && budget > 0) {
        if (!partial_.empty()) lines.push_back(std::move(partial_));  // the old file will not finish its line
        close();
        if (!open(false)) return false;
        if (!drain(lines, budget)) return false;
    }
    return true;
}

}  // namespace gitm
