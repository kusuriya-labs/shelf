#pragma once

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <unistd.h>

namespace shelf::app {

struct JsonlInput {
    static constexpr size_t drain_limit = 256 * 1024;
    static constexpr size_t buffer_limit = 64 * 1024 * 1024;
    int fd;
    std::string buffer;
    size_t begin = 0;
    bool eof = false;
    int error = 0;
};

inline void jsonl_poll_and_read(JsonlInput& input, bool block) {
    if (input.eof || input.error) return;
    input.buffer.erase(0, input.begin);
    input.begin = 0;
    if (block && input.buffer.find('\n') == std::string::npos) {
        pollfd descriptor{input.fd, POLLIN, 0};
        int ready;
        do {
            ready = ::poll(&descriptor, 1, -1);
        } while (ready < 0 && errno == EINTR);
        if (ready < 0) {
            input.error = errno;
            return;
        }
    }
    char chunk[64 * 1024];
    for (size_t budget = JsonlInput::drain_limit; budget > 0;) {
        const size_t room = JsonlInput::buffer_limit - input.buffer.size();
        if (room == 0) {
            if (input.buffer.find('\n') == std::string::npos) input.error = EMSGSIZE;
            break;
        }
        const ssize_t n = ::read(input.fd, chunk, std::min({sizeof(chunk), room, budget}));
        if (n > 0) {
            input.buffer.append(chunk, n);
            budget -= n;
        } else if (n == 0) {
            input.eof = true;
            break;
        } else if (errno != EINTR) {
            if (errno != EAGAIN && errno != EWOULDBLOCK) input.error = errno;
            break;
        }
    }
    if (input.buffer.size() == JsonlInput::buffer_limit &&
        input.buffer.find('\n') == std::string::npos) input.error = EMSGSIZE;
}

inline bool jsonl_take_line(JsonlInput& input, std::string& line) {
    auto end = input.buffer.find('\n', input.begin);
    if (end == std::string::npos) {
        if (!input.eof || input.begin == input.buffer.size()) return false;
        end = input.buffer.size();
    }
    line.assign(input.buffer, input.begin, end - input.begin);
    input.begin = end + (end < input.buffer.size());
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

}
