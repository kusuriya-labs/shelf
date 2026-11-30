#include "apps/compute/jsonl_input.h"

#include <cstdio>

using namespace shelf::app;

int main() {
    FILE* file = std::tmpfile();
    if (!file) return 1;
    std::string large = "{\"text\":\"" + std::string(37091, 'x') + "\"}";
    for (int i = 0; i < 10; ++i) {
        if (std::fprintf(file, "%s\r\n", large.c_str()) < 0) return 1;
    }
    std::rewind(file);
    JsonlInput input{fileno(file)};
    jsonl_poll_and_read(input, true);
    std::string line;
    int count = 0;
    while (jsonl_take_line(input, line)) {
        if (line != large) return 1;
        ++count;
    }
    if (input.buffer.size() != JsonlInput::drain_limit || count != 7 || input.eof) return 1;
    jsonl_poll_and_read(input, true);
    while (jsonl_take_line(input, line)) {
        if (line != large) return 1;
        ++count;
    }
    if (count != 10 || !input.eof || input.error) return 1;
    std::fclose(file);

    int fds[2];
    if (::pipe2(fds, O_NONBLOCK) < 0) return 1;
    JsonlInput pipe{fds[0]};
    if (::write(fds[1], "{\"op\":", 6) != 6) return 1;
    jsonl_poll_and_read(pipe, true);
    if (pipe.eof || pipe.error || jsonl_take_line(pipe, line)) return 1;
    if (::write(fds[1], "1}\n{}\n{", 7) != 7) return 1;
    jsonl_poll_and_read(pipe, false);
    if (!jsonl_take_line(pipe, line) || line != "{\"op\":1}") return 1;
    if (!jsonl_take_line(pipe, line) || line != "{}") return 1;
    if (jsonl_take_line(pipe, line) || pipe.eof) return 1;
    if (::write(fds[1], "}", 1) != 1) return 1;
    ::close(fds[1]);
    jsonl_poll_and_read(pipe, true);
    if (!pipe.eof || pipe.error || !jsonl_take_line(pipe, line) || line != "{}") return 1;
    if (jsonl_take_line(pipe, line)) return 1;
    ::close(fds[0]);
    JsonlInput bad{-1};
    jsonl_poll_and_read(bad, false);
    if (bad.error != EBADF) return 1;

    int zeros = ::open("/dev/zero", O_RDONLY | O_NONBLOCK);
    if (zeros < 0) return 1;
    JsonlInput oversized{zeros};
    while (!oversized.error) jsonl_poll_and_read(oversized, false);
    ::close(zeros);
    return oversized.error == EMSGSIZE && oversized.buffer.size() == JsonlInput::buffer_limit ? 0 : 1;
}
