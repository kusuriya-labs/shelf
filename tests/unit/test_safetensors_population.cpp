#include <shelf/io/safetensors_reader.h>
#include <shelf/io/safetensors_writer.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/wait.h>

int main() {
    auto path = std::string("/tmp/shelf_population_") + std::to_string(getpid());
    std::array<uint8_t, 8192> expected{};
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = static_cast<uint8_t>(i * 17);
    auto writer = shelf::io::SafetensorsWriter::create(path);
    if (!writer.ok() || !writer.value().plan_tensor("x", shelf::io::SType::U8, {expected.size()}).ok() ||
        !writer.value().write_header().ok() ||
        !writer.value().write_tensor("x", expected.data(), expected.size()).ok() || !writer.value().finish().ok())
        return 1;
    auto opened = shelf::io::SafetensorsReader::open(path);
    if (!opened.ok()) return 2;
    auto reader = opened.release();
    if (!reader.populate_read().ok()) return 3;
    if (!reader.advise_dontneed().ok()) return 15;
    const long page = sysconf(_SC_PAGESIZE);
    size_t length = 0;
    auto data = reader.tensor_data("x", length);
    if (page <= 0 || !data.ok() || length != expected.size()) return 4;
    auto *base = const_cast<char *>(static_cast<const char *>(data.value())) - reader.data_base_offset();
    const size_t page_count = (reader.file_size() + page - 1) / page;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 12;
    const size_t tail = (page_count - 1) * page;
    const bool dropped = fsync(fd) == 0 &&
                         madvise(base + tail, reader.file_size() - tail, MADV_DONTNEED) == 0 &&
                         posix_fadvise(fd, tail, 0, POSIX_FADV_DONTNEED) == 0;
    close(fd);
    if (!dropped || !reader.populate_missing_pages().ok() || !reader.populate_missing_pages().ok())
        return 13;
    auto restored = reader.resident_pages();
    if (!restored.ok() || restored.value() != page_count) return 14;
    pid_t child = fork();
    if (child < 0) return 7;
    if (child == 0) {
        rlimit descriptors{32, 32};
        if (setrlimit(RLIMIT_NOFILE, &descriptors) != 0) _exit(11);
        std::vector<shelf::io::SafetensorsReader> readers;
        for (unsigned i = 0; i < 64; ++i) {
            auto next = shelf::io::SafetensorsReader::open(path);
            if (!next.ok()) _exit(12);
            readers.push_back(next.release());
        }
        size_t bytes = 0;
        auto data = readers.front().tensor_data("x", bytes);
        if (!data.ok() || bytes != expected.size() || std::memcmp(data.value(), expected.data(), bytes)) _exit(13);
        rlimit limit{0, 0};
        if (setrlimit(RLIMIT_MEMLOCK, &limit) != 0) _exit(8);
        _exit(reader.lock_pages().ok() ? 9 : 0);
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return 10;
    if (!reader.lock_pages().ok()) return 6;
    auto resident = reader.resident_pages();
    if (!resident.ok() || resident.value() != page_count) return 4;
    if (!data.ok() || length != expected.size() || std::memcmp(data.value(), expected.data(), length)) return 5;
    std::remove(path.c_str());
    return 0;
}
