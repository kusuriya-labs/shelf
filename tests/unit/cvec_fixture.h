#pragma once

#include <shelf/runtime/cvec.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace cvec_test {

struct Tensor {
    std::string name;
    uint32_t type;
    uint64_t width = 2048;
};

inline std::string write_gguf(std::initializer_list<Tensor> tensors, bool unit_axis = false) {
    std::string path = (std::filesystem::temp_directory_path() / "shelf_cvec_XXXXXX").string();
    const int fd = mkstemp(path.data());
    if (fd < 0) return {};
    close(fd);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    auto write = [&](auto x) { f.write(reinterpret_cast<const char*>(&x), sizeof(x)); };
    f.write("GGUF", 4);
    write(uint32_t{3});
    write(uint64_t{tensors.size()});
    write(uint64_t{0});
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        write(uint64_t{t.name.size()});
        f.write(t.name.data(), t.name.size());
        write(uint32_t{1});
        write(t.width);
        write(t.type);
        write(offset);
        offset += ((t.width * (t.type == 0 ? 4 : 2) + 31) / 32) * 32;
    }
    for (const auto& t : tensors) {
        while (f.tellp() % 32 != 0 && f) f.put(0);
        if (t.type == 0) {
            write(unit_axis ? 1.0f : -3.0f);
            write(unit_axis ? 0.0f : 4.0f);
        } else if (unit_axis) {
            write(static_cast<uint16_t>(t.type == 1 ? 0x3c00 : 0x3f80));
            write(uint16_t{0});
        } else {
            write(static_cast<uint16_t>(t.type == 1 ? 0xc200 : 0xc040));
            write(static_cast<uint16_t>(t.type == 1 ? 0x4400 : 0x4080));
        }
        for (uint64_t i = 2; i < t.width; ++i) {
            if (t.type == 0) write(uint32_t{0});
            else write(uint16_t{0});
        }
    }
    f.close();
    if (f) return path;
    std::remove(path.c_str());
    return {};
}

inline shelf::cvec::CvecHostTable load(std::initializer_list<Tensor> tensors,
                                       uint32_t first = 0, uint32_t last = UINT32_MAX) {
    const auto path = write_gguf(tensors);
    if (path.empty()) return {};
    auto table = shelf::cvec::load_from_file(path.c_str(), first, last, 1.0f, true);
    std::remove(path.c_str());
    return table;
}

}
