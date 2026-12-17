#include "cvec_fixture.h"
#include <cmath>
#include <cstdlib>

namespace {

using namespace shelf;
using cvec_test::load;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void check_direction(const cvec::CvecHostTable& table, uint32_t layer) {
    const size_t i = layer * table.hidden;
    check(table.covers(layer) && table.scales[layer] == 5.0f &&
          std::fabs(table.dirs[i] + 0.6f) < 1e-6f &&
          std::fabs(table.dirs[i + 1] - 0.8f) < 1e-6f, "normalized vector and scale");
}

void test_loader() {
    for (uint32_t type : {0u, 1u, 30u}) check_direction(load({{"direction.0", type}}), 0);
    const auto mixed = load({{"direction.0", 0}, {"direction.2", 1}, {"direction.5", 30}});
    for (uint32_t layer : {0u, 2u, 5u}) check_direction(mixed, layer);
    check(!load({{"direction.0", 0}, {"direction.1", 8}}).loaded, "unsupported type");
    check(!load({{"direction.0", 0}, {"direction.1", 1, 16}}).loaded, "mixed width");
    for (const std::string& suffix : std::vector<std::string>{
             "", "+0", "-1", " 1", "0x1", "0 ", "4097", "4294967296", std::string("0\0bad", 5)}) {
        check(!load({{"direction.1", 0}, {"direction." + suffix, 1}}).loaded, "invalid layer");
    }
    check_direction(load({{"direction.0", 0}, {"direction.0", 30}}), 0);
    for (const char* range : {"", "+1", "1-", "1:+2", "1:2 ", "1:4294967296", "2-1"}) {
        uint32_t first = 0, last = 0;
        check(!cvec::parse_layer_range(range, first, last), "invalid layer range");
    }
    auto empty = load({{"direction.1", 30}}, 2, 3);
    cvec::CvecDeviceTable dev;
    check(!empty.loaded && empty.dirs.empty() &&
          cvec::upload_device_table_from(empty, dev, -1).ok() && !dev.valid(), "empty filter");
    struct Op { uint32_t cvec_layer; };
    struct Program { std::vector<Op> dispatches; };
    const std::vector<Program> programs{{{{UINT32_MAX}, {1}}}, {{{5}}}};
    check(!mixed.intersects(programs, 5) && mixed.intersects(programs, 6), "program layer intersection");
    auto partial = load({{"direction.1", 0}, {"direction.5", 1}}, 3, 6);
    check(!partial.covers(1) && partial.covers(5), "partial filter");
}

void test_release() {
    for (int mask : {1, 2, 3}) {
        float dirs = 0.0f, scales = 0.0f;
        cvec::CvecDeviceTable table;
        table.d_dirs = &dirs;
        table.d_scales = &scales;
        table.device_id = 7;
        table.num_layers = table.hidden = 1;
        table.host_scales = {1.0f};
        int calls = 0;
        bool fail_select = true;
        auto select = [&](int dev) -> Result<int> {
            check(dev == 7, "owner device retained");
            if (fail_select) return Status::invalid_state("select", __FILE__, __LINE__);
            return dev;
        };
        auto release = [&](float* ptr) {
            const int bit = ptr == &scales ? 1 : 2;
            check((calls & bit) == 0, "no duplicate free");
            calls |= bit;
            if (mask & bit) return Status::invalid_state("free", __FILE__, __LINE__);
            return Status::make_ok();
        };
        auto destroy = [&] { return cvec::detail::release_table(table, select, release); };
        check(!destroy().ok() && !calls && table.valid(), "selection failure preserves ownership");
        fail_select = false;
        check(!destroy().ok() && calls == 3 && table.device_id == 7, "continue after failure");
        check(table.d_scales == ((mask & 1) ? &scales : nullptr) &&
              table.d_dirs == ((mask & 2) ? &dirs : nullptr), "only failed pointers retained");
        calls &= ~mask;
        mask = 0;
        check(destroy().ok() && calls == 3 && !table.d_dirs && !table.d_scales &&
              table.device_id == -1 && table.host_scales.empty(), "retry releases outstanding pointers");
        check(destroy().ok(), "idempotent cleanup");
    }
}

}

int main() {
    test_loader();
    test_release();
    std::puts("test_cvec_cpu: PASS");
}
