#include <shelf/models/hy4_flash/exec/decoder.h>
#include <shelf/models/hy4_flash/generate.h>
#include "shelf/models/hy4_flash/state/slot_pages.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <linux/magic.h>
#include <sys/mman.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <vector>

using namespace shelf::hy4;

static void test_adaptive_recovery() {
    Hy4DflyAdaptiveController controller;
    for (int i = 0; i < 8; ++i)
        controller.observe(0, 1);
    if (controller.current_k != 2)
        throw std::runtime_error("低受理が続いても K=2 に下がりません");
    for (int i = 0; i < 8; ++i)
        controller.observe(0, 1);
    if (controller.current_k != 0)
        throw std::runtime_error("極低受理が続いても K=0 に下がりません");
    for (int i = 0; i < controller.ar_probe_interval - 1; ++i)
        if (controller.observe_ar(1) != 0)
            throw std::runtime_error("AR 退避がプローブ間隔前に解除されました");
    if (controller.observe_ar(1) != 2)
        throw std::runtime_error("AR 退避後のプローブで K=2 に復帰しません");

    for (int k = 2; k < 5; ++k) {
        const int accepted = k == 2 ? 1 : k;
        for (int i = 0; i < 16 && controller.current_k == k; ++i)
            controller.observe(accepted, 1);
        if (controller.current_k != k + 1)
            throw std::runtime_error("受理数が回復しても K=" + std::to_string(k + 1) + " に上がりません");
    }
}

static int test_adaptive_controller() {
    Hy4DflyAdaptiveController ctrl;
    if (ctrl.current_k != 4 || ctrl.switches != 0 || ctrl.rounds != 0)
        return 1;
    try {
        Hy4DflyAdaptiveController bad_interval(4, 0, 0.25f);
        return 1;
    } catch (const std::invalid_argument &) {}
    try {
        Hy4DflyAdaptiveController bad_alpha(4, 8, 0.f);
        return 1;
    } catch (const std::invalid_argument &) {}
    try {
        ctrl.observe(1.0, 0);
        return 1;
    } catch (const std::invalid_argument &) {}
    try {
        ctrl.observe(-0.1, 1);
        return 1;
    } catch (const std::invalid_argument &) {}

    try {
        ctrl.observe(5.0, 1);
        return 1;
    } catch (const std::invalid_argument &) {}

    for (int batch : {7, 8, 15, 16}) {
        Hy4DflyAdaptiveController c(2, 1);
        if (c.prepare(batch, true, batch) != 0 || c.prepare(batch - 1, true, batch) != 2)
            return 1;
        if (c.observe(0, batch) != 0)
            return 1;
        c.start_probe();
        double middle = batch < 8 ? 0.15 : batch < 16 ? 0.6 : 0.95;
        if (c.observe(middle, batch) != 0)
            return 1;
        c.start_probe();
        if (c.observe(1.1, batch) < 2)
            return 1;
    }
    for (int batch : {8, 16, 32}) {
        if (Hy4DflyAdaptiveController::select_k(4, 4.0, batch, 8) != 0)
            return 1;
        Hy4DflyAdaptiveController high_conc;
        for (int r = 0; r < 7; ++r)
            if (high_conc.observe(4, batch, true, 8) != 4)
                return 1;
        if (high_conc.observe(4, batch, true, 8) != 0)
            return 1;
        for (int r = 0; r < 64; ++r)
            if (high_conc.observe_ar(batch, true, 8) != 0)
                return 1;
    }
    if (Hy4DflyAdaptiveController::select_k(2, 0.20, 4, 0) != 2 ||
        Hy4DflyAdaptiveController::select_k(2, 0.05, 4, 0) != 0 ||
        Hy4DflyAdaptiveController::select_k(2, 0.70, 8, 0) != 2 ||
        Hy4DflyAdaptiveController::select_k(2, 0.40, 8, 0) != 0 ||
        Hy4DflyAdaptiveController::select_k(2, 0.90, 16, 0) != 3 ||
        Hy4DflyAdaptiveController::select_k(2, 0.80, 16, 0) != 0)
        return 1;

    for (int batch : {1, 16, 32}) {
        Hy4DflyAdaptiveController c;
        for (int r = 0; r < 7; ++r)
            if (c.observe(0, batch, true, 0) != 4)
                return 1;
        if (c.observe(0, batch, true, 0) != 2 || c.switches != 1)
            return 1;
        for (int r = 0; r < 7; ++r)
            if (c.observe(0, batch, true, 0) != 2)
                return 1;
        if (c.observe(0, batch, true, 0) != 0 || c.switches != 2)
            return 1;
        for (int r = 0; r < c.ar_probe_interval - 1; ++r)
            if (c.observe_ar(batch, true, 0) != 0)
                return 1;
        if (c.observe_ar(batch, true, 0) != 2 || c.switches != 3)
            return 1;

        const int cap = batch > 16 ? 4 : 5;
        for (int k = 2; k < cap; ++k) {
            for (int r = 0; r < 7; ++r)
                if (c.observe(k, batch, true, 0) != k || c.acc_ema != k)
                    return 1;
            if (c.observe(k, batch, true, 0) != k + 1)
                return 1;
        }
        for (int r = 0; r < 16; ++r)
            if (c.observe(cap, batch, true, 0) != cap)
                return 1;
        for (int r = 0; r < 24; ++r)
            c.observe(0, batch, true, 0);
        if (c.current_k != 0)
            return 1;
    }

    struct BandCase {
        int start_k;
        int batch;
        double a;
        double b;
    };
    const std::vector<BandCase> bands{
        {2, 4, 0.75, 0.875},
        {3, 4, 0.75, 0.875},
        {3, 4, 1.75, 1.875},
        {4, 4, 1.75, 1.875},
        {4, 4, 3.125, 3.25},
        {5, 4, 3.125, 3.25},
        {2, 32, 1.25, 1.375},
        {3, 32, 1.25, 1.375},
        {3, 32, 2.375, 2.50},
        {4, 32, 2.375, 2.50},
    };
    for (const auto &band : bands) {
        Hy4DflyAdaptiveController c(band.start_k, 8, 0.25f);
        for (int r = 0; r < 64; ++r) {
            int got = c.observe((r % 2) ? band.a : band.b, band.batch, true, 0);
            if (got != band.start_k || c.switches != 0)
                return 1;
        }
    }
    return 0;
}

static void test_dfly_single_gpu_and_head_screen_config() {
    unsetenv("SHELF_HY4_DFLY_SINGLE_GPU");
    unsetenv("SHELF_HY4_DFLY_HEAD_SCREEN");
    unsetenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT");
    unsetenv("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN");

    if (Checkpoint::resolve_dfly_single_gpu(1, true) || Checkpoint::resolve_dfly_single_gpu(4, false) ||
        Checkpoint::resolve_dfly_single_gpu(2, true) || Checkpoint::resolve_dfly_single_gpu(4, true))
        throw std::runtime_error("単一 GPU DFly2 の既定無効条件が不正です");
    setenv("SHELF_HY4_DFLY_SINGLE_GPU", "1", 1);
    if (!Checkpoint::resolve_dfly_single_gpu(4, true) || !Checkpoint::resolve_dfly_single_gpu(2, true))
        throw std::runtime_error("SHELF_HY4_DFLY_SINGLE_GPU=1 が反映されません");
    setenv("SHELF_HY4_DFLY_SINGLE_GPU", "0", 1);
    if (Checkpoint::resolve_dfly_single_gpu(4, true))
        throw std::runtime_error("SHELF_HY4_DFLY_SINGLE_GPU=0 が反映されません");
    setenv("SHELF_HY4_DFLY_SINGLE_GPU", "2", 1);
    bool threw = false;
    try {
        (void)Checkpoint::resolve_dfly_single_gpu(4, true);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error("不正な SHELF_HY4_DFLY_SINGLE_GPU が拒否されません");
    unsetenv("SHELF_HY4_DFLY_SINGLE_GPU");

    if (Residency::resolve_dfly_head_screen(false) || !Residency::resolve_dfly_head_screen(true, 1, false) ||
        !Residency::resolve_dfly_head_screen(true, 2, false) || Residency::resolve_dfly_head_screen(true, 4, false) ||
        !Residency::resolve_dfly_head_screen(true, 4, true))
        throw std::runtime_error("DFly2 head screen の既定値が不正です");
    setenv("SHELF_HY4_DFLY_HEAD_SCREEN", "0", 1);
    if (Residency::resolve_dfly_head_screen(true))
        throw std::runtime_error("SHELF_HY4_DFLY_HEAD_SCREEN=0 が反映されません");
    setenv("SHELF_HY4_DFLY_HEAD_SCREEN", "3bit", 1);
    if (!Residency::resolve_dfly_head_screen(true))
        throw std::runtime_error("SHELF_HY4_DFLY_HEAD_SCREEN=3bit が反映されません");
    setenv("SHELF_HY4_DFLY_HEAD_SCREEN", "invalid", 1);
    threw = false;
    try {
        (void)Residency::resolve_dfly_head_screen(true);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error("不正な SHELF_HY4_DFLY_HEAD_SCREEN が拒否されません");
    unsetenv("SHELF_HY4_DFLY_HEAD_SCREEN");

    if (Residency::resolve_dfly_head_screen_hot() != 32u)
        throw std::runtime_error("DFly2 head screen hot の既定値が不正です");
    setenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT", "0", 1);
    if (Residency::resolve_dfly_head_screen_hot() != 0u)
        throw std::runtime_error("SHELF_HY4_DFLY_HEAD_SCREEN_HOT=0 が反映されません");
    setenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT", "200", 1);
    threw = false;
    try {
        (void)Residency::resolve_dfly_head_screen_hot();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error("範囲外の SHELF_HY4_DFLY_HEAD_SCREEN_HOT が拒否されません");
    unsetenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT");

    if (Residency::resolve_adaptive_ar_min() != default_adaptive_ar_min)
        throw std::runtime_error("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN の既定値が不正です");
    setenv("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN", "0", 1);
    if (Residency::resolve_adaptive_ar_min() != 0)
        throw std::runtime_error("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN=0 が反映されません");
    setenv("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN", "40", 1);
    threw = false;
    try {
        (void)Residency::resolve_adaptive_ar_min();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error("範囲外の SHELF_HY4_DFLY_ADAPTIVE_AR_MIN が拒否されません");
    unsetenv("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN");

    Checkpoint model;
    model.tp = 4;
    model.ranks = 4;
    model.has_draft = true;
    model.split_lm_head = true;
    model.dfly_single_gpu = false;
    Residency tp4_default(model, 32, 2);
    if (tp4_default.dfly_head_screen || tp4_default.dfly_head_screen_sharded ||
        tp4_default.dfly_head_overhead_bytes(0) != 0)
        throw std::runtime_error("TP=4 既定の head screen 設定が不正です");
    setenv("SHELF_HY4_DFLY_HEAD_SCREEN", "1", 1);
    Residency tp4_opt_in(model, 32, 2);
    unsetenv("SHELF_HY4_DFLY_HEAD_SCREEN");
    if (!tp4_opt_in.dfly_head_screen || !tp4_opt_in.dfly_head_screen_sharded ||
        tp4_opt_in.dfly_head_overhead_bytes(0) == 0 ||
        tp4_opt_in.dfly_head_overhead_bytes(1) != tp4_opt_in.dfly_head_overhead_bytes(0) ||
        tp4_opt_in.dfly_head_overhead_bytes(0) > (110ull << 20))
        throw std::runtime_error("TP=4 明示有効時の分散 head screen 設定または VRAM 予約サイズが不正です");

    setenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT", "unused", 1);
    Residency disabled_hot(model, 32, 2);
    unsetenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT");
    for (int r = 0; r < 4; ++r)
        if (disabled_hot.dfly_head_overhead_bytes(r) || disabled_hot.dfly_head_full_kmajor)
            throw std::runtime_error("無効な head_screen にメモリを予約しています");

    const auto quarter_head = tp4_opt_in.dfly_head_overhead_bytes(0);
    model.tp = 2;
    model.ranks = 2;
    Residency tp2_sharded(model, 32, 2);
    if (!tp2_sharded.dfly_head_screen || !tp2_sharded.dfly_head_screen_sharded ||
        tp2_sharded.dfly_head_overhead_bytes(0) == 0 ||
        tp2_sharded.dfly_head_overhead_bytes(1) != tp2_sharded.dfly_head_overhead_bytes(0) ||
        tp2_sharded.dfly_head_overhead_bytes(0) != 2 * quarter_head)
        throw std::runtime_error("TP=2 の分散 head screen 設定または VRAM 予約サイズが不正です");
    model.tp = 4;
    model.ranks = 4;

    model.dfly_single_gpu = true;
    Residency single_hot32(model, 32, 2);
    if (!single_hot32.dfly_head_screen || single_hot32.dfly_head_screen_sharded ||
        single_hot32.dfly_head_screen_hot != 32u || single_hot32.dfly_head_overhead_bytes(1) != 0)
        throw std::runtime_error("単一 GPU DFly2 で head screen が有効になりません");
    const size_t bytes_hot32 = single_hot32.dfly_head_overhead_bytes(0);
    setenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT", "0", 1);
    Residency single_hot0(model, 32, 2);
    const size_t bytes_hot0 = single_hot0.dfly_head_overhead_bytes(0);
    unsetenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT");
    if (bytes_hot0 == 0 || bytes_hot0 >= bytes_hot32 || bytes_hot0 > (430ull << 20) || bytes_hot32 > (710ull << 20))
        throw std::runtime_error("DFly2 head screen の VRAM 予約サイズ計算が不正です");
}

static void test_weight_slice_and_cache_lifecycle() {
    constexpr size_t rows = 5;
    constexpr size_t full_row = 24;
    constexpr size_t tp_size = 2;
    constexpr size_t local_row = full_row / tp_size;
    std::vector<uint8_t> raw(rows * full_row);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = static_cast<uint8_t>((i * 37 + 11) & 0xffu);

    for (size_t tp_rank = 0; tp_rank < tp_size; ++tp_rank) {
        Weight w{};
        w.host = raw.data() + tp_rank * local_row;
        w.bytes = rows * local_row;
        w.host_row_bytes = local_row;
        w.host_row_stride = full_row;

        std::vector<uint8_t> expected(w.bytes);
        for (size_t r = 0; r < rows; ++r)
            std::memcpy(expected.data() + r * local_row, raw.data() + r * full_row + tp_rank * local_row, local_row);

        std::vector<uint8_t> whole(w.bytes, 0);
        copy_weight_host(w, 0, w.bytes, whole.data());
        if (whole != expected)
            throw std::runtime_error("strided 重みの全体コピーが一致しません");

        std::vector<uint8_t> chunked(w.bytes, 0);
        for (size_t off = 0; off < w.bytes; off += 7) {
            const size_t take = std::min<size_t>(7, w.bytes - off);
            copy_weight_host(w, off, take, chunked.data() + off);
        }
        if (chunked != expected)
            throw std::runtime_error("strided 重みの分割コピーが一致しません");

        bool threw = false;
        try {
            uint8_t dummy = 0;
            copy_weight_host(w, w.bytes, 1, &dummy);
        } catch (const std::out_of_range &) {
            threw = true;
        }
        if (!threw)
            throw std::runtime_error("範囲外コピーが拒否されませんでした");
    }

    Checkpoint cp;
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        throw std::runtime_error("page size の取得に失敗しました");
    const size_t file_bytes = size_t(page_size) * 16;
    auto name = (std::filesystem::temp_directory_path() / "shelf-hy4-cache-XXXXXX").string();
    std::vector<uint8_t> payload(file_bytes, 0x5au);
    const int fd = ::mkostemp(name.data(), O_CLOEXEC);
    if (fd < 0)
        throw std::runtime_error("一時ファイルを作成できません");
    const Path tmp(name);
    void *mapped = MAP_FAILED;
    try {
        size_t written = 0;
        while (written < file_bytes) {
            const ssize_t n = ::write(fd, payload.data() + written, file_bytes - written);
            if (n <= 0)
                throw std::runtime_error("一時ファイルの書き込みに失敗しました");
            written += size_t(n);
        }
        if (::fsync(fd) != 0)
            throw std::runtime_error("一時ファイルの同期に失敗しました");
        mapped = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED)
            throw std::runtime_error("一時ファイルの mmap に失敗しました");

        volatile uint8_t sink = 0;
        const auto *bytes = static_cast<const uint8_t *>(mapped);
        for (size_t off = 0; off < file_bytes; off += size_t(page_size))
            sink ^= bytes[off];
        (void)sink;

        std::vector<unsigned char> vec(file_bytes / size_t(page_size), 0);
        if (::mincore(mapped, file_bytes, vec.data()) != 0)
            throw std::runtime_error("mincore に失敗しました");
        const size_t before = std::count_if(vec.begin(), vec.end(), [](unsigned char v) { return (v & 1u) != 0; });
        if (before != vec.size())
            throw std::runtime_error("fault 後のページ常駐数が一致しません");

        cp.weight_files.push_back(WeightFile{tmp, mapped, file_bytes});
        cp.drop_weight_page_cache();

        std::fill(vec.begin(), vec.end(), 0);
        if (::mincore(mapped, file_bytes, vec.data()) != 0)
            throw std::runtime_error("解放後の mincore に失敗しました");
        const size_t after = std::count_if(vec.begin(), vec.end(), [](unsigned char v) { return (v & 1u) != 0; });
        struct statfs fs{};
        if (::fstatfs(fd, &fs) != 0)
            throw std::runtime_error("一時ファイルのファイルシステムを確認できません");
        if (fs.f_type != TMPFS_MAGIC && fs.f_type != RAMFS_MAGIC && after != 0)
            throw std::runtime_error("重みページキャッシュの解放後に常駐ページが残りました");
        if (bytes[0] != 0x5au || bytes[file_bytes - 1] != 0x5au)
            throw std::runtime_error("キャッシュ解放後の再読み取りに失敗しました");
    } catch (...) {
        ::close(fd);
        if (mapped != MAP_FAILED)
            ::munmap(mapped, file_bytes);
        std::filesystem::remove(tmp);
        throw;
    }
    ::close(fd);
    ::munmap(mapped, file_bytes);
    std::filesystem::remove(tmp);
}

static void test_rank_sharded_engram_gather() {
    Checkpoint model;
    std::array<std::vector<int32_t>, 4> luts;
    std::array<std::vector<uint8_t>, 4> embeds;
    std::array<std::vector<uint8_t>, 4> scales;
    for (int g = 0; g < 4; ++g) {
        const int layer = 1 + 10 * g;
        luts[g].resize(120818);
        for (size_t i = 0; i < luts[g].size(); ++i)
            luts[g][i] = int((i * 13 + g * 7) % 92620);
        size_t total_rows = 0;
        for (int h = 0; h < 16; ++h) {
            model.moduli[g][h] = 17 + g * 3 + h;
            total_rows += size_t(model.moduli[g][h]);
        }
        embeds[g].resize(total_rows * 96);
        scales[g].resize(total_rows * 2);
        for (size_t i = 0; i < embeds[g].size(); ++i)
            embeds[g][i] = static_cast<uint8_t>((i * 29 + g * 19 + 5) & 0xffu);
        for (size_t i = 0; i < scales[g].size(); ++i)
            scales[g][i] = static_cast<uint8_t>((i * 43 + g * 11 + 3) & 0xffu);
        const std::string p = "model.layers." + std::to_string(layer) + ".engram_layer.";
        const std::string table = p + "multi_head_embedding.embedding.weight";
        model.source.emplace(p + "lookup_table",
                             Weight{{shelf::io::SType::I32, {120818}, 0, luts[g].size() * 4}, luts[g].data(),
                                    luts[g].size() * 4, -1, 0});
        model.source.emplace(table,
                             Weight{{shelf::io::SType::F8_E4M3, {total_rows, 96}, 0, embeds[g].size()}, embeds[g].data(),
                                    embeds[g].size(), -1, 0});
        model.source.emplace(table + ".scale",
                             Weight{{shelf::io::SType::BF16, {total_rows, 1}, 0, scales[g].size()}, scales[g].data(),
                                    scales[g].size(), -1, 0});
    }

    const std::vector<int> single_prior{42, 105, 777};
    const std::vector<int> single_ids{12, 345, 6789, 1001, 55};
    for (int ranks : {1, 2, 4}) {
        std::array<std::vector<uint8_t>, 4> combined;
        for (int rank = 0; rank < ranks; ++rank) {
            std::array<std::vector<uint8_t>, 4> probe;
            gather_engram_layers_for_rank(model, rank, ranks, int(single_ids.size()), single_ids, single_prior, probe);
            for (int g = 0; g < 4; ++g) {
                const bool owned = (g % ranks) == rank;
                if (owned != !probe[g].empty())
                    throw std::runtime_error("単一 Engram の担当層分担が一致しません");
                if (owned)
                    combined[g] = std::move(probe[g]);
            }
        }
        for (int g = 0; g < 4; ++g) {
            auto expected = gather_engram(model, 1 + 10 * g, int(single_ids.size()), single_ids, single_prior);
            if (combined[g] != expected)
                throw std::runtime_error("単一 Engram の rank 分担結果が基準と一致しません");
        }
    }

    const std::vector<int> prior0{10, 20, 30};
    const std::vector<int> prior1{40};
    const std::vector<int> prior2{};
    const std::vector<const std::vector<int> *> priors{&prior0, &prior1, &prior2};
    const std::vector<int> uniform_ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const std::vector<int> ragged_ids{101, 102, 103, 201, 202, 301, 302, 303, 304, 305};
    const std::vector<int> ragged_offsets{0, 3, 5, 10};

    for (bool ragged : {false, true}) {
        const auto &ids = ragged ? ragged_ids : uniform_ids;
        const std::span<const int> offsets = ragged ? std::span<const int>(ragged_offsets) : std::span<const int>{};
        for (int ranks : {1, 2, 4}) {
            std::array<std::vector<uint8_t>, 4> combined;
            for (int rank = 0; rank < ranks; ++rank) {
                std::array<std::vector<uint8_t>, 4> probe;
                gather_batch_engram_layers_for_rank(model, rank, ranks, priors, ids, offsets, probe);
                for (int g = 0; g < 4; ++g) {
                    const bool owned = (g % ranks) == rank;
                    if (owned != !probe[g].empty())
                        throw std::runtime_error("バッチ Engram の担当層分担が一致しません");
                    if (owned)
                        combined[g] = std::move(probe[g]);
                }
            }
            for (int g = 0; g < 4; ++g) {
                std::vector<uint8_t> expected;
                for (size_t lane = 0; lane < priors.size(); ++lane) {
                    const size_t first = ragged ? offsets[lane] : lane * (ids.size() / priors.size());
                    const size_t end = ragged ? offsets[lane + 1] : first + ids.size() / priors.size();
                    const std::vector<int> lane_ids(ids.begin() + first, ids.begin() + end);
                    auto packed = gather_engram(model, 1 + 10 * g, int(lane_ids.size()), lane_ids, *priors[lane]);
                    expected.insert(expected.end(), packed.begin(), packed.end());
                }
                if (combined[g] != expected)
                    throw std::runtime_error("バッチ Engram の rank 分担結果が基準と一致しません");
            }
        }
    }

    for (const std::vector<int> offsets : {std::vector<int>{0, 5, 3, 10}, {0, 3}, {1, 3, 5, 10}, {0, 3, 5, 11}}) {
        try {
            (void)gather_batch_engram(model, 1, priors, ragged_ids, offsets);
            throw std::runtime_error("不正な行境界が拒否されませんでした");
        } catch (const std::invalid_argument &) {
        }
    }

    std::array<std::vector<uint8_t>, 4> invalid_out;
    bool rejected = false;
    try {
        gather_batch_engram_layers_for_rank(model, 4, 4, priors, uniform_ids, {}, invalid_out);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("不正な rank 指定が拒否されませんでした");
}

int main() {
    test_weight_slice_and_cache_lifecycle();
    test_rank_sharded_engram_gather();
    {
        std::vector<size_t> attempts;
        bool fail = true;
        try {
            SlotPages pages{3, [&](size_t slot) {
                attempts.push_back(slot);
                if (slot == 1 && std::exchange(fail, false))
                    throw std::runtime_error("release");
            }};
            pages.release().check();
            return 1;
        } catch (const std::runtime_error& e) {
            if (std::string_view(e.what()) != "release" || attempts != std::vector<size_t>{2, 1, 0, 2, 1, 0})
                return 1;
        }
        attempts.clear();
        try {
            SlotPages pages{3, [&](size_t slot) {
                attempts.push_back(slot);
                if (slot == 1) throw std::runtime_error("release");
            }};
            throw std::runtime_error("request");
        } catch (const std::runtime_error& e) {
            if (std::string_view(e.what()) != "request" || attempts != std::vector<size_t>{2, 1, 0})
                return 1;
        }
    }
    unsetenv("SHELF_HY4_DFLY_DRAFTS");
    unsetenv("SHELF_HY4_DFLY_ADAPTIVE");
    if (!Residency::check_batch_topology(1, 32).ok())
        return 1;
    if (!Residency::check_batch_topology(2, 16).ok())
        return 1;
    if (!Residency::check_batch_topology(4, 16).ok())
        return 1;
    if (Residency::check_batch_topology(3, 1).code() != shelf::Status::Code::unsupported)
        return 1;
    if (Residency::check_batch_topology(1, 33).code() != shelf::Status::Code::unsupported)
        return 1;
    if (Residency::check_batch_topology(2, 17).code() != shelf::Status::Code::unsupported)
        return 1;
    if (Residency::check_batch_topology(4, 17).code() != shelf::Status::Code::unsupported)
        return 1;
    Checkpoint model;
    model.tp = 3;
    Residency parallel(model, 32, 2);
    if (parallel.reserve().code() != shelf::Status::Code::unsupported)
        return 1;
    model.tp = 1;
    Residency gpu(model, 32, 2);
    if (gpu.draft_tokens != 4)
        return 1;
    for (int k : {2, 3, 4, 5}) {
        Residency configured(model, 32, 2, 0, k);
        if (configured.draft_tokens != k)
            return 1;
        Hy4BatchSession scoped(configured, {}, {}, k);
        if (scoped.draft_tokens() != k)
            return 1;
    }
    for (int bad : {-1, 1, 6}) {
        try {
            Residency rejected(model, 32, 2, 0, bad);
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    setenv("SHELF_HY4_DFLY_DRAFTS", "3", 1);
    Residency env_gpu(model, 32, 2);
    if (env_gpu.draft_tokens != 3)
        return 1;
    setenv("SHELF_HY4_DFLY_DRAFTS", "6", 1);
    try {
        Residency env_bad(model, 32, 2);
        return 1;
    } catch (const std::invalid_argument &) {}
    unsetenv("SHELF_HY4_DFLY_DRAFTS");
    if (gpu.adaptive_draft)
        return 1;
    setenv("SHELF_HY4_DFLY_ADAPTIVE", "1", 1);
    Residency adaptive_env_gpu(model, 32, 2);
    if (!adaptive_env_gpu.adaptive_draft)
        return 1;
    Hy4BatchSession adaptive_session(adaptive_env_gpu, {}, {});
    if (!adaptive_session.adaptive() || adaptive_session.k_switches() != 0)
        return 1;
    setenv("SHELF_HY4_DFLY_ADAPTIVE", "2", 1);
    try {
        Residency adaptive_bad(model, 32, 2);
        return 1;
    } catch (const std::invalid_argument &) {}
    unsetenv("SHELF_HY4_DFLY_ADAPTIVE");
    Residency adaptive_explicit(model, 32, 2, 0, 4, true);
    if (!adaptive_explicit.adaptive_draft)
        return 1;
    for (int batch : {2, 17}) {
        Hy4DflyAdaptiveController high, low;
        int cap = batch > 16 ? 4 : 5;
        for (int i = 0; i < 32; ++i) {
            high.observe(high.current_k, batch, true, 0);
            low.observe(0, batch, true, 0);
        }
        if (high.current_k != cap || low.current_k != 0) return 1;
        for (int i = 0; i < low.ar_probe_interval; ++i)
            low.observe_ar(batch, true, 0);
        if (low.current_k != 2) return 1;
        for (int i = 0; i < 48; ++i) {
            high.observe(0, batch, true, 0);
            low.observe(low.current_k, batch, true, 0);
        }
        if (high.current_k != 0 || low.current_k != cap) return 1;
        high.reset(3);
        if (high.switches || high.rounds || high.acc_ema || low.current_k != cap) return 1;
    }
    test_adaptive_recovery();
    if (test_adaptive_controller())
        return 1;
    test_dfly_single_gpu_and_head_screen_config();
    std::vector<int> cancelled;
    Hy4BatchSession session(gpu, {}, [&](int id, const std::vector<int> &ids, const char *reason) {
        if (!ids.empty() || std::string_view(reason) != "cancelled")
            throw std::runtime_error("キャンセルの通知が不正です");
        cancelled.push_back(id);
    });
    if (session.draft_tokens() != 4)
        return 1;
    session.set_draft_tokens(5);
    if (session.draft_tokens() != 5)
        return 1;
    try {
        session.set_draft_tokens(1);
        return 1;
    } catch (const std::invalid_argument &) {}
    for (int id = 0; id < 5; ++id) session.admit({id, {100}, 3, {}});
    if (session.active() != 2 || session.queued() != 3) return 1;
    for (int id : {0, 3}) {
        try {
            session.admit({id, {200}, 2, {}});
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    if (session.slot_stats(0)->draft_tokens != 5 || session.slot_stats(1)->draft_tokens != 5) return 1;
    session.cancel(3);
    session.cancel(0);
    session.cancel(1);
    if (session.active() != 2 || session.queued() != 0) return 1;
    session.cancel(4);
    session.cancel(2);
    session.step();
    if (session.active() || cancelled != std::vector<int>{3, 0, 1, 4, 2})
        return 1;
    if (session.prefill_decode_interval() != 1)
        return 1;
    session.set_prefill_decode_interval(0);
    if (session.prefill_decode_interval() != 0)
        return 1;
    session.set_prefill_decode_interval(2);
    if (session.prefill_decode_interval() != 2)
        return 1;
    try {
        session.set_prefill_decode_interval(-1);
        return 1;
    } catch (const std::invalid_argument &) {}
    Hy4BatchSession reused(gpu, {}, [](int, const auto &, const char *) {}, 4, true);
    reused.admit({10, {100}, 2, {1024, 0, 0, 0, 1, false, 2}});
    reused.admit({11, {200}, 2, {1024, 0, 0, 0, 1, false, 5}});
    reused.admit({12, {300}, 2, {}});
    reused.cancel(10);
    if (reused.last_request_stats().draft_tokens != 2 || reused.slot_stats(0)->draft_tokens != 4 ||
        reused.slot_stats(1)->draft_tokens != 5 || reused.slot_stats(0)->acc_ema != 0)
        return 1;
    reused.cancel(12);
    if (reused.slot_stats(0)) return 1;
    if (gpu.pages_for_tokens(0) != 0 || gpu.pages_for_tokens(1) != 1 ||
        gpu.pages_for_tokens(kv_page_tokens) != 1 || gpu.pages_for_tokens(kv_page_tokens + 1) != 2)
        return 1;
    return 0;
}
