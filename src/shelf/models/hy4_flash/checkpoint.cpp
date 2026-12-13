#include <shelf/models/hy4_flash/checkpoint.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/resource.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace shelf::hy4 {
namespace {
using Json = nlohmann::json;
Json read_json(const Path &path, Json::parser_callback_t callback = {}) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("ファイルを開けません: " + path.string());
    return Json::parse(in, std::move(callback));
}
void require(bool valid, const std::string &msg) {
    if (!valid)
        throw std::runtime_error(msg);
}
template <class T> T take(Result<T> value) {
    if (!value.ok())
        throw std::runtime_error(value.status().message());
    return value.release();
}
enum class Split { None, N, K };
std::string base_name(const std::string &key) {
    for (std::string_view suffix :
         {".suh", ".svh", ".trellis", ".mul1", ".int8_w32", ".int8_w32_scales"})
        if (key.ends_with(suffix))
            return key.substr(0, key.size() - suffix.size());
    return key;
}
bool expert_name(const std::string &base) { return base.find(".mlp.experts.") != std::string::npos; }
bool shared_expert_name(const std::string &base) { return base.find(".mlp.shared_experts.") != std::string::npos; }
bool draft_name(const std::string &base) { return base.starts_with("model.dfly_layers."); }
bool lm_head_tp_enabled(int ranks) {
    if (ranks <= 1 || 120832 % (ranks * 128) != 0)
        return false;
    const char *env = std::getenv("SHELF_HY4_LM_HEAD_TP");
    return !env || !*env || std::string_view(env) != "0";
}
Split split_name(const std::string &base, int tp, bool split_lm_head, bool dfly_single_gpu) {
    if (base == "lm_head")
        return split_lm_head ? Split::N : Split::None;
    if (base.find(".mlp.shared_experts.") != std::string::npos)
        return Split::None;
    if (draft_name(base)) {
        if (dfly_single_gpu)
            return Split::None;
        if (base == "model.dfly_layers.mtp_fusion.eh_proj")
            return Split::None;
        if (base.ends_with(".self_attn.q_b_proj") || base.ends_with(".self_attn.kv_b_proj") ||
            base.ends_with(".self_attn.linear_gate") || base.ends_with(".gate_proj") ||
            base.ends_with(".up_proj"))
            return Split::N;
        if (base.ends_with(".self_attn.o_proj") || base.ends_with(".down_proj"))
            return Split::K;
        return Split::None;
    }
    if (expert_name(base)) {
        if (tp == 4)
            return Split::None;
        if (base.ends_with(".down_proj"))
            return Split::K;
        if (base.ends_with(".gate_proj") || base.ends_with(".up_proj"))
            return Split::N;
        return Split::None;
    }
    if (base == "lm_head")
        return split_lm_head ? Split::N : Split::None;
    if (base.ends_with(".self_attn.q_b_proj") || base.ends_with(".self_attn.kv_b_proj") ||
        base.ends_with(".self_attn.linear_gate") || base.ends_with(".gate_proj") ||
        base.ends_with(".up_proj"))
        return Split::N;
    if (base.ends_with(".self_attn.o_proj") || base.ends_with(".down_proj"))
        return Split::K;
    return Split::None;
}
Weight make_view(const std::string &key, const Weight &source, Split split, int tp_rank, int tp_size) {
    require(tp_rank >= 0 && tp_rank < tp_size, "重みを分割する TP rank が範囲外です");
    Weight view = source;
    view.rank = 0;
    view.offset = 0;
    view.host_row_bytes = 0;
    view.host_row_stride = 0;
    if (split == Split::None || tp_size == 1)
        return view;
    const size_t element = io::stype_elem_size(source.spec.dtype);
    if (key.ends_with(".suh")) {
        if (split == Split::N)
            return view;
        size_t padded = source.spec.shape.at(0);
        require(padded % tp_size == 0, "suh を TP で分割できません");
        size_t local = padded / tp_size;
        view.host = static_cast<const uint8_t *>(source.host) + size_t(tp_rank) * local * element;
        view.spec.shape = {local};
        view.bytes = local * element;
    } else if (key.ends_with(".svh")) {
        if (split == Split::K)
            return view;
        size_t padded = source.spec.shape.at(0);
        require(padded % tp_size == 0, "svh を TP で分割できません");
        size_t local = padded / tp_size;
        view.host = static_cast<const uint8_t *>(source.host) + size_t(tp_rank) * local * element;
        view.spec.shape = {local};
        view.bytes = local * element;
    } else if (key.ends_with(".trellis")) {
        require(source.spec.shape.size() == 3, "trellis の次元数が不正です");
        size_t rows = source.spec.shape.at(0), cols = source.spec.shape.at(1), bits = source.spec.shape.at(2);
        require(rows && cols && bits && element && source.bytes / rows / cols / bits == element,
                "trellis の形状とバイト数が一致しません");
        if (split == Split::N) {
            require(cols % tp_size == 0, "trellis の N を TP で分割できません");
            size_t local_cols = cols / tp_size;
            size_t row_bytes = cols * bits * element, local_row = local_cols * bits * element;
            view.host = static_cast<const uint8_t *>(source.host) + size_t(tp_rank) * local_row;
            view.host_row_bytes = local_row;
            view.host_row_stride = row_bytes;
            view.spec.shape = {rows, local_cols, bits};
            view.bytes = rows * local_row;
        } else {
            require(rows % tp_size == 0, "trellis の K を TP で分割できません");
            size_t local_rows = rows / tp_size;
            size_t row_bytes = cols * bits * element;
            view.host = static_cast<const uint8_t *>(source.host) + size_t(tp_rank) * local_rows * row_bytes;
            view.spec.shape = {local_rows, cols, bits};
            view.bytes = local_rows * row_bytes;
        }
    } else {
        throw std::runtime_error("TP 分割できない tensor です: " + key);
    }
    return view;
}
}
int resolve_linear_bits(std::string_view name, const io::StTensorSpec &trellis_spec, bool expert, bool mixed,
                        std::optional<int> declared_bits) {
    require(trellis_spec.dtype == io::SType::I16 && trellis_spec.shape.size() == 3 && trellis_spec.shape[0] > 0 &&
                trellis_spec.shape[1] > 0 && trellis_spec.shape[2] > 0 &&
                trellis_spec.shape[2] % 16 == 0,
            "trellis の型またはビット幅が不正です: " + std::string(name));
    const size_t bits_u = trellis_spec.shape[2] / 16;
    if (name == "lm_head") {
        require(bits_u == 6, "lm_head は 6 ビットのみ対応します");
    } else if (expert) {
        require(bits_u == 4 || (mixed && bits_u == 3), "routed expert のビット幅が不正です: " + std::string(name));
    } else {
        require(bits_u == 3 || bits_u == 4 || bits_u == 5 || bits_u == 6,
                "線形のビット幅が未対応です: " + std::string(name));
    }
    const int bits = static_cast<int>(bits_u);
    if (declared_bits.has_value())
        require(bits == *declared_bits, "量子化設定と trellis のビット幅が一致しません: " + std::string(name));
    return bits;
}
Weight split_weight_view(const std::string &key, const Weight &source, int tp_rank, int tp_size,
                         bool split_lm_head, bool dfly_single_gpu) {
    const Split split = split_name(base_name(key), tp_size, split_lm_head, dfly_single_gpu);
    return make_view(key, source, split, tp_rank, tp_size);
}
void copy_weight_host(const Weight &weight, size_t byte_offset, size_t count, void *dst) {
    if (count == 0)
        return;
    if (byte_offset > weight.bytes || count > weight.bytes - byte_offset)
        throw std::out_of_range("重みの転送範囲がサイズを超えています");
    const auto *src = static_cast<const uint8_t *>(weight.host);
    if (weight.host_row_stride == 0 || weight.host_row_stride == weight.host_row_bytes) {
        std::memcpy(dst, src + byte_offset, count);
        return;
    }
    if (weight.host_row_bytes == 0 || weight.host_row_stride < weight.host_row_bytes)
        throw std::invalid_argument("strided 重みの行幅が不正です");
    auto *out = static_cast<uint8_t *>(dst);
    size_t pos = byte_offset;
    size_t rem = count;
    while (rem > 0) {
        const size_t row = pos / weight.host_row_bytes;
        const size_t col = pos % weight.host_row_bytes;
        const size_t take = std::min(rem, weight.host_row_bytes - col);
        std::memcpy(out, src + row * weight.host_row_stride + col, take);
        out += take;
        pos += take;
        rem -= take;
    }
}
Owners read_owners(const Path &file) {
    const auto data = read_json(file);
    Owners owners{};
    require(data.is_array() && data.size() == 41, "配置表の層数が違います");
    for (size_t i = 0; i < 41; ++i) {
        require(data[i].is_array() && data[i].size() == 512, "配置表の expert 数が違います");
        for (size_t e = 0; e < 512; ++e) {
            require(data[i][e].is_number_integer(), "配置表の rank が不正です");
            const auto rank = data[i][e].get<std::uint64_t>();
            require(rank < 4, "配置表の rank が範囲外です");
            owners[i][e] = static_cast<int>(rank);
        }
    }
    return owners;
}
const Weight &Checkpoint::at(const std::string &key, int rank) const {
    if (rank < 0) {
        const auto it = source.find(key);
        if (it == source.end())
            throw std::runtime_error("重みがありません: " + key);
        return it->second;
    }
    const auto it = local.at(rank).find(key);
    if (it == local.at(rank).end())
        throw std::runtime_error("重みがありません: " + key);
    return it->second;
}
const Weight *Checkpoint::find(const std::string &key, int rank) const {
    const auto &map = local.at(rank);
    const auto it = map.find(key);
    return it == map.end() ? nullptr : &it->second;
}
const std::array<int, 2> *Checkpoint::shape_of(const std::string &key, int rank) const {
    const auto &map = local_shape.at(rank);
    const auto it = map.find(key);
    return it == map.end() ? nullptr : &it->second;
}
bool Checkpoint::row_parallel(const std::string &key, int rank) const {
    return row_split.at(rank).contains(base_name(key));
}
void Checkpoint::populate_engram(bool lock) const {
    auto begin = std::chrono::steady_clock::now();
    if (lock) {
        rlimit limit{};
        if (getrlimit(RLIMIT_MEMLOCK, &limit) != 0)
            throw std::runtime_error("memlock 上限を取得できません");
        long page = sysconf(_SC_PAGESIZE);
        if (page <= 0) throw std::runtime_error("page size の取得に失敗しました");
        size_t bytes = 0;
        for (auto index : engram_files)
            bytes += (files.at(index).file_size() + page - 1) / page * page;
        if (limit.rlim_cur != RLIM_INFINITY && bytes > limit.rlim_cur)
            throw std::runtime_error("Engram の固定に必要な memlock 上限が不足しています");
    }
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        throw std::runtime_error("page size の取得に失敗しました");
    for (auto index : engram_files) {
        const auto &file = files.at(index);
        auto status = lock ? file.lock_pages() : file.populate_read();
        if (!status.ok())
            throw std::runtime_error("Engram の populate に失敗しました: " + status.message());
        if (!lock)
            (void)file.advise_random();
    }
    std::array<size_t, 4> pages{}, totals{};
    auto measure = [&] {
        for (size_t g = 0; g < engram_files.size(); ++g) {
            const auto &file = files.at(engram_files[g]);
            totals[g] = (file.file_size() + page - 1) / page;
            pages[g] = take(file.resident_pages());
        }
    };
    measure();
    for (unsigned pass = 0; !lock && pages != totals && pass < 3; ++pass) {
        const size_t previous = std::accumulate(pages.begin(), pages.end(), size_t{0});
        for (size_t g = 0; g < engram_files.size(); ++g) {
            if (pages[g] == totals[g])
                continue;
            auto status = files.at(engram_files[g]).populate_missing_pages();
            if (!status.ok())
                throw std::runtime_error("Engram の不足ページを読み込めません: " + status.message());
        }
        measure();
        if (std::accumulate(pages.begin(), pages.end(), size_t{0}) <= previous)
            break;
    }
    fprintf(stderr, "engram_populate_s=%.3f locked=%d\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(), lock);
    for (size_t g = 0; g < engram_files.size(); ++g) {
        fprintf(stderr, "engram_populate layer=%zu pages=%zu total=%zu\n", 1 + 10 * g, pages[g], totals[g]);
    }
    if (pages != totals) {
        if (lock) throw std::runtime_error("固定した Engram の常駐確認に失敗しました");
        fprintf(stderr, "engram_populate_incomplete=1\n");
    }
}
void Checkpoint::report_engram_residency(const char *phase) const {
    size_t resident = 0, total = 0;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        throw std::runtime_error("page size の取得に失敗しました");
    for (auto index : engram_files) {
        const auto &file = files.at(index);
        auto count = file.resident_pages();
        if (!count.ok())
            throw std::runtime_error("Engram の常駐確認に失敗しました: " + count.status().message());
        resident += count.value();
        total += (file.file_size() + page - 1) / page;
    }
    fprintf(stderr, "engram_resident phase=%s pages=%zu total=%zu page_size=%ld\n",
            phase, resident, total, page);
}
void Checkpoint::drop_weight_file_cache(size_t index) const {
    if (index >= weight_files.size())
        return;
    const auto &wf = weight_files[index];
    const long page = sysconf(_SC_PAGESIZE);
    if (wf.base && wf.size > 0 && page > 0 && (reinterpret_cast<uintptr_t>(wf.base) % size_t(page)) == 0)
        (void)::madvise(const_cast<void *>(wf.base), wf.size, MADV_DONTNEED);
    if (!wf.path.empty()) {
        const int fd = ::open(wf.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    }
}
void Checkpoint::drop_weight_page_cache() const {
    for (size_t i = 0; i < weight_files.size(); ++i)
        drop_weight_file_cache(i);
}
bool Checkpoint::resolve_dfly_single_gpu(int tp_size, bool has_draft) {
    if (tp_size <= 1 || !has_draft)
        return false;
    const char *env = std::getenv("SHELF_HY4_DFLY_SINGLE_GPU");
    if (!env || !*env)
        return false;
    if (std::string_view(env) == "0")
        return false;
    if (std::string_view(env) == "1")
        return true;
    throw std::invalid_argument("SHELF_HY4_DFLY_SINGLE_GPU は 0 または 1 で指定してください");
}
Checkpoint::Checkpoint(const Path &model, const Path &engram, const Path &draft, const Owners &layout,
                       int ep_size, int tp_size, int requested_host_experts, bool requested_moe_cpu,
                       const std::vector<int> &requested_devices)
    : owners(layout), has_draft(!draft.empty()), ep(ep_size), tp(tp_size), ranks(0),
      host_experts(requested_host_experts), moe_cpu(requested_moe_cpu) {
    require(ep >= 1 && ep <= 4 && tp >= 1 && tp <= 4 / ep, "EP / TP の構成が不正です");
    ranks = ep * tp;
    if (!requested_devices.empty()) {
        require(static_cast<int>(requested_devices.size()) == ranks, "EP × TP と GPU 数が一致しません");
        for (int r = 0; r < ranks; ++r) {
            devices[r] = requested_devices[r];
        }
    }
    if (!moe_cpu) {
        const char *env = std::getenv("SHELF_MOE_CPU");
        if (env && *env) {
            require(std::string_view(env) == "0" || std::string_view(env) == "1",
                    "SHELF_MOE_CPU は 0 または 1 で指定してください");
            moe_cpu = std::string_view(env) == "1";
        }
    }
    if (host_experts == 0) {
        const char *env = std::getenv("SHELF_MOE_HOST_EXPERTS");
        if (env && *env) {
            auto [p, err] = std::from_chars(env, env + std::strlen(env), host_experts);
            require(err == std::errc{} && p == env + std::strlen(env) && host_experts >= 0 && host_experts <= 511,
                    "SHELF_MOE_HOST_EXPERTS が不正です");
        }
    } else {
        require(host_experts > 0 && host_experts <= 511, "ホスト常駐 expert 数は 1〜511 で指定してください");
    }
    require(!(moe_cpu || host_experts > 0) || (ep == 1 && tp == 1),
            "CPU MoE / ホスト常駐 expert は EP=1, TP=1 の単一 GPU のみ対応します");
    require(tp == 1 || tp == 2 || (tp == 4 && ep == 1), "TP は 1、2 または EP 1 × TP 4 に対応します");
    split_lm_head = lm_head_tp_enabled(ranks);
    dfly_single_gpu = resolve_dfly_single_gpu(tp, has_draft);
    const int mg = moe_groups();
    for (const auto &row : owners)
        for (int owner : row)
            require(owner >= 0 && owner < mg, "配置表の expert owner が EP 数を超えています");
    const auto cfg = read_json(model / "config.json", [](int depth, Json::parse_event_t event, Json &value) {
        return depth != 2 || event != Json::parse_event_t::key || value != "tensor_storage";
    });
    require(cfg.value("model_type", std::string{}) == "hy_v4_flash" && cfg.value("exl3_text_only", false) &&
                cfg.at("num_hidden_layers") == 42 && cfg.at("hc_mult") == 4 &&
                cfg.at("n_routed_experts") == 512 && cfg.at("num_experts_per_tok") == 16 &&
                cfg.at("hidden_size") == 3072 && cfg.at("routed_expert_hidden_size") == 1536 &&
                cfg.at("kv_lora_rank") == 512 && cfg.at("vocab_size") == 120832,
            "Hy4-flash の text 専用 checkpoint が必要です");
    const auto &quant = cfg.at("quantization_config");
    mixed = quant.at("bits") == 3.5;
    require(quant.at("mul1_multiplier") == quantization::exl3::kExl3Mul24Multiplier &&
                (mixed || quant.at("bits") == 4) && quant.at("head_bits") == 6,
            "量子化形式が不正です");
    require(std::filesystem::is_regular_file(model / "conversion_report.json"), "本体の組立が未完了です");
    for (int i = 0; i < 42; ++i) {
        const bool sparse = i == 0 || i % 4 == 1;
        require(cfg.at("layer_types").at(i) == (sparse ? "deepseek_sparse_attention" : "sliding_attention"),
                "attention 層の順序が異なります");
    }
    std::map<std::string, int> declared_bits;
    auto record_storage = [&](const Json &storage, bool primary) {
        require(storage.is_object(), "linear_storage の形式が不正です");
        for (const auto &[name, meta] : storage.items()) {
            const std::string stem = name.ends_with(".weight") ? name.substr(0, name.size() - 7) : name;
            require(meta.is_object(), "linear_storage の項目が不正です: " + stem);
            if (primary || meta.contains("original_shape")) {
                const auto &dims = meta.at("original_shape");
                require(dims.is_array() && dims.size() == 2, "線形の形状が不正です: " + stem);
                for (const auto &dim : dims)
                    require(dim.is_number_integer() && dim > 0 && dim <= 120832, "線形の幅が不正です: " + stem);
                const auto logical = dims.get<std::array<int, 2>>();
                if (primary)
                    require(shape.emplace(stem, logical).second, "線形の設定が重複しています: " + stem);
                else
                    require(shape.contains(stem) && shape.at(stem) == logical, "線形の形状が設定間で異なります: " + stem);
            }
            if (!meta.contains("bits"))
                continue;
            const auto &value = meta.at("bits");
            require(value.is_number_integer() && value >= 3 && value <= 6, "linear_storage のビット幅が不正です: " + stem);
            const int bits = value.get<int>();
            auto [it, inserted] = declared_bits.emplace(stem, bits);
            require(inserted || it->second == bits, "量子化設定のビット幅が矛盾しています: " + stem);
        }
    };
    record_storage(quant.at("linear_storage"), true);
    if (std::filesystem::is_regular_file(model / "quantization_config.json")) {
        const auto qc = read_json(model / "quantization_config.json",
                                  [](int depth, Json::parse_event_t event, Json &value) {
                                      return depth != 1 || event != Json::parse_event_t::key || value != "tensor_storage";
                                  });
        if (qc.contains("linear_storage"))
            record_storage(qc.at("linear_storage"), false);
    }
    load(model, false);
    for (int g = 0; g < 4; ++g) {
        int layer = 1 + 10 * g;
        const auto &orders = cfg.at("engram_layer_head_vocab_sizes").at(std::to_string(layer + 1));
        size_t rows = 0;
        for (int h = 0; h < 16; ++h) {
            int size = orders.at(h / 8).at(h % 8).get<int>();
            require(size > 0, "Engram の語彙数が不正です");
            rows += size;
            moduli[g][h] = size;
        }
        auto key =
            "model.layers." + std::to_string(layer) + ".engram_layer.multi_head_embedding.embedding.weight";
        auto reader = take(io::SafetensorsReader::open((engram / (key + ".fp8.safetensors")).string()));
        for (bool scale : {false, true}) {
            auto name = scale ? key + ".scale" : key;
            auto spec = take(reader.tensor_spec(name));
            auto expected = scale ? io::SType::BF16 : io::SType::F8_E4M3;
            require(spec.dtype == expected && spec.shape == std::vector<size_t>{rows, scale ? 1u : 96u},
                    "Engram 表の型または形状が不正です");
            size_t length;
            auto data = take(reader.tensor_data(name, length));
            source.emplace(name, Weight{spec, data, length, -1, 0});
        }
        engram_files[g] = files.size();
        files.push_back(std::move(reader));
    }
    if (has_draft) {
        auto q = read_json(draft / "conversion_report.json");
        require(q.at("method") == "dfly" && q.at("bits") == 4, "DFly の変換結果が不正です");
        const auto report = read_json(model / "conversion_report.json");
        const auto &signature = report.at("assembly_signature");
        require(q.at("body_assembly_signature") ==
                        (mixed ? report.at("dfly_calibration_signature") : signature) &&
                    (!mixed || q.at("body_report_sha256") == signature.at("body_report_sha256")),
                "DFly と本体の校正元が一致しません");
        for (const auto &[name, dims] : q.at("linear_shapes").items())
            shape[name] = dims.get<std::array<int, 2>>();
        load(draft, true);
    }
    uint64_t decoder_weights = 0;
    uint64_t decoder_code_bits = 0;
    for (const auto &[key, w] : source) {
        if (!key.ends_with(".trellis"))
            continue;
        const auto name = key.substr(0, key.size() - 8);
        const bool expert = expert_name(name);
        auto logical = expert ? std::array<int, 2>{1536, 1536} : shape.at(name);
        std::optional<int> decl;
        if (auto it = declared_bits.find(name); it != declared_bits.end()) {
            decl = it->second;
            declared_bits.erase(it);
        }
        const int k = logical[0], n = logical[1];
        const int bits = resolve_linear_bits(name, w.spec, expert, mixed, decl);
        require(k > 0 && n > 0 && k <= 120832 && n <= 120832, "線形の幅が不正です: " + name);
        size_t pk = (k + 127) / 128 * 128, pn = (n + 127) / 128 * 128;
        auto matrix = [&](const std::string &suffix, io::SType dtype, std::vector<size_t> dims) {
            const auto &part = source.at(name + suffix);
            require(part.spec.dtype == dtype && part.spec.shape == dims,
                    "量子化 tensor が不正です: " + name + suffix);
        };
        matrix(".suh", io::SType::F16, {pk});
        matrix(".svh", io::SType::F16, {pn});
        matrix(".trellis", io::SType::I16, {pk / 16, pn / 16, size_t(16 * bits)});
        matrix(".mul1", io::SType::I32, {});
        int32_t marker;
        std::memcpy(&marker, source.at(name + ".mul1").host, sizeof(marker));
        require(marker == quantization::exl3::kExl3Mul24Multiplier, "mul24 乗数が不正です");
        if (mixed && name != "lm_head" && !draft_name(name)) {
            const uint64_t elements = uint64_t(k) * n;
            decoder_weights += elements;
            decoder_code_bits += elements * bits;
        }
    }
    require(declared_bits.empty(), "linear_storage の射影に trellis がありません");
    auto raw = [&](const std::string &name, io::SType dtype, std::vector<size_t> dims) {
        const auto &w = source.at(name);
        require(w.spec.dtype == dtype && w.spec.shape == dims, "未量子化 tensor の型・形状が不正です: " + name);
    };
    auto linear = [&](const std::string &name, int k, int n, bool allow_raw = false) {
        auto it = shape.find(name);
        if (it == shape.end() && allow_raw) {
            const auto &w = source.at(name + ".weight");
            require(w.spec.shape == std::vector<size_t>{size_t(n), size_t(k)} &&
                        (w.spec.dtype == io::SType::BF16 || w.spec.dtype == io::SType::F32),
                    "indexer 線形の形状・型が不正です: " + name);
        } else {
            require(it != shape.end() && it->second == std::array<int, 2>{k, n},
                    "射影の形状が不正です: " + name);
        }
    };
    auto norm = [&](const std::string &name, size_t n) {
        const auto &w = source.at(name);
        require(w.spec.shape == std::vector<size_t>{n} &&
                    (w.spec.dtype == io::SType::BF16 || w.spec.dtype == io::SType::F32),
                "正規化係数の型・形状が不正です: " + name);
    };
    auto mlp = [&](const std::string &p, int k, int n, int out) {
        linear(p + ".gate_proj", k, n);
        linear(p + ".up_proj", k, n);
        linear(p + ".down_proj", n, out);
    };
    auto attention = [&](const std::string &p, int heads) {
        linear(p + "q_a_proj", 3072, 1024);
        linear(p + "q_b_proj", 1024, heads * 256);
        linear(p + "kv_a_proj_with_mqa", 3072, 576);
        linear(p + "kv_b_proj", 512, heads * 448);
        linear(p + "linear_gate", 3072, heads * 256);
        linear(p + "o_proj", heads * 256, 3072);
        norm(p + "q_a_layernorm.weight", 1024);
        norm(p + "kv_a_layernorm.weight", 512);
        norm(p + "learnable_sink_param", heads);
        norm(p + "post_proj_norm.weight", 3072);
    };
    const bool has_embed_i8 = source.contains("model.embed_tokens.int8_w32") ||
                              source.contains("model.embed_tokens.int8_w32_scales");
    if (has_embed_i8) {
        require(!source.contains("model.embed_tokens.weight"),
                "embed_tokens に BF16 と int8_w32 が混在しています");
        raw("model.embed_tokens.int8_w32", io::SType::I8, {120832, 3072});
        raw("model.embed_tokens.int8_w32_scales", io::SType::F16, {120832, 96});
        const auto &scales = source.at("model.embed_tokens.int8_w32_scales");
        const auto *scale_words = static_cast<const uint16_t *>(scales.host);
        for (size_t i = 0; i < scales.bytes / 2u; ++i) {
            const uint16_t bits = scale_words[i];
            require((bits & 0x7C00u) != 0x7C00u &&
                        !((bits & 0x8000u) != 0u && (bits & 0x7FFFu) != 0u),
                    "embed_tokens int8_w32 scale が不正です");
        }
    } else {
        raw("model.embed_tokens.weight", io::SType::BF16, {120832, 3072});
    }
    raw("model.hc_head.hc_head_fn", io::SType::F32, {4, 12288});
    raw("model.hc_head.hc_head_base", io::SType::F32, {4});
    norm("model.norm.weight", 3072);
    require(source.at("model.hc_head.hc_head_scale").bytes == 4 &&
                source.at("model.hc_head.hc_head_scale").spec.dtype == io::SType::F32,
            "head の scale が不正です");
    linear("lm_head", 3072, 120832);
    for (int i = 0; i < 42; ++i) {
        auto p = "model.layers." + std::to_string(i) + ".";
        bool sparse = i == 0 || i % 4 == 1;
        attention(p + "self_attn.", sparse ? 32 : 64);
        norm(p + "input_layernorm.weight", 3072);
        norm(p + "post_attention_layernorm.weight", 3072);
        for (auto sub : {"hc_attn_layer.", "hc_mlp_layer."}) {
            auto h = p + sub + "hc_pre.hc_";
            raw(h + "fn", io::SType::F32, {8, 12288});
            raw(h + "scale", io::SType::F32, {2});
            raw(h + "base", io::SType::F32, {8});
        }
        if (sparse) {
            auto a = p + "self_attn.compressed_indexer.";
            linear(a + "token_key_projection", 3072, 128, true);
            linear(a + "head_weight_projection", 3072, 16, true);
            linear(a + "query_projection", 1024, 2048, true);
            for (auto key : {"key_value_projection.weight", "key_gate_projection.weight"})
                raw(a + key, io::SType::F32, {128, 128});
            raw(a + "intra_group_ape", io::SType::F32, {4, 128});
            norm(a + "key_norm.weight", 128);
            norm(a + "token_key_norm.weight", 128);
        }
        if (i == 0) {
            mlp(p + "mlp", 3072, 13824, 3072);
            norm(p + "mlp.post_fc2_norm.weight", 3072);
        } else {
            raw(p + "mlp.gate.weight", io::SType::BF16, {512, 3072});
            raw(p + "mlp.gate.e_score_correction_bias", io::SType::F32, {512});
            linear(p + "mlp.routed_expert_down_proj", 3072, 1536);
            linear(p + "mlp.routed_expert_up_proj", 1536, 3072);
            mlp(p + "mlp.shared_experts", 3072, 1536, 3072);
            norm(p + "mlp.combine_output_norm.weight", 3072);
        }
        if (i % 10 == 1 && i <= 31) {
            auto e = p + "engram_layer.";
            raw(e + "lookup_table", io::SType::I32, {120818});
            auto &lut_weight = source.at(e + "lookup_table");
            auto lut = static_cast<const int32_t *>(lut_weight.host);
            auto bounds = std::minmax_element(lut, lut + 120818);
            require(*bounds.first >= 0 && *bounds.second == 92619, "Engram の正規化語彙が異なります");
            auto &owned_lut = engram_lookup_tables[(i - 1) / 10];
            owned_lut.assign(lut, lut + 120818);
            lut_weight.host = owned_lut.data();
            linear(e + "value_proj", 1536, 3072);
            for (auto name : {"value_proj.bias", "unified_pre_gamma"})
                raw(e + name, io::SType::BF16, {3072});
            for (int j = 0; j < 16; ++j)
                raw(e + "lookup_per_head_norms." + std::to_string(j) + ".weight", io::SType::BF16, {96});
            for (int j = 0; j < 4; ++j) {
                auto num = std::to_string(j);
                linear(e + "key_projs." + num, 1536, 3072);
                raw(e + "key_projs." + num + ".bias", io::SType::BF16, {3072});
                raw(e + "norm_key." + num + ".weight", io::SType::BF16, {3072});
                raw(e + "norm_query." + num + ".weight", io::SType::BF16, {3072});
                raw(e + "unified_per_hc_scales." + num, io::SType::BF16, {3072});
            }
        }
    }
    if (has_draft) {
        std::string p = "model.dfly_layers.";
        for (int i = 0; i < 5; ++i) {
            auto l = p + std::to_string(i) + ".";
            attention(l + "self_attn.", 32);
            norm(l + "input_layernorm.weight", 3072);
            norm(l + "post_attention_layernorm.weight", 3072);
            mlp(l + "mlp", 3072, 9216, 3072);
        }
        for (auto name : {"mtp_fusion.enorm", "mtp_fusion.hnorm", "hidden_correction.embed_norm",
                          "hidden_correction.hidden_norm", "final_norm"})
            norm(p + name + ".weight", 3072);
        raw(p + "mtp_fusion.gate", io::SType::BF16, {3072});
        linear(p + "mtp_fusion.eh_proj", 6144, 3072);
        mlp(p + "hidden_correction", 6144, 3072, 3072);
    }
    for (const auto &[name, dims] : shape)
        (void)source.at(name + ".trellis");
    for (int i = 1; i < 42; ++i)
        for (int e = 0; e < 512; ++e) {
            auto stem = "model.layers." + std::to_string(i) + ".mlp.experts." + std::to_string(e) + ".";
            int bits = source.at(stem + "gate_proj.trellis").spec.shape[2] / 16;
            for (auto name : {"up_proj", "down_proj"})
                require(source.at(stem + name + ".trellis").spec.shape[2] == size_t(bits * 16),
                        "expert の 3 射影の bpw が一致しません");
            expert_bits[i - 1][e] = bits;
        }
    if (mixed) {
        const auto report = read_json(model / "conversion_report.json");
        size_t count = 0;
        for (int i = 0; i < 41; ++i)
            for (int e = 0; e < 512; ++e)
                if (expert_bits[i][e] == 3)
                    ++count;
        const bool has_plan = std::filesystem::is_regular_file(model / "mixed_plan.json");
        require(has_plan || !report.contains("mixed_3bit_experts"), "mixed 変換の計画がありません");
        if (has_plan) {
            const auto plan = read_json(model / "mixed_plan.json");
            for (int i = 0; i < 41; ++i) {
                std::array<uint8_t, 512> expected;
                expected.fill(4);
                for (const auto &id : plan.at(std::to_string(i + 1))) {
                    require(id.is_number_integer() && id >= 0 && id < 512, "mixed 計画の expert ID が範囲外です");
                    int e = id.get<int>();
                    require(expected[e] == 4, "mixed 計画に不正な expert ID があります");
                    expected[e] = 3;
                }
                require(expert_bits[i] == expected, "mixed 計画と実 expert のビット幅が一致しません");
            }
        }
        const auto &elements = report.at("decoder_quantized_weights");
        require(elements.is_number_unsigned() && elements == decoder_weights && decoder_weights > 0,
                "mixed 変換の重み数が実テンソルと一致しません");
        require(count > 0 && count < 41 * 512, "mixed 変換には 3 bit と 4 bit の routed expert が必要です");
        if (report.contains("mixed_3bit_experts")) {
            const auto &expected = report.at("mixed_3bit_experts");
            require(expected.is_number_unsigned() && expected == count, "mixed 変換の件数が report と一致しません");
            const double base_bpw = 4.0 - double(count * 3ull * 1536 * 1536) / double(decoder_weights);
            require(std::abs(base_bpw - 3.5) <= 0.0001, "mixed 計画の基準ビット幅が不正です");
        }
        const double bpw = double(decoder_code_bits) / double(decoder_weights);
        require(std::abs(bpw - report.at("decoder_code_bpw").get<double>()) < 1e-8,
                "実重みに基づく平均 bpw が一致しません");
    }
    require(!moe_cpu || !mixed, "Hy4 の --moe-cpu は混合ビット幅モデル（mixed_plan）に未対応です");
    auto slot_bytes_of = [&] {
        size_t total_slot = 0;
        for (int layer = 1; layer <= 41; ++layer) {
            std::string stem = "model.layers." + std::to_string(layer) + ".mlp.experts.0.";
            for (const char *proj : {"gate_proj", "up_proj", "down_proj"})
                for (const char *ext : {".suh", ".svh", ".trellis"})
                    total_slot += (source.at(stem + proj + ext).bytes + 15) & ~size_t(15);
        }
        return total_slot;
    };
    size_t slot_bytes = 0;
    if (moe_cpu && host_experts == 0) {
        slot_bytes = slot_bytes_of();
        const char *reserve_env = std::getenv("SHELF_MOE_CPU_RESERVE_MIB");
        unsigned long reserve_mib = 4096ul;
        if (reserve_env && *reserve_env) {
            auto [p, err] = std::from_chars(reserve_env, reserve_env + std::strlen(reserve_env), reserve_mib);
            require(err == std::errc{} && p == reserve_env + std::strlen(reserve_env),
                    "SHELF_MOE_CPU_RESERVE_MIB が不正です");
        }
        size_t free_vram = 0, total_vram = 0;
        require(hipSetDevice(devices[0]) == hipSuccess && hipMemGetInfo(&free_vram, &total_vram) == hipSuccess,
                "GPU 空き容量の取得に失敗しました");
        const size_t body = (bytes[0] + 15) & ~size_t(15);
        require(body < free_vram && reserve_mib <= ((free_vram - body - 1) >> 20),
                "VRAM の空き容量が CPU MoE の予約要件に不足しています");
        const size_t reserve_bytes = size_t(reserve_mib) << 20;
        const size_t hot = std::min<size_t>(512, (free_vram - body - reserve_bytes) / slot_bytes);
        require(hot >= 2, "VRAM に常駐可能な expert 数が不足しています");
        host_experts = int(512 - hot);
    }
    if (host_experts > 0) {
        if (!slot_bytes) slot_bytes = slot_bytes_of();
        const int hot = 512 - host_experts;
        require(hot >= 1 && host_experts <= 511, "ホスト常駐 expert 数が範囲外です");
        for (int layer = 0; layer < 41; ++layer)
            for (int e = 0; e < 512; ++e)
                owners[layer][e] = e < hot ? 0 : (moe_cpu ? (-1 - (e - hot)) : 0);
        fprintf(stderr, "CPU_MOE hot=%d cold=%d slot_bytes=%zu\n", hot, host_experts, slot_bytes);
    }
    const int hot = 512 - host_experts;
    for (const auto &key : deferred_expert_keys) {
        const auto &src = source.at(key);
        const auto base = base_name(key);
        int layer = 0, e = 0;
        require(sscanf(key.c_str(), "model.layers.%d.mlp.experts.%d.", &layer, &e) == 2 && layer >= 1 &&
                    layer <= 41 && e >= 0 && e < 512,
                "expert 名が不正です");
        if (host_experts > 0 && e >= hot)
            continue;
        int group = owners[layer - 1][e];
        require(group >= 0 && group < mg, "expert の所有 group が不正です");
        std::vector<int> targets;
        if (tp == 4) {
            targets.push_back(group);
        } else {
            for (int t = 0; t < tp; ++t)
                targets.push_back(group * tp + t);
        }
        const Split split = split_name(base, tp, split_lm_head, dfly_single_gpu);
        for (int r : targets) {
            const int slice_rank = r % tp;
            Weight view = make_view(key, src, split, slice_rank, tp);
            view.rank = r;
            view.offset = (bytes[r] + 15) & ~size_t(15);
            view.expert_trellis = key.ends_with(".trellis");
            bytes[r] = view.offset + view.bytes;
            auto [it, ok] = local[r].emplace(key, std::move(view));
            require(ok, "tensor 名の重複: " + key);
            upload_order[r].push_back(&it->second);
            auto &logical = local_shape[r][base];
            logical = {1536, 1536};
            if (split == Split::N)
                logical[1] /= tp;
            else if (split == Split::K)
                logical[0] /= tp;
            if (tp > 1 && split == Split::K)
                row_split[r].insert(base);
        }
    }
    deferred_expert_keys.clear();
}
void Checkpoint::load(const Path &directory, bool draft) {
    std::map<std::string, std::vector<std::string>> shards;
    {
        const auto index = read_json(directory / "model.safetensors.index.json");
        for (const auto &[key, file] : index.at("weight_map").items()) {
            require(key.starts_with("model.dfly_layers.") == draft, "本体・DFly の index が混在しています");
            if (key.ends_with(".multi_head_embedding.embedding.weight") ||
                key.ends_with(".multi_head_embedding.embedding.weight.scale"))
                continue;
            shards[file.get<std::string>()].push_back(key);
        }
    }
    for (const auto &[file, keys] : shards) {
        require(Path(file).filename() == file, "shard ファイル名が不正です");
        const Path shard_path = directory / file;
        auto reader = take(io::SafetensorsReader::open(shard_path.string()));
        const size_t file_index = weight_files.size();
        WeightFile wf{shard_path, nullptr, reader.file_size()};
        for (const auto &key : keys) {
            size_t length;
            auto ptr = take(reader.tensor_data(key, length));
            auto spec = take(reader.tensor_spec(key));
            if (!wf.base) {
                const size_t abs_offset = reader.data_base_offset() + spec.data_begin;
                wf.base = static_cast<const uint8_t *>(ptr) - abs_offset;
            }
            auto [entry, inserted] =
                source.emplace(key, Weight{std::move(spec), ptr, length, -1, 0, false, 0, 0, file_index});
            require(inserted, "tensor 名の重複");
            if (key.ends_with(".mul1") || key.ends_with(".lookup_table"))
                continue;
            const auto base = base_name(key);
            if (expert_name(base)) {
                deferred_expert_keys.push_back(key);
                continue;
            }
            const bool lm_head_slice = split_lm_head && base == "lm_head";
            const bool rank0_draft = draft && dfly_single_gpu;
            std::vector<int> targets;
            if (shared_expert_name(base)) {
                int layer = 0;
                require(sscanf(key.c_str(), "model.layers.%d.mlp.shared_experts.", &layer) == 1 && layer >= 1 &&
                            layer <= 41,
                        "shared_experts 名が不正です");
                for (int r = 0; r < ranks; ++r)
                    if (shared_expert_owned(layer, r, tp))
                        targets.push_back(r);
            } else if (rank0_draft) {
                targets.push_back(0);
            } else {
                for (int r = 0; r < ranks; ++r)
                    if (tp > 1 || lm_head_slice || r == 0)
                        targets.push_back(r);
            }
            const Split split = split_name(base, tp, split_lm_head, dfly_single_gpu);
            const auto logical_shape = shape.find(base);
            const int slice_parts = lm_head_slice ? ranks : (rank0_draft ? 1 : tp);
            for (int r : targets) {
                const int slice_rank = lm_head_slice ? r : (rank0_draft ? 0 : (r % tp));
                Weight view = make_view(key, entry->second, split, slice_rank, slice_parts);
                view.rank = r;
                view.offset = (bytes[r] + 15) & ~size_t(15);
                bytes[r] = view.offset + view.bytes;
                auto [it, ok] = local[r].emplace(key, std::move(view));
                require(ok, "tensor 名の重複: " + key);
                upload_order[r].push_back(&it->second);
                if (logical_shape != shape.end()) {
                    auto &logical = local_shape[r][base];
                    logical = logical_shape->second;
                    if (split == Split::N)
                        logical[1] /= slice_parts;
                    else if (split == Split::K)
                        logical[0] /= slice_parts;
                }
                if (tp > 1 && !rank0_draft && split == Split::K)
                    row_split[r].insert(base);
            }
        }
        weight_files.push_back(std::move(wf));
        files.push_back(std::move(reader));
    }
}

}
