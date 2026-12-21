#include <shelf/models/hy4_flash/state/checkpoint.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace shelf::hy4;

namespace {

shelf::io::StTensorSpec make_trellis_spec(size_t kt, size_t nt, size_t last_dim,
                                          shelf::io::SType dtype = shelf::io::SType::I16) {
    shelf::io::StTensorSpec spec{};
    spec.dtype = dtype;
    spec.shape = {kt, nt, last_dim};
    return spec;
}

template <class Fn>
bool throws_runtime_error(Fn &&fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error &) {
        return true;
    }
}

}

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char *msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++failures;
        }
    };

    for (const std::string &name : {
             std::string("model.layers.0.self_attn.q_a_proj"),
             std::string("model.layers.0.self_attn.q_b_proj"),
             std::string("model.layers.0.self_attn.kv_a_proj_with_mqa"),
             std::string("model.layers.0.self_attn.kv_b_proj"),
             std::string("model.layers.0.self_attn.linear_gate"),
             std::string("model.layers.0.self_attn.o_proj"),
             std::string("model.layers.1.mlp.shared_experts.gate_proj"),
             std::string("model.layers.1.mlp.shared_experts.up_proj"),
             std::string("model.layers.1.mlp.shared_experts.down_proj"),
             std::string("model.layers.1.mlp.routed_expert_down_proj"),
             std::string("model.layers.1.mlp.routed_expert_up_proj"),
             std::string("model.dfly_layers.0.self_attn.q_b_proj"),
         }) {
        for (int bits : {3, 4, 5, 6}) {
            const auto spec = make_trellis_spec(8, 8, size_t(16 * bits));
            check(resolve_linear_bits(name, spec, false, false) == bits,
                  "非 expert 線形の 3/4/5/6 bit 動的解決に失敗しました");
            check(resolve_linear_bits(name, spec, false, true, bits) == bits,
                  "declared_bits 一致時の非 expert 線形解決に失敗しました");
            check(throws_runtime_error([&] {
                      (void)resolve_linear_bits(name, spec, false, false, bits == 5 ? 4 : 5);
                  }),
                  "declared_bits 不一致が拒否されません");
        }
        for (int bad_bits : {1, 2, 7, 8}) {
            const auto bad_spec = make_trellis_spec(8, 8, size_t(16 * bad_bits));
            check(throws_runtime_error([&] { (void)resolve_linear_bits(name, bad_spec, false, false); }),
                  "範囲外ビット幅が拒否されません");
        }
        check(throws_runtime_error([&] {
                  (void)resolve_linear_bits(name, make_trellis_spec(8, 8, 72), false, false);
              }),
              "16 の倍数でない trellis 末尾次元が拒否されません");
        check(throws_runtime_error([&] {
                  (void)resolve_linear_bits(name, make_trellis_spec(8, 8, 80, shelf::io::SType::BF16), false, false);
              }),
              "I16 以外の trellis 型が拒否されません");
        shelf::io::StTensorSpec bad_rank{};
        bad_rank.dtype = shelf::io::SType::I16;
        bad_rank.shape = {8, 80};
        check(throws_runtime_error([&] { (void)resolve_linear_bits(name, bad_rank, false, false); }),
              "3 次元でない trellis が拒否されません");
    }

    for (const auto &bad : {make_trellis_spec(0, 8, 80), make_trellis_spec(8, 0, 80),
                            make_trellis_spec(8, 8, (size_t(1) << 36) + 80)}) {
        check(throws_runtime_error([&] { (void)resolve_linear_bits("projection", bad, false, true); }),
              "ゼロ次元または過大なビット幅が拒否されません");
    }

    check(resolve_linear_bits("lm_head", make_trellis_spec(192, 7552, 96), false, false, 6) == 6,
          "lm_head 6 bit の解決に失敗しました");
    for (int bad : {3, 4, 5}) {
        check(throws_runtime_error([&] {
                  (void)resolve_linear_bits("lm_head", make_trellis_spec(192, 7552, size_t(16 * bad)), false, false);
              }),
              "6 bit 以外の lm_head が拒否されません");
    }

    const std::string exp_name = "model.layers.1.mlp.experts.0.gate_proj";
    check(resolve_linear_bits(exp_name, make_trellis_spec(96, 96, 64), true, false) == 4,
          "4 bit routed expert の解決に失敗しました");
    check(resolve_linear_bits(exp_name, make_trellis_spec(96, 96, 48), true, true) == 3,
          "mixed 3 bit routed expert の解決に失敗しました");
    check(throws_runtime_error([&] {
              (void)resolve_linear_bits(exp_name, make_trellis_spec(96, 96, 48), true, false);
          }),
          "非 mixed での 3 bit routed expert が拒否されません");
    for (int bad : {5, 6}) {
        check(throws_runtime_error([&] {
                  (void)resolve_linear_bits(exp_name, make_trellis_spec(96, 96, size_t(16 * bad)), true, true);
              }),
              "5/6 bit routed expert が拒否されません");
    }

    auto make_source_trellis = [](size_t kt, size_t nt, int bits, std::vector<uint16_t> &storage) {
        const size_t last = size_t(16 * bits);
        storage.resize(kt * nt * last);
        for (size_t i = 0; i < storage.size(); ++i)
            storage[i] = static_cast<uint16_t>((i * 257u + 13u) & 0xffffu);
        Weight w{};
        w.spec = make_trellis_spec(kt, nt, last);
        w.host = storage.data();
        w.bytes = storage.size() * sizeof(uint16_t);
        w.rank = -1;
        return w;
    };

    for (int tp : {2, 4}) {
        std::vector<uint16_t> data5, data4;
        const size_t kt = 32, nt = 64;
        const Weight src5 = make_source_trellis(kt, nt, 5, data5);
        const Weight src4 = make_source_trellis(kt, nt, 4, data4);
        check(src5.bytes * 4 == src4.bytes * 5, "5-bit trellis の全体サイズが 5/4 倍ではありません");

        const std::string kv_key = "model.layers.0.self_attn.kv_b_proj.trellis";
        std::vector<uint16_t> reassembled(data5.size(), 0);
        const size_t local_nt = nt / size_t(tp);
        for (int r = 0; r < tp; ++r) {
            const Weight v5 = split_weight_view(kv_key, src5, r, tp);
            const Weight v4 = split_weight_view(kv_key, src4, r, tp);
            check(v5.spec.shape == std::vector<size_t>{kt, local_nt, 80u},
                  "Split::N 5-bit trellis 形状が不正です");
            check(v5.bytes * 4 == v4.bytes * 5,
                  "Split::N 5-bit trellis の rank サイズが 5/4 倍ではありません");
            check(v5.host_row_bytes == local_nt * 80u * sizeof(uint16_t) &&
                      v5.host_row_stride == nt * 80u * sizeof(uint16_t),
                  "Split::N 5-bit trellis の strided パラメーターが不正です");

            std::vector<uint8_t> copied(v5.bytes, 0);
            const size_t step = 317;
            for (size_t off = 0; off < v5.bytes; off += step) {
                const size_t take = std::min(step, v5.bytes - off);
                copy_weight_host(v5, off, take, copied.data() + off);
            }
            const auto *words = reinterpret_cast<const uint16_t *>(copied.data());
            for (size_t k = 0; k < kt; ++k) {
                const size_t dst_off = (k * nt + size_t(r) * local_nt) * 80u;
                const size_t src_off = k * local_nt * 80u;
                std::memcpy(reassembled.data() + dst_off, words + src_off, local_nt * 80u * sizeof(uint16_t));
            }
        }
        check(reassembled == data5, "Split::N 5-bit trellis の再構成が元データと一致しません");

        const std::string o_key = "model.layers.0.self_attn.o_proj.trellis";
        std::vector<uint16_t> reassembled_k(data5.size(), 0);
        const size_t local_kt = kt / size_t(tp);
        for (int r = 0; r < tp; ++r) {
            const Weight v5 = split_weight_view(o_key, src5, r, tp);
            const Weight v4 = split_weight_view(o_key, src4, r, tp);
            check(v5.spec.shape == std::vector<size_t>{local_kt, nt, 80u},
                  "Split::K 5-bit trellis 形状が不正です");
            check(v5.bytes * 4 == v4.bytes * 5,
                  "Split::K 5-bit trellis の rank サイズが 5/4 倍ではありません");
            check(v5.host_row_stride == 0, "Split::K 5-bit trellis は連続配置である必要があります");
            copy_weight_host(v5, 0, v5.bytes, reassembled_k.data() + size_t(r) * local_kt * nt * 80u);
        }
        check(reassembled_k == data5, "Split::K 5-bit trellis の再構成が元データと一致しません");

        for (const std::string &unsplit_key : {
                 std::string("model.layers.0.self_attn.q_a_proj.trellis"),
                 std::string("model.layers.0.self_attn.kv_a_proj_with_mqa.trellis"),
                 std::string("model.layers.1.mlp.shared_experts.gate_proj.trellis"),
                 std::string("model.layers.1.mlp.shared_experts.up_proj.trellis"),
                 std::string("model.layers.1.mlp.shared_experts.down_proj.trellis"),
             }) {
            const Weight v5 = split_weight_view(unsplit_key, src5, 0, tp);
            const Weight v4 = split_weight_view(unsplit_key, src4, 0, tp);
            check(v5.spec.shape == std::vector<size_t>{kt, nt, 80u} && v5.bytes * 4 == v4.bytes * 5,
                  "非分割 5-bit trellis のサイズまたは形状が不正です");
        }
    }

    {
        std::vector<uint16_t> s5_g, s5_u, s5_d, r4_d, r4_u;
        const Weight sg5 = make_source_trellis(192, 96, 5, s5_g);
        const Weight su5 = make_source_trellis(192, 96, 5, s5_u);
        const Weight sd5 = make_source_trellis(96, 192, 5, s5_d);
        const Weight rd4 = make_source_trellis(192, 96, 4, r4_d);
        const Weight ru4 = make_source_trellis(96, 192, 4, r4_u);
        const size_t mixed_layer_bytes = sg5.bytes + su5.bytes + sd5.bytes + rd4.bytes + ru4.bytes;
        const size_t base4_layer_bytes = 5u * rd4.bytes;
        const size_t expected_delta = 3u * (rd4.bytes / 4u);
        check(mixed_layer_bytes == base4_layer_bytes + expected_delta,
              "4-bit/5-bit 混在層のメモリ見積り差分が 5/4 倍計算と一致しません");
    }

    return failures ? 1 : 0;
}
