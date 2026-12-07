#include "fixture.h"

namespace weight_load_test {

void check_eq_u64(uint64_t got, uint64_t want, const std::string& msg) {
    if (got != want) fail(msg + " got=" + std::to_string(got) + " want=" + std::to_string(want));
}

std::vector<uint8_t> d2h(const void* dev, std::size_t bytes) {
    std::vector<uint8_t> host(bytes);
    if (bytes == 0) return host;
    const hipError_t e = hipMemcpy(host.data(), dev, bytes, hipMemcpyDeviceToHost);
    if (e != hipSuccess) {
        fail(std::string("d2h ") + hipGetErrorString(e));
        host.assign(bytes, 0);
    }
    return host;
}

std::string crc_hex(const std::vector<uint8_t>& bytes) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x",
                  quantization::manifest::crc32_iso_hdlc(bytes.data(), bytes.size()));
    return buf;
}

void write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
}

std::vector<uint8_t> bf16_bytes(uint64_t n, uint32_t seed) {
    std::vector<uint8_t> out(n * 2u);
    auto* u = reinterpret_cast<uint16_t*>(out.data());
    for (uint64_t i = 0; i < n; ++i) {
        u[i] = static_cast<uint16_t>(0x3F80u + ((seed + static_cast<uint32_t>(i)) % 64u));
    }
    return out;
}

std::vector<uint8_t> f32_bytes(uint64_t n, uint32_t seed) {
    std::vector<uint8_t> out(n * 4u);
    auto* f = reinterpret_cast<float*>(out.data());
    for (uint64_t i = 0; i < n; ++i) {
        f[i] = 0.25f * static_cast<float>((seed + static_cast<uint32_t>(i)) % 251u) - 31.0f;
    }
    return out;
}

bool bf16_convert_matches(const std::vector<uint8_t>& got, const std::vector<uint8_t>& src) {
    const auto* sf = reinterpret_cast<const float*>(src.data());
    const uint64_t n = src.size() / 4u;
    for (uint64_t i = 0; i < n; ++i) {
        const uint16_t want = f32_to_bf16_rne(sf[i]);
        if (std::memcmp(got.data() + i * 2, &want, 2) != 0) return false;
    }
    return true;
}

uint64_t numel(const std::vector<std::size_t>& shape) {
    uint64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

bool write_shard(const std::string& path, std::vector<Planned>& tensors,
                        const std::vector<std::pair<std::string, std::string>>& metadata) {
    auto w = io::SafetensorsWriter::create(path);
    if (!w.ok()) { fail("writer create"); return false; }
    io::SafetensorsWriter writer = w.release();
    for (auto& t : tensors) {
        if (!writer.plan_tensor(t.name, t.dtype, t.shape).ok()) { fail("plan " + t.name); return false; }
    }
    for (auto& kv : metadata) {
        if (!writer.set_metadata(kv.first, kv.second).ok()) { fail("metadata " + kv.first); return false; }
    }
    auto hdr = writer.write_header();
    if (!hdr.ok()) { fail("write_header"); return false; }
    for (auto& t : tensors) {
        if (!writer.write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok()) { fail("write " + t.name); return false; }
    }
    if (!writer.finish().ok()) { fail("finish"); return false; }
    return true;
}

std::string config_json(uint32_t layers, const std::string& layer_types) {
    return std::string("{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,\"text_config\":{") +
        "\"model_type\":\"qwen3_5_text\",\"vocab_size\":40,\"hidden_size\":32,\"intermediate_size\":32,\"" +
        "num_hidden_layers\":" + std::to_string(layers) + ",\"full_attention_interval\":2,\"layer_types\":[" +
        layer_types + "]}}";
}

fs::path make_case_dir(const std::string& name) {
    const fs::path dir = g_root / name;
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

void write_index(const std::string& dir, const std::string& shard,
                        const std::vector<Planned>& tensors) {
    std::string j = "{\"weight_map\":{";
    bool first = true;
    for (auto& t : tensors) {
        if (!first) j += ",";
        first = false;
        j += "\"" + t.name + "\":\"" + shard + "\"";
    }
    j += "},\"metadata\":{\"total_size\":0}}";
    write_text(dir + "/model.safetensors.index.json", j);
}

std::vector<uint8_t> as_bytes(std::span<const float> v) {
    std::vector<uint8_t> out(v.size_bytes());
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

QMatrixPlan make_matrix(quantization::manifest::QuantizedEncoding enc, uint64_t rows,
                               uint64_t k, const std::string& logical) {
    using namespace quantization;
    using manifest::QuantizedEncoding;
    QMatrixPlan plan;
    plan.meta.encoding = enc;
    plan.meta.role = "weight";
    plan.meta.logical_shape = {static_cast<int64_t>(rows), static_cast<int64_t>(k)};

    if (enc == manifest::QuantizedEncoding::Bf16) {
        plan.meta.k_padded = k;
        QTensor data;
        data.physical = logical + ".__shelf_data";
        data.dtype = io::SType::BF16;
        data.shape = {static_cast<size_t>(rows), static_cast<size_t>(k)};
        data.bytes = bf16_bytes(rows * k, static_cast<uint32_t>(rows * 7 + k));
        manifest::QuantizedTensorRef ref;
        ref.tensor = data.physical;
        ref.dtype = "BF16";
        ref.crc32 = crc_hex(data.bytes);
        plan.meta.data = ref;
        plan.codes = data.bytes;
        plan.physical.push_back(std::move(data));
        return plan;
    }

    if (enc == manifest::QuantizedEncoding::Fp8) {
        const uint64_t fkp = (k + 127u) / 128u * 128u;
        plan.meta.k_padded = fkp;
        fp8::Fp8BlockCanonicalStore fstore;
        fstore.init(1, rows, k, fkp);
        std::mt19937 rng(static_cast<uint32_t>(rows * 131 + k + 5));
        std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
        std::vector<float> src(rows * k);
        for (auto& v : src) v = dist(rng);
        if (!fstore.quantize_matrix(0, src.data(), k)) fail("fp8 quantize_matrix " + logical);
        if (!fstore.view().validate()) fail("fp8 store invalid " + logical);
        plan.codes = fstore.codes;
        plan.metadata1 = as_bytes(fstore.scales);

        QTensor ct;
        ct.physical = logical + ".__shelf_codes";
        ct.dtype = io::SType::U8;
        ct.shape = {static_cast<std::size_t>(rows), static_cast<std::size_t>(fkp)};
        ct.bytes = fstore.codes;
        manifest::QuantizedTensorRef cref;
        cref.tensor = ct.physical;
        cref.dtype = "U8";
        cref.crc32 = crc_hex(ct.bytes);
        plan.meta.codes = cref;
        plan.physical.push_back(std::move(ct));

        QTensor st;
        st.physical = logical + ".__shelf_metadata1";
        st.dtype = io::SType::F32;
        st.shape = {static_cast<std::size_t>((rows + 127u) / 128u),
                    static_cast<std::size_t>(fkp / 128u)};
        st.bytes = plan.metadata1;
        manifest::QuantizedTensorRef sref;
        sref.tensor = st.physical;
        sref.dtype = "F32";
        sref.crc32 = crc_hex(st.bytes);
        plan.meta.metadata1 = sref;
        plan.physical.push_back(std::move(st));
        return plan;
    }

    fail("unsupported matrix encoding " + logical);
    return plan;
}

quantization::fp8::Fp8NativeHost expect_native_fp8(
    const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales_bytes,
    uint64_t rows, uint64_t kp) {
    quantization::fp8::Fp8BlockCanonicalView cv;
    cv.batch = 1;
    cv.n = rows;
    cv.padded_k = kp;
    cv.codes = codes.data();
    cv.codes_bytes = codes.size();
    cv.scales = reinterpret_cast<const float*>(scales_bytes.data());
    cv.scales_bytes = scales_bytes.size();
    cv.scale_n = (rows + 127u) / 128u;
    cv.scale_k = kp / 128u;
    quantization::fp8::Fp8NativeHost native;
    if (!quantization::fp8::preshuffle_fp8_native(cv, native)) fail("expect_native_fp8");
    return native;
}

QTensor make_small(uint64_t n, const std::string& logical, std::vector<std::size_t> shape) {
    QTensor t;
    t.physical = logical + ".__shelf_data";
    t.dtype = io::SType::BF16;
    t.shape = std::move(shape);
    t.bytes = bf16_bytes(n, static_cast<uint32_t>(n * 3 + 11));
    return t;
}

quantization::manifest::QuantizedTensorMetadata small_meta(const QTensor& t, const std::string& role) {
    using namespace quantization::manifest;
    QuantizedTensorMetadata m;
    m.role = role;
    m.encoding = QuantizedEncoding::Bf16;
    for (auto d : t.shape) m.logical_shape.push_back(static_cast<int64_t>(d));
    m.k_padded = static_cast<uint64_t>(t.shape.back());
    QuantizedTensorRef ref;
    ref.tensor = t.physical;
    ref.dtype = "BF16";
    ref.crc32 = crc_hex(t.bytes);
    m.data = ref;
    return m;
}

static std::size_t tensor_span_bytes(const gpu::Tensor& t) {
    std::size_t span = 0;
    if (!t.required_span_bytes(span).ok()) {
        fail("required_span_bytes");
        return 0;
    }
    return span;
}

void check_matrix_bytes(const weights::MatrixWeight& w, std::span<const uint8_t> want_codes,
                               std::span<const uint8_t> want_scales, const std::string& tag) {
    check_eq_u64(want_codes.size(), tensor_span_bytes(w.codes), tag + " codes size");
    if (!want_codes.empty()) {
        const auto got = d2h(w.codes.data<void>(), want_codes.size());
        check(std::equal(got.begin(), got.end(), want_codes.begin(), want_codes.end()),
              tag + " codes bytes");
    }
    check_eq_u64(want_scales.size(), tensor_span_bytes(w.scales), tag + " scale size");
    if (!want_scales.empty()) {
        const auto got = d2h(w.scales.data<void>(), want_scales.size());
        check(std::equal(got.begin(), got.end(), want_scales.begin(), want_scales.end()),
              tag + " scales bytes");
    }
}

}
