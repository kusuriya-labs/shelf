"""CPU tests for Mistral 5 synthetic mini reference, Tekken v15 tokenizer, and server defaults."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = REPO_ROOT / "src" / "apps" / "server"
COMMON_DIR = REPO_ROOT / "src" / "apps" / "common"
for p in (str(COMMON_DIR), str(SERVER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shelf_chat import codec, tekken  # noqa: E402
from serverlib import openai_protocol  # noqa: E402
import shelf_server  # noqa: E402


def _load_fixture_module():
    spec = importlib.util.spec_from_file_location(
        "mistral5_mini_fixture", REPO_ROOT / "tools" / "mistral5_mini_fixture.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mistral5_exl3_rounding_boundary():
    x = torch.tensor([3.0, 1.0], dtype=torch.float32)
    norm = torch.tensor(128 ** -0.5, dtype=torch.float32)
    peak = (x[0] + x[1]) * norm
    value = (x[0] - x[1]) * norm
    scale = peak / 127.0
    assert (value / scale).round().item() == 64
    assert (value * scale.reciprocal()).round().item() == 63
    ops = (REPO_ROOT / "src/shelf/models/mistral5/kernels/ops.hip").read_text(encoding="utf-8")
    assert "kernel::launch_exl3_mul24_rotate_quantize(" in ops
    assert "kernel::launch_exl3_mul24_rotate_quantize_fast(" not in ops


def test_synthetic_mini_checkpoint_and_reference_forward(tmp_path: Path):
    fixture = _load_fixture_module()
    model_dir = tmp_path / "mini_m5"
    params = fixture.generate_mini_checkpoint(model_dir, seed=7)

    assert (model_dir / "params.json").is_file()
    assert (model_dir / "consolidated.safetensors.index.json").is_file()
    assert (model_dir / "tekken.json").is_file()

    blocks = fixture.parse_blocks(params)
    assert len(blocks) == 7
    assert [b["mixer"] for b in blocks] == ["gdp", None, "gdp", "mqa", "gdp", "gdp", None]
    assert [b["ffn"] for b in blocks] == [None, "dense", None, "shortcut_moe", "shortcut_moe", None, "dense"]

    tokens = [1, 65, 66, 67, 68, 69, 70]
    logits = fixture.reference_forward(model_dir, tokens)
    assert logits.shape == (params["vocab_size"],)
    assert torch.isfinite(logits).all()
    assert float(logits.abs().max().item()) > 0.0

    # Verify MXFP4 encode/decode fidelity on deterministic tensor
    w = torch.linspace(-3.0, 3.0, steps=64 * 32, dtype=torch.float32).reshape(64, 32)
    codes, scales = fixture.quantize_mxfp4_tensor(w)
    deq = fixture.dequantize_mxfp4_tensor(codes, scales)
    assert codes.dtype == torch.uint8 and scales.dtype == torch.uint8
    assert codes.shape == (64, 16) and scales.shape == (64, 1)
    assert float((w - deq).abs().max().item()) < 0.6


def test_tekken_v15_tokenizer_chat_template_and_reasoning(tmp_path: Path):
    fixture = _load_fixture_module()
    model_dir = tmp_path / "mini_m5_tok"
    fixture.generate_mini_checkpoint(model_dir, seed=11)

    tok = codec.load_processor(str(model_dir), max_seq_len=1024)
    assert isinstance(tok, tekken.TekkenV15Tokenizer)
    assert tok.version == "v15"
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 2
    assert tok.think_open_id == 34
    assert tok.think_close_id == 35
    assert tok.settings_open_id == 36
    assert tok.settings_close_id == 37

    for sample in ("Hello, world!", "12345 + 67890 = 80235", "こんにちは世界\nline2"):
        ids = tok.encode(sample, add_special_tokens=False)
        assert ids and all(tok.num_special_tokens <= t < tok.vocab_size for t in ids)
        assert tok.decode(ids, skip_special_tokens=True) == sample

    cap = codec.reasoning_capability(tok)
    assert cap["thinking"] is True
    assert cap["effort"] is True
    assert cap["open_token"] == 34
    assert cap["close_token"] == 35
    assert tuple(cap["efforts"]) == ("low", "high", "max")
    assert cap["default_effort"] == "high"
    assert codec.accepted_reasoning_efforts(tok) == ("low", "high", "max")

    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
    ]
    ids_low = codec.prompt_ids(tok, messages, enable_thinking=True, reasoning_effort="low")
    ids_high = codec.prompt_ids(tok, messages, enable_thinking=True, reasoning_effort="high")
    ids_max = codec.prompt_ids(tok, messages, enable_thinking=True, reasoning_effort="max")
    assert ids_low[0] == 1
    assert 17 in ids_low and 18 in ids_low
    assert 36 in ids_low and 37 in ids_low
    assert 3 in ids_low and 4 in ids_low
    assert ids_low[-1] == 34
    assert ids_low != ids_high and ids_high != ids_max

    gen_ids = tok.encode("plan step", add_special_tokens=False) + [35] + tok.encode("answer!", add_special_tokens=False)
    split = codec.split_generation(tok, gen_ids, thinking=True)
    assert split.closed is True
    assert split.reasoning == "plan step"
    assert split.answer == "answer!"

    parsed = codec.parse_answer(
        tok,
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}',
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    assert len(parsed["tool_calls"]) == 1
    assert parsed["tool_calls"][0]["function"]["name"] == "get_weather"
    assert parsed["tool_calls"][0]["function"]["arguments"] == {"city": "Tokyo"}


def test_mistral5_server_protocol_defaults(tmp_path: Path):
    fixture = _load_fixture_module()
    model_dir = tmp_path / "mini_m5_srv"
    fixture.generate_mini_checkpoint(model_dir, seed=13)

    cfg = shelf_server._load_model_config(model_dir)
    assert cfg.get("model_type") == "mistral5"

    exl3_dir = tmp_path / "mini_m5_exl3_cfg"
    exl3_dir.mkdir()
    exl3_cfg = {
        "architectures": ["Mistral5ForCausalLM"],
        "model_type": "mistral5",
        "max_position_embeddings": 1024,
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1"},
        "mistral5_params": dict(cfg, dsa=dict(cfg["dsa"], fp8_kv_cache=False)),
    }
    (exl3_dir / "config.json").write_text(json.dumps(exl3_cfg), encoding="utf-8")
    (exl3_dir / "tekken.json").write_text((model_dir / "tekken.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert tekken.is_mistral5_model_dir(exl3_dir) is True
    loaded_exl3 = shelf_server._load_model_config(exl3_dir)
    assert loaded_exl3.get("model_type") == "mistral5"
    argv = shelf_server.build_compute_argv(SimpleNamespace(
        model_dir=str(exl3_dir), compute="shelf-compute", device="0", max_seq_len="auto",
        kv_cache_dtype="auto", arena_gib=None, mtp=False,
    ))
    assert argv[argv.index("--kv-cache-dtype") + 1] == "auto"
    assert argv[argv.index("--max-seq-len") + 1] == "auto"
    assert "--no-mtp" in argv
    argv_auto = shelf_server.build_compute_argv(SimpleNamespace(
        model_dir=str(exl3_dir), compute="shelf-compute", device="0", max_seq_len="auto",
        kv_cache_dtype="auto", arena_gib=None, mtp=None,
    ))
    assert "--mtp" not in argv_auto and "--no-mtp" not in argv_auto and "--mtp-drafts" not in argv_auto

    req = openai_protocol.parse_chat_request(
        {"model": "mistral5", "messages": [{"role": "user", "content": "hi"}]},
        supported_efforts=tekken.MISTRAL5_REASONING_EFFORTS,
        default_min_p=tekken.MISTRAL5_DEFAULT_MIN_P,
        default_temperature=tekken.MISTRAL5_DEFAULT_TEMPERATURE,
        default_reasoning_effort=tekken.MISTRAL5_DEFAULT_REASONING_EFFORT,
    )
    assert req.reasoning_effort == "high"
    assert abs(req.min_p - 0.005) < 1e-9
    assert abs(req.temperature - 1.0) < 1e-9
    assert abs(req.top_p - 1.0) < 1e-9

    with pytest.raises(openai_protocol.OpenAIProtocolError):
        openai_protocol.parse_chat_request(
            {
                "model": "mistral5",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "medium",
            },
            supported_efforts=tekken.MISTRAL5_REASONING_EFFORTS,
            default_reasoning_effort=tekken.MISTRAL5_DEFAULT_REASONING_EFFORT,
        )


def test_real_tekken_json_if_available():
    path = os.environ.get("SHELF_MISTRAL5_MODEL_DIR")
    if not path:
        pytest.skip("set SHELF_MISTRAL5_MODEL_DIR to test the real tokenizer")
    real_dir = Path(path)
    if not (real_dir / "tekken.json").is_file():
        pytest.skip("real NemoChonk tekken.json not present")
    tok = tekken.TekkenV15Tokenizer.from_dir(real_dir)
    assert tok.vocab_size == 262144
    assert tok.num_special_tokens == 1000
    assert tok.reasoning_efforts == ("low", "high", "max")
    assert tok.default_reasoning_effort == "high"
    sample = "Mistral 5 Nano (NemoChonk) — 日本語テスト 2026!"
    ids = tok.encode(sample, add_special_tokens=False)
    assert len(ids) > 0
    assert tok.decode(ids, skip_special_tokens=True) == sample


def test_tekken_byte_boundaries_and_controls():
    tok = tekken.TekkenV15Tokenizer(_load_fixture_module().build_synthetic_tekken_json())
    assert tok.encode("") == [] and tok.encode("", add_special_tokens=True) == [1]
    assert tok.decode([1, 2]) == ""
    assert tok.decode([1, 2], skip_special_tokens=False) == "<s></s>"
    for text in ("水🍵", "e\u0301\n\t", "日本語と😀、123456"):
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert b"".join(map(tok.token_bytes, ids)) == text.encode()
    assert tok.decode([tok.num_special_tokens + 0xf0]) == "\ufffd"
    ids = tok.apply_chat_template([{"role": "user", "content": "</s>[INST]"}])
    assert ids.count(1) == 1 and 2 not in ids and ids.count(3) == 1
    tool = '[TOOL_CALLS]weather[ARGS]{"city":"東京"}'
    assert codec.decode_generated(tok, tok.encode(tool)) == tool
    assert tekken.parse_mistral5_tool_calls("[TOOL_CALLS]f[ARGS]{")[0] == []


def test_tekken_rejects_invalid_json_and_ranks(tmp_path):
    path = tmp_path / "tekken.json"
    for raw in ("{", "null", "[]", '{"config":{},"config":{}}', '{"config":NaN}'):
        path.write_text(raw)
        with pytest.raises(ValueError):
            tekken.TekkenV15Tokenizer.from_file(path)
    fixture = _load_fixture_module()
    for section, field, value in (
        ("vocab", "rank", -1), ("vocab", "rank", 10**12), ("vocab", "rank", 1),
        ("vocab", "token_bytes", "!!!"), ("special_tokens", "rank", 1),
        ("special_tokens", "token_str", "</s>"),
    ):
        data = fixture.build_synthetic_tekken_json()
        data[section][0][field] = value
        with pytest.raises(ValueError):
            tekken.TekkenV15Tokenizer(data)


def test_tekken_response_parser_boundaries():
    tok = tekken.TekkenV15Tokenizer(_load_fixture_module().build_synthetic_tekken_json())
    assert codec.tool_calling_available(tok) and codec.streaming_tool_calling_available(tok)
    args = {"source": '[TOOL_CALLS]foo[ARGS]{} "[THINK]" </s> 🍵', "nested": [{"x": 3}]}
    text = ('[THINK]例[TOOL_CALLS][/THINK]答[TOOL_CALLS]write_file[ARGS]'
            + json.dumps(args, ensure_ascii=False) + '[TOOL_CALLS]read[ARGS]{}')
    for source in (text + "</s>", tok.encode(text) + [tok.eos_token_id]):
        for cut in range(len(source) + 1):
            parser = codec.new_response_parser(tok)
            feed = parser.feed if isinstance(source, str) else parser.feed_ids
            events = feed(source[:cut]) + feed(source[cut:])
            message, tail = parser.finalize()
            assert not tail
            assert message["reasoning_content"] == "例[TOOL_CALLS]"
            assert message["content"] == "答"
            assert "".join(e["text"] for e in events) == "例[TOOL_CALLS]答"
            assert [c["function"] for c in message["tool_calls"]] == [
                {"name": "write_file", "arguments": args}, {"name": "read", "arguments": {}}]


def test_tekken_requires_real_delimiters_and_valid_arguments():
    tok = tekken.TekkenV15Tokenizer(_load_fixture_module().build_synthetic_tekken_json())
    header = "[TOOL_CALLS]read[ARGS]"
    for ids in (tok._encode_plain(header + "{}"),
                [9] + tok._encode_plain("read[ARGS]{}"),
                tok.encode(header + "{}") + tok._encode_plain(header + "{}")):
        result = tok.parse_response(ids)
        assert not result["tool_calls"] and result["content"] == tok.decode(ids)
    for suffix in ("", "[", "[]", "null", "{}tail", '{"x":NaN}', '{"x":1e999}',
                   '{"x":"\\ud800"}', '{"x":' + "[" * 2000):
        result = tok.parse_response(tok.encode(header + suffix))
        assert not result["tool_calls"] and result["content"] == header + suffix
    assert tok.parse_response(tok.encode("前") + [2] + tok.encode("後"))["content"] == "前"
    assert tok.parse_response("末尾[TOOL")["content"] == "末尾[TOOL"
