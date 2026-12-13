import asyncio
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "apps" / "common"))
sys.path.insert(0, str(ROOT / "src" / "apps" / "server"))

from aiohttp.test_utils import TestClient, TestServer

from serverlib.compute_client import (
    AsyncComputeClient, ComputeCapabilities, ComputeUnavailableError, ComputeUnsupportedError,
)
from serverlib.replica_router import ReplicaRouter
from serverlib.systemone_protocol import (
    SystemOneProtocolError,
    encode_record,
    encode_systemone_response,
    parse_systemone_request,
    question_options,
    render,
    softmax,
    systemone_answer,
)
from serverlib.systemone_service import SystemOneService
import shelf_server

CLEF2_MODEL_DIR = Path(os.environ.get("SHELF_CLEF2_MODEL_DIR", ""))


class _MergeSensitiveTokenizer:
    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def _id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab) + 1
        return self._vocab[piece]

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)

        class _Out:
            def __init__(self, values):
                self.input_ids = values

        return _Out(ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        pieces = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_start|>", i):
                pieces.append("<|im_start|>")
                i += len("<|im_start|>")
            elif text.startswith("<|im_end|>", i):
                pieces.append("<|im_end|>")
                i += len("<|im_end|>")
            elif text.startswith("<think>", i):
                pieces.append("<think>")
                i += len("<think>")
            elif text.startswith("</think>", i):
                pieces.append("</think>")
                i += len("</think>")
            else:
                chunk = text[i : i + 2]
                pieces.append(chunk)
                i += len(chunk)
        return [self._id(p) for p in pieces]


class _FakeCompute:
    def __init__(self, *, systemone: bool = True, logits=None) -> None:
        self.capabilities = ComputeCapabilities(
            prefix_cache=True,
            max_seq_len=16384,
            systemone=systemone,
            clef_max_prompt_tokens=16384 if systemone else None,
            clef_max_questions=64 if systemone else None,
            clef_max_options=512 if systemone else None,
            clef_max_lex_tokens=8192 if systemone else None,
        )
        self.logits = logits or []
        self.calls: list[dict] = []
        self.inflight = 0
        self.queued = 0
        self.last_kv_stats = None
        self.max_inflight = 4

    def is_alive(self) -> bool:
        return True

    async def start(self) -> None:
        return None

    async def kv_stats(self, timeout: float = 5.0):
        return None

    async def shutdown(self, timeout: float = 10.0) -> None:
        return None

    async def clef_decide(self, input_ids, questions, *, prefix_cache_save_hint=0):
        self.calls.append(
            {
                "input_ids": list(input_ids),
                "questions": questions,
                "prefix_cache_save_hint": prefix_cache_save_hint,
            }
        )
        return {
            "event": "clef_done",
            "request_id": 1,
            "logits": self.logits,
            "prompt_tokens": len(input_ids),
            "restored_tokens": 0,
            "prefill_tokens": len(input_ids),
            "head_ms": 1.2,
        }


class _FakeChatService:
    def __init__(self, processor, model_name="Cloudflare/clef-2", max_seq_len=16384):
        self.prompt_processor = processor
        self.model_name = model_name
        self.max_seq_len = max_seq_len


class SystemOneProtocolTests(unittest.TestCase):
    def test_render_and_question_options(self):
        self.assertEqual(render("plain"), "plain")
        self.assertEqual(
            render({"b": 1, "a": "日本語"}),
            '{"a":"日本語","b":1}',
        )
        noul_default = question_options({"type": "noul"})
        self.assertEqual(
            noul_default,
            [
                ("true", "The proposition is true or the answer is yes."),
                ("false", "The proposition is false or the answer is no."),
            ],
        )
        noul_override = question_options({"type": "noul", "criteria": {"true": "Yes outage"}})
        self.assertEqual(noul_override[0], ("true", "Yes outage"))
        self.assertEqual(noul_override[1][0], "false")

        choice_opts = question_options(
            {"type": "choice", "criteria": {"zeta": "Z", "alpha": "A", "あ": "JP"}}
        )
        self.assertEqual([k for k, _ in choice_opts], ["alpha", "zeta", "あ"])

        score_opts = question_options({"type": "score", "criteria": ["low", "mid", "high"]})
        self.assertEqual(score_opts, [("0", "low"), ("1", "mid"), ("2", "high")])

    def test_encode_record_fragment_boundaries_and_empty_instructions(self):
        tok = _MergeSensitiveTokenizer()
        record = {
            "state": {"step": 2, "a_static": "rules"},
            "questions": {
                "dept": {
                    "type": "choice",
                    "instructions": "",
                    "criteria": {"tech": "Bugs", "billing": "Pay"},
                },
                "urg": {
                    "type": "score",
                    "instructions": "Urgency?",
                    "criteria": ["Later", "Now"],
                },
                "down": {
                    "type": "noul",
                },
            },
        }
        enc = encode_record(tok, record, max_length=4096)
        self.assertEqual(len(enc.questions), 3)
        self.assertEqual(enc.questions[0].option_ids, ("billing", "tech"))
        self.assertEqual(enc.questions[1].option_ids, ("0", "1"))
        self.assertEqual(enc.questions[2].option_ids, ("true", "false"))
        self.assertGreater(enc.schema_offset, 0)
        self.assertLess(enc.schema_offset, len(enc.input_ids))
        for q in enc.questions:
            self.assertGreaterEqual(q.question_span[0], enc.schema_offset)
            self.assertLess(q.question_span[0], q.question_span[1])
            for s, e in q.option_spans:
                self.assertLess(s, e)
                self.assertLessEqual(e, len(enc.input_ids))

    def test_systemone_answer_rounding_and_key_order(self):
        choice_q = {
            "type": "choice",
            "criteria": {"tech": "Bugs", "billing": "Pay"},
        }
        ans = systemone_answer(choice_q, {"billing": 0.05884, "tech": 0.94116})
        self.assertEqual(ans["choice"], "tech")
        self.assertEqual(ans["confidence"], 0.9412)
        self.assertEqual(list(ans["probabilities"].keys()), ["tech", "billing"])
        self.assertEqual(ans["probabilities"], {"tech": 0.9412, "billing": 0.0588})

        score_q = {"type": "score", "criteria": ["Can wait", "This week", "Today"]}
        sans = systemone_answer(score_q, {"0": 0.0077, "1": 0.1022, "2": 0.8901})
        self.assertEqual(sans["score"], round(0 * 0.0077 + 1 * 0.1022 + 2 * 0.8901, 4))
        self.assertEqual(sans["confidence"], 0.8901)
        self.assertEqual(sans["legend"], {"0": "Can wait", "1": "This week", "2": "Today"})

        nans = systemone_answer({"type": "noul"}, {"true": 0.91234, "false": 0.08766})
        self.assertEqual(nans, {"type": "noul", "noul": 0.9123})

    def test_request_validation_errors(self):
        bad_cases = [
            ("not-dict", 400),
            ({"state": {}, "questions": {"a": {"type": "noul"}}}, 400),
            ({"model": "m", "questions": {"a": {"type": "noul"}}}, 400),
            ({"model": "m", "state": {}, "questions": {}}, 400),
            ({"model": "m", "state": {}, "questions": {"a": {"type": "bad"}}}, 400),
            ({"model": "m", "state": {}, "questions": {"a": {"type": "choice", "criteria": {}}}}, 400),
            ({"model": "m", "state": {}, "questions": {"a": {"type": "score", "criteria": []}}}, 400),
            ({"model": "m", "state": {}, "questions": {"a": {"type": "noul"}}, "images": ["img"]}, 501),
            ({"model": "m", "state": {}, "questions": {"a": {"type": "noul"}}, "videos": ["vid"]}, 501),
        ]
        for body, status in bad_cases:
            with self.subTest(body=body):
                with self.assertRaises(SystemOneProtocolError) as ctx:
                    parse_systemone_request(body)
                self.assertEqual(ctx.exception.status, status)

    def test_compute_errors_release_inflight(self):
        async def run():
            client = AsyncComputeClient([], max_inflight=1)
            for code, exc in (("busy", ComputeUnavailableError), ("unsupported", ComputeUnsupportedError)):
                async def send(payload):
                    mailbox = client._mailboxes[payload["request_id"]]
                    mailbox.put_nowait({"event": "error", "code": code})
                client._send = send
                with self.assertRaises(exc):
                    await client.clef_decide([1], [])
                self.assertEqual(client.inflight, 0)
                self.assertFalse(client._mailboxes)

        asyncio.run(run())

    def test_http_routes_and_replica_router(self):
        async def run():
            tok = _MergeSensitiveTokenizer()
            compute = _FakeCompute(
                systemone=True,
                logits=[[0.0, 2.0], [1.5, -1.5]],
            )
            chat = _FakeChatService(tok)
            app = shelf_server.create_app(chat, compute, {"model": "Cloudflare/clef-2"})
            async with TestClient(TestServer(app)) as client:
                meta_resp = await client.get("/v1/meta")
                self.assertEqual(meta_resp.status, 200)
                meta_data = await meta_resp.json()
                self.assertTrue(meta_data["systemone"])

                req_body = {
                    "model": "Cloudflare/clef-2",
                    "state": {"tick": 42},
                    "questions": {
                        "dept": {
                            "type": "choice",
                            "instructions": "Which team?",
                            "criteria": {"tech": "Bugs", "billing": "Pay"},
                        },
                        "outage": {
                            "type": "noul",
                            "instructions": "Down?",
                        },
                    },
                }
                resp = await client.post("/v1/systemone", json=req_body)
                self.assertEqual(resp.status, 200)
                data = await resp.json()
                self.assertEqual(data["model"], "Cloudflare/clef-2")
                self.assertEqual(data["usage"]["output_tokens"], 0)
                self.assertGreater(data["usage"]["input_tokens"], 0)
                self.assertEqual(data["answers"]["dept"]["choice"], "tech")
                self.assertEqual(list(data["answers"]["dept"]["probabilities"].keys()), ["tech", "billing"])
                self.assertGreater(data["answers"]["outage"]["noul"], 0.9)
                self.assertEqual(len(compute.calls), 1)
                self.assertGreater(compute.calls[0]["prefix_cache_save_hint"], 0)

                for invalid in (b'{"state":0,"state":1}', b'{"state":1e999}',
                                b'{"state":"\\ud800"}', b' ' * (1024 * 1024 + 1)):
                    resp = await client.post("/v1/systemone", data=invalid)
                    self.assertEqual(resp.status, 400)
                invalid = {**req_body, "questions": {"  ": {"type": "noul"}}}
                self.assertEqual((await client.post("/v1/systemone", json=invalid)).status, 400)
                self.assertEqual(len(compute.calls), 1)
                for row in (None, [None, 0], [float("nan"), 0], [True, 1]):
                    compute.logits = [row, [0, 0]]
                    resp = await client.post("/v1/systemone", json=req_body)
                    self.assertEqual(resp.status, 500)
                    self.assertEqual((await resp.json())["error"]["code"], "internal_error")

                bad_model = await client.post("/v1/systemone", json={**req_body, "model": "other"})
                self.assertEqual(bad_model.status, 404)

                bad_body = await client.post("/v1/systemone", json={"model": "Cloudflare/clef-2"})
                self.assertEqual(bad_body.status, 400)

            no_clef = _FakeCompute(systemone=False)
            app_no_clef = shelf_server.create_app(chat, no_clef, {"model": "Cloudflare/clef-2"})
            async with TestClient(TestServer(app_no_clef)) as client:
                resp = await client.post(
                    "/v1/systemone",
                    json={
                        "model": "Cloudflare/clef-2",
                        "state": "x",
                        "questions": {"q": {"type": "noul"}},
                    },
                )
                self.assertEqual(resp.status, 501)
                err = await resp.json()
                self.assertEqual(err["error"]["code"], "systemone_not_supported")

            r0 = _FakeCompute(systemone=True, logits=[[1.0, 0.0]])
            r1 = _FakeCompute(systemone=True, logits=[[1.0, 0.0]])
            router = ReplicaRouter([r0, r1], prefix_block_tokens=4)
            await router.start()
            self.assertTrue(router.capabilities.systemone)
            shared_prefix = list(range(1, 20))
            await router.clef_decide(shared_prefix + [100, 101], [{"type_id": 0, "question_span": [0, 1], "option_spans": [[1, 2], [2, 3]]}])
            await router.clef_decide(shared_prefix + [200, 201], [{"type_id": 0, "question_span": [0, 1], "option_spans": [[1, 2], [2, 3]]}])
            self.assertEqual(len(r0.calls), 2)
            self.assertEqual(len(r1.calls), 0)
            mixed = ReplicaRouter([r0, no_clef])
            await mixed.start()
            self.assertFalse(mixed.capabilities.systemone)
            with self.assertRaises(ComputeUnsupportedError):
                await mixed.clef_decide(shared_prefix, [])
            self.assertEqual(mixed.inflight, 0)

        asyncio.run(run())

    @unittest.skipUnless(
        os.environ.get("SHELF_CLEF2_MODEL_DIR"),
        "Cloudflare/clef-2 local weights not present",
    )
    def test_official_clef2_encode_record_and_pytorch_oracle(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file

        spec = importlib.util.spec_from_file_location(
            "official_clef2_joint_schema_model",
            CLEF2_MODEL_DIR / "joint_schema_model.py",
        )
        official = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = official
        spec.loader.exec_module(official)

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(CLEF2_MODEL_DIR), trust_remote_code=True, local_files_only=True
        )
        record = {
            "model": "Cloudflare/clef-2",
            "state": {
                "a_static": {"game": "Factorio", "goal": "鉄板を量産する"},
                "b_dynamic": {"tick": 4200, "inventory": {"iron-ore": 12, "coal": 5}},
            },
            "questions": {
                "next_action": {
                    "type": "choice",
                    "instructions": "Select the best next action.",
                    "criteria": {
                        "smelt": "Insert iron-ore into furnace",
                        "mine_coal": "Mine coal nearby",
                        "craft": "Craft stone furnace",
                    },
                },
                "stuck": {
                    "type": "noul",
                    "instructions": "",
                    "criteria": {"true": "Agent is repeating failed actions."},
                },
                "progress": {
                    "type": "score",
                    "instructions": "Rate bootstrap progress.",
                    "criteria": ["None", "Early", "Smelting", "Complete"],
                },
            },
        }
        ref_enc = official.encode_record(tokenizer, record, max_length=16384)
        our_enc = encode_record(tokenizer, record, max_length=16384)

        self.assertEqual(our_enc.input_ids, ref_enc.input_ids)
        self.assertEqual(len(our_enc.questions), len(ref_enc.questions))
        for ours, refs in zip(our_enc.questions, ref_enc.questions):
            self.assertEqual(ours.question_id, refs.question_id)
            self.assertEqual(ours.question_type, refs.question_type)
            self.assertEqual(ours.question_span, refs.question_span)
            self.assertEqual(ours.option_spans, refs.option_spans)
            self.assertEqual(ours.option_ids, refs.option_ids)

        cpu_bin = os.environ.get("SHELF_TEST_CLEF_CPU_BIN")
        if not cpu_bin or not Path(cpu_bin).is_file():
            self.skipTest("SHELF_TEST_CLEF_CPU_BIN not set")

        jcfg = json.loads((CLEF2_MODEL_DIR / "joint_head_config.json").read_text())
        head_f32 = official.JointSchemaHead(**jcfg).eval()
        sd = load_file(str(CLEF2_MODEL_DIR / "joint_head.safetensors"), device="cpu")
        head_f32.load_state_dict(sd, strict=True)

        unique_ids = sorted(set(our_enc.input_ids))
        id_to_compact = {tid: idx for idx, tid in enumerate(unique_ids)}
        compact_ids = [id_to_compact[tid] for tid in our_enc.input_ids]

        index_data = json.loads((CLEF2_MODEL_DIR / "model.safetensors.index.json").read_text())
        lm_shard = CLEF2_MODEL_DIR / index_data["weight_map"]["lm_head.weight"]
        with safe_open(str(lm_shard), framework="pt", device="cpu") as f:
            lm_slice_view = f.get_slice("lm_head.weight")
            lm_rows = [lm_slice_view[tid : tid + 1, :] for tid in unique_ids]
        lm_compact_bf16 = torch.cat(lm_rows, dim=0).to(torch.bfloat16).contiguous()

        seq_len = len(our_enc.input_ids)
        hidden_size = jcfg["hidden_size"]
        gen = torch.Generator().manual_seed(20261213)
        hidden_bf16 = (torch.randn((1, seq_len, hidden_size), generator=gen) * 0.5).to(torch.bfloat16).contiguous()

        compact_record = official.EncodedRecord(
            input_ids=tuple(compact_ids),
            questions=ref_enc.questions,
            record_id="oracle",
        )
        attn_mask = torch.ones((1, seq_len), dtype=torch.long)
        input_ids_t = torch.tensor([compact_ids], dtype=torch.long)

        with torch.inference_mode():
            ref_logits_f32 = head_f32(
                hidden_bf16.float(),
                input_ids_t,
                attn_mask,
                [compact_record],
                lm_compact_bf16.float(),
            )[0]
            head_bf16 = official.JointSchemaHead(**jcfg).eval()
            head_bf16.load_state_dict(sd, strict=True)
            head_bf16 = head_bf16.to(dtype=torch.bfloat16)
            ref_logits_bf16 = head_bf16(
                hidden_bf16,
                input_ids_t,
                attn_mask,
                [compact_record],
                lm_compact_bf16,
            )[0]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meta_path = tmp_dir / "meta.json"
            hidden_path = tmp_dir / "hidden.bf16"
            lm_path = tmp_dir / "lm.bf16"
            meta_path.write_text(
                json.dumps(
                    {
                        "seq_len": seq_len,
                        "vocab_size": len(unique_ids),
                        "input_ids": compact_ids,
                        "questions": [
                            {
                                "type_id": q.question_type,
                                "question_span": [q.question_span[0], q.question_span[1]],
                                "option_spans": [[s, e] for s, e in q.option_spans],
                            }
                            for q in our_enc.questions
                        ],
                    }
                )
            )
            hidden_path.write_bytes(hidden_bf16.view(torch.uint16).numpy().tobytes())
            lm_path.write_bytes(lm_compact_bf16.view(torch.uint16).numpy().tobytes())

            proc = subprocess.run(
                [cpu_bin, "--oracle", str(CLEF2_MODEL_DIR), str(meta_path), str(hidden_path), str(lm_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            cpp_out = json.loads(proc.stdout)

        cpp_logits = cpp_out["logits"]
        self.assertEqual(len(cpp_logits), len(ref_logits_f32))

        max_f32_logit_err = 0.0
        max_f32_prob_err = 0.0
        max_bf16_prob_err = 0.0
        for q, cpp_q, ref_f32_q, ref_bf16_q in zip(
            our_enc.questions, cpp_logits, ref_logits_f32, ref_logits_bf16
        ):
            ref_f32_list = ref_f32_q.float().tolist()
            ref_bf16_list = ref_bf16_q.float().tolist()
            cpp_probs = softmax(cpp_q)
            f32_probs = ref_f32_q.float().softmax(-1).tolist()
            bf16_probs = ref_bf16_q.float().softmax(-1).tolist()
            for a, b in zip(cpp_q, ref_f32_list):
                max_f32_logit_err = max(max_f32_logit_err, abs(a - b))
            for a, b in zip(cpp_probs, f32_probs):
                max_f32_prob_err = max(max_f32_prob_err, abs(a - b))
            for a, b in zip(cpp_probs, bf16_probs):
                max_bf16_prob_err = max(max_bf16_prob_err, abs(a - b))

            ours_ans = systemone_answer(
                record["questions"][q.question_id],
                dict(zip(q.option_ids, cpp_probs)),
            )
            refs_ans_f32 = official.systemone_answer(
                record["questions"][q.question_id],
                dict(zip(q.option_ids, f32_probs)),
            )
            self.assertEqual(ours_ans, refs_ans_f32)

        self.assertLess(max_f32_logit_err, 1e-4)
        self.assertLess(max_f32_prob_err, 1e-5)
        self.assertLess(max_bf16_prob_err, 5e-3)


if __name__ == "__main__":
    unittest.main()
