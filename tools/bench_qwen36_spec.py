#!/usr/bin/env python3
import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def parse_memory_plan(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    in_plan = False
    for line in text.splitlines():
        if "MEMORY_PLAN mode=" in line:
            in_plan = True
            continue
        if in_plan:
            m = re.match(
                r"^\s+(target weights|draft weights|drafter runtime|runtime workspace|KV budget|prefix cache|required|available|arena capacity|left)\s+([0-9]+(?:\.[0-9]+)?)\s*(MiB|GiB|MB|GB|B)\b",
                line,
            )
            if m:
                key = m.group(1).replace(" ", "_")
                val = float(m.group(2))
                unit = m.group(3)
                if unit in ("GiB", "GB"):
                    val *= 1024.0
                elif unit == "B":
                    val /= 1024.0 * 1024.0
                out[key] = val
            elif "MEMORY_PLAN host memory" in line or line.strip() == "":
                in_plan = False
    return out


def load_prompts(
    prompts_dir: Path | None,
    prompts_json: Path | None,
    token_ids_json: Path | None,
    cases: list[str] | None,
    out_prompts_dir: Path,
    max_new_tokens: int,
) -> tuple[list[tuple[str, str]], dict[str, Path], dict[str, list[int]]]:
    selected: list[tuple[str, str]] = []
    prompt_files: dict[str, Path] = {}
    ar_refs: dict[str, list[int]] = {}

    if prompts_dir is not None:
        files = sorted(prompts_dir.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No .txt prompt ID files found in {prompts_dir}")
        for pf in files:
            key = pf.stem
            if cases is not None and key not in cases:
                continue
            dom = key.rsplit("-", 1)[0] if "-" in key else "default"
            selected.append((key, dom))
            prompt_files[key] = pf
        return selected, prompt_files, ar_refs

    if prompts_json is not None and token_ids_json is not None:
        prompts_meta = json.loads(prompts_json.read_text())
        opener = gzip.open if token_ids_json.suffix == ".gz" else open
        with opener(token_ids_json, "rt", encoding="utf-8") as f:
            token_data = json.load(f)
        out_prompts_dir.mkdir(parents=True, exist_ok=True)
        for item in prompts_meta:
            k, dom = item[0], item[1]
            if cases is not None and k not in cases:
                continue
            selected.append((k, dom))
            pf = out_prompts_dir / f"{k}.txt"
            pf.write_text(" ".join(str(x) for x in token_data[k]["input"]))
            prompt_files[k] = pf
            if "ar" in token_data[k]:
                ar_refs[k] = [int(x) for x in token_data[k]["ar"][:max_new_tokens]]
        return selected, prompt_files, ar_refs

    raise ValueError("Provide either --prompts-dir or both --prompts-json and --token-ids-json")


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(
        description="Benchmark Qwen3.6 speculative decoding (AR / DFlash2 / MTP)"
    )
    p.add_argument("--build-dir", type=Path, default=repo / "build")
    p.add_argument("--target", type=str, required=True, help="Target quantized or BF16 model dir")
    p.add_argument("--dflash2-bf16", type=str, default=None, help="BF16 DFlash2 model dir")
    p.add_argument("--dflash2-fp8", type=str, default=None, help="FP8 DFlash2 model dir")
    p.add_argument("--dflash2-exl3", type=str, default=None, help="EXL3 DFlash2 model dir")
    p.add_argument("--mtp-dir", type=str, default=None, help="External BF16 checkpoint dir for MTP")
    p.add_argument(
        "--prompts-dir",
        type=Path,
        default=None,
        help="Directory of <case>.txt files containing space-separated input token IDs",
    )
    p.add_argument("--prompts-json", type=Path, default=None, help="JSON list of [case, domain, ...]")
    p.add_argument(
        "--token-ids-json",
        type=Path,
        default=None,
        help="JSON(.gz) mapping case -> {'input': [...], optional 'ar': [...]}",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--drafts", type=int, default=7)
    p.add_argument("--verify-weights", type=int, default=0)
    p.add_argument("--cases", nargs="*", default=None, help="Optional subset of prompt case keys")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["ar", "dflash2_exl3", "mtp_bf16"],
        choices=[
            "ar",
            "dflash2_bf16",
            "dflash2_bf16_exact",
            "dflash2_fp8",
            "dflash2_exl3",
            "dflash2_serial",
            "mtp_bf16",
        ],
    )
    p.add_argument("--extra-env", action="append", default=[], help="Extra KEY=VAL env vars")
    p.add_argument("--ar-json", type=Path, default=None, help="Optional prior results.json for AR tokens")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected, prompt_files, ar_refs = load_prompts(
        args.prompts_dir,
        args.prompts_json,
        args.token_ids_json,
        args.cases,
        args.out_dir / "prompts",
        args.max_new_tokens,
    )

    env = os.environ.copy()
    ld_parts: list[str] = []
    libcxx_root = os.environ.get("SHELF_LIBCXX_LLVM_ROOT", "").strip()
    if libcxx_root:
        ld_parts.append(f"{libcxx_root}/lib/x86_64-unknown-linux-gnu")
        ld_parts.append(f"{libcxx_root}/lib")
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm/core").strip()
    if rocm_path:
        ld_parts.append(f"{rocm_path}/lib")
    ld_parts.append(str(args.build_dir))
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    for item in args.extra_env:
        if "=" in item:
            ek, ev = item.split("=", 1)
            env[ek] = ev

    shelf_compute = args.build_dir / "shelf-compute"

    def require_arg(val: str | None, flag: str, mode: str) -> str:
        if not val:
            raise ValueError(f"Mode '{mode}' requires {flag}")
        return val

    def mode_args(mode: str):
        vw = ["--verify-weights", str(args.verify_weights)] if args.verify_weights else []
        if mode == "ar":
            return ["--no-mtp", "--kv-cache-dtype", "bf16"] + vw, {}
        if mode == "dflash2_bf16":
            d = require_arg(args.dflash2_bf16, "--dflash2-bf16", mode)
            return ["--dflash2-model-dir", d, "--dflash2-drafts", str(args.drafts)] + vw, {}
        if mode == "dflash2_bf16_exact":
            d = require_arg(args.dflash2_bf16, "--dflash2-bf16", mode)
            return ["--dflash2-model-dir", d, "--dflash2-drafts", str(args.drafts)] + vw, {
                "SHELF_GDN_VERIFY_CHUNKED_EXACT": "1"
            }
        if mode == "dflash2_fp8":
            d = require_arg(args.dflash2_fp8, "--dflash2-fp8", mode)
            return ["--dflash2-model-dir", d, "--dflash2-drafts", str(args.drafts)] + vw, {}
        if mode == "dflash2_exl3":
            d = require_arg(args.dflash2_exl3, "--dflash2-exl3", mode)
            return ["--dflash2-model-dir", d, "--dflash2-drafts", str(args.drafts)] + vw, {}
        if mode == "dflash2_serial":
            d = require_arg(args.dflash2_bf16, "--dflash2-bf16", mode)
            return ["--dflash2-model-dir", d, "--dflash2-drafts", str(args.drafts)] + vw, {
                "SHELF_MOE_SERIAL_VERIFY": "1"
            }
        if mode == "mtp_bf16":
            m = ["--mtp-dir", args.mtp_dir] if args.mtp_dir else []
            return ["--mtp"] + m + ["--mtp-drafts", str(args.drafts)] + vw, {}
        raise ValueError(f"unknown mode: {mode}")

    ar_tps_ext: dict[str, float] = {}
    if args.ar_json is not None and args.ar_json.exists():
        for prev in json.loads(args.ar_json.read_text()):
            if prev.get("mode") == "ar" and prev.get("rc") == 0 and prev.get("tokens"):
                ar_refs[prev["case"]] = [int(x) for x in prev["tokens"]]
                ar_tps_ext[prev["case"]] = float(prev.get("tok_s", 0.0))

    records = []
    for k, dom in selected:
        for mode in args.modes:
            extra_args, extra_env = mode_args(mode)
            run_env = env.copy()
            run_env.update(extra_env)
            cmd = [
                str(shelf_compute),
                "--model-dir",
                args.target,
                "--input-ids-file",
                str(prompt_files[k]),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--max-seq-len",
                str(args.max_seq_len),
                "--temperature",
                "0",
                "--prefix-cache",
                "0",
            ] + extra_args
            res = subprocess.run(cmd, env=run_env, text=True, capture_output=True)
            (args.out_dir / f"{k}.{mode}.log").write_text(res.stdout + "\n---STDERR---\n" + res.stderr)
            kv = parse_kv(res.stdout)
            raw_ids = kv.get("GENERATED_IDS", "")
            toks = [int(x) for x in raw_ids.split(",") if x]
            if mode == "ar":
                ar_refs[k] = toks
                diff_idx = None
                identical = res.returncode == 0 and len(toks) > 0
            else:
                ref = ar_refs.get(k, [])
                diff_idx = next((i for i, (a, b) in enumerate(zip(ref, toks)) if a != b), None)
                if diff_idx is None and len(ref) != len(toks):
                    diff_idx = min(len(ref), len(toks))
                identical = res.returncode == 0 and len(toks) > 0 and toks == ref

            decode_tokens = max(len(toks) - 1, 0)
            decode_ms = float(kv.get("DECODE_MS", "0") or 0.0)
            tok_s = (decode_tokens * 1000.0 / decode_ms) if decode_ms > 0 else 0.0

            prefix = "MTP" if mode.startswith("mtp") else "DFLASH2"
            rounds = float(kv.get(f"{prefix}_ROUNDS", "0") or 0.0)
            acc = float(kv.get(f"{prefix}_ACCEPTED_DRAFTS", "0") or 0.0)
            draft_ms = float(kv.get(f"{prefix}_DRAFT_MS", "0") or 0.0)
            if prefix == "DFLASH2":
                draft_ms += float(kv.get("DFLASH2_D2H_MS", "0") or 0.0)
            verify_ms = float(kv.get(f"{prefix}_VERIFY_MS", "0") or 0.0)
            tau = (acc / rounds) if rounds > 0 else 0.0

            rec = {
                "case": k,
                "domain": dom,
                "mode": mode,
                "rc": res.returncode,
                "generated": len(toks),
                "decode_tokens": decode_tokens,
                "decode_ms": decode_ms,
                "tok_s": tok_s,
                "identical": identical,
                "first_difference": diff_idx,
                "sha256": hashlib.sha256(raw_ids.encode()).hexdigest(),
                "tokens": toks,
                "rounds": rounds,
                "accepted_drafts": acc,
                "tau": tau,
                "draft_ms": draft_ms,
                "draft_ms_per_round": (draft_ms / rounds) if rounds > 0 else 0.0,
                "verify_ms": verify_ms,
                "verify_ms_per_round": (verify_ms / rounds) if rounds > 0 else 0.0,
                "mem": parse_memory_plan(res.stdout + "\n" + res.stderr),
            }
            records.append(rec)
            print(
                f"{k:14s} | {mode:17s} | rc={res.returncode} len={len(toks):3d} eq={str(identical):5s} "
                f"diff={str(diff_idx):4s} tok/s={tok_s:6.2f} tau={tau:.2f} "
                f"draft/rnd={rec['draft_ms_per_round']:.2f}ms verify/rnd={rec['verify_ms_per_round']:.2f}ms",
                flush=True,
            )

    (args.out_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "| mode | cases_ok | exact_ar | mean_tau | draft_mib | draft_ms/rnd | verify_ms/rnd | mean_tok/s | ar_ratio |",
        "|------|----------|----------|----------|-----------|--------------|---------------|------------|----------|",
    ]
    ar_by_case = {r["case"]: r["tok_s"] for r in records if r["mode"] == "ar" and r["rc"] == 0}
    if not ar_by_case and ar_tps_ext:
        ar_by_case = {k: ar_tps_ext[k] for k, _ in selected if k in ar_tps_ext}
    ar_mean_tps = sum(ar_by_case.values()) / max(len(ar_by_case), 1)
    for mode in args.modes:
        rows = [r for r in records if r["mode"] == mode]
        ok_rows = [r for r in rows if r["rc"] == 0 and r["generated"] > 0]
        eq_cnt = sum(1 for r in ok_rows if r["identical"])
        mean_tau = sum(r["tau"] for r in ok_rows) / max(len(ok_rows), 1)
        mean_dw = sum(r["mem"].get("draft_weights", 0.0) for r in ok_rows) / max(len(ok_rows), 1)
        mean_dr = sum(r["draft_ms_per_round"] for r in ok_rows) / max(len(ok_rows), 1)
        mean_vr = sum(r["verify_ms_per_round"] for r in ok_rows) / max(len(ok_rows), 1)
        mean_tps = sum(r["tok_s"] for r in ok_rows) / max(len(ok_rows), 1)
        ratio = mean_tps / ar_mean_tps if ar_mean_tps > 0 else 0.0
        lines.append(
            f"| {mode} | {len(ok_rows)}/{len(rows)} | {eq_cnt}/{len(rows)} | {mean_tau:.3f} | "
            f"{mean_dw:.1f} | {mean_dr:.2f} | {mean_vr:.2f} | {mean_tps:.2f} | {ratio:.3f}x |"
        )
    domains = []
    for _, dom in selected:
        if dom not in domains:
            domains.append(dom)
    if domains:
        lines.extend(
            [
                "",
                "| domain | mode | exact_ar | mean_tau | mean_tok/s | ar_ratio |",
                "|--------|------|----------|----------|------------|----------|",
            ]
        )
        for dom in domains:
            dom_ar = [ar_by_case[k] for k, d in selected if d == dom and k in ar_by_case]
            dom_ar_tps = sum(dom_ar) / max(len(dom_ar), 1)
            for mode in args.modes:
                drows = [r for r in records if r["domain"] == dom and r["mode"] == mode]
                dok = [r for r in drows if r["rc"] == 0 and r["generated"] > 0]
                deq = sum(1 for r in dok if r["identical"])
                dtau = sum(r["tau"] for r in dok) / max(len(dok), 1)
                dtps = sum(r["tok_s"] for r in dok) / max(len(dok), 1)
                drat = (dtps / dom_ar_tps) if dom_ar_tps > 0 else 0.0
                lines.append(
                    f"| {dom} | {mode} | {deq}/{len(drows)} | {dtau:.3f} | {dtps:.2f} | {drat:.3f}x |"
                )
    summary_md = "\n".join(lines) + "\n"
    (args.out_dir / "summary.md").write_text(summary_md)
    print("\n" + summary_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
