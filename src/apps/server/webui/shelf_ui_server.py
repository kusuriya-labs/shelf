#!/usr/bin/env python3
"""shelf_ui_server.py — shelf-ui: home 側の差し込み専用 UI アダプタ。

shelf 本体（shelf-server :8131）は無手術のまま、このサーバが :8132 で
  - SPA（web/index.html + web/*）を静配信し、
  - /v1/chat/completions と /v1/models を shelf-server へ透過し（SSE ストリーム含む）、
  - /api/monitor で monitor 5 項目（Speed / GPU load / VRAM / GPU temp / Power）を返す。

計源: GPU load と Power は amdgpu sysfs、VRAM・温度は rocm-smi、
Speed はこのプロキシが通した最後のリクエストの実測（初チャンク→EOF、decode 窓）。
Based on Strata's serve UI (MIT, https://github.com/Niko1221/Strata).
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import re
import subprocess
import time
from pathlib import Path

from aiohttp import web, ClientSession, ClientTimeout

WEB_DIR = Path(__file__).resolve().parent / "web"
ROCM_SMI = "/opt/rocm/bin/rocm-smi"
SYSFS_GLOB = "/sys/class/drm/card?"
UPSTREAM = "http://127.0.0.1:8131"

CTYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json",
    ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf", ".otf": "font/otf",
}
SPEED: dict = {"tokens": None, "seconds": None, "tok_s": None, "est": None, "ts": 0}
MON_CACHE: dict = {"ts": 0.0, "j": None}
ROCM_CACHE: dict = {"ts": 0.0, "j": None}


def _read(path: str) -> float | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return float(fh.read().strip())
    except (OSError, ValueError):
        return None


def sysfs_cards() -> list[dict]:
    cards = []
    for dev_dir in sorted(glob.glob(SYSFS_GLOB)):
        idx = int(re.search(r"\d+", dev_dir).group())
        dev = Path(dev_dir) / "device"
        cards.append({
            "idx": idx,
            "name": f"GPU {idx}",
            "mem_busy": _read(str(dev / "mem_busy_percent")),
            "gpu_busy": _read(str(dev / "gpu_busy_percent")),
            "power_w": None if _read(str(dev / "power")) is None else _read(str(dev / "power")) / 1e6,
        })
    return cards


def rocm_cards() -> dict[int, dict]:
    """rocm-smi --json を総当たりで読む。key 名は版で揺れるので部分一致で拾う。失敗は {}。"""
    now = time.time()
    if ROCM_CACHE["j"] is not None and now - ROCM_CACHE["ts"] < 3.0:
        return ROCM_CACHE["j"]
    found: dict[int, dict] = {}
    try:
        out = subprocess.run(
            [ROCM_SMI, "--showmeminfo", "vram", "--showtemp", "--showpower", "--showid", "--json"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode == 0:
            for key, vals in json.loads(out.stdout).items():
                if not isinstance(vals, dict):
                    continue
                m = re.search(r"(\d+)", str(key))
                if not m:
                    continue
                slot = found.setdefault(int(m.group(1)), {})
                for k, v in vals.items():
                    lk = str(k).lower()
                    if isinstance(v, str):
                        try:
                            v = float(v)
                        except ValueError:
                            continue
                    if not isinstance(v, (int, float)):
                        continue
                    if "used" in lk:
                        slot["vram_used"] = float(v)
                    elif "total" in lk:
                        slot["vram_total"] = float(v)
                    elif "temp" in lk and "temp_c" not in slot:
                        slot["temp_c"] = float(v)   # JSON 順が edge 先、1 行目を採る
                    elif "power" in lk:
                        slot["power_w"] = float(v)
    except (subprocess.SubprocessError, OSError, ValueError, json.JSONDecodeError):
        found = {}
    ROCM_CACHE["j"] = found
    ROCM_CACHE["ts"] = now
    return found


async def build_monitor() -> dict:
    now = time.time()
    if MON_CACHE["j"] is not None and now - MON_CACHE["ts"] < 2.5:
        return MON_CACHE["j"]
    cards = await asyncio.to_thread(sysfs_cards)
    extra = await asyncio.to_thread(rocm_cards)
    for c in cards:
        e = extra.get(c["idx"], {})
        c["vram_used"] = e.get("vram_used")
        c["vram_total"] = e.get("vram_total")
        c["temp_c"] = e.get("temp_c")
        if e.get("power_w") is not None:
            c["power_w"] = e["power_w"]
        if e.get("name"):
            c["name"] = e["name"]
    j = {"ok": True, "ts": now, "cards": cards, "speed": dict(SPEED),
         "busy": any((c.get("mem_busy") or 0) >= 50 for c in cards)}
    MON_CACHE["ts"] = now
    MON_CACHE["j"] = j
    return j


USAGE_RE = re.compile(r'"completion_tokens"\s*:\s*(\d+)')
DELTA_CHARS = re.compile(r'"(?:content|reasoning_content)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def note_speed(tokens: int | None, first: float, last: float, est: bool = False) -> None:
    if not tokens:
        return
    seconds = max(last - first, 1e-6)
    SPEED["tokens"] = tokens
    SPEED["seconds"] = seconds
    SPEED["tok_s"] = tokens / seconds
    SPEED["est"] = est
    SPEED["ts"] = last


async def chat_completions(request: web.Request) -> web.StreamResponse:
    body = await request.read()
    stream = False
    try:
        stream = bool(json.loads(body).get("stream"))
    except ValueError:
        pass
    url = f"{UPSTREAM}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    t0 = time.monotonic()
    session: ClientSession = request.app["session"]
    try:
        async with session.post(url, data=body, headers=headers) as up:
            ctype = up.headers.get("Content-Type", "application/json")
            if not stream:
                raw = await up.read()
                m = USAGE_RE.search(raw.decode("utf-8", "replace"))
                note_speed(int(m.group(1)) if m else None, t0, time.monotonic())
                return web.Response(body=raw, status=up.status,
                                   content_type=ctype.partition(";")[0].strip())
            resp = web.StreamResponse(status=up.status, headers={
                "Content-Type": ctype, "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"})
            await resp.prepare(request)
            first = last = None
            tail = ""
            chars = 0
            while True:
                chunk = await up.content.read(8192)
                if not chunk:
                    break
                now = time.monotonic()
                first = first or now
                last = now
                text = chunk.decode("utf-8", "replace")
                tail = (tail + text)[-4096:]
                chars += sum(len(x) for x in DELTA_CHARS.findall(text))
                await resp.write(chunk)
            await resp.write_eof()
            m = USAGE_RE.search(tail)
            # SSE 生では usage を送らない（OpenAI 契約）— delta 文字数÷4 を概算 tok として拾う
            tokens = int(m.group(1)) if m else (round(chars / 4) or None)
            note_speed(tokens, first or t0, last or time.monotonic(), est=m is None)
            return resp
    except Exception as exc:  # shelf-server 不調 — UI 側は toast で返す
        return web.json_response(
            {"error": {"message": f"upstream shelf-server unreachable: {exc}"}},
            status=502)


async def models(request: web.Request) -> web.Response:
    session: ClientSession = request.app["session"]
    try:
        async with session.get(f"{UPSTREAM}/v1/models") as up:
            return web.Response(body=await up.read(), status=up.status,
                               content_type=up.headers.get("Content-Type", "application/json").partition(";")[0].strip())
    except Exception as exc:
        return web.json_response({"error": {"message": str(exc)}}, status=502)


async def static_file(request: web.Request) -> web.StreamResponse:
    name = request.match_info["path"]
    target = (WEB_DIR / name).resolve()
    if not str(target).startswith(str(WEB_DIR)) or not target.is_file():
        raise web.HTTPNotFound(text=name)
    return web.FileResponse(target, headers={
        "Content-Type": CTYPES.get(target.suffix, "application/octet-stream"),
        "Cache-Control": "public, max-age=0"})


async def static_fonts(request: web.Request) -> web.StreamResponse:
    target = (WEB_DIR / "fonts" / request.match_info["path"]).resolve()
    if not str(target).startswith(str(WEB_DIR / "fonts")) or not target.is_file():
        raise web.HTTPNotFound(text=request.path)
    return web.FileResponse(target, headers={
        "Content-Type": CTYPES.get(target.suffix, "application/octet-stream"),
        "Cache-Control": "public, max-age=86400"})


async def index(request: web.Request) -> web.StreamResponse:
    if not request.app["webui"]:
        return web.json_response({"webui": False, "hint": "start shelf-ui with --webui"}, status=410)
    return web.FileResponse(WEB_DIR / "index.html",
                           headers={"Content-Type": "text/html; charset=utf-8",
                                    "Cache-Control": "no-cache"})


async def monitor(request: web.Request) -> web.StreamResponse:
    j = await build_monitor()
    return web.json_response(j)


async def session_ctx(app: web.Application):
    # aiohttp cleanup_ctx: yield 前が startup（running loop の内側）、yield 後が shutdown
    app["session"] = ClientSession(
        timeout=ClientTimeout(total=None, connect=10, sock_read=None))
    yield
    await app["session"].close()


def main() -> None:
    global UPSTREAM
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8132)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--upstream", default=UPSTREAM, help="shelf-server base URL")
    webui = ap.add_mutually_exclusive_group()
    webui.add_argument("--webui", dest="webui", action="store_true", default=True,
                       help="serve the chat/monitor UI (default on)")
    webui.add_argument("--no-webui", dest="webui", action="store_false")
    args = ap.parse_args()
    UPSTREAM = args.upstream.rstrip("/")

    app = web.Application()
    app["webui"] = args.webui
    app.cleanup_ctx.append(session_ctx)
    app.router.add_get("/", index)
    app.router.add_get(r"/web/{path:.+}", static_file)
    app.router.add_get(r"/fonts/{path:.+}", static_fonts)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_get("/api/monitor", monitor)
    app.router.add_get("/healthz", lambda r: web.json_response({"ok": True}))
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
