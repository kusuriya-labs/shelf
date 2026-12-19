#!/usr/bin/env python3
"""Optional chat and monitor adapter for shelf-server."""
from __future__ import annotations

import argparse
import asyncio
import glob
import hmac
import ipaddress
import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, web

WEB_DIR = Path(__file__).resolve().parent / "web"
ROCM_SMI = "/opt/rocm/bin/rocm-smi"
SYSFS_GLOB = "/sys/class/drm/card?"
UPSTREAM = "http://127.0.0.1:8000"
MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

CTYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
}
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
        match = re.search(r"\d+", dev_dir)
        if match is None:
            continue
        idx = int(match.group())
        dev = Path(dev_dir) / "device"
        power = _read(str(dev / "power"))
        cards.append({
            "idx": idx,
            "name": f"GPU {idx}",
            "mem_busy": _read(str(dev / "mem_busy_percent")),
            "gpu_busy": _read(str(dev / "gpu_busy_percent")),
            "power_w": None if power is None else power / 1e6,
        })
    return cards


def rocm_cards() -> dict[int, dict]:
    now = time.time()
    if ROCM_CACHE["j"] is not None and now - ROCM_CACHE["ts"] < 3.0:
        return ROCM_CACHE["j"]
    found: dict[int, dict] = {}
    try:
        out = subprocess.run(
            [ROCM_SMI, "--showmeminfo", "vram", "--showtemp", "--showpower", "--showid", "--json"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode == 0:
            values = json.loads(out.stdout)
            if isinstance(values, dict):
                for key, vals in values.items():
                    if not isinstance(vals, dict):
                        continue
                    match = re.search(r"(\d+)", str(key))
                    if match is None:
                        continue
                    slot = found.setdefault(int(match.group(1)), {})
                    for name, value in vals.items():
                        lowered = str(name).lower()
                        if isinstance(value, str):
                            try:
                                value = float(value)
                            except ValueError:
                                continue
                        if not isinstance(value, (int, float)) or isinstance(value, bool):
                            continue
                        if "used" in lowered:
                            slot["vram_used"] = float(value)
                        elif "total" in lowered:
                            slot["vram_total"] = float(value)
                        elif "temp" in lowered and "temp_c" not in slot:
                            slot["temp_c"] = float(value)
                        elif "power" in lowered:
                            slot["power_w"] = float(value)
    except (subprocess.SubprocessError, OSError, ValueError, json.JSONDecodeError):
        found = {}
    ROCM_CACHE["j"] = found
    ROCM_CACHE["ts"] = now
    return found


def _host_only(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("[") and "]" in value:
        value = value[1:value.index("]")]
    elif value.count(":") == 1:
        value = value.split(":", 1)[0]
    return value.rstrip(".")


def _allowed_hosts(values) -> frozenset[str]:
    return frozenset(_host_only(str(value)) for value in values if str(value).strip())


def _is_loopback_host(value: str) -> bool:
    value = value.strip().lower()
    if value == "localhost":
        return True
    try:
        return ipaddress.ip_address(value.strip("[]")).is_loopback
    except ValueError:
        return False


def _split_host(value: str | None) -> tuple[str, int | None] | None:
    if not value:
        return None
    try:
        parsed = urlsplit("//" + value)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not host:
        return None
    return host.lower().rstrip("."), port


def _valid_api_key(value: str) -> bool:
    return bool(value) and value.isascii() and value.isprintable() and " " not in value


def _authorized(request: web.Request, expected: str) -> bool:
    authorization = request.headers.get("Authorization")
    bearer = None
    if authorization and authorization.isascii():
        parts = authorization.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1]:
            bearer = parts[1]
    x_api_key = request.headers.get("x-api-key")
    return bool(
        (bearer is not None and hmac.compare_digest(bearer, expected))
        or (x_api_key is not None and x_api_key.isascii() and hmac.compare_digest(x_api_key, expected))
    )


def _origin_allowed(request: web.Request) -> bool:
    origin = request.headers.get("Origin")
    fetch_site = request.headers.get("Sec-Fetch-Site", "").lower()
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and fetch_site not in {"", "same-origin", "none"}:
        return False
    if origin is None:
        return True
    if origin == "null":
        return False
    try:
        parsed = urlsplit(origin)
        origin_host = parsed.hostname
        origin_port = parsed.port
    except ValueError:
        return False
    request_host = _split_host(request.headers.get("Host"))
    if not origin_host or request_host is None or parsed.scheme != request.scheme:
        return False
    if origin_port is None:
        origin_port = 443 if parsed.scheme == "https" else 80
    request_port = request_host[1]
    if request_port is None:
        request_port = 443 if request.scheme == "https" else 80
    return origin_host.lower().rstrip(".") == request_host[0] and origin_port == request_port


def make_security_middleware(api_key: str | None, allowed_hosts: frozenset[str]):
    @web.middleware
    async def security_middleware(request: web.Request, handler):
        host = _split_host(request.headers.get("Host"))
        if host is None or host[0] not in allowed_hosts:
            return web.json_response({"error": {"message": "invalid Host header"}}, status=403)
        if not _origin_allowed(request):
            return web.json_response({"error": {"message": "cross-origin request rejected"}}, status=403)
        disabled_ui = request.path in {"/", "/web", "/api/monitor"} or request.path.startswith(("/web/", "/fonts/"))
        if not request.app["webui"] and disabled_ui:
            return web.json_response({"error": {"message": "webui disabled"}}, status=410)
        if api_key is not None and (request.path.startswith("/v1/") or request.path.startswith("/api/")):
            if not _authorized(request, api_key):
                return web.json_response(
                    {"error": {"message": "Invalid API key", "code": "invalid_api_key"}},
                    status=401,
                )
        return await handler(request)

    return security_middleware


def auth_headers(request: web.Request) -> dict[str, str]:
    headers = {}
    for name in ("Authorization", "x-api-key"):
        value = request.headers.get(name)
        if value is not None:
            headers[name] = value
    return headers


def _meta_cards(meta: dict | None) -> list[dict]:
    if not isinstance(meta, dict):
        return []
    raw = meta.get("gpu_cards", meta.get("cards", []))
    if isinstance(raw, list):
        return [dict(card) for card in raw if isinstance(card, dict)]
    gpu = meta.get("gpu")
    if isinstance(gpu, dict):
        return [dict(gpu)]
    return []


async def _fetch_meta(request: web.Request) -> dict | None:
    session: ClientSession = request.app["session"]
    try:
        async with session.get(
            request.app["upstream"] + "/v1/meta",
            headers=auth_headers(request),
        ) as response:
            if response.status != 200:
                return None
            value = await response.json(content_type=None)
            return value if isinstance(value, dict) else None
    except asyncio.CancelledError:
        raise
    except Exception:
        return None


async def build_monitor(request: web.Request) -> dict:
    cache = request.app["monitor_cache"]
    now = time.time()
    if cache["j"] is not None and now - cache["ts"] < 2.5:
        return cache["j"]
    meta = await _fetch_meta(request)
    cards = _meta_cards(meta)
    if request.app["enable_sysfs"]:
        cards = await asyncio.to_thread(sysfs_cards)
        if meta is not None:
            by_idx = {card.get("idx"): card for card in cards}
            for card in _meta_cards(meta):
                idx = card.get("idx")
                if idx in by_idx:
                    by_idx[idx].update(card)
                else:
                    cards.append(card)
    if request.app["enable_rocm_smi"]:
        extra = await asyncio.to_thread(rocm_cards)
        for card in cards:
            values = extra.get(card.get("idx"), {})
            card.update({key: value for key, value in values.items() if key != "name"})
    busy = bool(meta and isinstance(meta.get("inflight"), int) and meta["inflight"] > 0)
    busy = busy or any((card.get("mem_busy") or 0) >= 50 for card in cards)
    result = {
        "ok": meta is not None or bool(cards),
        "ts": now,
        "cards": cards,
        "busy": busy,
        "meta": meta,
    }
    cache["ts"] = now
    cache["j"] = result
    return result


async def read_limited_body(request: web.Request) -> bytes:
    if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_BODY_BYTES)
    raw = bytearray()
    try:
        async for chunk in request.content.iter_chunked(65536):
            if len(raw) + len(chunk) > MAX_BODY_BYTES:
                raise web.HTTPRequestEntityTooLarge(max_size=MAX_BODY_BYTES)
            raw.extend(chunk)
    except web.HTTPRequestEntityTooLarge:
        raise
    return bytes(raw)


async def read_json_request(request: web.Request) -> tuple[bytes, dict]:
    raw = await read_limited_body(request)
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise web.HTTPBadRequest(text="request body must be a UTF-8 JSON object") from exc
    if not isinstance(value, dict):
        raise web.HTTPBadRequest(text="request body must be a JSON object")
    if "stream" in value and not isinstance(value["stream"], bool):
        raise web.HTTPBadRequest(text="stream must be a boolean")
    return raw, value


async def _watch_disconnect(request: web.Request, upstream_response) -> None:
    transport = request.transport
    while transport is not None and not transport.is_closing():
        await asyncio.sleep(0.05)
    if transport is not None:
        upstream_response.close()


async def chat_completions(request: web.Request) -> web.StreamResponse:
    raw, payload = await read_json_request(request)
    stream = payload.get("stream", False)
    session: ClientSession = request.app["session"]
    headers = {"Content-Type": "application/json", **auth_headers(request)}
    response = None
    upstream_response = None
    watcher = None
    prepared = False
    try:
        async with session.post(
            request.app["upstream"] + "/v1/chat/completions",
            data=raw,
            headers=headers,
        ) as upstream:
            upstream_response = upstream
            if stream:
                watcher = asyncio.create_task(_watch_disconnect(request, upstream))
            content_type = upstream.headers.get("Content-Type", "application/json")
            if not stream:
                body = await upstream.read()
                return web.Response(
                    body=body,
                    status=upstream.status,
                    content_type=content_type.partition(";")[0].strip(),
                )
            response = web.StreamResponse(status=upstream.status, headers={
                "Content-Type": content_type,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            })
            await response.prepare(request)
            prepared = True
            while True:
                chunk = await upstream.content.read(8192)
                if not chunk:
                    break
                await response.write(chunk)
            await response.write_eof()
            return response
    except asyncio.CancelledError:
        raise
    except (ConnectionResetError, BrokenPipeError):
        raise
    except asyncio.TimeoutError as exc:
        if prepared:
            raise
        return web.json_response({"error": {"message": f"upstream timeout: {exc}"}}, status=504)
    except Exception as exc:
        if prepared:
            raise
        return web.json_response({"error": {"message": f"upstream shelf-server unreachable: {exc}"}}, status=502)
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        if upstream_response is not None:
            upstream_response.close()


async def proxy_get(request: web.Request, path: str) -> web.Response:
    session: ClientSession = request.app["session"]
    try:
        async with session.get(
            request.app["upstream"] + path,
            headers=auth_headers(request),
        ) as upstream:
            content_type = upstream.headers.get("Content-Type", "application/json")
            return web.Response(
                body=await upstream.read(),
                status=upstream.status,
                content_type=content_type.partition(";")[0].strip(),
            )
    except asyncio.CancelledError:
        raise
    except asyncio.TimeoutError as exc:
        return web.json_response({"error": {"message": f"upstream timeout: {exc}"}}, status=504)
    except Exception as exc:
        return web.json_response({"error": {"message": f"upstream shelf-server unreachable: {exc}"}}, status=502)


async def models(request: web.Request) -> web.Response:
    return await proxy_get(request, "/v1/models")


async def meta(request: web.Request) -> web.Response:
    return await proxy_get(request, "/v1/meta")


def resolve_static_file(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or "\x00" in name:
        raise web.HTTPNotFound(text=name)
    root = root.resolve()
    current = root
    try:
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise web.HTTPNotFound(text=name)
        target = current.resolve(strict=True)
    except web.HTTPNotFound:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise web.HTTPNotFound(text=name) from exc
    if not target.is_relative_to(root) or not target.is_file():
        raise web.HTTPNotFound(text=name)
    return target


async def static_file(request: web.Request) -> web.StreamResponse:
    if not request.app["webui"]:
        raise web.HTTPGone(text="webui disabled")
    target = resolve_static_file(WEB_DIR, request.match_info["path"])
    return web.FileResponse(target, headers={
        "Content-Type": CTYPES.get(target.suffix, "application/octet-stream"),
        "Cache-Control": "public, max-age=0",
    })


async def static_fonts(request: web.Request) -> web.StreamResponse:
    if not request.app["webui"]:
        raise web.HTTPGone(text="webui disabled")
    target = resolve_static_file(WEB_DIR / "fonts", request.match_info["path"])
    return web.FileResponse(target, headers={
        "Content-Type": CTYPES.get(target.suffix, "application/octet-stream"),
        "Cache-Control": "public, max-age=86400",
    })


async def index(request: web.Request) -> web.StreamResponse:
    if not request.app["webui"]:
        raise web.HTTPGone(text="webui disabled")
    return web.FileResponse(WEB_DIR / "index.html", headers={
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-cache",
    })


async def monitor(request: web.Request) -> web.StreamResponse:
    if not request.app["webui"]:
        raise web.HTTPGone(text="webui disabled")
    return web.json_response(await build_monitor(request))


async def healthz(request: web.Request) -> web.Response:
    return web.json_response({"ok": True})


async def session_ctx(app: web.Application):
    timeout = ClientTimeout(
        total=None,
        connect=app["connect_timeout"],
        sock_connect=app["connect_timeout"],
        sock_read=app["read_timeout"],
    )
    app["session"] = ClientSession(timeout=timeout)
    try:
        yield
    finally:
        await app["session"].close()


def create_app(
    *,
    upstream: str = UPSTREAM,
    webui: bool = True,
    api_key: str | None = None,
    allowed_hosts=None,
    enable_rocm_smi: bool = False,
    enable_sysfs: bool = False,
    connect_timeout: float = 10.0,
    read_timeout: float = 60.0,
) -> web.Application:
    if api_key is not None and not _valid_api_key(api_key):
        raise ValueError("API key must contain only visible ASCII characters without spaces")
    hosts = DEFAULT_ALLOWED_HOSTS if allowed_hosts is None else _allowed_hosts(allowed_hosts)
    app = web.Application(
        client_max_size=MAX_BODY_BYTES,
        middlewares=[make_security_middleware(api_key, hosts)],
    )
    app["upstream"] = upstream.rstrip("/")
    app["webui"] = webui
    app["api_key"] = api_key
    app["allowed_hosts"] = hosts
    app["enable_rocm_smi"] = enable_rocm_smi
    app["enable_sysfs"] = enable_sysfs
    app["connect_timeout"] = connect_timeout
    app["read_timeout"] = read_timeout
    app["monitor_cache"] = {"ts": 0.0, "j": None}
    app.cleanup_ctx.append(session_ctx)
    app.router.add_get("/", index)
    app.router.add_get(r"/web/{path:.+}", static_file)
    app.router.add_get(r"/fonts/{path:.+}", static_fonts)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/v1/meta", meta)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_get("/api/monitor", monitor)
    app.router.add_get("/healthz", healthz)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8132)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--upstream", default=UPSTREAM, help="shelf-server base URL")
    parser.add_argument("--api-key", default=os.environ.get("SHELF_API_KEY"))
    parser.add_argument("--allowed-host", action="append", default=[])
    parser.add_argument("--enable-rocm-smi", action="store_true")
    parser.add_argument("--enable-sysfs", action="store_true")
    parser.add_argument("--upstream-connect-timeout", type=float, default=10.0)
    parser.add_argument("--upstream-read-timeout", type=float, default=60.0)
    webui_group = parser.add_mutually_exclusive_group()
    webui_group.add_argument("--webui", dest="webui", action="store_true", default=True)
    webui_group.add_argument("--no-webui", dest="webui", action="store_false")
    args = parser.parse_args()
    if not _is_loopback_host(args.host) and not args.allowed_host:
        parser.error("non-loopback --host requires at least one --allowed-host")
    allowed_hosts = list(args.allowed_host)
    if _is_loopback_host(args.host):
        allowed_hosts = list(DEFAULT_ALLOWED_HOSTS) + allowed_hosts
    app = create_app(
        upstream=args.upstream,
        webui=args.webui,
        api_key=args.api_key,
        allowed_hosts=allowed_hosts,
        enable_rocm_smi=args.enable_rocm_smi,
        enable_sysfs=args.enable_sysfs,
        connect_timeout=args.upstream_connect_timeout,
        read_timeout=args.upstream_read_timeout,
    )
    web.run_app(app, host=args.host, port=args.port, print=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
