#!/usr/bin/env python3
"""Optional chat and monitor adapter for shelf-server."""
from __future__ import annotations

import argparse
import asyncio
import glob
import hmac
import io
import ipaddress
import json
import math
import os
import re
import stat
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, DummyCookieJar, web

WEB_DIR = Path(__file__).resolve().parent / "web"
ROCM_SMI = "/opt/rocm/bin/rocm-smi"
SYSFS_GLOB = "/sys/class/drm/card?"
UPSTREAM = "http://127.0.0.1:8000"
MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

UPSTREAM_KEY = web.AppKey("upstream", str)
WEBUI_KEY = web.AppKey("webui", bool)
ENABLE_ROCM_SMI_KEY = web.AppKey("enable_rocm_smi", bool)
ENABLE_SYSFS_KEY = web.AppKey("enable_sysfs", bool)
CONNECT_TIMEOUT_KEY = web.AppKey("connect_timeout", float)
READ_TIMEOUT_KEY = web.AppKey("read_timeout", float)
SESSION_KEY = web.AppKey("session", ClientSession)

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


def _allowed_hosts(values) -> frozenset[str]:
    hosts = set()
    for value in values:
        host = _split_host("[::1]" if value == "::1" else value)
        if host is None:
            raise ValueError("invalid allowed host")
        hosts.add(host[0])
    return frozenset(hosts)


def _is_loopback_host(value: str) -> bool:
    value = value.strip().lower()
    if value == "localhost":
        return True
    try:
        return ipaddress.ip_address(value.strip("[]")).is_loopback
    except ValueError:
        return False


def _split_host(value: str | None) -> tuple[str, int | None] | None:
    if not value or not re.fullmatch(r"(?:[a-zA-Z0-9._-]+|\[[a-fA-F0-9:.]+\])(?::[0-9]+)?", value):
        return None
    try:
        parsed = urlsplit("//" + value)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not host or host.startswith(".") or ".." in host:
        return None
    return host.lower(), port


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
    prefix = request.scheme + "://"
    if not origin.startswith(prefix):
        return False
    source = _split_host(origin[len(prefix):])
    target = _split_host(request.headers.get("Host"))
    if source is None or target is None:
        return False
    default = 443 if request.scheme == "https" else 80
    return source[0] == target[0] and (
        source[1] if source[1] is not None else default
    ) == (target[1] if target[1] is not None else default)


def make_security_middleware(api_key: str | None, allowed_hosts: frozenset[str]):
    @web.middleware
    async def security_middleware(request: web.Request, handler):
        for header in ("Host", "Origin", "Sec-Fetch-Site", "Authorization", "x-api-key"):
            if len(request.headers.getall(header, [])) > 1:
                raise web.HTTPBadRequest(text="duplicate header")
        host = _split_host(request.headers.get("Host"))
        if host is None or host[0] not in allowed_hosts:
            return web.json_response({"error": {"message": "invalid Host header"}}, status=403)
        if not _origin_allowed(request):
            return web.json_response({"error": {"message": "cross-origin request rejected"}}, status=403)
        disabled_ui = request.path in {"/", "/web", "/api/monitor"} or request.path.startswith(("/web/", "/fonts/"))
        if not request.app[WEBUI_KEY] and disabled_ui:
            return web.json_response({"error": {"message": "webui disabled"}}, status=410)
        if api_key is not None and (request.path.startswith("/v1/") or request.path.startswith("/api/")):
            if not _authorized(request, api_key):
                return web.json_response(
                    {"error": {"message": "Invalid API key", "code": "invalid_api_key"}},
                    status=401,
                )
        response = await handler(request)
        if not response.prepared:
            if request.path.startswith("/v1/"):
                response.headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
        return response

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
    raw = meta.get("gpu_cards", meta.get("cards"))
    if isinstance(raw, list):
        return [dict(card) for card in raw if isinstance(card, dict)]
    gpu = meta.get("gpu")
    if isinstance(gpu, dict):
        return [dict(gpu)]
    return []


async def _fetch_meta(request: web.Request) -> dict | None:
    session: ClientSession = request.app[SESSION_KEY]
    try:
        async with session.get(
            request.app[UPSTREAM_KEY] + "/v1/meta",
            allow_redirects=False,
            headers=auth_headers(request),
        ) as response:
            if response.status == 401:
                raise web.HTTPUnauthorized()
            if response.status == 403:
                raise web.HTTPForbidden()
            if response.status != 200:
                return None
            value = await response.json(content_type=None)
            return value if isinstance(value, dict) else None
    except web.HTTPException:
        raise
    except Exception:
        return None


async def build_monitor(request: web.Request) -> dict:
    meta = await _fetch_meta(request)
    cards = {}
    if request.app[ENABLE_SYSFS_KEY]:
        cards = {card["idx"]: card for card in await asyncio.to_thread(sysfs_cards)}
    if request.app[ENABLE_ROCM_SMI_KEY]:
        for idx, values in (await asyncio.to_thread(rocm_cards)).items():
            cards.setdefault(idx, {"idx": idx, "name": f"GPU {idx}"}).update(values)
    for position, card in enumerate(_meta_cards(meta)):
        idx = card.get("idx", position)
        if type(idx) is int:
            cards.setdefault(idx, {"idx": idx, "name": f"GPU {idx}"}).update(card)
    busy = bool(meta and isinstance(meta.get("inflight"), int) and meta["inflight"] > 0)
    return {
        "ok": meta is not None or bool(cards),
        "ts": time.time(),
        "cards": list(cards.values()),
        "busy": busy,
        "meta": meta,
    }


async def read_limited_body(request: web.Request) -> bytes:
    if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_BODY_BYTES, actual_size=request.content_length)
    raw = bytearray()
    async for chunk in request.content.iter_chunked(65536):
        size = len(raw) + len(chunk)
        if size > MAX_BODY_BYTES:
            raise web.HTTPRequestEntityTooLarge(max_size=MAX_BODY_BYTES, actual_size=size)
        raw.extend(chunk)
    return bytes(raw)


def _invalid_constant(value: str):
    raise ValueError(value)


async def read_json_request(request: web.Request) -> tuple[bytes, dict]:
    raw = await read_limited_body(request)
    try:
        value = json.loads(raw.decode("utf-8"), parse_constant=_invalid_constant)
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
    session: ClientSession = request.app[SESSION_KEY]
    headers = {"Content-Type": "application/json", **auth_headers(request)}
    response = None
    upstream_response = None
    watcher = None
    prepared = False
    try:
        async with session.post(
            request.app[UPSTREAM_KEY] + "/v1/chat/completions",
            allow_redirects=False,
            data=io.BytesIO(raw) if len(raw) > 1024 * 1024 else raw,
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
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'none'; sandbox",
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
    except asyncio.TimeoutError:
        if prepared:
            raise
        return web.json_response({"error": {"message": "upstream timeout"}}, status=504)
    except Exception:
        if prepared:
            raise
        return web.json_response({"error": {"message": "upstream shelf-server unreachable"}}, status=502)
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        if upstream_response is not None:
            upstream_response.close()


async def proxy_get(request: web.Request, path: str) -> web.Response:
    session: ClientSession = request.app[SESSION_KEY]
    try:
        async with session.get(
            request.app[UPSTREAM_KEY] + path,
            allow_redirects=False,
            headers=auth_headers(request),
        ) as upstream:
            content_type = upstream.headers.get("Content-Type", "application/json")
            return web.Response(
                headers={"Cache-Control": "no-store"},
                body=await upstream.read(),
                status=upstream.status,
                content_type=content_type.partition(";")[0].strip(),
            )
    except asyncio.CancelledError:
        raise
    except asyncio.TimeoutError:
        return web.json_response({"error": {"message": "upstream timeout"}}, status=504)
    except Exception:
        return web.json_response({"error": {"message": "upstream shelf-server unreachable"}}, status=502)


async def models(request: web.Request) -> web.Response:
    return await proxy_get(request, "/v1/models")


async def meta(request: web.Request) -> web.Response:
    return await proxy_get(request, "/v1/meta")


def resolve_static_file(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or "\x00" in name:
        raise web.HTTPNotFound(text=name)
    try:
        if root.is_symlink():
            raise web.HTTPNotFound()
        root = root.resolve(strict=True)
        current = root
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


def _static_response(name: str, cache_control: str) -> web.Response:
    target = resolve_static_file(WEB_DIR, name)
    parts = Path(name).parts
    try:
        directory = os.open(WEB_DIR, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = child
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise web.HTTPNotFound()
                body = source.read()
        finally:
            os.close(directory)
    except OSError as exc:
        raise web.HTTPNotFound() from exc
    return web.Response(body=body, headers={
        "Content-Type": CTYPES.get(target.suffix, "application/octet-stream"),
        "Cache-Control": cache_control,
    })


async def static_file(request: web.Request) -> web.Response:
    return await asyncio.to_thread(_static_response, request.match_info["path"], "public, max-age=0")


async def static_fonts(request: web.Request) -> web.Response:
    name = request.match_info["path"]
    if Path(name).is_absolute():
        raise web.HTTPNotFound()
    return await asyncio.to_thread(_static_response, "fonts/" + name, "public, max-age=86400")


async def index(request: web.Request) -> web.Response:
    return await asyncio.to_thread(_static_response, "index.html", "no-cache")


async def monitor(request: web.Request) -> web.StreamResponse:
    if not request.app[WEBUI_KEY]:
        raise web.HTTPGone(text="webui disabled")
    return web.json_response(await build_monitor(request), headers={"Cache-Control": "no-store"})


async def healthz(request: web.Request) -> web.Response:
    return web.json_response({"ok": True})


async def session_ctx(app: web.Application):
    timeout = ClientTimeout(
        total=None,
        connect=app[CONNECT_TIMEOUT_KEY],
        sock_connect=app[CONNECT_TIMEOUT_KEY],
        sock_read=app[READ_TIMEOUT_KEY],
    )
    app[SESSION_KEY] = ClientSession(timeout=timeout, cookie_jar=DummyCookieJar())
    try:
        yield
    finally:
        await app[SESSION_KEY].close()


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
    if any(not math.isfinite(value) or value <= 0 for value in (connect_timeout, read_timeout)):
        raise ValueError("timeouts must be positive and finite")
    hosts = DEFAULT_ALLOWED_HOSTS if allowed_hosts is None else _allowed_hosts(allowed_hosts)
    app = web.Application(
        client_max_size=MAX_BODY_BYTES,
        middlewares=[make_security_middleware(api_key, hosts)],
    )
    app[UPSTREAM_KEY] = upstream.rstrip("/")
    app[WEBUI_KEY] = webui
    app[ENABLE_ROCM_SMI_KEY] = enable_rocm_smi
    app[ENABLE_SYSFS_KEY] = enable_sysfs
    app[CONNECT_TIMEOUT_KEY] = connect_timeout
    app[READ_TIMEOUT_KEY] = read_timeout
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
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
