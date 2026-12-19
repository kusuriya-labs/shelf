from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = ROOT / "src/apps/server/webui/shelf_ui_server.py"
JS_PATH = ROOT / "src/apps/server/webui/web/shelf-ui.js"
SPEC = importlib.util.spec_from_file_location("shelf_ui_server_under_test", SERVER_PATH)
ui = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ui)


@asynccontextmanager
async def running(app: web.Application):
    client = TestClient(TestServer(app, handler_cancellation=True))
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()


def wildcard_app(handler) -> web.Application:
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    return app


def upstream_url(client: TestClient) -> str:
    return str(client.server.make_url("/")).rstrip("/")


def test_static_containment_rejects_traversal_symlink_and_prefix_sibling(tmp_path):
    root = tmp_path / "web"
    root.mkdir()
    (root / "index.html").write_text("ok")
    sibling = tmp_path / "web_evil"
    sibling.mkdir()
    (sibling / "secret.txt").write_text("secret")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (root / "escape.txt").symlink_to(outside)
    (root / "inside.txt").write_text("inside")
    (root / "inside-link.txt").symlink_to(root / "inside.txt")

    assert ui.resolve_static_file(root, "index.html") == root / "index.html"
    for name in ("../web_evil/secret.txt", str(outside), "escape.txt", "inside-link.txt"):
        with pytest.raises(web.HTTPNotFound):
            ui.resolve_static_file(root, name)


async def exercise_no_webui():
    async with running(ui.create_app(webui=False, api_key="secret")) as client:
        for path in ("/", "/web/index.html", "/fonts/outfit-latin-wght.woff2", "/api/monitor"):
            response = await client.get(path)
            assert response.status == 410, path


def test_no_webui_disables_every_ui_route():
    asyncio.run(exercise_no_webui())


async def exercise_auth_forwarding():
    seen = []

    async def upstream_handler(request):
        seen.append((request.path, dict(request.headers)))
        if request.path == "/v1/meta":
            return web.json_response({"inflight": 0, "reasoning": {"reasoning_efforts": ["low", "high"]}})
        if request.path == "/v1/chat/completions":
            return web.json_response({"choices": [], "usage": {"completion_tokens": 1}})
        return web.json_response({"data": []})

    async with running(wildcard_app(upstream_handler)) as upstream:
        app = ui.create_app(upstream=upstream_url(upstream), api_key="secret")
        async with running(app) as client:
            for path in ("/v1/models", "/api/monitor"):
                response = await client.get(path)
                assert response.status == 401
            response = await client.get(
                "/v1/models",
                headers={"Authorization": "Bearer secret", "x-api-key": "secret"},
            )
            assert response.status == 200
            response = await client.post(
                "/v1/chat/completions",
                data=b'{"stream":false}',
                headers={"Content-Type": "application/json", "Authorization": "Bearer secret"},
            )
            assert response.status == 200
            response = await client.get("/api/monitor", headers={"x-api-key": "secret"})
            assert response.status == 200

    model_headers = next(headers for path, headers in seen if path == "/v1/models")
    assert model_headers["Authorization"] == "Bearer secret"
    assert model_headers["x-api-key"] == "secret"
    chat_headers = next(headers for path, headers in seen if path == "/v1/chat/completions")
    assert chat_headers["Authorization"] == "Bearer secret"


def test_auth_protects_monitor_and_forwards_credentials():
    asyncio.run(exercise_auth_forwarding())


async def exercise_host_and_origin():
    async with running(ui.create_app()) as client:
        response = await client.get("/healthz", headers={"Host": "evil.test"})
        assert response.status == 403
        response = await client.post(
            "/v1/chat/completions",
            data=b"{}",
            headers={"Origin": "http://evil.test"},
        )
        assert response.status == 403
        response = await client.post(
            "/v1/chat/completions",
            data=b"{}",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert response.status == 403

    async with running(ui.create_app(allowed_hosts=["ui.example.test"])) as client:
        response = await client.get("/healthz", headers={"Host": "ui.example.test"})
        assert response.status == 200
        response = await client.get("/healthz", headers={"Host": "evil.test"})
        assert response.status == 403


def test_host_origin_and_non_loopback_allowlist():
    asyncio.run(exercise_host_and_origin())


async def exercise_json_validation():
    async with running(ui.create_app()) as client:
        for body in (b"{", b"[]", b'"text"', b"null", b'{"stream":"yes"}'):
            response = await client.post(
                "/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            assert response.status == 400, body


def test_json_object_validation():
    asyncio.run(exercise_json_validation())


async def exercise_body_limits():
    async with running(ui.create_app()) as client:
        response = await client.post(
            "/v1/chat/completions",
            data=b"x" * (ui.MAX_BODY_BYTES + 1),
            headers={"Content-Type": "application/json"},
        )
        assert response.status == 413

    class Content:
        def __init__(self, chunks):
            self.chunks = chunks

        async def iter_chunked(self, size):
            for chunk in self.chunks:
                yield chunk

    class Request:
        content_length = None

        def __init__(self, chunks):
            self.content = Content(chunks)

    request = Request([b"x" * 65536 for _ in range(ui.MAX_BODY_BYTES // 65536 + 1)])
    with pytest.raises(web.HTTPRequestEntityTooLarge):
        await ui.read_limited_body(request)


def test_content_length_and_streaming_body_limits():
    asyncio.run(exercise_body_limits())


async def exercise_read_timeout():
    async def upstream_handler(request):
        await asyncio.sleep(0.2)
        return web.json_response({"data": []})

    async with running(wildcard_app(upstream_handler)) as upstream:
        app = ui.create_app(upstream=upstream_url(upstream), read_timeout=0.02)
        async with running(app) as client:
            response = await client.post(
                "/v1/chat/completions",
                data=b'{"stream":false}',
                headers={"Content-Type": "application/json"},
            )
            assert response.status == 504


def test_upstream_read_timeout():
    asyncio.run(exercise_read_timeout())


async def exercise_disconnect_cancellation():
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    completed = False

    async def upstream_handler(request):
        nonlocal completed
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n')
        started.set()
        try:
            await release.wait()
            await response.write(b'data: {"choices":[{"delta":{"content":"second"}}]}\n\n')
            await response.write_eof()
            completed = True
        finally:
            finished.set()
        return response

    async with running(wildcard_app(upstream_handler)) as upstream:
        app = ui.create_app(upstream=upstream_url(upstream))
        async with running(app) as client:
            response = await client.post(
                "/v1/chat/completions",
                data=b'{"stream":true}',
                headers={"Content-Type": "application/json"},
            )
            assert response.status == 200
            await asyncio.wait_for(started.wait(), 1)
            await response.content.read(8192)
            response.close()
            await asyncio.sleep(0.001)
            release.set()
            await asyncio.wait_for(finished.wait(), 2)
            assert not completed


def test_client_disconnect_cancels_upstream_generation():
    asyncio.run(exercise_disconnect_cancellation())


async def exercise_monitor_meta_only(monkeypatch):
    def forbidden():
        raise AssertionError("external GPU command or sysfs access was used")

    monkeypatch.setattr(ui, "rocm_cards", forbidden)
    monkeypatch.setattr(ui, "sysfs_cards", forbidden)
    meta_calls = []

    async def upstream_handler(request):
        meta_calls.append(request.path)
        return web.json_response({
            "inflight": 1,
            "gpu_cards": [{"idx": 0, "name": "meta-gpu", "mem_busy": 75}],
        })

    async with running(wildcard_app(upstream_handler)) as upstream:
        app = ui.create_app(upstream=upstream_url(upstream))
        async with running(app) as client:
            response = await client.get("/api/monitor")
            assert response.status == 200
            value = await response.json()
            assert value["ok"] is True
            assert value["busy"] is True
            assert value["cards"][0]["name"] == "meta-gpu"
            assert meta_calls == ["/v1/meta"]


def test_monitor_defaults_to_meta_without_external_commands(monkeypatch):
    asyncio.run(exercise_monitor_meta_only(monkeypatch))


def test_defaults_and_documentation_link():
    app = ui.create_app()
    assert app["upstream"] == "http://127.0.0.1:8000"
    assert app["connect_timeout"] == 10.0
    assert app["read_timeout"] == 60.0
    assert app["enable_rocm_smi"] is False
    assert app["enable_sysfs"] is False
    document = ROOT / "docs/user/server.md"
    link = "../../src/apps/server/webui/README.md"
    assert f"[webui/README.md]({link})" in document.read_text()
    assert (document.parent / link).resolve().is_file()


def test_ui_state_race_and_monitor_dom_guards():
    source = JS_PATH.read_text()
    assert "function newChat() {\n  cancelBusy();" in source
    assert "function deleteChat(id) {\n  cancelBusy();" in source
    assert "if (busy === state)" in source
    monitor_source = source.split("function makeMetricTile", 1)[1].split("async function monitorTick", 1)[0]
    assert "innerHTML" not in monitor_source
    assert "textContent" in monitor_source
    html = (ROOT / "src/apps/server/webui/web/index.html").read_text()
    assert 'id="s-seed" type="number" min=' not in html
    assert "何も外に出ません" not in html


def run_ui_javascript():
    script = r"""
const assert = require("assert");
const ui = require(process.env.UI_JS);
const events = [];
const parser = ui.createSseParser((data) => events.push(data));
const source = ":comment\r\nevent: message\r\ndata: {\"text\":\"😀\",\r\ndata: \"n\":1}\r\n\r\ndata: {\"last\":true}";
const encoded = new TextEncoder().encode(source);
for (const byte of encoded) parser.push(Uint8Array.of(byte));
parser.flush();
assert.strictEqual(events.length, 2);
assert.strictEqual(events[0], "{\"text\":\"😀\",\n\"n\":1}");
assert.strictEqual(events[1], "{\"last\":true}");

const base = {temp: 1, topp: 1, topk: 64, thinking: "high", max: null, seed: 0};
const zero = ui.buildRequestBody("model", [], base);
assert.strictEqual(zero.seed, 0);
assert.strictEqual(JSON.parse(ui.serializeRequestBody(zero)).seed, 0);
const negative = ui.buildRequestBody("model", [], Object.assign({}, base, {seed: -42}));
assert.strictEqual(JSON.parse(ui.serializeRequestBody(negative)).seed, -42);
const minimumText = "-9223372036854775808";
const minimum = ui.serializeRequestBody(ui.buildRequestBody("model", [], Object.assign({}, base, {seed: minimumText})));
assert(minimum.includes('"seed":-9223372036854775808'));
assert.strictEqual(ui.validSeed(minimumText), true);
assert.strictEqual(ui.validSeed("9223372036854775808"), false);
assert.deepStrictEqual(ui.reasoningEffortsFromMeta({reasoning: {reasoning_efforts: ["minimal", "high"]}}), ["minimal", "high"]);
assert.strictEqual(ui.reasoningEffortsFromMeta({reasoning: {reasoning_efforts: []}}), null);

const state = {id: "request", usageTokens: null, estimatedTokens: 0, chars: 0, firstAt: null, lastAt: null, liveEl: null, speed: null};
const assistant = {text: "", thinking: ""};
ui.consumeSseData(JSON.stringify({choices: [{delta: {content: "abcd"}}]}), assistant, state);
ui.consumeSseData(JSON.stringify({usage: {completion_tokens: 9}, choices: []}), assistant, state);
assert.strictEqual(state.estimatedTokens, 1);
assert.strictEqual(ui.requestSpeed(state).tokens, 9);
assert.strictEqual(ui.requestSpeed(state).est, false);

class FakeElement {
  constructor(tag) { this.tag = tag; this.children = []; this.textContent = ""; this.dataset = {}; }
  append(...children) { this.children.push(...children); }
  setAttribute(name, value) { this[name] = value; }
}
global.document = {createElement: (tag) => new FakeElement(tag)};
const payload = '<img src=x onerror="globalThis.__xss=1">';
const tile = ui.makeMetricTile("GPU", [[payload, payload]], payload);
assert.strictEqual(globalThis.__xss, undefined);
assert.strictEqual(tile.innerHTML, undefined);
const texts = [];
function walk(value) {
  if (typeof value.textContent === "string" && value.textContent) texts.push(value.textContent);
  for (const child of value.children || []) walk(child);
}
walk(tile);
assert(texts.includes(payload));
"""
    environment = dict(os.environ, UI_JS=str(JS_PATH))
    result = subprocess.run(
        ["node", "-e", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_sse_seed_speed_and_xss_cpu_tests():
    run_ui_javascript()
