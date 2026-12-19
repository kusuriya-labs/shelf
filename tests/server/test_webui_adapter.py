from __future__ import annotations

import asyncio
import importlib.util
import io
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
    for name in ("../web_evil/secret.txt", str(outside), "escape.txt", "inside-link.txt", "a\x00b", "dir/../index.html"):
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
    meta_headers = next(headers for path, headers in seen if path == "/v1/meta")
    assert meta_headers["x-api-key"] == "secret"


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
        for body in (b"{", b"[]", b'"text"', b"null", b'{"stream":"yes"}', b'{"n":NaN}', b'{"n":Infinity}', b"\xff"):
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
            data=io.BytesIO(b"x" * (ui.MAX_BODY_BYTES + 1)),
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
    assert app[ui.UPSTREAM_KEY] == "http://127.0.0.1:8000"
    assert app[ui.CONNECT_TIMEOUT_KEY] == 10.0
    assert app[ui.READ_TIMEOUT_KEY] == 60.0
    assert app[ui.ENABLE_ROCM_SMI_KEY] is False
    assert app[ui.ENABLE_SYSFS_KEY] is False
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
    assert "innerHTML" not in source
    assert "textContent" in monitor_source
    html = (ROOT / "src/apps/server/webui/web/index.html").read_text()
    assert 'id="s-seed" type="text"' in html
    assert 'id="sidebar" data-open="false" aria-label' in html
    assert "sidebar.hidden" not in source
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
const mixed = [];
const other = ui.createSseParser((data) => mixed.push(data));
for (const byte of new TextEncoder().encode("data: a\r\n\r\ndata: b\r\ndata: c\r\rdata: d\n\n")) other.push(Uint8Array.of(byte));
other.flush();
assert.deepStrictEqual(mixed, ["a", "b\nc", "d"]);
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

assert.deepStrictEqual(ui.reasoningEffortsFromMeta({reasoning: {enabled: false, reasoning_efforts: []}}), []);
assert(!("reasoning_effort" in ui.buildRequestBody("model", [], {...base, thinking: null})));
assert(ui.serializeRequestBody(ui.buildRequestBody("model", [], {...base, seed: "09223372036854775807"})).includes('"seed":9223372036854775807'));
const state = {id: "request", usageTokens: null, estimatedTokens: 0, chars: 0, firstAt: null, lastAt: null, liveEl: null, speed: null};
const assistant = {text: "", thinking: ""};
ui.consumeSseData(JSON.stringify({choices: [{delta: {content: "abcd"}}]}), assistant, state);
ui.consumeSseData(JSON.stringify({usage: {completion_tokens: 9}, choices: []}), assistant, state);
assert.strictEqual(state.estimatedTokens, 1);
assert.strictEqual(ui.requestSpeed(state).tokens, 9);
assert.strictEqual(ui.requestSpeed(state).est, false);
const second = {...state, id: "other", usageTokens: null, chars: 0};
ui.consumeSseData(JSON.stringify({choices: [{delta: {content: "12345678"}}]}), assistant, second);
assert.strictEqual(ui.requestSpeed(second).tokens, 2);
assert.strictEqual(ui.requestSpeed(second).est, true);
assert.strictEqual(ui.requestSpeed(state).tokens, 9);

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


def test_static_routes_and_symlink_swap(tmp_path, monkeypatch):
    root = tmp_path / "web"
    root.mkdir()
    other = tmp_path / "web_evil"
    other.mkdir()
    (other / "file").write_text("secret")
    (root / "index.html").symlink_to(other / "file")
    (root / "fonts").symlink_to(other, target_is_directory=True)
    (root / "app.js").write_text("safe")
    (root / "app.js.gz").symlink_to(other / "file")
    monkeypatch.setattr(ui, "WEB_DIR", root)

    async def exercise():
        async with running(ui.create_app()) as client:
            for path in ("/", "/web/index.html", "/fonts/file", "/web/fonts/file", "/web/%2Fetc%2Fpasswd"):
                assert (await client.get(path)).status == 404, path
            response = await client.get("/web/app.js", headers={"Accept-Encoding": "gzip"})
            assert await response.text() == "safe"
            resolve = ui.resolve_static_file

            def swap(directory, name):
                path = resolve(directory, name)
                path.unlink()
                path.symlink_to(other / "file")
                return path

            monkeypatch.setattr(ui, "resolve_static_file", swap)
            assert (await client.get("/web/app.js")).status == 404

    asyncio.run(exercise())


def test_cli_defaults_and_explicit_gpu_opt_in(monkeypatch):
    calls = []
    monkeypatch.delenv("SHELF_API_KEY", raising=False)
    monkeypatch.setattr(web, "run_app", lambda app, **options: calls.append((app, options)))
    monkeypatch.setattr(sys, "argv", ["shelf_ui_server.py"])
    ui.main()
    app, options = calls.pop()
    assert options["host"] == "127.0.0.1" and options["handler_cancellation"] is True
    assert not app[ui.ENABLE_ROCM_SMI_KEY] and not app[ui.ENABLE_SYSFS_KEY]
    for args in (["--host", "0.0.0.0"], ["--enable-rocm"]):
        monkeypatch.setattr(sys, "argv", ["shelf_ui_server.py", *args])
        with pytest.raises(SystemExit, match="2"):
            ui.main()
    for key in ("", "a b", "改行", "abc\n"):
        with pytest.raises(ValueError):
            ui.create_app(api_key=key)
    for timeout in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            ui.create_app(read_timeout=timeout)


def test_invalid_authority_and_credentials():
    async def exercise():
        async with running(ui.create_app(api_key="secret")) as client:
            for headers in (
                {"Host": "user@localhost"}, {"Host": "localhost/path"}, {"Host": "localhost:65536"},
                {"Host": "localhost", "Origin": "http://localhost:81"},
                {"Host": "localhost", "Origin": "http://user@localhost"},
                {"Host": "localhost", "Origin": "http://localhost/path"},
                {"Origin": "null"}, {"Origin": "https://localhost"},
            ):
                assert (await client.get("/healthz", headers=headers)).status == 403, headers
            assert (await client.get("/healthz", headers={"Host": "[::1]:80", "Origin": "http://[::1]"})).status == 200
            assert (await client.get("/healthz", headers=[("Origin", "null"), ("Origin", "null")])).status == 400
            for path in ("/v1/models", "/v1/meta", "/api/monitor"):
                assert (await client.get(path, headers={"x-api-key": "wrong"})).status == 401
            assert (await client.post("/v1/chat/completions", json={})).status == 401

    asyncio.run(exercise())


def test_monitor_isolation_no_fallback_or_redirect(monkeypatch):
    accesses = []

    def forbidden(*args, **kwargs):
        accesses.append(args)
        raise AssertionError("unexpected GPU access")

    monkeypatch.setattr(ui.subprocess, "run", forbidden)
    monkeypatch.setattr(ui.glob, "glob", forbidden)
    monkeypatch.setattr(ui, "_read", forbidden)
    seen = []

    async def upstream_handler(request):
        key = request.headers.get("x-api-key")
        seen.append((request.path, key, request.headers.get("Cookie"), request.headers.get("Origin")))
        if key == "redirect":
            raise web.HTTPTemporaryRedirect(location="/other")
        if key == "missing":
            return web.Response(status=503)
        if key == "valid":
            return web.json_response({"gpu": {"name": "private"}})
        return web.Response(status=401)

    async def exercise():
        async with running(wildcard_app(upstream_handler)) as upstream:
            async with running(ui.create_app(upstream=upstream_url(upstream))) as client:
                headers = {"x-api-key": "valid", "Cookie": "session=ignored", "Origin": upstream_url(client)}
                response = await client.get("/api/monitor", headers=headers)
                assert (await response.json())["cards"][0]["name"] == "private"
                assert response.headers["Cache-Control"] == "no-store"
                assert (await client.get("/api/monitor")).status == 401
                for key in ("missing", "redirect"):
                    response = await client.get("/api/monitor", headers={"x-api-key": key})
                    assert (await response.json())["ok"] is False
                headers = {"x-api-key": "redirect"}
                assert (await client.get("/v1/meta", headers=headers)).status == 307
                assert (await client.post("/v1/chat/completions", headers=headers, json={})).status == 307

    asyncio.run(exercise())
    assert not accesses
    assert len(seen) == 6
    assert all(path != "/other" and cookie is None and origin is None for path, _, cookie, origin in seen)


def test_monitor_opt_in_sources_are_independent(monkeypatch):
    calls = []

    def fake_smi():
        calls.append("smi")
        return {0: {"temp_c": 45}}

    def fake_sysfs():
        calls.append("sysfs")
        return [{"idx": 0, "gpu_busy": 30}]

    monkeypatch.setattr(ui, "rocm_cards", fake_smi)
    monkeypatch.setattr(ui, "sysfs_cards", fake_sysfs)

    async def upstream_handler(request):
        return web.json_response({})

    async def exercise():
        async with running(wildcard_app(upstream_handler)) as upstream:
            for flag, metric in (("enable_rocm_smi", "temp_c"), ("enable_sysfs", "gpu_busy")):
                async with running(ui.create_app(upstream=upstream_url(upstream), **{flag: True})) as client:
                    assert (await (await client.get("/api/monitor")).json())["cards"][0][metric] > 0

    asyncio.run(exercise())
    assert calls == ["smi", "sysfs"]


@pytest.mark.parametrize("stream", [True, False])
def test_disconnect_before_upstream_headers(stream):
    async def exercise():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def handler(request):
            await request.read()
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async with running(wildcard_app(handler)) as upstream:
            async with running(ui.create_app(upstream=upstream_url(upstream))) as client:
                task = asyncio.create_task(client.post("/v1/chat/completions", json={"stream": stream}))
                await asyncio.wait_for(started.wait(), 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                await asyncio.wait_for(cancelled.wait(), 3)

    asyncio.run(exercise())


def test_chat_request_abort_history_and_storage_fallback():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const source = fs.readFileSync(process.env.UI_JS, "utf8");
const {createChatStore} = require(path.join(path.dirname(process.env.UI_JS), "chatstore.js"));
const requests = [];
const elements = {};
const context = vm.createContext({
  document: {getElementById: id => elements[id] ||= {}},
  AbortController, Headers,
  fetch: (url, options) => new Promise((resolve, reject) => {
    requests.push(options);
    options.signal.addEventListener("abort", () => reject(options.signal.reason));
  }),
});
vm.runInContext(source, context);
const run = code => vm.runInContext(code, context);
(async () => {
  let problem;
  Object.defineProperty(globalThis, "indexedDB", {get() { throw new Error("blocked"); }});
  const store = createChatStore({onProblem: kind => { problem = kind; }});
  assert.equal(await store.start(), false);
  assert.equal(problem, "memory");
  assert.deepEqual(await store.all(), []);
  run("renderChat = renderSidebar = drawSampling = () => {}; newChat();");
  run('applyReasoningMeta({reasoning: {reasoning_efforts: ["minimal", "medium"], default_reasoning_effort: "medium"}})');
  run('chat.messages.push({role:"user", text:"hello"}); uiApiKey = "example";');
  const first = run("generateReply()");
  const firstBody = JSON.parse(requests[0].body);
  assert.deepEqual(firstBody.messages, [{role:"user", content:"hello"}]);
  assert.equal(firstBody.reasoning_effort, "medium");
  assert.equal(requests[0].headers.get("Authorization"), "Bearer example");
  assert(!requests[0].body.includes("example"));
  run("newChat()");
  assert(requests[0].signal.aborted);
  run('applyReasoningMeta({reasoning:{enabled:false}}); chat.messages.push({role:"user", text:"second"})');
  const second = run("generateReply()");
  assert(!("reasoning_effort" in JSON.parse(requests[1].body)));
  await first;
  assert.equal(run("busy.ctrl.signal"), requests[1].signal);
  run("deleteChat(chatId)");
  assert(requests[1].signal.aborted);
  await second;
  assert.equal(run("busy"), null);
  assert.equal(run("chats.length"), 1);
  assert.equal(run("chat.messages.length"), 1);
  assert.equal(run("speedByChat.size"), 0);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
    subprocess.run(["node", "-e", script], env=dict(os.environ, UI_JS=str(JS_PATH)), timeout=30, check=True)


def test_chunked_limit_and_exact_boundary():
    async def upstream_handler(request):
        received = 0
        async for chunk in request.content.iter_chunked(65536):
            received += len(chunk)
        return web.json_response({"bytes": received})

    async def chunks(extra):
        yield b"{}" + b" " * (65536 - 2)
        for _ in range(ui.MAX_BODY_BYTES // 65536 - 1):
            yield b" " * 65536
        if extra:
            yield b" "

    async def exercise():
        async with running(wildcard_app(upstream_handler)) as upstream:
            async with running(ui.create_app(upstream=upstream_url(upstream))) as client:
                response = await client.post("/v1/chat/completions", data=chunks(False))
                assert (await response.json())["bytes"] == 16 * 1024 * 1024
                response = await client.post("/v1/chat/completions", data=chunks(True))
                assert response.status == 413

    asyncio.run(exercise())


def test_no_webui_keeps_api_and_handles_unreachable_upstream():
    async def handler(request):
        return web.json_response({"path": request.path})

    async def exercise():
        async with running(wildcard_app(handler)) as upstream:
            url = upstream_url(upstream)
            async with running(ui.create_app(webui=False, upstream=url)) as client:
                for path in ("/healthz", "/v1/models", "/v1/meta"):
                    assert (await client.get(path)).status == 200
                assert (await client.post("/v1/chat/completions", json={})).status == 200
        async with running(ui.create_app(upstream=url)) as client:
            assert (await client.get("/v1/meta")).status == 502
            assert (await client.post("/v1/chat/completions", json={})).status == 502
            assert (await (await client.get("/api/monitor")).json())["ok"] is False

    asyncio.run(exercise())
