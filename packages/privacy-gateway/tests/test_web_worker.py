import asyncio
import io
from types import SimpleNamespace

import pytest

from privacy_gateway.models import DetectionUnavailable
from privacy_gateway.web_worker import WebWorker, markdown_structure, serve_lines


def request(text="秘密 😀", format="txt"):
    return {"requestId": "request-1", "format": format, "text": text}


class Stub:
    def __init__(self, result="masked", error=None):
        self.result = result
        self.error = error
        self.events = []

    async def start(self):
        self.events.append("start")

    async def redact(self, text, **options):
        self.events.append((len(text), options))
        if self.error:
            raise self.error
        return SimpleNamespace(body={
            "redacted_text": self.result,
            "replacement_map": {"masked": "secret original"},
            "model_text": "secret original",
            "findings": [
                {"label": "contact", "action": "mask"},
                {"label": "contact", "action": "mask"},
                {"label": "person", "action": "keep"},
            ],
        })

    async def close(self):
        self.events.append("close")


@pytest.mark.parametrize(("backend", "sizes"), [
    ("local", (1, 2000, 2001, 10000)),
    ("api", (1, 2000, 2001, 10000)),
])
def test_lifecycle_and_wire_only_returns_redacted_result(backend, sizes):
    service = Stub()

    async def run():
        worker = WebWorker(lambda: service, backend=backend)
        assert service.events == []
        for size in sizes:
            assert await worker.handle(request("😀" * size)) == {
                "requestId": "request-1", "status": "ok", "text": "masked", "counts": {"contact": 2},
            }
        await worker.close()

    asyncio.run(run())
    assert service.events == [
        "start", *((n, {"tenant": "default", "request_id": "request-1", "amount_generalization": None})
                   for n in sizes), "close",
    ]


@pytest.mark.parametrize("invalid", [
    None,
    request("😀" * 10001),
    request(""),
    request(format="html"),
    request(text=1),
    {**request(), "mapping": True},
    {**request(), "requestId": 123},
    request(text="\ud800"),
])
def test_invalid_input_does_not_initialize(invalid):
    worker = WebWorker(lambda: pytest.fail("invalid input started the model"))
    result = asyncio.run(worker.handle(invalid))
    assert result["status"] == "invalid_input"
    assert set(result) == {"requestId", "status"}


@pytest.mark.parametrize(("error", "status"), [
    (FileNotFoundError("secret path"), "assets_missing"),
    (TimeoutError("secret input"), "timeout"),
    (DetectionUnavailable("secret input", details={"failures": [{"code": "timeout"}]}), "timeout"),
    (RuntimeError("secret input or path"), "failed"),
])
def test_errors_do_not_expose_details(error, status):
    service = Stub(error=error)
    worker = WebWorker(lambda: service)
    assert asyncio.run(worker.handle(request())) == {"requestId": "request-1", "status": status}


def test_failed_start_closes_service_and_next_request_retries():
    failing, healthy = Stub(), Stub()

    async def fail_start():
        raise FileNotFoundError("missing local asset")

    failing.start = fail_start
    services = iter((failing, healthy))

    async def run():
        worker = WebWorker(lambda: next(services))
        assert (await worker.handle(request()))["status"] == "assets_missing"
        assert failing.events == ["close"]
        assert (await worker.handle(request()))["status"] == "ok"
        await worker.close()

    asyncio.run(run())


def test_busy_response_has_no_text():
    started, finish = asyncio.Event(), asyncio.Event()
    service = Stub()
    redact = service.redact

    async def delayed(*args, **kwargs):
        started.set()
        await finish.wait()
        return await redact(*args, **kwargs)

    service.redact = delayed

    async def run():
        worker = WebWorker(lambda: service)
        first = asyncio.create_task(worker.handle(request()))
        await started.wait()
        assert await worker.handle(request()) == {"requestId": "request-1", "status": "busy"}
        finish.set()
        await first
        await worker.close()

    asyncio.run(run())


def test_markdown_structure_preserves_table_links_and_marker_layout():
    original = (
        "# 张三\r\n\r\n- 张三\r\n  - a\r\n\r\n"
        "| 名字 | 备注 |\r\n|:---|---:|\r\n| 张三 \\| a ||\r\n\r\n"
        + chr(96) * 3 + "txt\r\n张三\r\n" + chr(96) * 3 + "\r\n\r\n"
        "[张三](https://example.com/张三)\r\n"
    )
    masked = original.replace("张三", "【姓名_1】")
    assert markdown_structure(original) == markdown_structure(masked)
    for damaged in (
        masked.replace("##", "#").replace("# 【姓名_1】", "【姓名_1】"),
        masked.replace("  - a", "- a"),
        masked.replace("|:---|---:|", "|:---|"),
        masked.replace("\\| a", "| a"),
        masked.replace("| 【姓名_1】 \\| a ||", "| 【姓名_1】 \\| a |"),
        masked.replace(chr(96) * 3 + "txt", "txt"),
        masked.replace("](https://", " https://"),
        masked.replace("\r\n", "\n"),
        masked.rstrip("\r\n"),
    ):
        assert markdown_structure(original) != markdown_structure(damaged), damaged


@pytest.mark.parametrize("fmt", ["md", "txt"])
def test_harness_tokens_remain_literal_in_markdown_only(fmt):
    from privacy_gateway.models import Finding, PlannedFinding
    from privacy_gateway.redaction import ReplacementRegistry, TextTransformer

    value = "13800138000"
    original = (
        "# 联系信息\r\n\r\n"
        "- 电话 13800138000\r\n\r\n"
        "[回拨](<tel:13800138000>)\r\n\r\n"
        + chr(96) * 3 + "text\r\n" + value + "\r\n" + chr(96) * 3 + "\r\n\r\n"
        "原有占位符：<CONTACT:1> 和 [帮助](<https://example.org/help>)\r\n"
    )

    class HarnessOutput(Stub):
        async def redact(self, text, **options):
            import re

            findings = [
                PlannedFinding(Finding("contact", *match.span(), ()), "mask", "high")
                for match in re.finditer(value, text)
            ]
            transformed = TextTransformer().transform(text, findings, ReplacementRegistry())
            return SimpleNamespace(body={
                "redacted_text": transformed.redacted_text,
                "replacement_map": transformed.replacement_map,
                "findings": [{"label": item.finding.label, "action": item.action} for item in findings],
            })

    result = asyncio.run(WebWorker(HarnessOutput).handle(request(original, fmt)))
    placeholder = "＜CONTACT:2＞" if fmt == "md" else "<CONTACT:2>"
    assert result == {
        "requestId": "request-1", "status": "ok",
        "text": original.replace(value, placeholder), "counts": {"contact": 3},
    }


def test_changed_markdown_structure_is_not_returned():
    worker = WebWorker(lambda: Stub("masked"))
    assert asyncio.run(worker.handle(request("# secret", "md"))) == {
        "requestId": "request-1", "status": "structure_changed",
    }


def test_wire_reports_invalid_json_and_closes_at_eof():
    service = Stub()
    destination = io.StringIO()
    asyncio.run(serve_lines(
        ["{", '{"requestId":"request-1","text":"secret","format":"txt"}'],
        destination,
        WebWorker(lambda: service),
    ))
    assert destination.getvalue().splitlines() == [
        '{"requestId":null,"status":"invalid_input"}',
        '{"requestId":"request-1","status":"ok","text":"masked","counts":{"contact":2}}',
    ]
    assert service.events[-1] == "close"


@pytest.mark.parametrize("pipeline", ["harness", "model_only"])
def test_api_pipeline_uses_rc6_span_contract_without_local_assets(monkeypatch, pipeline):
    import json
    import httpx
    from privacy_gateway import web_worker

    for name in ("BASE_MODEL", "MODEL_PACKAGE", "TOKENIZER_PATH", "RUNTIME"):
        monkeypatch.delenv(f"SPARKACE_PRIVACY_{name}", raising=False)
    monkeypatch.setenv("SPARKACE_PRIVACY_BACKEND", "api")
    monkeypatch.setenv("SPARKACE_PRIVACY_PIPELINE", pipeline)
    monkeypatch.setenv("SPARKACE_PRIVACY_API_PROTOCOL", "entities")
    monkeypatch.setenv("SPARKACE_PRIVACY_API_BASE_URL", "https://privacy.invalid/v1")
    monkeypatch.setenv("SPARKACE_PRIVACY_API_MODEL", "private-span-model")
    monkeypatch.setenv("PRIVACY_GATEWAY_LOCAL_LLM_API_KEY", "test-key")
    monkeypatch.setattr(web_worker, "_asset", lambda *a, **kw: pytest.fail("API looked for local assets"))

    async def fake_endpoint(http_request):
        assert str(http_request.url) == "https://privacy.invalid/v1/entities"
        assert http_request.headers["authorization"] == "Bearer test-key"
        payload = json.loads(http_request.content)
        assert set(payload) == {"text", "request_id"}
        start = payload["text"].index("13800138000")
        return httpx.Response(200, json={
            "request_id": payload["request_id"], "model": "private-span-model",
            "entities": [{"start": start, "end": start + 11, "text": "13800138000", "label": "contact"}],
        })

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(fake_endpoint)
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: real_client(*a, transport=transport, **kw))

    async def run():
        worker = WebWorker()
        try:
            result = await worker.handle(request("# 联系信息\r\n\r\n联系电话 13800138000。\r\n", "md"))
            assert (await worker.handle(request("😀" * 10001)))["status"] == "invalid_input"
        finally:
            await worker.close()
        return result

    token, category = ("CONTACT", "contact") if pipeline == "harness" else ("SENSITIVE", "sensitive")
    assert asyncio.run(run()) == {
        "requestId": "request-1", "status": "ok",
        "text": f"# 联系信息\r\n\r\n联系电话 ＜{token}:1＞。\r\n",
        "counts": {category: 1},
    }


def test_local_model_only_reuses_model_client_and_counts_merged_masks(monkeypatch, tmp_path):
    from privacy_gateway import web_worker
    from privacy_inference.client import ModelClient

    paths = {"BASE_MODEL": tmp_path / "test.gguf", "MODEL_PACKAGE": tmp_path / "model",
             "TOKENIZER_PATH": tmp_path / "tokenizer", "RUNTIME": tmp_path / "runtime"}
    monkeypatch.setattr(web_worker.sys, "platform", "win32")
    for key, path in paths.items():
        monkeypatch.setenv(f"SPARKACE_PRIVACY_{key}", str(path))
    for asset in (paths["BASE_MODEL"], paths["MODEL_PACKAGE"] / "manifest.json",
                  paths["TOKENIZER_PATH"] / "tokenizer.json", paths["TOKENIZER_PATH"] / "chat_template.jinja",
                  paths["RUNTIME"] / "runtime-manifest.json", paths["RUNTIME"] / "spark17_backbone.dll",
                  paths["RUNTIME"] / "spark17_head.dll"):
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.touch()
    monkeypatch.setenv("SPARKACE_PRIVACY_BACKEND", "local")
    monkeypatch.setenv("SPARKACE_PRIVACY_PIPELINE", "model_only")
    monkeypatch.setattr(web_worker, "harness_from_options", lambda options: pytest.fail("model_only loaded Harness"))
    events = []

    class TestBackend:
        async def start(self):
            events.append("start")

        async def predict_chunk(self, text):
            events.append("predict")
            return [{"start": 0, "end": 2, "text": "甲乙", "label": "person"}]

        async def close(self):
            events.append("close")

    def test_client(options):
        assert options["backend"] == "embedded"
        assert options["engine"] == "llama_cpp"
        assert options["pipeline"] == "model_only"
        assert options["max_request_chars"] == 2000
        assert options["base_model_path"] == str(paths["BASE_MODEL"])
        return ModelClient(TestBackend())

    monkeypatch.setattr(web_worker, "client_from_options", test_client, raising=False)

    async def run():
        worker = WebWorker()
        try:
            return await worker.handle(request("甲乙"))
        finally:
            await worker.close()

    assert asyncio.run(run()) == {"requestId": "request-1", "status": "ok",
                                  "text": "<SENSITIVE:1>", "counts": {"sensitive": 1}}
    assert events == ["start", "predict", "close"]


def test_api_missing_configuration_returns_status_without_constructing_service(monkeypatch):
    monkeypatch.setenv("SPARKACE_PRIVACY_BACKEND", "api")
    monkeypatch.delenv("SPARKACE_PRIVACY_API_BASE_URL", raising=False)
    monkeypatch.delenv("SPARKACE_PRIVACY_API_MODEL", raising=False)
    worker = WebWorker()
    assert asyncio.run(worker.handle(request())) == {"requestId": "request-1", "status": "assets_missing"}


def test_model_only_timeout_preserves_wire_status():
    from privacy_inference.protocol import InferenceError

    class DirectService:
        async def redact(self, text):
            raise InferenceError("Model inference timed out")

        async def close(self):
            pass

    worker = WebWorker(DirectService, backend="api", pipeline="model_only")
    assert asyncio.run(worker.handle(request())) == {"requestId": "request-1", "status": "timeout"}


@pytest.mark.parametrize("backend", ["local", "api"])
def test_model_only_limits_each_backend_before_startup(backend):
    worker = WebWorker(lambda: pytest.fail("oversize input started the model"), backend=backend, pipeline="model_only")
    result = asyncio.run(worker.handle(request("😀" * 2001)))
    assert result == {"requestId": "request-1", "status": "invalid_input"}


@pytest.mark.parametrize("candidate", [
    "assets_root", "package_tokenizer", "package_root", "gguf_named_sibling", "gguf_parent",
])
def test_tokenizer_discovery_requires_a_complete_pair(monkeypatch, tmp_path, candidate):
    from privacy_gateway import web_worker

    managed = tmp_path / "managed"
    package = tmp_path / "weights"
    directory = tmp_path / "base"
    base = directory / "base.gguf"
    choices = {
        "assets_root": managed / "tokenizer",
        "package_tokenizer": package / "tokenizer",
        "package_root": package,
        "gguf_named_sibling": directory / "Spark-X2.6-1.7B",
        "gguf_parent": directory,
    }
    monkeypatch.delenv("SPARKACE_PRIVACY_TOKENIZER_PATH", raising=False)
    monkeypatch.setenv("SPARKACE_PRIVACY_ASSETS_ROOT", str(managed))
    winner = choices[candidate]
    for location in choices.values():
        location.mkdir(parents=True, exist_ok=True)
        (location / "tokenizer.json").touch()
    (winner / "chat_template.jinja").touch()
    assert web_worker._tokenizer_directory(base, package, managed) == winner


def test_tokenizer_explicit_path_overrides_complete_managed_candidate(monkeypatch, tmp_path):
    from privacy_gateway import web_worker

    managed = tmp_path / "managed"
    supplied = tmp_path / "supplied"
    for directory in (managed / "tokenizer", supplied):
        directory.mkdir(parents=True)
        (directory / "tokenizer.json").touch()
        (directory / "chat_template.jinja").touch()
    monkeypatch.setenv("SPARKACE_PRIVACY_TOKENIZER_PATH", str(supplied))
    base = tmp_path / "local-base/model.gguf"
    package = tmp_path / "weights"
    assert web_worker._tokenizer_directory(base, package, managed) == supplied
    (supplied / "chat_template.jinja").unlink()
    with pytest.raises(FileNotFoundError):
        web_worker._tokenizer_directory(base, package, managed)


def test_packaged_tokenizer_precedes_shared_assets_but_explicit_wins(monkeypatch, tmp_path):
    from privacy_gateway import web_worker

    managed = tmp_path / "managed"
    package = tmp_path / "package"
    supplied = tmp_path / "supplied"
    base = tmp_path / "base/model.gguf"
    monkeypatch.delenv("SPARKACE_PRIVACY_TOKENIZER_PATH", raising=False)
    for directory in (managed / "tokenizer", package / "tokenizer", package, supplied):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "tokenizer.json").touch()
        (directory / "chat_template.jinja").touch()
    assert web_worker._tokenizer_directory(base, package, managed) == package / "tokenizer"
    (package / "tokenizer/chat_template.jinja").unlink()
    assert web_worker._tokenizer_directory(base, package, managed) == package
    monkeypatch.setenv("SPARKACE_PRIVACY_TOKENIZER_PATH", str(supplied))
    assert web_worker._tokenizer_directory(base, package, managed) == supplied


@pytest.mark.parametrize(("device", "vulkan_available", "expected"), [
    ("auto", True, "managed/win32-x64-vulkan"),
    ("auto", False, "bundled/win32-x64"),
    ("cpu", True, "bundled/win32-x64"),
    ("Vulkan0", True, "managed/win32-x64-vulkan"),
])
def test_windows_runtime_discovery_profiles(monkeypatch, tmp_path, device, vulkan_available, expected):
    from privacy_gateway import web_worker

    managed = tmp_path / "managed"
    bundled = tmp_path / "bundled"
    for profile in (managed / "win32-x64-vulkan", bundled / "win32-x64"):
        profile.mkdir(parents=True)
        for name in ("runtime-manifest.json", "spark17_backbone.dll", "spark17_head.dll"):
            (profile / name).touch()
    partial = managed / "win32-x64"
    partial.mkdir()
    # A manifest and one DLL alone must not suppress a complete CPU runtime.
    (partial / "runtime-manifest.json").touch()
    (partial / "spark17_backbone.dll").touch()
    monkeypatch.delenv("SPARKACE_PRIVACY_RUNTIME", raising=False)
    monkeypatch.setattr(web_worker.sys, "platform", "win32")
    monkeypatch.setattr(web_worker, "NATIVE_ROOT", bundled, raising=False)
    monkeypatch.setattr(web_worker, "_vulkan_available", lambda: vulkan_available, raising=False)

    assert web_worker._native_runtime(device, managed) == tmp_path / expected


def test_mac_runtime_and_explicit_path_precedence(monkeypatch, tmp_path):
    from privacy_gateway import web_worker

    managed = tmp_path / "managed"
    bundled = tmp_path / "bundled"
    explicit = tmp_path / "explicit"
    for profile in (managed / "darwin-arm64", bundled / "darwin-arm64", explicit):
        profile.mkdir(parents=True)
        for name in ("runtime-manifest.json", "libspark17_backbone.dylib", "libspark17_head.dylib"):
            (profile / name).touch()
    monkeypatch.delenv("SPARKACE_PRIVACY_RUNTIME", raising=False)
    monkeypatch.setattr(web_worker.sys, "platform", "darwin")
    monkeypatch.setattr(web_worker, "NATIVE_ROOT", bundled, raising=False)

    assert web_worker._native_runtime("auto", managed) == managed / "darwin-arm64"
    monkeypatch.setenv("SPARKACE_PRIVACY_RUNTIME", str(explicit))
    assert web_worker._native_runtime("auto", managed) == explicit
    (explicit / "runtime-manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        web_worker._native_runtime("auto", managed)


@pytest.fixture
def chat_options(monkeypatch):
    monkeypatch.setenv("SPARKACE_PRIVACY_BACKEND", "api")
    monkeypatch.delenv("SPARKACE_PRIVACY_API_PROTOCOL", raising=False)
    monkeypatch.setenv("SPARKACE_PRIVACY_API_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("SPARKACE_PRIVACY_API_MODEL", "chat-model")
    monkeypatch.setenv("PRIVACY_GATEWAY_LOCAL_LLM_API_KEY", "test-key")


@pytest.mark.parametrize("pipeline", ["harness", "model_only"])
def test_standard_chat_api_masks_original_markdown(chat_options, monkeypatch, pipeline):
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    original = "# 联络信息\r\n\r\n😀 联系方式为 13800138000。\r\n"
    telephone = "13800138000"
    seen = []

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], payload))
            # The exact value is unique. Incorrect model coordinates can be corrected locally.
            entities = [{"start": 0, "end": 4, "text": telephone, "label": "contact"}]
            output = {"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps(entities),
            }}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(output).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    monkeypatch.setenv("SPARKACE_PRIVACY_API_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    running = Thread(target=server.serve_forever, daemon=True)
    running.start()

    async def run():
        worker = WebWorker(pipeline=pipeline)
        try:
            return await worker.handle(request(original, "md"))
        finally:
            await worker.close()

    try:
        response = asyncio.run(run())
    finally:
        server.shutdown()
        server.server_close()
        running.join()

    token, label = ("CONTACT", "contact") if pipeline == "harness" else ("SENSITIVE", "sensitive")
    assert response == {"requestId": "request-1", "status": "ok", "counts": {label: 1},
                        "text": original.replace(telephone, f"＜{token}:1＞")}
    [(path, authorization, payload)] = seen
    assert path == "/v1/chat/completions" and authorization == "Bearer test-key"
    assert set(payload) == {"model", "messages"} and payload["model"] == "chat-model"
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    assert json.loads(payload["messages"][1]["content"]) == {"text": original}


@pytest.mark.parametrize("pipeline", ["harness", "model_only"])
@pytest.mark.parametrize(("upstream_status", "finish_reason", "content", "expected"), [
    (200, "stop", '[{"start":0,"end":2,"text":"张三","label":"person"}]', "api_invalid_output"),
    (200, "stop", '{"redacted_text":"rewritten"}', "api_invalid_output"),
    (200, "length", "[]", "api_invalid_output"),
    (401, "", "", "api_auth_failed"),
    (403, "", "", "api_auth_failed"),
    (404, "", "", "api_unsupported"),
    (503, "", "", "api_unavailable"),
])
def test_standard_chat_failures_do_not_return_text(
        chat_options, monkeypatch, pipeline, upstream_status, finish_reason, content, expected):
    import httpx

    def respond(request):
        return httpx.Response(upstream_status, json={"choices": [
            {"finish_reason": finish_reason, "message": {"content": content}},
        ]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **opts: real_client(
        transport=httpx.MockTransport(respond), **opts,
    ))

    async def run():
        worker = WebWorker(pipeline=pipeline)
        try:
            return await worker.handle(request("😀张三与张三。"))
        finally:
            await worker.close()

    assert asyncio.run(run()) == {"requestId": "request-1", "status": expected}


def test_progress_frames_track_threaded_start_and_warm_reuse(monkeypatch):
    import json
    import threading
    from privacy_gateway import web_worker

    owner = threading.get_ident()
    threads = []
    destination = io.StringIO()

    class StartedOnOwnerThread(Stub):
        async def start(self):
            def initialize():
                threads.append(threading.get_ident())
                for stage in ("verify_assets", "load_model", "warmup"):
                    on_stage(stage)
            await asyncio.to_thread(initialize)

        async def redact(self, text, **options):
            # Progress must already be visible while this stage runs.
            frames = [json.loads(line) for line in destination.getvalue().splitlines()]
            assert frames[-1]["stage"] == "redact"
            return await super().redact(text, **options)

    def service(backend, pipeline, *, progress=None):
        nonlocal on_stage
        on_stage = progress
        return StartedOnOwnerThread()

    on_stage = None
    monkeypatch.setattr(web_worker, "create_service", service)
    rows = [dict(request(), requestId=name, progress=True) for name in ("cold", "warm")]
    asyncio.run(serve_lines(map(json.dumps, rows), destination, WebWorker(backend="local")))
    packets = [json.loads(line) for line in destination.getvalue().splitlines()]
    assert threads and all(ident != owner for ident in threads)
    assert [packet.get("stage", packet.get("status")) for packet in packets] == [
        "verify_assets", "load_model", "warmup", "redact", "ok", "redact", "ok",
    ]
    for request_id in ("cold", "warm"):
        times = [pkt["elapsedMs"] for pkt in packets if pkt["requestId"] == request_id]
        assert all(type(t) is int and t >= 0 for t in times)
        assert times == sorted(times)
    for packet in packets:
        if packet.get("event") == "progress":
            assert packet.keys() == {"requestId", "event", "stage", "elapsedMs"}


def test_progress_finishes_on_error_and_jsonl_legacy_result_is_unchanged():
    import json

    destination = io.StringIO()
    rows = [dict(request(), requestId="failed", progress=True), dict(request(), requestId="legacy")]
    asyncio.run(serve_lines(
        map(json.dumps, rows), destination, WebWorker(lambda: Stub(error=TimeoutError()), backend="api"),
    ))
    progress, final, legacy = map(json.loads, destination.getvalue().splitlines())
    assert progress == {"requestId": "failed", "event": "progress", "stage": "redact",
                        "elapsedMs": progress["elapsedMs"]}
    assert final == {"requestId": "failed", "status": "timeout", "elapsedMs": final["elapsedMs"]}
    assert progress["elapsedMs"] <= final["elapsedMs"]
    assert legacy == {"requestId": "legacy", "status": "timeout"}
