"""Private JSONL adapter for the SparkACEHarness local text-redaction page."""
from __future__ import annotations

import asyncio
from collections import Counter
from functools import lru_cache, partial
import json
import logging
import os
from pathlib import Path
import re
import sys
from threading import get_ident
from time import perf_counter_ns
from typing import TextIO
from urllib.parse import urlsplit

from privacy_inference.cli import harness_from_options
from privacy_inference.configuration import client_from_options, load_options
from privacy_inference.protocol import InferenceError, SpanAPIError

from .models import DetectionUnavailable, InvalidRequest

MAX_CHARS = {"harness": 10_000, "model_only": 2_000}
BACKENDS = {"local", "api"}
API_FAILURES = {"api_auth_failed", "api_invalid_output", "api_unavailable", "api_unsupported"}
NATIVE_ROOT = Path(__file__).resolve().parents[2] / "native"
REQUEST_FIELDS = {"requestId", "text", "format"}
REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
LINE_END = re.compile(r"\r\n|\r|\n")
UNESCAPED_PIPE = re.compile(r"\\.|(\|)")
CLOSING_FENCE = re.compile(r"(?:[ \t]*>[ \t]?)*[ \t]*(\x60{3,}|~{3,})[ \t]*")
INLINE_TEXT_ATTRIBUTES = {"href", "src", "title", "alt"}


@lru_cache(maxsize=1)
def _markdown_parser():
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])


def markdown_structure(text: str) -> tuple:
    """Compare parsed structure and source line endings while allowing content changes."""
    lines = LINE_END.split(text)

    def signature(token):
        if token.type == "text":
            return None
        coordinates = tuple(token.map) if token.map is not None else ()
        attributes = tuple(sorted(
            (name, value) for name, value in token.attrs.items()
            if name not in INLINE_TEXT_ATTRIBUTES
        ))
        markers = ()
        if token.type == "fence":
            closing = CLOSING_FENCE.fullmatch(lines[token.map[1] - 1])
            closing_marker = closing[1] if closing else ""
            markers = (token.info, closing_marker)
        if token.type == "tr_open" and token.map is not None:
            row = lines[token.map[0]].strip()
            pipes = [match.start() for match in UNESCAPED_PIPE.finditer(row) if match[1]]
            markers = (len(pipes), pipes[:1] == [0], pipes[-1:] == [len(row) - 1])
        children = tuple(part for child in token.children or () if (part := signature(child)) is not None)
        return token.type, token.tag, token.nesting, token.markup, token.hidden, coordinates, attributes, markers, children

    return tuple(LINE_END.findall(text)), tuple(signature(token) for token in _markdown_parser().parse(text))


def _asset(name: str, *, required: bool = True) -> Path | None:
    value = os.environ.get(f"SPARKACE_PRIVACY_{name}")
    if value:
        return Path(value).expanduser().resolve()
    if required:
        raise FileNotFoundError
    return None


def _first_complete_directory(candidates, files):
    for directory in candidates:
        if all((directory / name).is_file() for name in files):
            return directory
    raise FileNotFoundError


def _tokenizer_directory(base: Path, model_package: Path, assets_root: Path | None) -> Path:
    explicit = _asset("TOKENIZER_PATH", required=False)
    if explicit is not None:
        return _first_complete_directory((explicit,), ("tokenizer.json", "chat_template.jinja"))
    managed = (assets_root / "tokenizer",) if assets_root is not None else ()
    return _first_complete_directory(
        (model_package / "tokenizer", model_package, *managed,
         base.parent / "Spark-X2.6-1.7B", base.parent),
        ("tokenizer.json", "chat_template.jinja"),
    )


def _vulkan_available() -> bool:
    import ctypes

    try:
        ctypes.WinDLL("vulkan-1.dll")
    except OSError:
        return False
    return True


def _native_runtime(device: str, managed: Path | None = None) -> Path:
    roots = (managed, NATIVE_ROOT) if managed is not None else (NATIVE_ROOT,)
    explicit = _asset("RUNTIME", required=False)
    if sys.platform == "darwin":
        files = ("runtime-manifest.json", "libspark17_backbone.dylib", "libspark17_head.dylib")
        candidates = (explicit,) if explicit is not None else (root / "darwin-arm64" for root in roots)
        return _first_complete_directory(candidates, files)
    if sys.platform != "win32":
        raise FileNotFoundError
    files = ("runtime-manifest.json", "spark17_backbone.dll", "spark17_head.dll")
    if explicit is not None:
        return _first_complete_directory((explicit,), files)

    cpu = "win32-x64"
    vulkan = "win32-x64-vulkan"
    if device == "cpu":
        # A CPU-only profile can run without the driver dependency of the Vulkan DLL.
        try:
            return _first_complete_directory((root / cpu for root in roots), files)
        except FileNotFoundError:
            pass
    if device == "auto":
        profiles = (vulkan, cpu) if _vulkan_available() else (cpu,)
    else:
        profiles = (vulkan,) if _vulkan_available() else ()
    return _first_complete_directory((root / profile for root in roots for profile in profiles), files)


def _local_options():
    base = _asset("BASE_MODEL")
    model_package = _asset("MODEL_PACKAGE")
    if not base.is_file() or not (model_package / "manifest.json").is_file():
        raise FileNotFoundError
    assets_root = _asset("ASSETS_ROOT", required=False)
    tokenizer = _tokenizer_directory(base, model_package, assets_root)
    device = os.environ.get("SPARKACE_PRIVACY_DEVICE", "auto")
    runtime = _native_runtime(device, assets_root / "native" if assets_root is not None else None)
    return {
        "backend": "embedded", "engine": "llama_cpp", "device": device,
        "base_model_path": base, "model_package_path": model_package,
        "tokenizer_path": tokenizer, "native_runtime": runtime,
    }


def _api_options():
    base_url = os.environ.get("SPARKACE_PRIVACY_API_BASE_URL", "").strip()
    model = os.environ.get("SPARKACE_PRIVACY_API_MODEL", "").strip()
    if not base_url or not model:
        raise FileNotFoundError
    endpoint = urlsplit(base_url)
    if (endpoint.scheme not in ("http", "https") or not endpoint.hostname
            or endpoint.username is not None or endpoint.query or endpoint.fragment):
        raise ValueError("Invalid span API endpoint")
    return {
        "backend": "api", "base_url": base_url, "model": model,
        "api_key": os.environ.get("PRIVACY_GATEWAY_LOCAL_LLM_API_KEY", ""),
    }


def create_service(backend="local", pipeline="harness", *, progress=None):
    overrides = _local_options() if backend == "local" else _api_options()
    options = load_options(overrides={
        **overrides, "pipeline": pipeline, "max_request_chars": MAX_CHARS[pipeline],
    })
    construct = harness_from_options if pipeline == "harness" else client_from_options
    if backend == "api":
        protocol = os.environ.get("SPARKACE_PRIVACY_API_PROTOCOL", "chat_completions")
        if protocol == "chat_completions":
            from .web_chat import ChatCompletionsBackend

            return construct(options, span_backend=ChatCompletionsBackend(
                options["base_url"], options["model"], api_key=options["api_key"],
                timeout_seconds=options["timeout_seconds"],
            ))
        if protocol != "entities":
            raise SpanAPIError("api_unsupported")
    progress_options = {"progress": progress} if progress is not None else {}
    return construct(options, **progress_options)


class WebWorker:
    def __init__(self, factory=None, *, backend=None, pipeline=None):
        self._factory = factory
        self._backend = backend or os.environ.get("SPARKACE_PRIVACY_BACKEND", "local")
        self._pipeline = pipeline or os.environ.get("SPARKACE_PRIVACY_PIPELINE", "harness")
        self._service = None
        self._busy = False

    async def _redact(self, text: str, request_id: str):
        if self._pipeline == "model_only":
            body = await self._service.redact(text)
            count = len(body["mask_spans"])
            return body, {"sensitive": count} if count else {}
        response = await self._service.redact(
            text, tenant="default", request_id=request_id, amount_generalization=None,
        )
        counts = Counter(
            finding["label"] for finding in response.body["findings"]
            if finding["action"] == "mask"
        )
        return response.body, dict(sorted(counts.items()))

    async def close(self):
        service, self._service = self._service, None
        if service is not None:
            await service.close()

    async def handle(self, request, *, progress=None) -> dict:
        request_id = request.get("requestId") if isinstance(request, dict) else None
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            return {"requestId": None, "status": "invalid_input"}
        result = {"requestId": request_id}
        text = request.get("text")
        fmt = request.get("format")
        limit = MAX_CHARS.get(self._pipeline)
        if limit is None or self._backend not in BACKENDS:
            return dict(result, status="assets_missing")
        if (not REQUEST_FIELDS <= request.keys() or request.keys() - REQUEST_FIELDS - {"progress"}
                or type(request.get("progress", False)) is not bool or fmt not in ("txt", "md")
                or not isinstance(text, str) or not 1 <= len(text) <= limit or not text.strip()):
            return dict(result, status="invalid_input")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return dict(result, status="invalid_input")
        if self._busy:
            return dict(result, status="busy")

        self._busy = True
        starting = self._service is None
        try:
            if starting:
                if self._factory is None:
                    startup_progress = progress if self._backend == "local" else None
                    self._service = create_service(self._backend, self._pipeline, progress=startup_progress)
                else:
                    self._service = self._factory()
                if self._pipeline == "harness":
                    await self._service.start()
                elif self._backend == "local":
                    await self._service.backend.start()
                starting = False
            if progress is not None:
                progress("redact")
            body, counts = await self._redact(text, request_id)
            output = body["redacted_text"]
            if not isinstance(output, str):
                return dict(result, status="failed")
            if fmt == "md":
                # Harness reserves the input when allocating replacement keys. Only
                # generated keys need literal brackets to avoid Markdown autolinks.
                for token in body["replacement_map"]:
                    if token.startswith("<") and token.endswith(">"):
                        output = output.replace(token, f"＜{token[1:-1]}＞")
                if markdown_structure(text) != markdown_structure(output):
                    return dict(result, status="structure_changed")
            return dict(result, status="ok", text=output, counts=counts)
        except InvalidRequest:
            return dict(result, status="invalid_input")
        except FileNotFoundError:
            return dict(result, status="assets_missing")
        except TimeoutError:
            return dict(result, status="timeout")
        except DetectionUnavailable as exc:
            failures = [detail["code"] for detail in exc.details.get("failures", ())]
            safe_status = next((code for code in failures if code == "timeout" or code in API_FAILURES), "failed")
            return dict(result, status=safe_status)
        except SpanAPIError as exc:
            return dict(result, status=exc.code if exc.code in API_FAILURES else "failed")
        except InferenceError as exc:
            return dict(result, status="timeout" if str(exc) == "Model inference timed out" else "failed")
        except Exception:
            return dict(result, status="failed")
        finally:
            if starting:
                try:
                    await self.close()
                except Exception:
                    pass
            self._busy = False


async def serve_lines(source, destination: TextIO, worker: WebWorker):
    loop = asyncio.get_running_loop()
    writer_thread = get_ident()

    def write(packet):
        destination.write(json.dumps(packet, separators=(",", ":")) + "\n")
        destination.flush()

    def report_progress(stage, *, request_id, started):
        packet = {
            "requestId": request_id, "event": "progress", "stage": stage,
            "elapsedMs": (perf_counter_ns() - started) // 1_000_000,
        }
        if get_ident() == writer_thread:
            write(packet)
        else:
            loop.call_soon_threadsafe(write, packet)

    try:
        for line in source:
            try:
                request = json.loads(line)
            except (ValueError, RecursionError):
                request = None
            opted_in = isinstance(request, dict) and request.get("progress") is True
            if not opted_in:
                write(await worker.handle(request))
                continue

            started = perf_counter_ns()
            progress = partial(report_progress, request_id=request.get("requestId"), started=started)
            result = await worker.handle(request, progress=progress)
            result["elapsedMs"] = (perf_counter_ns() - started) // 1_000_000
            write(result)
    finally:
        await worker.close()


def main():
    # Keep child stderr private, including output from native libraries.
    logging.disable(logging.CRITICAL)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), sys.stderr.fileno())
    try:
        sys.stdin.reconfigure(encoding="utf-8")
        asyncio.run(serve_lines(sys.stdin, sys.stdout, WebWorker()))
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
