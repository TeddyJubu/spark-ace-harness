from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from collections.abc import Iterable
from typing import Any, Literal

import httpx

from ..config import DEFAULT_CHUNK_OVERLAP_CHARS, DEFAULT_MAX_CHUNK_CHARS
from ..models import DetectionContext, DetectionUnavailable, Evidence, Finding
from ..prompts import DEFAULT_SYSTEM_PROMPT
from ..taxonomy import GENERIC_ORGANIZATION_VALUES, SENSITIVE_LABELS

DEFAULT_LABELS = SENSITIVE_LABELS


SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT

# Explicit compatibility mode keeps the training entity definitions and replaces
# only its output instructions, so it cannot ask for both a JSON array and object.
_FINDINGS_SYSTEM_PROMPT = SYSTEM_PROMPT.partition("\n输出要求：")[0] + """
输出要求：

只返回 JSON 对象，findings 为数组，每项仅包含 text、label 和 0 到 1 的 confidence。
text 必须逐字复制当前正文中的完整连续实体，label 使用上述英文类别名。
相同的 text 和 label 组合按首次符合规则的位置排序并去重。
没有符合条件的实体时返回 {"findings":[]}。
"""


def _extract_json(content: str) -> dict[str, Any]:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise TypeError("Local detector response must be an object")
    return parsed


_PLACEHOLDER = re.compile(r"<[^<>\n]+:\d+>|\[\[PG_[^\n]*?\]\]|\{MASKED_[^{}\n]+\}")
_ASCII_WORD = re.compile(r"[A-Za-z0-9_]")
_GENERIC_ORGANIZATIONS = GENERIC_ORGANIZATION_VALUES
_PERSON_EXCLUDED_SUFFIXES = (
    "公司", "集团", "银行", "证券", "基金", "保险", "科技", "技术", "股份",
    "医药", "医院", "学校", "大学", "政府", "委员会", "中心", "研究院",
)


def _recover_literal_offsets(
    text: str, value: str, *, allow_single_character: bool = False,
) -> list[tuple[int, int]]:
    """Locate every literal occurrence without accepting token substrings or masks."""
    if len(value.strip()) < (1 if allow_single_character else 2):
        return []
    placeholder_spans = [match.span() for match in _PLACEHOLDER.finditer(text)]
    spans = []
    for match in re.finditer(re.escape(value), text):
        start, end = match.span()
        if any(start < mask_end and end > mask_start for mask_start, mask_end in placeholder_spans):
            continue
        if (
            _ASCII_WORD.fullmatch(value[0])
            and start > 0
            and _ASCII_WORD.fullmatch(text[start - 1])
        ) or (
            _ASCII_WORD.fullmatch(value[-1])
            and end < len(text)
            and _ASCII_WORD.fullmatch(text[end])
        ):
            continue
        spans.append((start, end))
    return spans


def _is_embedded_person_initial(text: str, value: str, start: int, end: int) -> bool:
    return (
        len(value) == 1
        and value.isascii()
        and value.isalpha()
        and (
            (start > 0 and text[start - 1].isalnum())
            or (end < len(text) and text[end].isalnum())
        )
    )


def _valid_coarse_value(label: str, value: str) -> bool:
    value = value.strip()
    if label == "amount":
        # The current class includes business quantities and contextual bare
        # values. Whether it can be approximated as money is decided later.
        return bool(re.search(r"[0-9零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟]", value))
    if len(value) < 2:
        return False
    if label == "organization":
        return value not in _GENERIC_ORGANIZATIONS
    if label == "person":
        return (
            not any(char.isdigit() for char in value)
            and value not in _GENERIC_ORGANIZATIONS
            and not value.endswith(_PERSON_EXCLUDED_SUFFIXES)
        )
    if label == "contact":
        digit_count = sum(char.isdigit() for char in value)
        return "@" in value or digit_count >= 7 or bool(
            re.search(r"(?:https?://|www\.)", value, re.IGNORECASE)
        )
    if label == "ratio":
        return (
            "%" in value
            or "％" in value
            or "百分之" in value
            or bool(re.fullmatch(r"[零一二三四五六七八九十百0-9.]+成", value))
        )
    if label == "date":
        return bool(
            re.search(r"(?:年|月|日|时|分|秒|季度|周|星期|天|期限|个月)", value)
            or re.fullmatch(r"(?:19|20)\d{2}", value)
        )
    return True


_DATE_VALUE = re.compile(
    r"(?:19|20)\d{2}年(?:0?[1-9]|1[0-2])月"
    r"(?:(?:0?[1-9]|[12]\d|3[01])日)?(?:底|末|初|中旬|上旬|下旬)?"
    r"(?:(?:凌晨|早上|上午|中午|下午|傍晚|晚上|晚间)?"
    r"(?:[01]?\d|2[0-3])[时点](?:[0-5]?\d分)?(?:[0-5]?\d秒)?许?)?"
)
_PERCENT_VALUE = re.compile(r"[+\-]?[0-9]+(?:\.[0-9]+)?[%％]")
_MONEY_NUMBER = r"[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_MONEY_CURRENCY = r"(?:人民币|美元|港元|欧元|英镑|日元|元)"
_MONEY_POINT = rf"{_MONEY_NUMBER}\s*(?:亿|万|千|百)?\s*"
_MONEY_VALUE = re.compile(
    rf"(?:人民币\s*)?{_MONEY_POINT}"
    rf"(?:{_MONEY_CURRENCY}?\s*[-~～至到—–]\s*{_MONEY_POINT})?{_MONEY_CURRENCY}"
)


def _correct_coarse_label(label: str, value: str, text: str, start: int) -> str:
    """Recover explicit formats and immediately named roles; never guess bare numbers."""
    if label in {"amount", "ratio", "contact", "date"}:
        if _DATE_VALUE.fullmatch(value):
            return "date"
        if _PERCENT_VALUE.fullmatch(value):
            return "ratio"
        if _MONEY_VALUE.fullmatch(value):
            return "amount"
    if label == "contact":
        prefix = text[max(0, start - 32):start]
        if (
            re.search(r"(?:微信(?:账号|号)|QQ(?:账号|号)?|登录账号|用户名)\s*[:：]?\s*[“\"「?]?\s*$", prefix)
            and re.fullmatch(r"[\w\u4e00-\u9fff@.\-]{2,64}", value)
        ):
            return "account"
        if (
            re.fullmatch(r"[\u4e00-\u9fff·]{2,6}", value)
            and _valid_coarse_value("person", value)
            and re.search(r"(?:记者|编辑|作者|经办人|联系人|姓名)\s*[:：]?\s*[“\"「]?\s*$", prefix)
        ):
            return "person"
    return label


def _iter_chunks(text: str, max_chars: int, overlap: int = DEFAULT_CHUNK_OVERLAP_CHARS):
    from privacy_inference.chunks import iter_chunks
    return iter_chunks(text, max_chars, overlap)


class LocalLLMDetector:
    name = "local_llm"
    version = "1"

    def __init__(
        self,
        *,
        base_url: str | None,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 8.0,
        max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
        max_parallel_chunks: int = 2,
        allowed_labels: Iterable[str] = DEFAULT_LABELS,
        client: httpx.AsyncClient | None = None,
        response_protocol: Literal["findings", "entity_list", "entity_spans"] = "entity_list",
        system_prompt: str | None = None,
        input_protocol: Literal["context", "text"] = "text",
        context_window_chars: int = 0,
        span_backend=None,
    ) -> None:
        if response_protocol not in {"findings", "entity_list", "entity_spans"}:
            raise ValueError("response_protocol must be findings, entity_list or entity_spans")
        if system_prompt is not None and not system_prompt.strip():
            raise ValueError("system_prompt must be nonempty")
        if input_protocol not in {"context", "text"}:
            raise ValueError("input_protocol must be context or text")
        if response_protocol == "entity_spans" and input_protocol != "text":
            raise ValueError("entity_spans requires explicit input_protocol=text")
        if type(max_chunk_chars) is not int or max_chunk_chars < 2:
            raise ValueError("max_chunk_chars must be at least 2")
        if type(chunk_overlap_chars) is not int or chunk_overlap_chars < 0:
            raise ValueError("chunk_overlap_chars must be a nonnegative integer")
        if type(max_parallel_chunks) is not int or max_parallel_chunks < 1:
            raise ValueError("max_parallel_chunks must be positive")
        if type(context_window_chars) is not int or not 0 <= context_window_chars <= 2000:
            raise ValueError("context_window_chars must be between 0 and 2000")
        self._base_url = base_url.rstrip("/") if base_url else None
        self._span_backend = span_backend
        self._model = model
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._max_chunk_chars = max_chunk_chars
        self._chunk_overlap_chars = chunk_overlap_chars
        self._max_parallel_chunks = max_parallel_chunks
        self._labels = frozenset(allowed_labels)
        self._client = client
        self._owns_client = client is None
        self._response_protocol = response_protocol
        self._input_protocol = input_protocol
        self._context_window_chars = context_window_chars
        self._system_prompt = (
            system_prompt.strip() if system_prompt is not None else (
                SYSTEM_PROMPT if response_protocol == "entity_list" else _FINDINGS_SYSTEM_PROMPT
            )
        )
        self._prompt_sha256 = hashlib.sha256(self._system_prompt.encode("utf-8")).hexdigest()

    async def aclose(self) -> None:
        if self._span_backend is not None:
            await self._span_backend.close()
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def _chunk_context(
        text: str,
        start: int,
        end: int,
        context: DetectionContext,
        window: int = 400,
    ) -> DetectionContext:
        """Attach bounded neighboring text without changing target offsets."""
        before = text[max(0, start - window):start] if window else ""
        remaining = window - len(before)
        if remaining and context.context_before:
            before = context.context_before[-remaining:] + before
        after = text[end:end + window] if window else ""
        remaining = window - len(after)
        if remaining and context.context_after:
            after += context.context_after[:remaining]
        return DetectionContext(
            context_before=before,
            context_after=after,
            message_role=context.message_role,
            field_path=context.field_path,
            title=context.title,
            table_headers=context.table_headers,
            source_type=context.source_type,
            source_verified=context.source_verified,
        )

    async def detect(
        self, text: str, *, context: DetectionContext | None = None
    ) -> list[Finding]:
        if context is not None and not isinstance(context, DetectionContext):
            raise TypeError("context must be a DetectionContext")
        if not text or (context is not None and context.excluded):
            return []
        if self._response_protocol == "entity_spans":
            if context is not None and (
                context.context_before or context.context_after or context.table_headers
                or any(value is not None for value in (
                    context.message_role, context.field_path, context.title,
                    context.source_type, context.source_verified,
                ))
            ):
                raise DetectionUnavailable(
                    "entity_spans accepts raw text only; contextual metadata is unsupported"
                )
            # The deployed head owns its fixed prompt. Even empty caller context
            # must not turn neighboring chunks into an unrequested envelope.
            context = None
        if self._input_protocol == "context" and context is None:
            context = DetectionContext()
        if not self._base_url and self._span_backend is None:
            raise DetectionUnavailable(
                "Local LLM detector is enabled but no endpoint is configured"
            )
        if self._client is None and self._span_backend is None:
            options: dict[str, Any] = {"timeout": self._timeout}
            if self._response_protocol == "entity_spans":
                # Internal/LAN span endpoints must not inherit cloud HTTP proxies.
                options["trust_env"] = False
            self._client = httpx.AsyncClient(**options)
        chunks = _iter_chunks(text, self._max_chunk_chars, overlap=self._chunk_overlap_chars)
        if len(chunks) == 1:
            start, chunk = chunks[0]
            chunk_context = (
                self._chunk_context(
                    text, start, start + len(chunk), context, self._context_window_chars,
                )
                if context is not None else None
            )
            return await self._detect_chunk(chunk, start, chunk_context)

        semaphore = asyncio.Semaphore(self._max_parallel_chunks)

        async def run_chunk(offset: int, chunk: str) -> list[Finding]:
            async with semaphore:
                chunk_context = (
                    self._chunk_context(
                        text, offset, offset + len(chunk), context, self._context_window_chars,
                    )
                    if context is not None else None
                )
                return await self._detect_chunk(chunk, offset, chunk_context)

        tasks = [asyncio.create_task(run_chunk(offset, chunk)) for offset, chunk in chunks]
        try:
            detected = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        unique: dict[tuple[str, int, int], Finding] = {}
        for chunk_findings in detected:
            for finding in chunk_findings:
                key = (finding.label, finding.start, finding.end)
                prior = unique.get(key)
                if prior is None:
                    unique[key] = finding
                    continue
                # Overlapping chunks can report the same global span. Preserve
                # each distinct evidence (including score/context), not another
                # copy of the entity. Dict order keeps the first stable position.
                evidences = prior.evidences + tuple(
                    evidence for evidence in finding.evidences if evidence not in prior.evidences
                )
                unique[key] = Finding(prior.label, prior.start, prior.end, evidences)
        return list(unique.values())

    async def _detect_chunk(
        self,
        text: str,
        offset: int,
        context: DetectionContext | None = None,
    ) -> list[Finding]:
        if self._response_protocol == "entity_spans":
            return await self._detect_span_chunk(text, offset)
        raw_findings = await self._infer_findings(text, context=context)
        findings = self._parse_findings(
            text, offset, raw_findings, context_sensitive=context is not None,
        )
        unique = {}
        for f in findings:
            unique.setdefault((f.label, f.start, f.end), f)
        return list(unique.values())

    async def _detect_span_chunk(self, text: str, offset: int) -> list[Finding]:
        from privacy_inference.api import request_entities
        from privacy_inference.protocol import InferenceError, validate_entities
        try:
            if self._span_backend is not None:
                entities = validate_entities(text, await self._span_backend.predict_chunk(text))
                request_id = uuid.uuid4().hex
            else:
                if self._client is None:
                    raise DetectionUnavailable("Local span client is not initialized")
                entities, request_id = await request_entities(self._client, text,
                    base_url=self._base_url, model=self._model, api_key=self._api_key,
                    timeout_seconds=self._timeout)
        except InferenceError as exc:
            raise DetectionUnavailable(str(exc)) from None
        return [Finding(label=item['label'], start=item['start'] + offset, end=item['end'] + offset,
            evidences=(Evidence(detector=self.name, detector_version=self.version, score=None,
                attributes={'response_protocol':'entity_spans', 'validated_offsets':True,
                    'recovered_offsets':False, 'boundary_authority':True, 'chunk_offset':offset,
                    'context_sensitive':True, 'confidence_available':False, 'focused_review':False,
                    'remote_model':self._model, 'remote_request_id':request_id,
                    'prompt_owner':'server_fixed' if self._span_backend is None else 'model_package',
                    'remote_prompt_sha256_available':False,
                    'backend':'api' if self._span_backend is None else 'embedded'}),))
            for item in entities if item['label'] in self._labels]

    async def _infer_findings(
        self,
        text: str,
        *,
        context: DetectionContext | None = None,
    ) -> list[Any]:
        entity_list = self._response_protocol == "entity_list"
        headers = {"content-type": "application/json"}
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"
        user_content: str
        if entity_list and context is None:
            # Preserve the fine-tuned model's original raw-text contract when
            # no context envelope was requested.
            user_content = text
        elif context is None:
            user_content = json.dumps(
                {"operation": "classify", "text": text},
                ensure_ascii=False,
            )
        else:
            envelope = {"text": text, **context.as_payload()}
            if entity_list:
                user_content = json.dumps(envelope, ensure_ascii=False)
            else:
                user_content = json.dumps(
                    {"operation": "classify", **envelope},
                    ensure_ascii=False,
                )
        request = {
            "model": self._model,
            "temperature": 0,
            "stream": False,
            "enable_thinking": False,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": self._system_prompt,
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
        }
        if entity_list:
            # json_object forbids the array root used by the training contract.
            request.pop("response_format")
        if self._client is None:
            raise DetectionUnavailable("Local LLM client is not initialized")
        last_error: Exception | None = None
        parsed: list[Any] | None = None
        for _attempt in range(2):
            try:
                response = await self._client.post(
                    f"{self._base_url}/chat/completions",
                    json=request,
                    headers=headers,
                    timeout=self._timeout,
                )
                response.raise_for_status()
                body = response.json()
                content = body["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(
                        str(item.get("text", ""))
                        for item in content
                        if isinstance(item, dict)
                    )
                if entity_list:
                    candidate = json.loads(str(content).strip())
                    if not isinstance(candidate, list):
                        raise TypeError("entity_list response must be an array")
                    for item in candidate:
                        if not isinstance(item, dict) or set(item) != {"text", "label"}:
                            raise ValueError("entity_list items must contain only text and label")
                        if (not isinstance(item["label"], str)
                                or item["label"] not in DEFAULT_LABELS):
                            raise ValueError("entity_list label is outside the supported taxonomy")
                        if (not isinstance(item["text"], str) or not item["text"].strip()
                                or item["text"] not in text):
                            raise ValueError("entity_list text must be a nonempty literal input value")
                    parsed = candidate
                else:
                    candidate = _extract_json(str(content))
                    if not isinstance(candidate.get("findings"), list):
                        raise ValueError("Local LLM findings field is missing or invalid")
                    parsed = candidate["findings"]
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if parsed is None:
            raise DetectionUnavailable(
                "Local LLM inference or output validation failed"
            ) from last_error

        return parsed

    def _parse_findings(
        self, text: str, offset: int, raw_findings: list[Any], *, context_sensitive: bool = False,
    ) -> list[Finding]:
        findings: list[Finding] = []
        seen: set[tuple[str, int, int]] = set()
        entity_list = self._response_protocol == "entity_list"
        for item in raw_findings:
            if not isinstance(item, dict):
                continue
            original_label = str(item.get("label", ""))
            if original_label not in DEFAULT_LABELS or original_label not in self._labels:
                continue
            returned_text = item["text"] if entity_list else str(item.get("text", "")).strip()
            spans = _recover_literal_offsets(
                text, returned_text,
                allow_single_character=entity_list or original_label == "amount",
            )
            if not spans:
                continue
            raw_score = None if entity_list else item.get("confidence")
            try:
                score = (
                    min(1.0, max(0.0, float(raw_score)))
                    if raw_score is not None
                    else None
                )
            except (TypeError, ValueError):
                score = None
            for start, end in spans:
                label = original_label if entity_list else _correct_coarse_label(
                    original_label, returned_text, text, start,
                )
                if label not in self._labels or (
                    not entity_list and not _valid_coarse_value(label, returned_text)
                ):
                    continue
                if not entity_list and label == "person" and _is_embedded_person_initial(
                    text, returned_text, start, end
                ):
                    continue
                key = (label, start, end)
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    Finding(
                        label=label,
                        start=start + offset,
                        end=end + offset,
                        evidences=(
                            Evidence(
                                detector=self.name,
                                detector_version=self.version,
                                score=score,
                                attributes={
                                    "validated_offsets": True,
                                    "recovered_offsets": True,
                                    "chunk_offset": offset,
                                    "context_sensitive": context_sensitive,
                                    **({"response_protocol": "entity_list",
                                        "confidence_available": False,
                                        "focused_review": False,
                                        "prompt_sha256": self._prompt_sha256}
                                       if entity_list else {}),
                                    **({"original_label": original_label,
                                        "label_correction": "explicit_format_or_immediate_context"}
                                       if label != original_label else {}),
                                },
                            ),
                        ),
                    )
                )
        return findings
