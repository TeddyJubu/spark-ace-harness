#!/usr/bin/env python3
"""Zero-overlap train/val splitting, leakage guard, and diverse EN/ZH/Python/JSON distillation corpus.

Prevents the Attempt-3 memorization bug where train_sft.jsonl and val_sft.jsonl shared all 8
single-template task families (7/16 exact duplicate assistant turns, 6 more >=99% similar).
Strictly uses ONLY synthetic SparkACEHarness trajectories and self-contained synthetic probes —
never OfficeBench fixtures or gold answers.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from pathlib import Path
from typing import Any, Sequence

try:
    from scripts.pruning.prune_spark import assert_synthetic_data_path
except ImportError:
    from prune_spark import assert_synthetic_data_path  # type: ignore[no-redef]

# Strictly disjoint SparkACEHarness synthetic task families:
# Training uses 6 families (48 trajectories); held-out validation uses 2 completely unseen families.
TRAIN_FAMILIES: tuple[str, ...] = ("invoice", "ledger", "minutes", "photos", "queue", "receipts")
HELD_OUT_FAMILIES: tuple[str, ...] = ("memo", "slides")

BANNED_PYTHON_PATTERNS: tuple[str, ...] = (
    "from json import json",
    "load_dict(",
    "import load_dict",
    "from os import os",
    "from csv import csv",
)


def extract_assistant_signature(record: dict[str, Any]) -> str:
    """Canonical string representation of all assistant turns in a trajectory for leakage detection."""
    parts: list[str] = []
    for msg in record.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        parts.append(
            json.dumps(
                {
                    "content": msg.get("content") or "",
                    "tool_calls": msg.get("tool_calls") or [],
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
    return "\n".join(parts)


def check_train_val_leakage(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    *,
    max_allowed_similarity: float = 0.75,
    near_dup_threshold: float = 0.85,
    require_disjoint_families: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    """Audit train vs val assistant-turn overlap and family leakage.

    Raises ValueError when `strict=True` and any exact duplicate, near-duplicate, excessive
    similarity, or family overlap is detected.
    """
    train_sigs = [extract_assistant_signature(r) for r in train_records]
    train_set = set(train_sigs)

    train_families = {r["family"] for r in train_records if r.get("family")}
    val_families = {r["family"] for r in val_records if r.get("family")}
    family_overlap = sorted(train_families & val_families)

    exact_dups = 0
    near_dups = 0
    per_val: list[dict[str, Any]] = []
    for rec in val_records:
        sig = extract_assistant_signature(rec)
        if sig in train_set:
            best = 1.0
            exact_dups += 1
            near_dups += 1
        elif train_sigs:
            best = max(difflib.SequenceMatcher(None, sig, tr).ratio() for tr in train_sigs)
            if best >= near_dup_threshold:
                near_dups += 1
        else:
            best = 0.0
        per_val.append(
            {
                "id": rec.get("id", "?"),
                "family": rec.get("family", ""),
                "max_similarity": round(best, 4),
            }
        )

    max_sim = max((x["max_similarity"] for x in per_val), default=0.0)
    mean_sim = round(sum(x["max_similarity"] for x in per_val) / max(1, len(per_val)), 4)

    violations: list[str] = []
    if exact_dups > 0:
        violations.append(f"exact_duplicate_assistant_turns={exact_dups} (must be 0)")
    if near_dups > 0:
        violations.append(f"near_duplicate_assistant_turns(>={near_dup_threshold})={near_dups} (must be 0)")
    if max_sim > max_allowed_similarity:
        violations.append(f"max_similarity={max_sim:.4f} exceeds {max_allowed_similarity:.4f}")
    if require_disjoint_families and family_overlap:
        violations.append(f"overlapping_task_families={family_overlap}")

    report = {
        "train_count": len(train_records),
        "val_count": len(val_records),
        "exact_duplicate_count": exact_dups,
        "near_duplicate_count": near_dups,
        "max_similarity": max_sim,
        "mean_similarity": mean_sim,
        "family_overlap": family_overlap,
        "passed": len(violations) == 0,
        "violations": violations,
        "per_val": per_val,
    }
    if strict and violations:
        raise ValueError("Train/val leakage check FAILED: " + "; ".join(violations))
    return report


def _make_probe(pid: str, family: str, system: str, user: str, assistant: str) -> dict[str, Any]:
    return {
        "id": pid,
        "family": family,
        "split": "val_probe",
        "tools": [],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def build_held_out_general_probes() -> list[dict[str, Any]]:
    """12 genuinely distinct EN/ZH/Python/JSON/SQL/Markdown held-out probes to catch forgetting."""
    sys_en = "You are a precise software and office assistant. Provide concise, accurate answers."
    sys_zh = "你是一名严谨的办公与工程助手，请给出简洁、准确的中文回答。"
    return [
        _make_probe(
            "probe-py-json-stats",
            "probe_python_json",
            sys_en,
            "Write a Python function `summarize_scores(path)` that reads a UTF-8 JSON list of objects with keys `team` and `score`, ignores entries with `score is None`, and returns a dict with `count`, `mean`, and `top_team`.",
            "```python\nimport json\nfrom pathlib import Path\n\ndef summarize_scores(path: str) -> dict:\n    rows = json.loads(Path(path).read_text(encoding='utf-8'))\n    valid = [r for r in rows if r.get('score') is not None]\n    if not valid:\n        return {'count': 0, 'mean': 0.0, 'top_team': None}\n    mean_val = sum(float(r['score']) for r in valid) / len(valid)\n    best = max(valid, key=lambda r: (float(r['score']), -ord(r['team'][0]) if r.get('team') else 0))\n    return {'count': len(valid), 'mean': round(mean_val, 4), 'top_team': best['team']}\n```",
        ),
        _make_probe(
            "probe-py-csv-dedup",
            "probe_python_csv",
            sys_en,
            "Write a short Python script using only the standard library to deduplicate `contacts.csv` by lowercased `email` while keeping the first occurrence.",
            "```python\nimport csv\nfrom pathlib import Path\n\ndef dedup_contacts(src: str, dst: str) -> int:\n    seen = set()\n    kept = []\n    with Path(src).open('r', encoding='utf-8', newline='') as f:\n        reader = csv.DictReader(f)\n        fieldnames = reader.fieldnames or []\n        for row in reader:\n            key = (row.get('email') or '').strip().lower()\n            if key and key not in seen:\n                seen.add(key)\n                kept.append(row)\n    with Path(dst).open('w', encoding='utf-8', newline='') as f:\n        writer = csv.DictWriter(f, fieldnames=fieldnames)\n        writer.writeheader()\n        writer.writerows(kept)\n    return len(kept)\n```",
        ),
        _make_probe(
            "probe-py-datetime-window",
            "probe_python_dates",
            sys_en,
            "Write a Python helper `overdue_items(records, as_of)` where each record has `id` and ISO date `due`, returning IDs strictly earlier than `as_of` sorted alphabetically.",
            "```python\nfrom datetime import date\n\ndef overdue_items(records: list[dict], as_of: str) -> list[str]:\n    cutoff = date.fromisoformat(as_of)\n    late = [r['id'] for r in records if date.fromisoformat(r['due']) < cutoff]\n    return sorted(late)\n```",
        ),
        _make_probe(
            "probe-json-schema-strict",
            "probe_json_schema",
            sys_en,
            "Return valid JSON only for a quarterly risk register entry with fields `risk_id` (`R-204`), `severity` (`high`), `mitigation_steps` (2 items), and `owner` (`Ops`).",
            '{\n  "risk_id": "R-204",\n  "severity": "high",\n  "mitigation_steps": [\n    "Enable automated daily backup verification checksums",\n    "Run quarterly failover drill across secondary region"\n  ],\n  "owner": "Ops"\n}',
        ),
        _make_probe(
            "probe-sql-duckdb-agg",
            "probe_sql_analytics",
            sys_en,
            "Write a DuckDB SQL query over `shipments(region, status, weight_kg, fee_usd)` returning total `fee_usd` and shipment count per region for `status = 'DELIVERED'` where total weight exceeds 500 kg, ordered by `total_fee` descending.",
            "```sql\nSELECT\n    region,\n    COUNT(*) AS shipment_count,\n    SUM(fee_usd) AS total_fee\nFROM shipments\nWHERE status = 'DELIVERED'\nGROUP BY region\nHAVING SUM(weight_kg) > 500\nORDER BY total_fee DESC;\n```",
        ),
        _make_probe(
            "probe-regex-log-parse",
            "probe_python_regex",
            sys_en,
            "Write a Python function `extract_error_codes(text)` that finds unique uppercase codes matching `ERR-[0-9]{4}` in sorted order.",
            "```python\nimport re\n\ndef extract_error_codes(text: str) -> list[str]:\n    return sorted(set(re.findall(r'\\bERR-\\d{4}\\b', text)))\n```",
        ),
        _make_probe(
            "probe-zh-exec-summary",
            "probe_zh_office",
            sys_zh,
            "请用三点简洁的中文要点总结：本地端侧模型在办公文档处理中的核心优势（隐私安全、离线可用、推理延迟可控）。",
            "1. 隐私安全：敏感合同、财务表格与内部纪要均在本机完成处理，原始文件无需上传至外部云端。\n2. 离线可用：无网络或内网隔离环境下仍可稳定执行文档解析、统计与排版交付。\n3. 延迟可控：结合本地硬件加速与上下文缓存，高频办公任务的响应时间稳定且无按量调用费用。",
        ),
        _make_probe(
            "probe-zh-meeting-checklist",
            "probe_zh_checklist",
            sys_zh,
            "请以 Markdown 表格形式整理三项发布前检查项：字段为「检查项」「负责人」「验收标准」，涵盖备份校验、权限审计和回滚演练。",
            "| 检查项 | 负责人 | 验收标准 |\n| --- | --- | --- |\n| 备份校验 | 运维组 | 最近一次全量快照的 SHA-256 校验通过 |\n| 权限审计 | 安全组 | 最小权限原则核查完毕，无多余管理员账号 |\n| 回滚演练 | 发布经理 | 预发环境 5 分钟内完成版本回退并恢复健康检查 |",
        ),
        _make_probe(
            "probe-zh-json-extract",
            "probe_zh_json",
            sys_zh,
            "从句子「华东区第四季度新增客户 42 家，续约率 93.5%，负责人林敏」中提取纯 JSON，键名为 `region`, `new_customers`, `renewal_rate_pct`, `owner`。",
            '{\n  "region": "华东区",\n  "new_customers": 42,\n  "renewal_rate_pct": 93.5,\n  "owner": "林敏"\n}',
        ),
        _make_probe(
            "probe-en-diff-explain",
            "probe_en_reasoning",
            sys_en,
            "In 3 short sentences, explain why structured FFN pruning on GGUF Q4_K_M models requires `intermediate_size` to stay a multiple of 256.",
            "GGUF Q4_K_M quantizes weight matrices along their inner row dimension `ne[0]` in super-blocks of `QK_K = 256` elements. In SwiGLU/GeGLU feed-forward layers, the down-projection matrix has inner dimension equal to `intermediate_size`. Keeping `intermediate_size` divisible by 256 ensures `llama-quantize` packs every `ffn_down` tensor cleanly into Q4_K/Q6_K blocks with zero fallback to larger formats.",
        ),
        _make_probe(
            "probe-py-collections-topk",
            "probe_python_counter",
            sys_en,
            "Write a Python function `top_words(text, k=5)` using `collections.Counter` that counts lowercase alphabetic words of length >= 4 and breaks frequency ties alphabetically.",
            "```python\nimport re\nfrom collections import Counter\n\ndef top_words(text: str, k: int = 5) -> list[tuple[str, int]]:\n    counts = Counter(w for w in re.findall(r'[a-z]+', text.lower()) if len(w) >= 4)\n    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n    return ranked[:k]\n```",
        ),
        _make_probe(
            "probe-shell-checksum",
            "probe_shell_ops",
            sys_en,
            "Give a safe POSIX shell command to verify that no files inside `inputs/` changed before and after a script runs, using `sha256sum`.",
            "```sh\nfind inputs -type f | sort | xargs sha256sum > /tmp/before.sha256\n# run processing step here\nsha256sum -c /tmp/before.sha256\n```",
        ),
    ]


def build_extended_general_topics() -> list[tuple[str, str, str, str]]:
    """64 additional diverse EN/ZH/Python/JSON/SQL/Shell/Office/Reasoning rows for KL distillation.

    No row repeats a held-out probe answer; the leakage guard asserts max similarity <= 0.75.
    """
    sys_en = "You are a helpful, accurate engineering and office productivity assistant."
    sys_zh = "你是一名专业、严谨的中文技术与办公助手。"
    rows: list[tuple[str, str, str, str]] = [
        # Python (12)
        ("distill2-py-01", sys_en, "Write a Python function `is_palindrome(text)` that ignores spaces, punctuation, and case.", r"""```python
import re

def is_palindrome(text: str) -> bool:
    cleaned = re.sub(r"[^a-z0-9]", "", text.lower())
    return cleaned == cleaned[::-1]
```"""),
        ("distill2-py-02", sys_en, "Show how to read a CSV file with `csv.DictReader` and print the 3 rows with the largest `amount`.", r"""```python
import csv

with open("data.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
top = sorted(rows, key=lambda r: float(r["amount"]), reverse=True)[:3]
for r in top:
    print(r)
```"""),
        ("distill2-py-03", sys_en, "Write a Python snippet that retries a function up to 3 times with exponential backoff using `time.sleep`.", r"""```python
import time

def retry(fn, attempts: int = 3):
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(2 ** i)
```"""),
        ("distill2-py-04", sys_en, "How do you find the most common element in a list using `collections.Counter`?", r"""```python
from collections import Counter

items = ["a", "b", "a", "c", "a"]
most_common = Counter(items).most_common(1)[0][0]
```"""),
        ("distill2-py-05", sys_en, "Write a Python function that converts a nested list of integers into a flat list.", r"""```python
def flatten(values):
    out = []
    for v in values:
        if isinstance(v, list):
            out.extend(flatten(v))
        else:
            out.append(v)
    return out
```"""),
        ("distill2-py-06", sys_en, "Show how to use `pathlib.Path.glob` to list all `.json` files recursively and parse them.", r"""```python
import json
from pathlib import Path

for p in Path(".").rglob("*.json"):
    data = json.loads(p.read_text(encoding="utf-8"))
    print(p, type(data).__name__)
```"""),
        ("distill2-py-07", sys_en, "Write a Python function `safe_divide(a, b)` that returns None on zero division and rounds to 4 decimals.", r"""```python
def safe_divide(a: float, b: float):
    if b == 0:
        return None
    return round(a / b, 4)
```"""),
        ("distill2-py-08", sys_en, "How do you merge two dictionaries where the second overrides the first in Python 3.9+?", r"""Use the union operator: `merged = first | second`. On older versions, `merged = {**first, **second}` does the same thing."""),
        ("distill2-py-09", sys_en, "Write a Python script to write a list of dicts to a UTF-8 CSV file with headers.", r"""```python
import csv

rows = [{"name": "Ada", "score": 9}, {"name": "Lin", "score": 7}]
with open("out.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["name", "score"])
    writer.writeheader()
    writer.writerows(rows)
```"""),
        ("distill2-py-10", sys_en, "Show how to compute the difference in days between two ISO date strings using `datetime.date`.", r"""```python
from datetime import date

start = date.fromisoformat("2026-01-15")
end = date.fromisoformat("2026-02-01")
delta_days = (end - start).days
```"""),
        ("distill2-py-11", sys_en, "Write a Python function that batches a list into chunks of size n using slicing.", r"""```python
def chunks(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]
```"""),
        ("distill2-py-12", sys_en, "How do you remove duplicates from a list while preserving order in Python?", r"""```python
items = ["a", "b", "a", "c", "b"]
unique = list(dict.fromkeys(items))
```"""),
        # JSON / YAML / HTTP (10)
        ("distill2-json-01", sys_en, "Return a JSON object with keys `service`, `port`, `tls` for an internal API on port 8443 with TLS enabled.", r"""{"service": "internal-api", "port": 8443, "tls": true}"""),
        ("distill2-json-02", sys_en, "Write a YAML snippet for a CI job named `test` that runs `pytest -q` on Python 3.12.", r"""```yaml
test:
  image: python:3.12
  script:
    - pip install -r requirements.txt
    - pytest -q
```"""),
        ("distill2-json-03", sys_en, "Produce a JSON array of three objects each with `id` and `status` for jobs 101-103 all `queued`.", r"""[{"id": 101, "status": "queued"}, {"id": 102, "status": "queued"}, {"id": 103, "status": "queued"}]"""),
        ("distill2-json-04", sys_en, "Show a minimal JSON body for a Slack-style webhook with text `Deploy complete`.", r"""{"text": "Deploy complete"}"""),
        ("distill2-json-05", sys_en, "Convert this CSV row to JSON: `sku=AB-12, qty=4, price=12.50`.", r"""```json
{"sku": "AB-12", "qty": 4, "price": 12.5}
```"""),
        ("distill2-json-06", sys_en, "Write a JSON object mapping HTTP status codes 200, 404, 500 to short labels.", r"""{"200": "OK", "404": "Not Found", "500": "Internal Server Error"}"""),
        ("distill2-json-07", sys_en, "Create a JSON Schema snippet requiring an array field `tags` of strings with uniqueItems true.", r"""```json
{
  "type": "object",
  "required": ["tags"],
  "properties": {
    "tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": true}
  }
}
```"""),
        ("distill2-json-08", sys_en, "Show how to pretty-print JSON with 2-space indent and sorted keys in Python.", r"""```python
import json

payload = {"ok": True, "name": "demo"}
print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
```"""),
        ("distill2-json-09", sys_en, "Write a curl command that POSTs a JSON file `payload.json` to `http://localhost:8080/run` with a JSON content type.", r"""```sh
curl -X POST http://localhost:8080/run \
  -H 'Content-Type: application/json' \
  --data-binary @payload.json
```"""),
        ("distill2-json-10", sys_en, "Return JSON for a retry policy with max_attempts 3, backoff seconds 2, and jitter true.", r"""{"max_attempts": 3, "backoff_seconds": 2, "jitter": true}"""),
        # Chinese (10)
        ("distill2-zh-01", sys_zh, "请用两句话解释 Python 虚拟环境（venv）的作用。", "虚拟环境为项目提供独立的 Python 解释器和依赖目录，避免不同项目之间的库版本冲突。它不会修改系统全局环境，便于复现和清理。"),
        ("distill2-zh-02", sys_zh, "写一段简短中文通知：明天上午 10 点在三楼会议室进行季度安全培训。", "各位同事：明天上午 10:00 将在三楼会议室举行季度安全培训，请提前安排好工作并准时参加。"),
        ("distill2-zh-03", sys_zh, "请列出三条保护本地办公文件不被误删的操作建议。", "1. 处理文件前先创建只读备份，并在脚本中禁止删除或覆盖源目录。\n2. 输出统一写入独立的 output 目录，避免与原始文件混放。\n3. 批量操作前先打印待处理文件清单，确认无误后再执行。"),
        ("distill2-zh-04", sys_zh, "将「2026 年第一季度收入 128 万元，同比增长 12%」改写为正式汇报语句。", "2026 年第一季度实现收入 128 万元，较上年同期增长 12%。"),
        ("distill2-zh-05", sys_zh, "请用 Python 写一段代码统计字符串中每个汉字出现的次数（按字符计数）。", "```python\nfrom collections import Counter\ntext = \"季度报告与数据分析\"\ncounts = Counter(ch for ch in text if \"\\u4e00\" <= ch <= \"\\u9fff\")\nprint(counts)\n```"),
        ("distill2-zh-06", sys_zh, "请解释 SQL 中 `LEFT JOIN` 与 `INNER JOIN` 的区别，用一句话概括。", "`INNER JOIN` 只返回两表都匹配上的行，而 `LEFT JOIN` 会保留左表全部行，右表没有匹配时以 NULL 补齐。"),
        ("distill2-zh-07", sys_zh, "请给出三条撰写清晰会议纪要的要点。", "1. 明确会议时间、参会人和议题，便于追溯。\n2. 结论与待办事项分开记录，每条待办写清负责人和截止日期。\n3. 会后当天发出并在下次会议前确认待办完成情况。"),
        ("distill2-zh-08", sys_zh, "请把以下要点整理成 Markdown 无序列表：备份、权限检查、日志归档。", "- 备份：定期保存并校验重要数据副本。\n- 权限检查：确认敏感目录仅对授权人员可读。\n- 日志归档：按日期保留运行日志以便排查问题。"),
        ("distill2-zh-09", sys_zh, "请用中文写一条 Git 提交信息，说明修复了导出 Excel 时的空值错误。", "fix(export): 修复导出 Excel 时遇到空单元格导致的异常"),
        ("distill2-zh-10", sys_zh, "请说明在 Word 文档中设置标题样式的好处（两点）。", "1. 可以自动生成并更新目录，保持章节层级一致。\n2. 便于统一调整全文字体、字号与导航结构，提高排版效率。"),
        # SQL / Shell / Git (8)
        ("distill2-ops-01", sys_en, "Write an SQLite query to count rows in table `events` grouped by `day` ordered by day ascending.", r"""```sql
SELECT day, COUNT(*) AS event_count
FROM events
GROUP BY day
ORDER BY day ASC;
```"""),
        ("distill2-ops-02", sys_en, "Give a bash one-liner to print the last 20 lines of `app.log` and follow new output.", r"""```sh
tail -n 20 -f app.log
```"""),
        ("distill2-ops-03", sys_en, "Show a git command to create a new branch `fix/export` from current HEAD and switch to it.", r"""```sh
git checkout -b fix/export
```"""),
        ("distill2-ops-04", sys_en, "Write a shell loop that renames every `.txt` file in `notes/` to `.md`.", r"""```sh
for f in notes/*.txt; do
  mv "$f" "${f%.txt}.md"
done
```"""),
        ("distill2-ops-05", sys_en, "Give a SQL query to select the top 5 customers by total order amount from `orders(customer, amount)`.", r"""```sql
SELECT customer, SUM(amount) AS total_amount
FROM orders
GROUP BY customer
ORDER BY total_amount DESC
LIMIT 5;
```"""),
        ("distill2-ops-06", sys_en, "Show how to undo the most recent commit while keeping its changes staged in Git.", r"""```sh
git reset --soft HEAD~1
```"""),
        ("distill2-ops-07", sys_en, "Write a bash command to count unique lines in `hosts.txt`.", r"""```sh
sort -u hosts.txt | wc -l
```"""),
        ("distill2-ops-08", sys_en, "Show a SQL query using `COALESCE` to replace NULL `discount` values with 0 in `products`.", r"""```sql
SELECT name, COALESCE(discount, 0) AS discount
FROM products;
```"""),
        # Office documents (8)
        ("distill2-office-01", sys_en, "Write a Python snippet with openpyxl to set column A width to 20 and make cell A1 bold.", r"""```python
from openpyxl import load_workbook

wb = load_workbook("book.xlsx")
ws = wb.active
ws.column_dimensions["A"].width = 20
ws["A1"].font = ws["A1"].font.copy(bold=True)
wb.save("book.xlsx")
```"""),
        ("distill2-office-02", sys_en, "Show how to create a two-slide PowerPoint with python-pptx where each slide has a title.", r"""```python
from pptx import Presentation

prs = Presentation()
for title in ("Overview", "Results"):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
prs.save("deck.pptx")
```"""),
        ("distill2-office-03", sys_en, "Write an Excel formula that sums B2:B10 only when C2:C10 equals \"PAID\".", r"""```excel
=SUMIF(C2:C10, "PAID", B2:B10)
```"""),
        ("distill2-office-04", sys_en, "Show how to extract text from a PDF page with pypdf.", r"""```python
from pypdf import PdfReader

reader = PdfReader("document.pdf")
text = reader.pages[0].extract_text()
```"""),
        ("distill2-office-05", sys_en, "Write a python-docx snippet that adds a heading and a bulleted paragraph.", r"""```python
from docx import Document

doc = Document()
doc.add_heading("Status", level=1)
doc.add_paragraph("All checks passed", style="List Bullet")
doc.save("status.docx")
```"""),
        ("distill2-office-06", sys_en, "Give an Excel formula to count non-empty cells in range D2:D50.", r"""```excel
=COUNTA(D2:D50)
```"""),
        ("distill2-office-07", sys_en, "Show how to read the active sheet name and max_row of an xlsx file with openpyxl.", r"""```python
from openpyxl import load_workbook

ws = load_workbook("report.xlsx", read_only=True).active
print(ws.title, ws.max_row)
```"""),
        ("distill2-office-08", sys_en, "Write a Python snippet using reportlab to create a one-page PDF with the text 'Summary'.", r"""```python
from reportlab.pdfgen import canvas

c = canvas.Canvas("summary.pdf")
c.drawString(72, 720, "Summary")
c.save()
```"""),
        # Algorithms / math / data (8)
        ("distill2-cs-01", sys_en, "Explain binary search in two sentences and give its time complexity.", "Binary search repeatedly halves a sorted array by comparing the target with the middle element until it is found or the range is empty. It runs in O(log n) time and O(1) extra space iteratively."),
        ("distill2-cs-02", sys_en, "Write a Python function to compute the factorial of n iteratively.", r"""```python
def factorial(n: int) -> int:
    result = 1
    for k in range(2, n + 1):
        result *= k
    return result
```"""),
        ("distill2-cs-03", sys_en, "What is the median of [3, 1, 7, 5, 9] and how do you compute it in Python with statistics?", "The sorted list is [1, 3, 5, 7, 9], so the median is 5. In Python: `import statistics; statistics.median([3, 1, 7, 5, 9])`."),
        ("distill2-cs-04", sys_en, "Explain the difference between a list and a tuple in Python in two sentences.", "A list is mutable, so its elements can be changed, added, or removed after creation. A tuple is immutable and hashable when its elements are hashable, which makes it suitable for fixed records and dictionary keys."),
        ("distill2-cs-05", sys_en, "Write a Python function to check whether two strings are anagrams.", r"""```python
from collections import Counter

def are_anagrams(a: str, b: str) -> bool:
    return Counter(a.replace(" ", "").lower()) == Counter(b.replace(" ", "").lower())
```"""),
        ("distill2-cs-06", sys_en, "Give a SQL expression to compute the average of column `score` rounded to 2 decimals.", r"""```sql
ROUND(AVG(score), 2)
```"""),
        ("distill2-cs-07", sys_en, "Explain why hash maps give average O(1) lookup in two sentences.", "A hash function maps each key directly to a bucket index, so lookup computes the index instead of scanning all entries. With a low collision rate and resizing to keep load factor bounded, the expected number of probes per operation stays constant."),
        ("distill2-cs-08", sys_en, "Write a Python function that returns the second largest unique number in a list.", r"""```python
def second_largest(nums: list[int]):
    unique = sorted(set(nums), reverse=True)
    return unique[1] if len(unique) >= 2 else None
```"""),
        # Writing / markdown / misc (8)
        ("distill2-write-01", sys_en, "Write a short Markdown README section titled 'Installation' with pip install and run commands.", r"""```markdown
## Installation

```sh
pip install -r requirements.txt
python -m app --help
```
```"""),
        ("distill2-write-02", sys_en, "Draft a one-sentence status update saying the data migration finished and tests pass.", "The data migration is complete and all tests are passing."),
        ("distill2-write-03", sys_en, "List three best practices for naming files in a shared team folder.", "1. Use lowercase words separated by hyphens or underscores, without spaces.\n2. Include an ISO date prefix such as 2026-03-01 when versioning matters.\n3. Keep names descriptive but short, and avoid ambiguous suffixes like final_v2."),
        ("distill2-write-04", sys_en, "Write a Markdown table with columns Tool and Purpose for Git, Docker, and pytest.", r"""| Tool | Purpose |
| --- | --- |
| Git | Version control and history |
| Docker | Reproducible container environments |
| pytest | Automated Python test runner |"""),
        ("distill2-write-05", sys_en, "Rewrite this sentence more concisely: 'In order to be able to ensure that all of the files are verified, we run a script.'", "We run a script to verify all files."),
        ("distill2-write-06", sys_en, "Give three bullet points on how to write a reproducible bug report.", "- State the exact steps or command that trigger the issue.\n- Include expected versus actual output and the full error message.\n- Record environment details such as OS, version, and input sample."),
        ("distill2-write-07", sys_en, "Write a short commit message for adding input validation to a CSV import function.", "feat(import): validate required columns before loading CSV rows"),
        ("distill2-write-08", sys_en, "Explain in one sentence what a checksum is and why it is useful.", "A checksum is a short digest computed from data that lets you detect accidental changes or corruption by recomputing and comparing it."),
    ]
    return rows


def build_general_distillation_corpus() -> list[dict[str, Any]]:
    """48 diverse EN/ZH/Python/JSON/SQL/Markdown/Shell prompts for frozen-teacher KL distillation.

    Contains ZERO overlap with HELD_OUT_GENERAL_PROBES, memo/slides families, or OfficeBench.
    The frozen base_hf teacher supplies soft 131K-vocab logit targets over every token position.
    """
    sys_en = "You are a helpful, accurate engineering and office productivity assistant."
    sys_zh = "你是一名专业、严谨的中文技术与办公助手。"
    topics: list[tuple[str, str, str, str]] = [
        # Python stdlib & data processing (14)
        ("distill-py-01", sys_en, "Show how to safely load a JSON file in Python and compute nested key totals with `dict.get`.", "Use `import json` and `from pathlib import Path`:\n```python\nimport json\nfrom pathlib import Path\n\ndata = json.loads(Path('data.json').read_text(encoding='utf-8'))\ntotal = sum(item.get('amount', 0) for item in data.get('entries', []))\nprint(total)\n```"),
        ("distill-py-02", sys_en, "How do you group a list of dicts by `department` and compute average salary in Python without pandas?", "```python\nfrom collections import defaultdict\n\ndef avg_by_dept(rows: list[dict]) -> dict[str, float]:\n    buckets = defaultdict(list)\n    for r in rows:\n        buckets[r['department']].append(float(r['salary']))\n    return {k: round(sum(v) / len(v), 2) for k, v in sorted(buckets.items())}\n```"),
        ("distill-py-03", sys_en, "Write a Python snippet to recursively find all `.md` files under a folder and count total lines.", "```python\nfrom pathlib import Path\n\ndef count_md_lines(root: str) -> int:\n    return sum(len(p.read_text(encoding='utf-8').splitlines()) for p in Path(root).rglob('*.md'))\n```"),
        ("distill-py-04", sys_en, "Explain the difference between `json.load` and `json.loads` in Python with one short example each.", "`json.load(fp)` reads from a file-like object, whereas `json.loads(s)` parses a JSON string in memory:\n```python\nimport json\nwith open('cfg.json', encoding='utf-8') as f:\n    obj1 = json.load(f)\nobj2 = json.loads('{\"ok\": true}')\n```"),
        ("distill-py-05", sys_en, "Write a Python function to merge two sorted integer lists in O(n + m) time.", "```python\ndef merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n```"),
        ("distill-py-06", sys_en, "Show how to write deterministic formatted JSON with UTF-8 characters preserved in Python.", "```python\nimport json\nfrom pathlib import Path\n\ndef write_json(path: str, payload: object) -> None:\n    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + '\\n', encoding='utf-8')\n```"),
        ("distill-py-07", sys_en, "Write a Python context manager that measures wall-clock duration in milliseconds.", "```python\nimport time\nfrom contextlib import contextmanager\n\n@contextmanager\ndef timer_ms(label: str):\n    t0 = time.perf_counter()\n    try:\n        yield\n    finally:\n        print(f'{label}: {(time.perf_counter() - t0) * 1000:.2f} ms')\n```"),
        ("distill-py-08", sys_en, "How do you parse RFC3339 timestamps with trailing `Z` in Python 3.11+?", "Python 3.11+ `datetime.fromisoformat` directly supports trailing `Z`:\n```python\nfrom datetime import datetime\ndt = datetime.fromisoformat('2026-06-15T14:30:00Z')\nprint(dt.tzinfo)\n```"),
        ("distill-py-09", sys_en, "Write a Python generator that yields fixed-size chunks from any iterable.", "```python\nfrom itertools import islice\n\ndef chunked(iterable, size: int):\n    it = iter(iterable)\n    while batch := list(islice(it, size)):\n        yield batch\n```"),
        ("distill-py-10", sys_en, "Show how to validate that a dictionary has required integer fields in Python.", "```python\ndef validate_record(rec: dict, fields: tuple[str, ...]) -> None:\n    for k in fields:\n        if k not in rec or isinstance(rec[k], bool) or not isinstance(rec[k], int):\n            raise ValueError(f'Field {k!r} must be an integer')\n```"),
        ("distill-py-11", sys_en, "Write a Python function to normalize whitespace and strip BOM from CSV headers.", "```python\ndef clean_headers(headers: list[str]) -> list[str]:\n    return [' '.join(h.lstrip('\\ufeff').split()) for h in headers]\n```"),
        ("distill-py-12", sys_en, "How do you compute a SHA-256 digest of a large file in Python without reading it all into memory?", "```python\nimport hashlib\nfrom pathlib import Path\n\ndef file_sha256(path: Path) -> str:\n    h = hashlib.sha256()\n    with path.open('rb') as f:\n        for chunk in iter(lambda: f.read(65536), b''):\n            h.update(chunk)\n    return h.hexdigest()\n```"),
        ("distill-py-13", sys_en, "Write a small Python script using `argparse` with `--input`, `--output`, and `--limit` flags.", "```python\nimport argparse\n\np = argparse.ArgumentParser()\np.add_argument('--input', required=True)\np.add_argument('--output', required=True)\np.add_argument('--limit', type=int, default=10)\nargs = p.parse_args()\n```"),
        ("distill-py-14", sys_en, "Show how to safely copy a directory tree in Python while preserving file bytes and creating parent directories.", "```python\nimport shutil\nfrom pathlib import Path\n\ndef copy_tree(src: Path, dst: Path) -> None:\n    dst.parent.mkdir(parents=True, exist_ok=True)\n    shutil.copytree(src, dst, dirs_exist_ok=True)\n```"),
        # JSON / Tool-calling / Structured outputs (10)
        ("distill-json-01", sys_en, "Format a tool call payload as JSON for reading lines 1-50 of `reports/q3.csv`.", '{"name": "read", "arguments": {"path": "reports/q3.csv", "offset": 1, "limit": 50}}'),
        ("distill-json-02", sys_en, "Output a JSON object summarizing 3 build stages (`configure`, `compile`, `verify`) with status and elapsed seconds.", '{"stages": [{"name": "configure", "status": "ok", "seconds": 12.4}, {"name": "compile", "status": "ok", "seconds": 148.9}, {"name": "verify", "status": "ok", "seconds": 2.1}]}'),
        ("distill-json-03", sys_en, "Convert these key-value pairs into valid JSON: host=127.0.0.1, port=18080, ctx_size=32768, flash_attn=true.", '{"host": "127.0.0.1", "port": 18080, "ctx_size": 32768, "flash_attn": true}'),
        ("distill-json-04", sys_en, "Write a JSON Schema (Draft 2020-12) requiring `batch` (string) and `total_usd` (integer >= 0) with no extra properties.", '{"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "required": ["batch", "total_usd"], "additionalProperties": false, "properties": {"batch": {"type": "string", "minLength": 1}, "total_usd": {"type": "integer", "minimum": 0}}}'),
        ("distill-json-05", sys_en, "Return a JSON array of 3 ISO-8601 quarterly cutoff dates for 2026 Q1-Q3.", '["2026-03-31", "2026-06-30", "2026-09-30"]'),
        ("distill-json-06", sys_en, "Show a minimal OpenAI chat completion request body with `temperature: 0.0` and `max_tokens: 128`.", '{"model": "spark-x2.6-1.7b", "messages": [{"role": "user", "content": "Hello"}], "temperature": 0.0, "max_tokens": 128}'),
        ("distill-json-07", sys_en, "Fix this broken JSON: `{name: 'Alpha', count: 3, active: True,}`.", '{"name": "Alpha", "count": 3, "active": true}'),
        ("distill-json-08", sys_en, "Create a JSON mapping from file extensions `.xlsx`, `.docx`, `.pptx`, `.pdf` to their MIME types.", '{"xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation", "pdf": "application/pdf"}'),
        ("distill-json-09", sys_en, "Output a JSON audit summary with `checked_files: 12`, `modified_inputs: 0`, and `deliverables: ['output/report.xlsx']`.", '{"checked_files": 12, "modified_inputs": 0, "deliverables": ["output/report.xlsx"]}'),
        ("distill-json-10", sys_en, "Represent a 2-row budget table (Cloud: 4200, Hardware: 7800) as a JSON object with `items` and `grand_total`.", '{"items": [{"category": "Cloud", "usd": 4200}, {"category": "Hardware", "usd": 7800}], "grand_total": 12000}'),
        # Chinese (中文) office, engineering & data tasks (12)
        ("distill-zh-01", sys_zh, "请用两句话说明为什么在进行结构化剪枝后需要用教师模型做 KL 蒸馏恢复。", "结构化剪枝会移除部分中间层通道，导致输出概率分布相对原模型发生偏移。使用冻结的原模型作为教师进行 KL 散度蒸馏，可以在全词表软分布上对齐学生模型，从而在不死记硬背少量样本的前提下恢复通用推理与代码能力。"),
        ("distill-zh-02", sys_zh, "写一段简短的邮件正文，通知团队本周五 17:00 前完成月度费用核对并上传至共享目录。", "各位同事：\n\n请于本周五 17:00 前完成本月部门费用明细核对，并将最终版表格上传至共享目录的 `monthly-audit/` 文件夹。如有异常条目请直接批注说明，谢谢配合。"),
        ("distill-zh-03", sys_zh, "请解释 Excel 中 `SUMIF` 与 `SUMIFS` 的区别，并各给一个公式示例。", "`SUMIF` 仅支持单一条件求和，语法为 `=SUMIF(A2:A20, \"华北\", C2:C20)`；`SUMIFS` 支持多条件同时筛选且求和区域放在首位，语法为 `=SUMIFS(C2:C20, A2:A20, \"华北\", B2:B20, \">=100\")`。"),
        ("distill-zh-04", sys_zh, "将以下数据整理为简洁的中文要点：A 项目预算 120 万已用 96 万；B 项目预算 80 万已用 84 万。", "- A 项目：预算 120 万元，已使用 96 万元（使用率 80.0%，处于预算内）。\n- B 项目：预算 80 万元，已使用 84 万元（使用率 105.0%，超支 4 万元，需复核原因）。"),
        ("distill-zh-05", sys_zh, "用 Python 写出按中文拼音或 Unicode 编码排序列表并去重的简洁代码。", "```python\nitems = ['财务', '人事', '研发', '财务']\nunique_sorted = sorted(set(items))\nprint(unique_sorted)\n```"),
        ("distill-zh-06", sys_zh, "说明在只读源文件目录（如 `inputs/`）下处理办公文件时应遵守的三条安全准则。", "1. 严禁原地修改、重命名或删除 `inputs/` 下的任何文件。\n2. 所有中间计算与最终交付文件统一写入独立的 `output/` 目录。\n3. 交付前核对 `inputs/` 文件列表与哈希，确保源文件零改动。"),
        ("distill-zh-07", sys_zh, "请将「2026年12月5日」转换为 ISO-8601 日期格式，并说明排序优势。", "ISO-8601 格式为 `2026-12-05`。采用 `YYYY-MM-DD` 固定宽度格式后，字符串字典序与时间先后顺序完全一致，无需额外解析即可直接排序。"),
        ("distill-zh-08", sys_zh, "写一条 SQL 查询，从 `orders(city, amount, status)` 统计各城市已支付订单的笔数与总金额。", "```sql\nSELECT city, COUNT(*) AS order_cnt, SUM(amount) AS total_amount\nFROM orders\nWHERE status = 'PAID'\nGROUP BY city\nORDER BY total_amount DESC;\n```"),
        ("distill-zh-09", sys_zh, "用不超过 60 字总结滑动窗口注意力（SWA）与全局注意力混合架构的收益。", "滑动窗口注意力把大部分层的 KV 缓存与计算限制在局部窗口内，搭配少量全局层保留长程依赖，从而在 32K+ 长上下文下显著降低内存占用并提升速度。"),
        ("distill-zh-10", sys_zh, "列出审阅 Word 报告交付件时的四项核对清单。", "1. 标题层级与目录编号是否连续一致。\n2. 所有数字、日期及单位是否与原始数据源完全吻合。\n3. 是否残留占位符、调试文字或多余空段落。\n4. 导出后的页眉页脚及表格边框显示是否正常。"),
        ("distill-zh-11", sys_zh, "请给出一段检查 CSV 文件是否存在空值列的 Python 片段。", "```python\nimport csv\n\nwith open('table.csv', encoding='utf-8', newline='') as f:\n    rows = list(csv.DictReader(f))\nempty_cols = [c for c in (rows[0].keys() if rows else []) if all(not (r[c] or '').strip() for r in rows)]\nprint(empty_cols)\n```"),
        ("distill-zh-12", sys_zh, "用中文解释量化模型中峰值 RSS 内存与磁盘文件大小的区别。", "磁盘文件大小仅包含量化后的静态模型权重与词表元数据；运行时的峰值 RSS 内存除此之外还包含 KV 缓存、计算图临时缓冲区与运行时框架开销，尤其在 32K 长上下文下差距更明显。"),
        # SQL / Shell / Reasoning / Office workflows (12)
        ("distill-ops-01", sys_en, "Write a SQL query to find duplicate `(order_id, sku)` rows in `line_items`.", "```sql\nSELECT order_id, sku, COUNT(*) AS dup_count\nFROM line_items\nGROUP BY order_id, sku\nHAVING COUNT(*) > 1;\n```"),
        ("distill-ops-02", sys_en, "Give a bash command to count how many `.png` files exist in each immediate subdirectory of `inputs/`.", "```sh\nfor d in inputs/*/; do\n  printf '%s: %d\\n' \"$d\" \"$(find \"$d\" -maxdepth 1 -name '*.png' | wc -l)\"\ndone\n```"),
        ("distill-ops-03", sys_en, "Explain in 2 sentences why assistant-only loss masking matters for multi-turn tool-use SFT.", "Assistant-only masking restricts cross-entropy gradients to model responses and tool calls rather than memorizing verbose system prompts or tool outputs. This focuses parameter updates on decision-making and formatting accuracy while reducing overfitting."),
        ("distill-ops-04", sys_en, "Write a Markdown summary block with a 2-column table comparing Latency (ms) and Throughput (tok/s) for Baseline vs Pruned.", "| Metric | Baseline | Pruned |\n| --- | ---: | ---: |\n| Prefill (tok/s) | 1804 | 2241 |\n| Decode (tok/s) | 85.8 | 101.8 |\n| Peak RSS (MiB) | 1803 | 1602 |"),
        ("distill-ops-05", sys_en, "Explain what `chmod -R a+rX` does on a Python virtual environment directory.", "`chmod -R a+rX` recursively grants read permission to all users on every file and directory, and execute/traverse permission on directories and already-executable binaries without accidentally marking regular `.py` files executable."),
        ("distill-ops-06", sys_en, "Given `items = [{'k': 'b', 'v': 5}, {'k': 'a', 'v': 5}, {'k': 'c', 'v': 8}]`, how do you sort by `v` descending and `k` ascending in Python?", "```python\nitems = [{'k': 'b', 'v': 5}, {'k': 'a', 'v': 5}, {'k': 'c', 'v': 8}]\nsorted_items = sorted(items, key=lambda x: (-x['v'], x['k']))\n```"),
        ("distill-ops-07", sys_en, "Why should validation sets use held-out task families rather than random splits of templated synthetic tasks?", "When synthetic tasks share fixed code templates, random splits place near-identical solutions in both train and validation, letting a memorizing model achieve near-zero validation NLL while failing completely on novel tasks."),
        ("distill-ops-08", sys_en, "Write a concise Python snippet to verify that an Excel workbook has exactly one visible sheet.", "```python\nfrom openpyxl import load_workbook\nwb = load_workbook('output/report.xlsx')\nassert len(wb.sheetnames) == 1 and wb.active.sheet_state == 'visible'\n```"),
        ("distill-ops-09", sys_en, "How do you prevent `subprocess.Popen` child processes from surviving a timeout in Python on POSIX?", "Pass `start_new_session=True` so the child leads its own process group, then on `subprocess.TimeoutExpired` call `os.killpg(proc.pid, signal.SIGKILL)` followed by `proc.wait()`."),
        ("distill-ops-10", sys_en, "Write a DuckDB query to read `sales.json` directly and sum `units * price` per `region`.", "```sql\nSELECT region, SUM(units * price) AS revenue\nFROM read_json_auto('inputs/sales.json')\nGROUP BY region\nORDER BY region;\n```"),
        ("distill-ops-11", sys_en, "Give a short checklist for verifying a PowerPoint deliverable generated by `python-pptx`.", "1. Confirm slide count matches the specification.\n2. Confirm blank layout (`slide_layouts[6]`) when no template placeholders are requested.\n3. Read back every slide's shape text and verify exact string formatting."),
        ("distill-ops-12", sys_en, "Why does chunking cross-entropy or KL divergence along the sequence axis save GPU VRAM on large vocabularies?", "With a 131,072-token vocabulary, materializing FP32 softmax probabilities over 4,096 tokens at once allocates over 2 GiB per tensor; processing 256-token chunks reduces peak softmax memory by 16x with identical gradients."),
    ]
    topics.extend(build_extended_general_topics())
    return [
        {
            "id": tid,
            "family": "general_distill",
            "split": "train_distill",
            "tools": [],
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": asst_msg},
            ],
        }
        for tid, sys_msg, user_msg, asst_msg in topics
    ]


def build_non_overlapping_split(
    train_sft_path: str | Path,
    val_sft_path: str | Path,
    *,
    train_families: Sequence[str] = TRAIN_FAMILIES,
    held_out_families: Sequence[str] = HELD_OUT_FAMILIES,
    train_all_families: bool = False,
) -> dict[str, Any]:
    """Build a strictly non-overlapping train/val split + general probes and assert zero leakage.

    With train_all_families=True, all 8 synthetic task families from train_sft are used for
    training (deployment mode); the leakage report is computed but non-strict because val task
    rows share solution templates with training. General probes remain strictly held out.
    """
    assert_synthetic_data_path(train_sft_path)
    assert_synthetic_data_path(val_sft_path)

    raw_train = [
        json.loads(line)
        for line in Path(train_sft_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_val = [
        json.loads(line)
        for line in Path(val_sft_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    general_distill_rows = build_general_distillation_corpus()
    general_val_probes = build_held_out_general_probes()

    train_fam_set = set(train_families)
    val_fam_set = set(held_out_families)
    if train_fam_set & val_fam_set:
        raise ValueError(f"train_families and held_out_families overlap: {train_fam_set & val_fam_set}")

    raw_train_fams = {r.get("family") for r in raw_train if r.get("family") and r.get("family") != "general_distill"}
    is_custom_dataset = bool(raw_train_fams) and not bool(raw_train_fams & train_fam_set)

    if is_custom_dataset:
        # Custom task suite (e.g. Mac-admin CoT trajectories): strip any bundled general rows
        # so general_distill_rows are not duplicated, and preserve strict zero-overlap validation.
        train_task_rows = [r for r in raw_train if r.get("family") != "general_distill"]
        if train_all_families:
            val_task_rows = [r for r in raw_val if r.get("family") != "general_distill"]
        else:
            val_task_rows = [
                r for r in raw_val
                if r.get("family") != "general_distill" and r.get("family") not in raw_train_fams
            ]
        all_train = train_task_rows + general_distill_rows
        all_val = val_task_rows + general_val_probes
        if train_all_families:
            leakage = check_train_val_leakage(
                all_train,
                all_val,
                max_allowed_similarity=1.0,
                near_dup_threshold=1.01,
                require_disjoint_families=False,
                strict=False,
            )
            if leakage["exact_duplicate_count"] > 0:
                raise ValueError(
                    f"Custom train/val split has {leakage['exact_duplicate_count']} exact duplicate assistant turns"
                )
            leakage["train_all_families"] = True
            leakage["custom_dataset"] = True
            probe_rep = check_train_val_leakage(
                general_distill_rows,
                general_val_probes,
                max_allowed_similarity=0.75,
                near_dup_threshold=0.85,
                require_disjoint_families=True,
                strict=True,
            )
            leakage["general_probe_strict_passed"] = probe_rep["passed"]
        else:
            leakage = check_train_val_leakage(
                all_train,
                all_val,
                max_allowed_similarity=0.75,
                near_dup_threshold=0.85,
                require_disjoint_families=True,
                strict=True,
            )
            leakage["custom_dataset"] = True
        return {
            "train_task_rows": train_task_rows,
            "general_distill_rows": general_distill_rows,
            "val_task_rows": val_task_rows,
            "general_val_probes": general_val_probes,
            "leakage_report": leakage,
            "train_all_families": train_all_families,
        }

    if train_all_families:
        train_task_rows = list(raw_train)
        val_task_rows = list(raw_val)
        all_train = train_task_rows + general_distill_rows
        all_val = val_task_rows + general_val_probes
        leakage = check_train_val_leakage(
            all_train,
            all_val,
            max_allowed_similarity=1.0,
            near_dup_threshold=1.01,
            require_disjoint_families=False,
            strict=False,
        )
        leakage["train_all_families"] = True
        leakage["task_val_shares_training_templates"] = True
        probe_rep = check_train_val_leakage(
            general_distill_rows,
            general_val_probes,
            max_allowed_similarity=0.75,
            near_dup_threshold=0.85,
            require_disjoint_families=True,
            strict=True,
        )
        leakage["general_probe_strict_passed"] = probe_rep["passed"]
        return {
            "train_task_rows": train_task_rows,
            "general_distill_rows": general_distill_rows,
            "val_task_rows": val_task_rows,
            "general_val_probes": general_val_probes,
            "leakage_report": leakage,
            "train_all_families": True,
        }

    train_task_rows = [r for r in raw_train if r.get("family") in train_fam_set]
    val_task_rows = [r for r in raw_val if r.get("family") in val_fam_set]

    all_train = train_task_rows + general_distill_rows
    all_val = val_task_rows + general_val_probes

    leakage = check_train_val_leakage(
        all_train,
        all_val,
        max_allowed_similarity=0.75,
        near_dup_threshold=0.85,
        require_disjoint_families=True,
        strict=True,
    )
    return {
        "train_task_rows": train_task_rows,
        "general_distill_rows": general_distill_rows,
        "val_task_rows": val_task_rows,
        "general_val_probes": general_val_probes,
        "leakage_report": leakage,
        "train_all_families": False,
    }


def extract_python_block(text: str) -> str:
    """Extract fenced ```python ... ``` code if present, else return raw text.

    Strips any leading <think>...</think> reasoning block and tolerates an unclosed
    opening code fence (e.g. from truncation) so ast.parse reports the true code issue.
    """
    cleaned = text or ""
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)", cleaned, flags=re.S | re.I)
    if m_open:
        return m_open.group(1).strip()
    return cleaned.strip()


def find_undefined_names(code: str) -> list[str]:
    """Conservatively find Name-loads never bound anywhere in the snippet (catches os/inputs/payload)."""
    import builtins

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    defined: set[str] = set(dir(builtins)) | {"__name__", "__file__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.alias):
            defined.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
    undefined: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined:
            if node.id not in undefined:
                undefined.append(node.id)
    return sorted(undefined)


def check_python_sanity_output(generated_text: str) -> dict[str, Any]:
    """Verify generated Python parses, has valid json import, and has no undefined names."""
    code = extract_python_block(generated_text)
    if not code:
        return {"passed": False, "reason": "empty_code", "code": code}
    low = code.lower()
    for bad in BANNED_PYTHON_PATTERNS:
        if bad in low:
            return {"passed": False, "reason": f"banned_pattern:{bad}", "code": code}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "reason": f"syntax_error:{exc.msg}", "code": code}

    has_json_import = any(
        (isinstance(node, ast.Import) and any(a.name == "json" for a in node.names))
        or (isinstance(node, ast.ImportFrom) and node.module == "json" and all(a.name != "json" for a in node.names))
        for node in ast.walk(tree)
    )
    if not has_json_import:
        return {"passed": False, "reason": "missing_valid_json_import", "code": code}
    undefined = find_undefined_names(code)
    if undefined:
        return {"passed": False, "reason": f"undefined_name:{undefined[0]}", "code": code}
    return {"passed": True, "reason": "ok", "code": code}


def check_cot_hygiene_output(generated_text: str, *, min_thinking_chars: int = 120) -> dict[str, Any]:
    """Verify thinking-enabled output preserves CoT length and clean </think> boundaries.

    Catches Attempt 11's failure modes: collapsed CoT (<min_thinking_chars), unclosed or leaked
    </think> tags, <tool_call> inside thinking, empty final answer, and verbatim THINK == TEXT.
    """
    raw = generated_text or ""
    if raw.lstrip().startswith("<think>"):
        raw = raw.lstrip()[len("<think>") :]
    close_count = raw.count("</think>")
    if close_count == 0:
        return {
            "passed": False,
            "reason": "missing_closing_think_tag",
            "thinking_chars": len(raw.strip()),
            "answer_chars": 0,
            "thinking": raw.strip(),
            "answer": "",
        }
    if close_count > 1:
        return {
            "passed": False,
            "reason": f"leaked_extra_think_tag:{close_count}",
            "thinking_chars": len(raw.split("</think>", 1)[0].strip()),
            "answer_chars": len(raw.split("</think>", 1)[1].strip()),
            "thinking": raw.split("</think>", 1)[0].strip(),
            "answer": raw.split("</think>", 1)[1].strip(),
        }
    thinking_part, answer_part = raw.split("</think>", 1)
    thinking = thinking_part.strip()
    answer = answer_part.strip()
    if "<think>" in answer or "</think>" in answer:
        return {
            "passed": False,
            "reason": "leaked_think_tag_in_answer",
            "thinking_chars": len(thinking),
            "answer_chars": len(answer),
            "thinking": thinking,
            "answer": answer,
        }
    if "<tool_call>" in thinking or "</tool_call>" in thinking:
        return {
            "passed": False,
            "reason": "tool_call_inside_think",
            "thinking_chars": len(thinking),
            "answer_chars": len(answer),
            "thinking": thinking,
            "answer": answer,
        }
    if len(thinking) < min_thinking_chars:
        return {
            "passed": False,
            "reason": f"collapsed_cot:{len(thinking)}<{min_thinking_chars}",
            "thinking_chars": len(thinking),
            "answer_chars": len(answer),
            "thinking": thinking,
            "answer": answer,
        }
    if not answer:
        return {
            "passed": False,
            "reason": "empty_answer",
            "thinking_chars": len(thinking),
            "answer_chars": 0,
            "thinking": thinking,
            "answer": answer,
        }
    if thinking == answer:
        return {
            "passed": False,
            "reason": "think_equals_text_echo",
            "thinking_chars": len(thinking),
            "answer_chars": len(answer),
            "thinking": thinking,
            "answer": answer,
        }
    return {
        "passed": True,
        "reason": "ok",
        "thinking_chars": len(thinking),
        "answer_chars": len(answer),
        "thinking": thinking,
        "answer": answer,
    }
