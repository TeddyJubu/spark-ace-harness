"""Redact BBT-FinCUGE text records directly through the core privacy service."""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from privacy_gateway.config import Settings
from privacy_gateway.runtime import build_service

DEFAULT_DATASET_ROOT = Path(r"data/BBT-FinCUGE-Applications")
EXCEL_CELL_LIMIT = 32_767
TAXONOMY_VERSION = "coarse-v1"
ILLEGAL_EXCEL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

ARRAY_TEXT_INDEX = {
    "fincqa": 0,
    "finese": 1,
    "finfe": 0,
    "finna": 1,
    "finne": 0,
    "finnl": 0,
    "finnsp": 2,
    "finqa": 0,
    "finre": 3,
}

RESIDUAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(
        r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,63}", re.IGNORECASE
    ),
    "phone": re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"),
    "government_id": re.compile(r"(?<!\d)\d{17}[0-9Xx](?!\w)"),
    "bank_account_context": re.compile(
        r"(?:银行账号|银行账户|收款账号|结算账户|对公账户|银行卡号?)\s*[:：]?\s*\d{6,32}"
    ),
    "organization_identifier": re.compile(
        r"(?:统一社会信用代码|纳税人识别号|纳税识别号|税号)\s*[:：]?\s*[A-Z0-9-]{8,24}",
        re.IGNORECASE,
    ),
    "address_context": re.compile(r"(?:地址|住址|住所)\s*[:：]?\s*[^，。；;\n]{6,80}"),
    "person_context": re.compile(
        r"(?:联系人|申请人|负责人|法定代表人|原告|被告|当事人)\s*[:：]?\s*[\u4e00-\u9fff·]{2,6}"
    ),
}


@dataclass(frozen=True)
class DatasetRecord:
    record_id: str
    task: str
    split: str
    source_file: str
    source_index: int
    text: str


def _problem_input_text(task: str, value: object) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise TypeError(f"Unsupported problem input for {task}: {type(value).__name__}")
    if task == "finre" and len(value) >= 3:
        return str(value[2])
    if task == "finese" and value:
        return str(value[0])
    if task == "finnsp" and value:
        candidates = [str(item) for item in value[:2] if isinstance(item, str)]
        return max(candidates, key=len, default="")
    candidates = [str(item) for item in value if isinstance(item, str)]
    return max(candidates, key=len, default="")


def _array_text(task: str, row: list[object]) -> str:
    index = ARRAY_TEXT_INDEX.get(task)
    if index is None or index >= len(row):
        raise ValueError(f"Unknown array schema for task {task}")
    value = row[index]
    if not isinstance(value, str):
        raise TypeError(f"Text value is not a string for task {task}")
    return value


def parse_json_file(path: Path) -> list[DatasetRecord]:
    task = path.parent.name
    split = path.stem.removesuffix("_list")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError(f"Dataset file must contain a JSON list: {path}")

    records: list[DatasetRecord] = []
    for index, row in enumerate(payload):
        if isinstance(row, dict):
            raw_id = row.get("id", index)
            if "text" in row:
                text = row["text"]
                if not isinstance(text, str):
                    raise TypeError(f"text is not a string at {path}:{index}")
            else:
                text = _problem_input_text(task, row.get("input"))
        elif isinstance(row, list):
            raw_id = row[0] if task in {"finese", "finnsp"} and row else index
            text = _array_text(task, row)
        else:
            raise TypeError(f"Unsupported record at {path}:{index}")

        record_id = f"{task}/{split}/{raw_id}"
        records.append(
            DatasetRecord(
                record_id=record_id,
                task=task,
                split=split,
                source_file=path.relative_to(path.parents[2]).as_posix(),
                source_index=index,
                text=text,
            )
        )
    return records


def discover_records(
    dataset_root: Path,
    *,
    tasks: set[str] | None,
    splits: set[str],
    limit: int | None,
) -> list[DatasetRecord]:
    publish_root = dataset_root / "FinCUGE_Publish"
    if not publish_root.is_dir():
        raise FileNotFoundError(f"FinCUGE_Publish directory not found: {publish_root}")

    records: list[DatasetRecord] = []
    for path in sorted(publish_root.glob("*/*_list.json")):
        task = path.parent.name
        split = path.stem.removesuffix("_list")
        if tasks is not None and task not in tasks:
            continue
        if split not in splits:
            continue
        records.extend(parse_json_file(path))
        if limit is not None and len(records) >= limit:
            return records[:limit]
    return records


def load_checkpoint(path: Path) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    if not path.is_file():
        return results
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid checkpoint JSON at line {line_number}") from exc
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            results[item["id"]] = item
    return results


def append_checkpoint(path: Path, item: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file_handle:
        file_handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def used_detectors(findings: object) -> list[str]:
    if not isinstance(findings, list):
        return []
    return sorted(
        {
            detector
            for finding in findings
            if isinstance(finding, dict)
            for detector in finding.get("detectors", [])
            if isinstance(detector, str)
        }
    )


async def redact_record(service: Any, record: DatasetRecord) -> dict[str, object]:
    started = perf_counter()
    try:
        response = await service.redact(
            record.text,
            tenant="default",
            request_id=f"fincuge-{uuid4().hex}",
        )
        body = response.body
        redacted_text = str(body["redacted_text"])
        return {
            "id": record.record_id,
            "task": record.task,
            "split": record.split,
            "source_file": record.source_file,
            "source_index": record.source_index,
            "original_text": record.text,
            "redacted_text": redacted_text,
            "status": "success",
            "taxonomy_version": TAXONOMY_VERSION,
            "changed": redacted_text != record.text,
            "summary": body.get("summary", {}),
            "findings": body.get("findings", []),
            "detectors": used_detectors(body.get("findings")),
            "elapsed_ms": int((perf_counter() - started) * 1000),
        }
    except Exception as exc:  # noqa: BLE001
        details = getattr(exc, "details", None)
        return {
            "id": record.record_id,
            "task": record.task,
            "split": record.split,
            "source_file": record.source_file,
            "source_index": record.source_index,
            "original_text": record.text,
            "redacted_text": "",
            "status": "failed",
            "taxonomy_version": TAXONOMY_VERSION,
            "changed": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
            "error_details": details if isinstance(details, dict) else {},
            "elapsed_ms": int((perf_counter() - started) * 1000),
        }


async def process_records(
    records: list[DatasetRecord],
    *,
    checkpoint_path: Path,
    dictionary_path: Path | None,
    workers: int,
    resume: bool,
) -> dict[str, dict[str, object]]:
    prior = load_checkpoint(checkpoint_path) if resume else {}
    if not resume and checkpoint_path.exists():
        checkpoint_path.unlink()
    pending = [
        record
        for record in records
        if prior.get(record.record_id, {}).get("status") != "success"
        or prior.get(record.record_id, {}).get("taxonomy_version") != TAXONOMY_VERSION
    ]
    if not pending:
        return prior

    settings = Settings.load()
    service, configured_detectors = build_service(settings, dictionary_path=dictionary_path)
    semaphore = asyncio.Semaphore(workers)
    completed = 0

    async def run_one(record: DatasetRecord) -> dict[str, object]:
        async with semaphore:
            result = await redact_record(service, record)
            result["configured_detectors"] = sorted(configured_detectors)
            return result

    try:
        for start in range(0, len(pending), workers):
            batch = pending[start : start + workers]
            for item in await asyncio.gather(*(run_one(record) for record in batch)):
                prior[str(item["id"])] = item
                append_checkpoint(checkpoint_path, item)
                completed += 1
                if completed == 1 or completed % 10 == 0 or completed == len(pending):
                    failures = sum(value.get("status") == "failed" for value in prior.values())
                    print(
                        f"进度 {completed}/{len(pending)}；累计结果 {len(prior)}；失败 {failures}",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        await service.close()
    return prior


def excel_safe(value: object) -> str:
    text = ILLEGAL_EXCEL_CHARS.sub("", str(value))
    if len(text) <= EXCEL_CELL_LIMIT:
        return text
    marker = "\n[内容超过 Excel 单元格限制，已截断]"
    return text[: EXCEL_CELL_LIMIT - len(marker)] + marker


def write_excel(path: Path, records: list[DatasetRecord], results: dict[str, dict[str, object]]) -> None:
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise RuntimeError("生成 Excel 需要安装 openpyxl") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("脱敏结果")
    sheet.append(["id", "原始输入", "脱敏结果"])
    for record in records:
        item = results.get(record.record_id, {})
        sheet.append(
            [
                excel_safe(record.record_id),
                excel_safe(record.text),
                excel_safe(item.get("redacted_text", "")),
            ]
        )
    workbook.save(path)


def residual_categories(text: str) -> list[str]:
    scrubbed = re.sub(r"<[A-Z][A-Z0-9_]*:\d+>", "", text)
    return [name for name, pattern in RESIDUAL_PATTERNS.items() if pattern.search(scrubbed)]


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def build_metrics(
    records: list[DatasetRecord], results: dict[str, dict[str, object]]
) -> dict[str, object]:
    selected = [results[record.record_id] for record in records if record.record_id in results]
    success = [item for item in selected if item.get("status") == "success"]
    failures = [item for item in selected if item.get("status") == "failed"]
    changed = [item for item in success if item.get("changed")]
    residuals: Counter[str] = Counter()
    residual_records: list[dict[str, object]] = []
    labels: Counter[str] = Counter()
    detectors: Counter[str] = Counter()
    tasks: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    latencies: list[int] = []

    for item in success:
        summary = item.get("summary", {})
        if isinstance(summary, dict):
            labels.update(summary.get("by_label", {}))
        detectors.update(item.get("detectors", []))
        latency = int(item.get("elapsed_ms", 0))
        latencies.append(latency)
        key = (str(item.get("task")), str(item.get("split")))
        tasks[key]["records"] += 1
        tasks[key]["changed"] += int(bool(item.get("changed")))
        tasks[key]["findings"] += int(summary.get("finding_count", 0)) if isinstance(summary, dict) else 0
        categories = residual_categories(str(item.get("redacted_text", "")))
        residuals.update(categories)
        if categories and len(residual_records) < 100:
            residual_records.append(
                {
                    "id": item.get("id"),
                    "categories": categories,
                    "excerpt": str(item.get("redacted_text", ""))[:240],
                }
            )

    task_rows = [
        {
            "task": task,
            "split": split,
            "records": values["records"],
            "changed": values["changed"],
            "findings": values["findings"],
        }
        for (task, split), values in sorted(tasks.items())
    ]
    return {
        "generated_at": datetime.now().astimezone().isoformat(),
        "selected_records": len(records),
        "completed_records": len(selected),
        "succeeded": len(success),
        "failed": len(failures),
        "changed": len(changed),
        "unchanged": len(success) - len(changed),
        "finding_count": sum(labels.values()),
        "by_label": dict(labels.most_common()),
        "by_detector": dict(detectors.most_common()),
        "residual_candidates": dict(residuals.most_common()),
        "residual_samples": residual_records,
        "latency_ms": {
            "average": round(sum(latencies) / len(latencies)) if latencies else 0,
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "max": max(latencies, default=0),
        },
        "task_splits": task_rows,
        "failures": [
            {
                "id": item.get("id"),
                "error_type": item.get("error_type"),
                "error": item.get("error"),
                "error_details": item.get("error_details", {}),
            }
            for item in failures[:200]
        ],
    }


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def rows_from_mapping(mapping: dict[str, object], value_header: str) -> str:
    return "".join(
        f"<tr><td>{esc(key)}</td><td>{esc(value)}</td></tr>"
        for key, value in mapping.items()
    ) or f"<tr><td colspan='2'>暂无{esc(value_header)}</td></tr>"


def write_report(path: Path, metrics: dict[str, object], excel_path: Path) -> None:
    task_rows = "".join(
        f"<tr><td>{esc(item['task'])}</td><td>{esc(item['split'])}</td>"
        f"<td>{item['records']}</td><td>{item['changed']}</td><td>{item['findings']}</td></tr>"
        for item in metrics["task_splits"]
    )
    failure_rows = "".join(
        f"<tr><td>{esc(item['id'])}</td><td>{esc(item['error_type'])}</td>"
        f"<td>{esc(item['error'])}</td></tr>"
        for item in metrics["failures"]
    ) or "<tr><td colspan='3'>无失败记录</td></tr>"
    sample_rows = "".join(
        f"<tr><td>{esc(item['id'])}</td><td>{esc(', '.join(item['categories']))}</td>"
        f"<td>{esc(item['excerpt'])}</td></tr>"
        for item in metrics["residual_samples"][:50]
    ) or "<tr><td colspan='3'>未发现规则可识别的残留候选</td></tr>"
    latency = metrics["latency_ms"]
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    changed_rate = (
        metrics["changed"] / metrics["succeeded"] * 100 if metrics["succeeded"] else 0
    )
    content = f"""<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>BBT-FinCUGE 脱敏执行评估</title><style>
:root{{--bg:#f3f6f5;--paper:#fff;--ink:#1b2926;--muted:#66736f;--line:#d5dedb;--accent:#126758;--warn:#9b6100;--bad:#a43830}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.65}}header{{padding:44px max(20px,calc((100vw - 1120px)/2));color:#fff;background:#153f37;border-bottom:5px solid #d0a13a}}h1{{margin:0;font:700 2.35rem Georgia,"Microsoft YaHei",serif}}header p{{color:#d5ebe5}}.layout{{max-width:1120px;margin:auto;padding:26px 20px;display:grid;grid-template-columns:220px minmax(0,1fr);gap:22px}}nav{{position:sticky;top:16px;align-self:start;padding:16px;background:var(--paper);border:1px solid var(--line);border-radius:8px}}nav a{{display:block;padding:4px 0;color:var(--muted);text-decoration:none}}section{{margin-bottom:18px;padding:22px;background:var(--paper);border:1px solid var(--line);border-radius:8px}}h2{{margin:0 0 14px;color:#17463e}}.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}}.metric{{padding:14px;border:1px solid var(--line);border-radius:7px;background:#fafcfb}}.metric b{{display:block;color:var(--accent);font-size:1.55rem}}.callout{{padding:13px 15px;border-left:4px solid var(--warn);background:#fff5dd}}table{{width:100%;border-collapse:collapse;font-size:.87rem}}th,td{{padding:8px;border:1px solid var(--line);text-align:left;vertical-align:top}}th{{background:#eaf1ef}}.scroll{{overflow:auto}}code{{padding:1px 4px;background:#e8efec;border-radius:3px}}footer{{padding:22px;text-align:center;color:var(--muted)}}
@media(max-width:760px){{.layout{{display:block}}nav{{position:static;margin-bottom:16px}}.metrics{{grid-template-columns:1fr 1fr}}}}
@media print{{body{{background:#fff}}nav{{display:none}}.layout{{display:block;max-width:none}}section{{break-inside:auto}}}}
</style></head><body><header><h1>BBT-FinCUGE 脱敏执行评估</h1><p>核心规则、企业字典与本地 LLM 的批量执行统计</p></header><div class='layout'><nav><strong>目录</strong><a href='#summary'>执行概览</a><a href='#tasks'>任务统计</a><a href='#labels'>标签分布</a><a href='#residual'>疑似残留</a><a href='#failures'>失败记录</a><a href='#method'>评估口径</a></nav><main>
<section id='summary'><h2>执行概览</h2><div class='metrics'><div class='metric'><b>{metrics['completed_records']}</b>已完成</div><div class='metric'><b>{metrics['succeeded']}</b>成功</div><div class='metric'><b>{metrics['failed']}</b>失败</div><div class='metric'><b>{metrics['changed']}</b>发生脱敏</div><div class='metric'><b>{metrics['finding_count']}</b>命中总数</div></div><p>成功记录中 {changed_rate:.1f}% 的文本发生了替换；未变化 {metrics['unchanged']} 条。Excel：<code>{esc(excel_path)}</code></p><p>耗时：平均 {latency['average']} ms，P50 {latency['p50']} ms，P95 {latency['p95']} ms，最大 {latency['max']} ms。</p></section>
<section id='tasks'><h2>任务与切分</h2><div class='scroll'><table><thead><tr><th>任务</th><th>切分</th><th>成功记录</th><th>发生脱敏</th><th>命中数</th></tr></thead><tbody>{task_rows}</tbody></table></div></section>
<section id='labels'><h2>命中分布</h2><div class='scroll'><table><thead><tr><th>标签</th><th>次数</th></tr></thead><tbody>{rows_from_mapping(metrics['by_label'], '命中')}</tbody></table></div><h2 style='margin-top:20px'>检测来源</h2><div class='scroll'><table><thead><tr><th>检测器</th><th>涉及记录数</th></tr></thead><tbody>{rows_from_mapping(metrics['by_detector'], '来源')}</tbody></table></div></section>
<section id='residual'><h2>疑似敏感残留</h2><div class='callout'>这里是启发式复查候选，不是准确率。它只检查脱敏结果中仍然符合邮箱、手机、身份证、账号、税号、地址和人员字段格式的文本，可能包含误报。</div><div class='scroll'><table><thead><tr><th>候选类别</th><th>记录数</th></tr></thead><tbody>{rows_from_mapping(metrics['residual_candidates'], '残留')}</tbody></table></div><h2 style='margin-top:20px'>抽样</h2><div class='scroll'><table><thead><tr><th>ID</th><th>类别</th><th>脱敏结果片段</th></tr></thead><tbody>{sample_rows}</tbody></table></div></section>
<section id='failures'><h2>失败记录</h2><div class='scroll'><table><thead><tr><th>ID</th><th>错误类型</th><th>错误信息</th></tr></thead><tbody>{failure_rows}</tbody></table></div></section>
<section id='method'><h2>评估口径</h2><p>数据集没有人工标注的敏感信息位置，因此本报告不计算准确率、召回率或漏报率。报告统计替换覆盖、标签分布、检测来源、执行耗时和可由确定性格式再次检出的疑似残留。真正的识别质量仍需抽样人工标注或建立 expected_after 基准。</p><p>Excel 单元格最大长度为 32,767 字符；超长文本会在 Excel 中截断，完整结果仍保存在检查点 JSONL。</p></section>
</main></div><footer>生成时间：{esc(generated)}</footer></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def parse_csv_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Redact BBT-FinCUGE records and export id/original/redacted to Excel."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: <dataset-root>/privacy_gateway_results",
    )
    parser.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated tasks, or all",
    )
    parser.add_argument(
        "--splits",
        default="problem",
        help="Comma-separated train,eval,problem (default: problem)",
    )
    parser.add_argument("--limit", type=int, help="Global record limit for smoke testing")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent records")
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=project_root / "policies" / "dictionary.example.yaml",
    )
    parser.add_argument("--no-resume", action="store_true", help="Start a new checkpoint")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild Excel and report from the existing checkpoint",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else dataset_root / "privacy_gateway_results"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "fincuge_redaction_checkpoint.jsonl"
    excel_path = output_dir / "fincuge_redaction_results.xlsx"
    report_path = output_dir / "fincuge_redaction_evaluation.html"
    metrics_path = output_dir / "fincuge_redaction_evaluation.json"

    tasks = None if args.tasks.strip().lower() == "all" else parse_csv_set(args.tasks)
    splits = parse_csv_set(args.splits)
    if not splits <= {"train", "eval", "problem"}:
        print("ERROR: --splits only supports train,eval,problem", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("ERROR: --workers must be at least 1", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit <= 0:
        print("ERROR: --limit must be positive", file=sys.stderr)
        return 2

    try:
        records = discover_records(
            dataset_root,
            tasks=tasks,
            splits=splits,
            limit=args.limit,
        )
        if not records:
            raise ValueError("No matching dataset records")
        if args.report_only:
            results = load_checkpoint(checkpoint)
        else:
            dictionary = args.dictionary.expanduser().resolve() if args.dictionary else None
            results = asyncio.run(
                process_records(
                    records,
                    checkpoint_path=checkpoint,
                    dictionary_path=dictionary,
                    workers=args.workers,
                    resume=not args.no_resume,
                )
            )
        write_excel(excel_path, records, results)
        metrics = build_metrics(records, results)
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_report(report_path, metrics, excel_path)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"记录：{len(records)}；已完成：{metrics['completed_records']}")
    print(f"Excel：{excel_path}")
    print(f"报告：{report_path}")
    print(f"检查点：{checkpoint}")
    return 0 if metrics["completed_records"] == len(records) and metrics["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
