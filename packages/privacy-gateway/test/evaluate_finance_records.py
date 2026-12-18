"""Evaluate per-record finance redaction outputs without requiring gold annotations."""

from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from privacy_gateway.detectors.local_llm import DEFAULT_LABELS, _extract_json

DEFAULT_RECORDS_DIR = Path(r"results/finance/records")
BUSINESS_OFFSET_RECOVERY_LABELS = {"customer_supplier", "project_code"}
INTENTIONALLY_ALLOWED_LABELS = {"public_information", "job_title"}

PERSON_CONTEXT = re.compile(
    r"(?:董事长|总经理|记者|作者|联系人|负责人|法定代表人|分析师|经办人)"
    r"(?:是|为|：|:|\s){0,3}(?P<value>[\u4e00-\u9fff·]{2,4})"
)
ORGANIZATION = re.compile(
    r"(?P<value>(?:[A-Za-z][A-Za-z0-9 .()（）&,-]{2,48}"
    r"(?:Limited|Ltd\.?|Inc\.?|Corp\.?)|"
    r"[\u4e00-\u9fffA-Za-z0-9（）()·]{2,32}"
    r"(?:股份有限公司|有限责任公司|有限公司|集团|银行|证券|保险|基金|医药|科技|股份)))"
)


def load_records(records_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(records_dir.glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(item, dict):
            raise TypeError(f"Record must be an object: {path}")
        item["_file"] = path.name
        records.append(item)
    return records


def accepted_findings(record: dict[str, Any]) -> list[dict[str, Any]]:
    response = record.get("response")
    if not isinstance(response, dict):
        return []
    text = str(record.get("text", ""))
    result = []
    for finding in response.get("findings", []):
        if not isinstance(finding, dict):
            continue
        try:
            start, end = int(finding["start"]), int(finding["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= start < end <= len(text):
            continue
        result.append({**finding, "value": text[start:end]})
    return result


def raw_model_findings(record: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for call_index, call in enumerate(record.get("model_calls", [])):
        if not isinstance(call, dict) or not call.get("findings_schema_ok"):
            continue
        content = call.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        try:
            payload = _extract_json(content)
        except Exception:  # noqa: BLE001
            continue
        for finding in payload.get("findings", []):
            if not isinstance(finding, dict):
                continue
            value = str(finding.get("text", "")).strip()
            label = str(finding.get("label", "")).strip()
            if not value or not label:
                continue
            try:
                start, end = int(finding["start"]), int(finding["end"])
            except (KeyError, TypeError, ValueError):
                start, end = -1, -1
            result.append(
                {
                    "label": label,
                    "value": value,
                    "start": start,
                    "end": end,
                    "call_index": call_index,
                }
            )
    return result


def group_raw_candidates(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for finding in findings:
        grouped[(finding["label"], finding["value"])].append(finding)
    return [
        {"label": label, "value": value, "raw_findings": candidates}
        for (label, value), candidates in grouped.items()
    ]


def classify_dropped_candidate(
    candidate: dict[str, Any],
    text: str,
    accepted: list[dict[str, Any]],
) -> str:
    label, value = candidate["label"], candidate["value"]
    occurrences = text.count(value)
    if label not in DEFAULT_LABELS:
        return "unsupported_label"
    if occurrences == 0:
        return "model_text_not_in_input"
    occurrence_spans = [match.span() for match in re.finditer(re.escape(value), text)]
    overlap = any(
        start < int(item["end"]) and end > int(item["start"])
        for start, end in occurrence_spans
        for item in accepted
    )
    if (label, value) in {(item["label"], item["value"]) for item in accepted}:
        return "accepted_candidate_still_present"
    if overlap:
        return "partially_protected_overlap"
    exact_offset = any(
        0 <= item["start"] < item["end"] <= len(text)
        and text[item["start"] : item["end"]] == value
        for item in candidate["raw_findings"]
    )
    if exact_offset:
        return "valid_candidate_removed_later"
    if occurrences > 1 and label not in BUSINESS_OFFSET_RECOVERY_LABELS:
        return "ambiguous_repeat_with_bad_offsets"
    if occurrences == 1:
        return "unique_value_recovery_failed"
    return "offset_or_boundary_validation"


def heuristic_residuals(text: str, redacted_text: str) -> list[dict[str, str]]:
    residuals: dict[tuple[str, str], dict[str, str]] = {}
    for label, pattern in (
        ("private_person", PERSON_CONTEXT),
        ("organization_name", ORGANIZATION),
    ):
        for match in pattern.finditer(text):
            value = match.group("value").strip(" ，,。；;：:")
            if len(value) < 2 or value not in redacted_text:
                continue
            if value in {"股份", "有限公司", "集团", "银行", "证券", "基金"}:
                continue
            residuals[(label, value)] = {"label": label, "value": value}
    return list(residuals.values())[:20]


def evaluate(records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    status_counts: Counter[str] = Counter()
    accepted_labels: Counter[str] = Counter()
    detector_counts: Counter[str] = Counter()
    dropped_labels: Counter[str] = Counter()
    dropped_reasons: Counter[str] = Counter()
    provider_errors: Counter[str] = Counter()
    rows = []
    totals = Counter()

    for record in records:
        status = str(record.get("status", "unknown"))
        status_counts[status] += 1
        text = str(record.get("text", ""))
        response = record.get("response") if isinstance(record.get("response"), dict) else {}
        redacted_text = str(response.get("redacted_text", ""))
        accepted = accepted_findings(record)
        masked = [finding for finding in accepted if finding.get("action") == "mask"]
        for finding in masked:
            accepted_labels[str(finding.get("label"))] += 1
            detector_counts.update(
                detector
                for detector in finding.get("detectors", [])
                if isinstance(detector, str)
            )

        raw = raw_model_findings(record)
        candidates = group_raw_candidates(raw)
        accepted_pairs = {(item["label"], item["value"]) for item in accepted}
        dropped = []
        hallucinated = []
        for candidate in candidates:
            pair = (candidate["label"], candidate["value"])
            exact_offset = any(
                0 <= item["start"] < item["end"] <= len(text)
                and text[item["start"] : item["end"]] == candidate["value"]
                for item in candidate["raw_findings"]
            )
            totals["raw_candidates_with_valid_offsets"] += exact_offset
            totals["raw_candidates_with_invalid_offsets"] += not exact_offset
            if candidate["label"] in INTENTIONALLY_ALLOWED_LABELS:
                totals["intentionally_allowed_candidates"] += 1
                continue
            if candidate["value"] not in text:
                hallucinated.append(
                    {
                        "label": candidate["label"],
                        "value": candidate["value"],
                        "reason": "model_text_not_in_input",
                        "occurrences": 0,
                    }
                )
                totals["hallucinated_candidates"] += 1
                continue
            if candidate["value"] not in redacted_text:
                totals["model_candidates_protected"] += 1
                totals["model_candidates_preserved"] += pair in accepted_pairs
                totals["model_candidates_protected_by_other_mask"] += pair not in accepted_pairs
                continue
            reason = classify_dropped_candidate(candidate, text, accepted)
            detail = {
                "label": candidate["label"],
                "value": candidate["value"],
                "reason": reason,
                "occurrences": text.count(candidate["value"]),
            }
            dropped.append(detail)
            dropped_labels[candidate["label"]] += 1
            dropped_reasons[reason] += 1
            totals["dropped_candidates"] += 1

        residuals = heuristic_residuals(text, redacted_text) if status == "success" else []
        totals["raw_candidates"] += len(candidates)
        totals["accepted_findings"] += len(masked)
        totals["records_with_dropped"] += bool(dropped)
        totals["records_with_residuals"] += bool(residuals)
        totals["zero_final_findings"] += status == "success" and not masked
        totals["zero_final_with_model_candidates"] += (
            status == "success" and not masked and bool(candidates)
        )
        totals["zero_final_without_model_candidates"] += (
            status == "success" and not masked and not candidates
        )
        totals["changed_records"] += status == "success" and redacted_text != text
        totals["restoration_ok"] += record.get("restoration_ok") is True

        for call in record.get("model_calls", []):
            if isinstance(call, dict) and call.get("provider_error_code") is not None:
                provider_errors[str(call["provider_error_code"])] += 1

        issue = (
            "调用失败"
            if status != "success"
            else "模型结果被丢弃"
            if dropped
            else "疑似残留"
            if residuals
            else "最终结果为空"
            if not accepted
            else "正常"
        )
        rows.append(
            {
                "id": record.get("id"),
                "status": status,
                "issue": issue,
                "text_length": len(text),
                "accepted_count": len(masked),
                "raw_candidate_count": len(candidates),
                "dropped_count": len(dropped),
                "heuristic_residual_count": len(residuals),
                "elapsed_seconds": record.get("elapsed_seconds"),
                "accepted_labels": sorted({item["label"] for item in masked}),
                "dropped": dropped,
                "hallucinated": hallucinated,
                "heuristic_residuals": residuals,
                "text": text,
                "redacted_text": redacted_text,
                "error": record.get("error"),
            }
        )

    metrics = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "records": len(records),
        "status": dict(status_counts),
        **totals,
        "accepted_by_label": dict(accepted_labels.most_common()),
        "dropped_by_label": dict(dropped_labels.most_common()),
        "dropped_by_reason": dict(dropped_reasons.most_common()),
        "findings_by_detector": dict(detector_counts.most_common()),
        "provider_errors": dict(provider_errors.most_common()),
        "gold_annotation_entities": sum(len(item.get("entities") or []) for item in records),
    }
    return metrics, rows


def write_html(path: Path, metrics: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    payload = json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False).replace("</", "<\\/")
    generated = html.escape(str(metrics["generated_at"]))
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>金融脱敏效果诊断</title><style>
:root{{--bg:#f4f6f8;--paper:#fff;--ink:#17212b;--muted:#65717d;--line:#d9e0e6;--blue:#315f85;--amber:#a86514;--red:#a33a35;--green:#31715d}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI","Microsoft YaHei",sans-serif;letter-spacing:0;line-height:1.55}}header{{padding:30px max(20px,calc((100vw - 1240px)/2));background:#253746;color:#fff}}header h1{{margin:0 0 6px;font-size:28px}}header p{{margin:0;color:#dce5ec}}main{{max-width:1240px;margin:auto;padding:22px}}.notice{{padding:14px 16px;background:#fff8e8;border-left:4px solid var(--amber);margin-bottom:18px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:18px}}.card{{background:var(--paper);border:1px solid var(--line);padding:14px;border-radius:6px}}.card b{{display:block;font-size:24px;color:var(--blue)}}section{{background:var(--paper);border:1px solid var(--line);padding:18px;margin-bottom:18px;border-radius:6px}}h2{{margin:0 0 14px;font-size:19px}}.bars{{display:grid;gap:8px}}.bar-row{{display:grid;grid-template-columns:250px 1fr 70px;align-items:center;gap:10px}}.track{{height:12px;background:#edf1f4}}.fill{{height:100%;background:var(--blue)}}.filters{{display:grid;grid-template-columns:1fr 190px 190px auto auto;gap:8px;margin-bottom:12px}}input,select,button{{font:inherit;border:1px solid #bdc8d1;background:#fff;padding:8px 10px;border-radius:4px}}button{{cursor:pointer;color:#fff;background:var(--blue);border-color:var(--blue)}}button.secondary{{color:var(--ink);background:#fff;border-color:#9eabb6}}button:focus,input:focus,select:focus{{outline:3px solid #b8d4e8;outline-offset:1px}}.table-wrap{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{position:sticky;top:0;background:#edf2f6}}tbody tr{{cursor:pointer}}tbody tr:hover{{background:#f5f8fa}}.pill{{display:inline-block;padding:2px 7px;border:1px solid var(--line);border-radius:10px;white-space:nowrap}}.bad{{color:var(--red)}}.warn{{color:var(--amber)}}.good{{color:var(--green)}}.pager{{display:flex;justify-content:space-between;align-items:center;margin-top:12px}}dialog{{width:min(1000px,94vw);max-height:88vh;border:1px solid var(--line);border-radius:7px;padding:0}}dialog::backdrop{{background:#0f172a88}}.dialog-head{{position:sticky;top:0;display:flex;justify-content:space-between;align-items:center;padding:12px 16px;background:#edf2f6}}.dialog-body{{padding:16px;overflow:auto}}pre{{white-space:pre-wrap;word-break:break-word;background:#f4f6f8;padding:12px;border:1px solid var(--line);max-height:260px;overflow:auto}}footer{{padding:18px;text-align:center;color:var(--muted)}}@media(max-width:850px){{.cards{{grid-template-columns:repeat(2,1fr)}}.filters{{grid-template-columns:1fr 1fr}}.filters input{{grid-column:1/-1}}.bar-row{{grid-template-columns:130px 1fr 55px}}}}@media print{{body{{background:#fff}}button,.filters,.pager{{display:none}}main{{max-width:none}}}}
</style></head><body><header><h1>金融脱敏效果诊断</h1><p>区分模型漏报、位置校验丢弃与服务调用失败</p></header><main>
<div class="notice"><strong>评估限制：</strong>这 1,000 条记录的 entities 均为空，无法计算真实 Precision、Recall 或 F1。报告中的“漏检”是依据模型原始候选与高置信上下文残留进行诊断，不等同于人工金标。</div>
<div class="cards" id="cards"></div>
<section><h2>模型候选被丢弃的原因</h2><div class="bars" id="reasonBars"></div></section>
<section><h2>被丢弃的实体类型</h2><div class="bars" id="labelBars"></div></section>
<section><h2>记录明细</h2><div class="filters"><input id="search" aria-label="搜索" placeholder="搜索 ID、原文或实体"><select id="issue" aria-label="问题类型"><option value="">全部问题</option></select><select id="label" aria-label="实体类型"><option value="">全部类型</option></select><button id="export">导出筛选 JSON</button><button class="secondary" id="clear">清除筛选</button></div><div id="count"></div><div class="table-wrap"><table><thead><tr><th>ID</th><th>状态</th><th>诊断</th><th>最终实体</th><th>模型候选</th><th>被丢弃</th><th>疑似残留</th><th>耗时</th></tr></thead><tbody id="rows"></tbody></table></div><div class="pager"><button class="secondary" id="prev">上一页</button><span id="page"></span><button class="secondary" id="next">下一页</button></div></section>
</main><dialog id="detail"><div class="dialog-head"><strong id="detailTitle"></strong><button id="close">关闭</button></div><div class="dialog-body" id="detailBody"></div></dialog><footer>生成时间：{generated}</footer>
<script>const DATA={payload};const state={{page:1,pageSize:50}};const $=id=>document.getElementById(id);const fmt=n=>Number(n||0).toLocaleString();
function card(label,value,klass=''){{const d=document.createElement('div');d.className='card';const b=document.createElement('b');b.className=klass;b.textContent=value;const s=document.createElement('span');s.textContent=label;d.append(b,s);return d}}
function renderCards(){{const m=DATA.metrics,c=$('cards');c.replaceChildren(card('记录数',fmt(m.records)),card('成功',fmt(m.status.success||0),'good'),card('调用失败',fmt(m.status.error||0),'bad'),card('最终遮挡实体',fmt(m.accepted_findings)),card('错误偏移候选',fmt(m.raw_candidates_with_invalid_offsets),'warn'),card('模型候选被丢弃',fmt(m.dropped_candidates),'warn'),card('疑似残留记录',fmt(m.records_with_residuals),'warn'))}}
const reasonNames={{ambiguous_repeat_with_bad_offsets:'重复实体 + 错误偏移',unique_value_recovery_failed:'唯一值恢复失败',accepted_candidate_still_present:'已采纳但仍有重复原值残留',partially_protected_overlap:'部分重叠已保护但仍有残留',valid_candidate_removed_later:'有效候选在后处理丢失',offset_or_boundary_validation:'偏移或边界校验失败',unsupported_label:'不支持的标签'}};
function bars(id,obj,names={{}}){{const box=$(id),items=Object.entries(obj),max=Math.max(1,...items.map(x=>x[1]));box.replaceChildren();for(const [key,value] of items){{const row=document.createElement('div');row.className='bar-row';const name=document.createElement('span');name.textContent=names[key]||key;const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';fill.style.width=`${{100*value/max}}%`;track.append(fill);const count=document.createElement('b');count.textContent=fmt(value);row.append(name,track,count);box.append(row)}}}}
function options(){{const issues=[...new Set(DATA.rows.map(r=>r.issue))].sort(),labels=[...new Set(DATA.rows.flatMap(r=>[...r.accepted_labels,...r.dropped.map(x=>x.label),...r.heuristic_residuals.map(x=>x.label)]))].sort();for(const value of issues){{const o=document.createElement('option');o.value=o.textContent=value;$('issue').append(o)}}for(const value of labels){{const o=document.createElement('option');o.value=o.textContent=value;$('label').append(o)}}}}
function filtered(){{const q=$('search').value.trim().toLowerCase(),issue=$('issue').value,label=$('label').value;return DATA.rows.filter(r=>(!issue||r.issue===issue)&&(!label||r.accepted_labels.includes(label)||r.dropped.some(x=>x.label===label)||r.heuristic_residuals.some(x=>x.label===label))&&(!q||JSON.stringify(r).toLowerCase().includes(q)))}}
function td(value,klass=''){{const cell=document.createElement('td');cell.className=klass;cell.textContent=value;return cell}}
function renderRows(){{const data=filtered(),pages=Math.max(1,Math.ceil(data.length/state.pageSize));state.page=Math.min(state.page,pages);const start=(state.page-1)*state.pageSize,body=$('rows');body.replaceChildren();for(const r of data.slice(start,start+state.pageSize)){{const tr=document.createElement('tr');tr.append(td(r.id),td(r.status,r.status==='success'?'good':'bad'),td(r.issue,r.issue==='正常'?'good':'warn'),td(r.accepted_count),td(r.raw_candidate_count),td(r.dropped_count,r.dropped_count?'bad':''),td(r.heuristic_residual_count,r.heuristic_residual_count?'warn':''),td(`${{Number(r.elapsed_seconds||0).toFixed(2)}}s`));tr.addEventListener('click',()=>showDetail(r));body.append(tr)}}$('count').textContent=`筛选结果 ${{data.length}} 条`;$('page').textContent=`第 ${{state.page}} / ${{pages}} 页`;$('prev').disabled=state.page<=1;$('next').disabled=state.page>=pages}}
function heading(text){{const h=document.createElement('h3');h.textContent=text;return h}}function pre(value){{const p=document.createElement('pre'),c=document.createElement('code');c.textContent=typeof value==='string'?value:JSON.stringify(value,null,2);p.append(c);return p}}
function showDetail(r){{$('detailTitle').textContent=`${{r.id}} · ${{r.issue}}`;const b=$('detailBody');b.replaceChildren(heading('被丢弃的模型候选'),pre(r.dropped),heading('启发式疑似残留'),pre(r.heuristic_residuals),heading('原始文本'),pre(r.text),heading('脱敏结果'),pre(r.redacted_text),heading('错误'),pre(r.error||'无'));$('detail').showModal()}}
function exportRows(){{const blob=new Blob([JSON.stringify(filtered(),null,2)],{{type:'application/json;charset=utf-8'}}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='finance-redaction-filtered.json';a.click();URL.revokeObjectURL(a.href)}}
for(const id of ['search','issue','label'])$(id).addEventListener('input',()=>{{state.page=1;renderRows()}});$('clear').onclick=()=>{{$('search').value='';$('issue').value='';$('label').value='';state.page=1;renderRows()}};$('prev').onclick=()=>{{state.page--;renderRows()}};$('next').onclick=()=>{{state.page++;renderRows()}};$('close').onclick=()=>$('detail').close();$('export').onclick=exportRows;renderCards();bars('reasonBars',DATA.metrics.dropped_by_reason,reasonNames);bars('labelBars',DATA.metrics.dropped_by_label);options();renderRows();</script></body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-dir", type=Path, default=DEFAULT_RECORDS_DIR)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    records_dir = args.records_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else records_dir.parent
    )
    records = load_records(records_dir)
    if not records:
        raise SystemExit(f"No JSON records found under {records_dir}")
    metrics, rows = evaluate(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "finance_redaction_evaluation.json"
    html_path = output_dir / "finance_redaction_evaluation.html"
    json_path.write_text(
        json.dumps({"metrics": metrics, "records": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_html(html_path, metrics, rows)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"JSON: {json_path}")
    print(f"HTML: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
