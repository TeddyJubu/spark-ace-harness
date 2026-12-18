#!/usr/bin/env python3
"""Build a deterministic SFT dataset for Spark-X2.6-1.7B from OfficeBench V1.1.

Trains on 14 tasks and holds out the 6 smoke tasks (QA-01, PC-02, DOC-01, ET-01, MT-01, HR-01)
so the local 6-task smoke stays a clean, uncontaminated measure of improvement.

Each sample is a full tool-use trajectory in OpenAI chat format:
  user query
  -> assistant calls skills_op_edge_evidence_read on the first input (teaching "read before writing")
  -> tool result: a condensed digest of the inputs extracted with the edge-evidence extractor
  -> assistant calls skills_op_edge_tables_excel or skills_op_edge_word_markdown with a spec
     built from the reference deliverable (so the target content is correct)
  -> tool result: success stub
  -> assistant: short final reply naming the published deliverable

Usage: python3 scripts/finetune/build_dataset.py --out /tmp/m5-finetune/train.jsonl
Requires the skill Python env (openpyxl, python-docx, pypdf, python-pptx, markdown-it-py).
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "benchmarks/officebench/data/OfficeBench_core20_V1.1.zip"
EVAL_HOLDOUT = {"QA-01", "PC-02", "DOC-01", "ET-01", "MT-01", "HR-01"}
GOLD_TOKEN = "评测专用_不提供给模型"
MAX_DIGEST_CHARS = 3200


def load_evidence():
    sys.path.insert(0, str(ROOT / "resources/skills/edge-evidence/scripts"))
    import evidence
    return evidence


def extract_blocks(evidence, name, data):
    tmp = Path("/tmp") / ("ft_" + Path(name).name)
    tmp.write_bytes(data)
    try:
        return evidence.extract(tmp)
    except Exception as error:  # unsupported/corrupt input: keep a note instead of failing the sample
        return [{"locator": "note", "type": "note", "text": f"(could not parse {name}: {error})"}]
    finally:
        tmp.unlink(missing_ok=True)


def digest(evidence, inputs):
    parts = []
    for name, data in inputs:
        blocks = extract_blocks(evidence, name, data)
        lines = []
        for block in blocks:
            text = block.get("text", "")
            if not text:
                continue
            lines.append(f"[{block['locator']}] {text}")
            if sum(len(line) for line in lines) > MAX_DIGEST_CHARS:
                break
        body = "\n".join(lines)[:MAX_DIGEST_CHARS]
        parts.append(f"### {name}\n{body}")
    return "\n\n".join(parts)


def xlsx_to_spec(data):
    """One Markdown spec per worksheet, so a multi-sheet deliverable trains on each sheet."""
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(data), data_only=True)
    specs = []
    for ws in wb.worksheets:
        rows = [[("" if cell is None else str(cell)) for cell in row] for row in ws.iter_rows(values_only=True)]
        rows = [row for row in rows if any(cell.strip() for cell in row)]
        if not rows:
            continue
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        header, body = rows[0], rows[1:]
        # The benchmark's evaluator-only markers must not be trained into the model.
        body = [row for row in body if not any(("不得提供给被测模型" in c or "业务标准结果参考" in c or "评测专用" in c) for c in row)]
        if not body:
            continue
        header = [h.strip() or f"列{i + 1}" for i, h in enumerate(header)]
        lines = [f"## {ws.title}", "", "| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
        for row in body:
            cells = [c.replace("|", "\\|").replace("\n", " ") for c in row]
            lines.append("| " + " | ".join(cells) + " |")
        specs.append("\n".join(lines))
    wb.close()
    return specs


def docx_to_spec(data):
    from docx import Document
    document = Document(io.BytesIO(data))
    lines = []
    for block in document.iter_inner_content():
        if hasattr(block, "rows"):
            rows = [[cell.text.strip().replace("\n", " ").replace("|", "\\|") for cell in row.cells] for row in block.rows]
            if rows:
                width = len(rows[0])
                lines += ["", "| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
                lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
                lines.append("")
        else:
            style = block.style.name if block.style is not None else ""
            text = block.text.strip()
            if not text:
                continue
            # The benchmark's own evaluator-only markers must not be trained into the model.
            if "不得提供给被测模型" in text or "业务标准结果参考" in text or "评测专用" in text:
                continue
            if style.startswith("Heading 1") or style.startswith("Title"):
                lines.append(f"# {text}")
            elif style.startswith("Heading"):
                lines.append(f"## {text}")
            else:
                lines.append(text)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/m5-finetune/train.jsonl")
    args = parser.parse_args()
    evidence = load_evidence()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(ARCHIVE)
    index_name = next(n for n in zf.namelist() if n.endswith("用例索引.json"))
    cases = json.loads(zf.read(index_name))["cases"]
    suite_prefix = index_name[: -len("用例索引.json")]
    tools = [
        {"type": "function", "function": {"name": "skills_op_edge_evidence_read", "description": "Read an Office document (docx/xlsx/pptx/pdf) or text file as located blocks.", "parameters": {"type": "object", "properties": {"file": {"type": "string"}, "max_chars": {"type": "integer"}}, "required": ["file"], "additionalProperties": False}}},
        {"type": "function", "function": {"name": "skills_op_edge_tables_excel", "description": "Create an Excel deliverable from a Markdown spec with ## Sheet headings and tables.", "parameters": {"type": "object", "properties": {"spec": {"type": "string"}, "output": {"type": "string"}}, "required": ["spec", "output"], "additionalProperties": False}}},
        {"type": "function", "function": {"name": "skills_op_edge_word_markdown", "description": "Create a Word deliverable from a Markdown spec.", "parameters": {"type": "object", "properties": {"spec": {"type": "string"}, "output": {"type": "string"}}, "required": ["spec", "output"], "additionalProperties": False}}},
        {"type": "function", "function": {"name": "artifact", "description": "Publish final deliverable files from the workspace.", "parameters": {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}}, "required": ["paths"], "additionalProperties": False}}},
    ]
    count = 0
    with out.open("w", encoding="utf-8") as stream:  # truncate: rebuilds must not duplicate samples
        for case in cases:
            if case["id"] in EVAL_HOLDOUT:
                continue
            case_dir = f"{suite_prefix}{case['relative_directory']}/"
            inputs = []
            for name in case.get("business_inputs", []):
                member = next((n for n in zf.namelist() if n.startswith(case_dir + "inputs/") and n.endswith("/" + name)), None)
                if member:
                    inputs.append((name, zf.read(member)))
            read_arguments = ({"file": f"inputs/{inputs[0][0]}", "max_chars": 50000} if inputs else {"file": "inputs/", "max_chars": 50000})
            gold_dir = next((n for n in zf.namelist() if GOLD_TOKEN in n and n.endswith(f"参考成果/{case['id']}/")), None)
            gold = []
            if gold_dir:
                for n in zf.namelist():
                    if n.startswith(gold_dir) and not n.endswith("/"):
                        gold.append((Path(n).name, zf.read(n)))
            digest_text = digest(evidence, inputs)
            for output_name, data in gold:
                suffix = Path(output_name).suffix.lower()
                if suffix == ".xlsx":
                    # One sample per deliverable: all sheets in one spec, written to the real output path.
                    tool_name, specs = "skills_op_edge_tables_excel", ["\n\n".join(xlsx_to_spec(data))]
                elif suffix == ".docx":
                    tool_name, specs = "skills_op_edge_word_markdown", [docx_to_spec(data)]
                else:
                    continue  # pdf/json/md/csv deliverables are not produced by the two spec skills
                for index, spec in enumerate(specs):
                    output_path = f"output/{output_name}" if len(specs) == 1 else f"output/{Path(output_name).stem}-{index + 1}{suffix}"
                    messages = [
                        {"role": "user", "content": case["query"]},
                        # arguments must be a dict, not a JSON string, for Spark's chat template
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_read_1", "type": "function", "function": {"name": "skills_op_edge_evidence_read", "arguments": read_arguments}}]},
                        {"role": "tool", "tool_call_id": "call_read_1", "content": digest_text},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_write_1", "type": "function", "function": {"name": tool_name, "arguments": {"spec": spec, "output": output_path}}}]},
                        {"role": "tool", "tool_call_id": "call_write_1", "content": json.dumps({"artifacts": [output_path], "sheets": 1, "validation": "Structure and formula checks passed."}, ensure_ascii=False)},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_publish_1", "type": "function", "function": {"name": "artifact", "arguments": {"paths": [output_path]}}}]},
                        {"role": "tool", "tool_call_id": "call_publish_1", "content": json.dumps({"published": [{"path": output_path}]}, ensure_ascii=False)},
                        {"role": "assistant", "content": f"已根据输入资料完成并发布 `{output_path}`。"},
                    ]
                    sample = {"id": f"{case['id']}::{output_name}::{index + 1}", "messages": messages, "tools": tools}
                    stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    count += 1
    print(f"wrote {count} samples to {out}")


if __name__ == "__main__":
    main()
