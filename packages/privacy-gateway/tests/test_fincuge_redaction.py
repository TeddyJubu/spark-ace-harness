from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def load_script():
    path = Path(__file__).parents[1] / "test" / "fincuge_redaction.py"
    spec = importlib.util.spec_from_file_location("fincuge_redaction", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_parse_problem_schemas(tmp_path: Path) -> None:
    script = load_script()

    finre = tmp_path / "FinCUGE_Publish" / "finre" / "problem_list.json"
    write_json(finre, [{"id": 7, "input": ["甲", "乙", "甲与乙签订合同"]}])
    records = script.parse_json_file(finre)
    assert records[0].record_id == "finre/problem/7"
    assert records[0].text == "甲与乙签订合同"

    finnsp = tmp_path / "FinCUGE_Publish" / "finnsp" / "problem_list.json"
    write_json(finnsp, [{"id": 8, "input": ["短文本", "这是更长的正文文本", "主体"]}])
    assert script.parse_json_file(finnsp)[0].text == "这是更长的正文文本"


def test_parse_array_schemas_and_limit(tmp_path: Path) -> None:
    script = load_script()
    root = tmp_path
    write_json(
        root / "FinCUGE_Publish" / "finese" / "train_list.json",
        [["source-id", "正文", "标签", "主体"]],
    )
    write_json(
        root / "FinCUGE_Publish" / "finre" / "eval_list.json",
        [["头实体", "尾实体", "关系", "关系正文"]],
    )
    records = script.discover_records(
        root,
        tasks={"finese", "finre"},
        splits={"train", "eval"},
        limit=2,
    )
    assert [(record.record_id, record.text) for record in records] == [
        ("finese/train/source-id", "正文"),
        ("finre/eval/0", "关系正文"),
    ]


def test_metrics_report_changed_failures_and_residuals() -> None:
    script = load_script()
    records = [
        script.DatasetRecord("task/problem/1", "task", "problem", "a.json", 0, "邮箱a@b.com"),
        script.DatasetRecord("task/problem/2", "task", "problem", "a.json", 1, "电话13800138000"),
    ]
    results = {
        "task/problem/1": {
            "id": "task/problem/1",
            "task": "task",
            "split": "problem",
            "status": "success",
            "changed": True,
            "redacted_text": "邮箱<EMAIL:1>",
            "summary": {"finding_count": 1, "by_label": {"private_email": 1}},
            "detectors": ["rules"],
            "elapsed_ms": 10,
        },
        "task/problem/2": {
            "id": "task/problem/2",
            "task": "task",
            "split": "problem",
            "status": "success",
            "changed": False,
            "redacted_text": "电话13800138000",
            "summary": {"finding_count": 0, "by_label": {}},
            "detectors": [],
            "elapsed_ms": 20,
        },
    }
    metrics = script.build_metrics(records, results)
    assert metrics["changed"] == 1
    assert metrics["unchanged"] == 1
    assert metrics["by_label"] == {"private_email": 1}
    assert metrics["residual_candidates"] == {"phone": 1}
