#!/usr/bin/env python3
"""Spark-ACE OfficeBench V1.1 helper: verify integrity, list tasks, and prepare isolated workspaces.

Zero external dependencies (Python 3.10+ stdlib only). Keeps evaluator-only gold answers and
reference outputs strictly outside any prepared agent workspace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVE = BENCHMARK_ROOT / "data" / "OfficeBench_core20_V1.1.zip"
DEFAULT_CHECKSUMS = BENCHMARK_ROOT / "data" / "SHA256SUMS.txt"
EVALUATOR_DIR_TOKEN = "评测专用_不提供给模型"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checksums(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            mapping[parts[1].lstrip("*")] = parts[0].lower()
    return mapping


def load_index(zf: zipfile.ZipFile) -> tuple[str, dict]:
    candidates = [n for n in zf.namelist() if n.endswith("/用例索引.json") or n == "用例索引.json"]
    if not candidates:
        raise FileNotFoundError("用例索引.json not found inside archive")
    index_member = sorted(candidates, key=len)[0]
    suite_prefix = index_member[: -len("用例索引.json")]
    data = json.loads(zf.read(index_member).decode("utf-8"))
    return suite_prefix, data


def safe_write_member(zf: zipfile.ZipFile, member: str, dest: Path, root: Path) -> None:
    resolved_root = root.resolve()
    resolved_dest = dest.resolve()
    if resolved_dest != resolved_root and resolved_root not in resolved_dest.parents:
        raise ValueError(f"Refusing path escape for archive member: {member}")
    if member.endswith("/"):
        resolved_dest.mkdir(parents=True, exist_ok=True)
    else:
        resolved_dest.parent.mkdir(parents=True, exist_ok=True)
        resolved_dest.write_bytes(zf.read(member))


def cmd_verify(args: argparse.Namespace) -> int:
    archive = Path(args.archive).resolve()
    checksums = Path(args.checksums).resolve()
    if not archive.is_file():
        print(f"ERROR: archive not found: {archive}", file=sys.stderr)
        return 1
    actual = sha256_file(archive)
    if checksums.is_file():
        expected_map = parse_checksums(checksums)
        expected = expected_map.get(archive.name)
        if not expected:
            print(f"ERROR: {archive.name} missing from {checksums}", file=sys.stderr)
            return 1
        if actual != expected:
            print(f"ERROR: SHA-256 mismatch\n  expected: {expected}\n  actual:   {actual}", file=sys.stderr)
            return 1
        print(f"OK   SHA-256 verified ({actual[:16]}...)")
    else:
        print(f"WARN checksum file not found: {checksums} (actual sha256={actual})")

    with zipfile.ZipFile(archive, "r") as zf:
        suite_prefix, index = load_index(zf)
        cases = index.get("cases", [])
        names = set(zf.namelist())
        missing = []
        for item in cases:
            rel = item["relative_directory"].rstrip("/")
            case_md = f"{suite_prefix}{rel}/case.md"
            inputs_prefix = f"{suite_prefix}{rel}/inputs/"
            if case_md not in names:
                missing.append(f"{item['id']}: missing case.md")
            if not any(n.startswith(inputs_prefix) and not n.endswith("/") for n in names):
                missing.append(f"{item['id']}: missing inputs/")
        if missing:
            print("ERROR: incomplete suite:", *missing, sep="\n  ", file=sys.stderr)
            return 1
        print(f"OK   Suite {index.get('version', 'unknown')} — {len(cases)} tasks verified")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    archive = Path(args.archive).resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        _, index = load_index(zf)
        cases = index.get("cases", [])
        if args.json:
            print(json.dumps(cases, ensure_ascii=False, indent=2))
            return 0
        print(f"Suite: {index.get('version', 'unknown')} ({len(cases)} tasks)\n")
        print(f"{'ID':<8} {'Format':<18} {'Title':<18} {'Outputs'}")
        print("-" * 78)
        for item in cases:
            outputs = ", ".join(item.get("outputs") or [])
            print(f"{item['id']:<8} {item.get('primary_format', ''):<18} {item.get('title', ''):<18} {outputs}")
    return 0


def extract_case(zf: zipfile.ZipFile, suite_prefix: str, item: dict, workspace: Path, include_case_md: bool) -> dict:
    if workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError(f"Target workspace is not empty: {workspace}")
    workspace.mkdir(parents=True, exist_ok=True)
    rel = item["relative_directory"].rstrip("/")
    inputs_prefix = f"{suite_prefix}{rel}/inputs/"
    case_md = f"{suite_prefix}{rel}/case.md"

    copied = 0
    for member in zf.namelist():
        if EVALUATOR_DIR_TOKEN in member:
            continue
        if member.startswith(inputs_prefix):
            sub = member[len(inputs_prefix):]
            if not sub:
                continue
            safe_write_member(zf, member, workspace / "inputs" / sub, workspace)
            if not member.endswith("/"):
                copied += 1
        elif include_case_md and member == case_md:
            safe_write_member(zf, member, workspace / "case.md", workspace)

    (workspace / "output").mkdir(parents=True, exist_ok=True)
    return {
        "id": item["id"],
        "title": item["title"],
        "workspace": str(workspace.resolve()),
        "input_files": copied,
        "outputs": item.get("outputs") or [],
        "query": item.get("query", ""),
        "followup": item.get("followup"),
    }


def cmd_prepare(args: argparse.Namespace) -> int:
    archive = Path(args.archive).resolve()
    workspace = Path(args.workspace).resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        suite_prefix, index = load_index(zf)
        cases = index.get("cases", [])
        if args.all:
            summaries = []
            for item in cases:
                target = workspace / item["id"]
                summaries.append(extract_case(zf, suite_prefix, item, target, args.with_case_md))
            print(f"Prepared {len(summaries)} isolated workspaces under {workspace}")
            return 0

        by_id = {c["id"].upper(): c for c in cases}
        target_case = by_id.get((args.case or "").upper())
        if not target_case:
            print(f"ERROR: unknown case '{args.case}'. Run 'list' to view valid task IDs.", file=sys.stderr)
            return 1
        summary = extract_case(zf, suite_prefix, target_case, workspace, args.with_case_md)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Spark-ACE OfficeBench V1.1 dataset utility")
    p.add_argument("--archive", default=str(DEFAULT_ARCHIVE), help="Path to OfficeBench_core20_V1.1.zip")
    sub = p.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Verify archive SHA-256 and 20-task structure")
    p_verify.add_argument("--checksums", default=str(DEFAULT_CHECKSUMS), help="Path to SHA256SUMS.txt")
    p_verify.set_defaults(func=cmd_verify)

    p_list = sub.add_parser("list", help="List all 20 benchmark tasks")
    p_list.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_list.set_defaults(func=cmd_list)

    p_prep = sub.add_parser("prepare", help="Prepare an isolated agent workspace (excludes evaluator gold answers)")
    group = p_prep.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", help="Task ID, e.g. QA-01, PC-01, KB-02")
    group.add_argument("--all", action="store_true", help="Prepare all 20 tasks into subdirectories")
    p_prep.add_argument("--workspace", required=True, help="Empty directory for the prepared workspace(s)")
    p_prep.add_argument("--with-case-md", action="store_true", help="Also copy case.md into the workspace")
    p_prep.set_defaults(func=cmd_prepare)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
