"""显式文件清单的扫描、预览和执行；不推断哪些文件应该删除。"""
import argparse
import re
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def digest(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inside(root, value):
    relative = Path(value)
    if relative.anchor or ".." in relative.parts or not relative.parts:
        raise ValueError("Use a relative path inside the root: " + value)
    if os.name == "nt" and any(os.path.isreserved(part) for part in relative.parts):
        raise ValueError("Path contains Windows reserved names or characters: " + value)
    path = root / relative
    for part in [path, *path.parents]:
        if part == root:
            break
        if part.is_symlink() or part.is_junction():
            raise ValueError("Symlinks and junctions are unsupported: " + value)
    if not path.resolve().is_relative_to(root):
        raise ValueError("Path is outside the root: " + value)
    return path


SCAN_LISTED = 200


def harness_entry(relative):
    """SparkACEHarness's own entries in a workspace: the records these tools keep (.sparkaceharness/) and skill copies."""
    parts = Path(relative).parts
    return bool(parts) and parts[0].startswith(".sparkaceharness")


def scan(root, output=None):
    """Every visible file under root with its size and modification time. Names starting with a dot
    are left out, as a file manager and a shell glob leave them out; SparkACEHarness's own records are among
    them. Without output the listing comes back with the call; with output the whole list is written
    for SQL (FROM <file name>) and only the count comes back."""
    root = Path(root).resolve(strict=True)
    files, hidden, links = [], 0, 0
    for directory, folders, names in os.walk(root):
        visible = []
        for name in sorted(folders):
            folder = Path(directory) / name
            if name.startswith("."):
                hidden += 1
            elif folder.is_symlink() or folder.is_junction():
                links += 1
            else:
                visible.append(name)
        folders[:] = visible
        for name in sorted(names):
            file = Path(directory) / name
            if name.startswith("."):
                hidden += 1
            elif file.is_symlink() or file.is_junction():
                links += 1
            elif file.is_file():
                stat = file.stat()
                files.append({"path": file.relative_to(root).as_posix(), "bytes": stat.st_size,
                              "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")})
    files.sort(key=lambda item: item["path"])
    result = {"root": str(root), "total": len(files), "files": files}
    if hidden:
        result["hidden"] = hidden
    if links:
        result["links_skipped"] = links
    if output is None and len(files) > SCAN_LISTED:
        result["files"] = files[:SCAN_LISTED]
        result["note"] = f"Showing {SCAN_LISTED} of {len(files)} files. To filter, save the full inventory with output and query it in a files_plan SQL block."
    return result


def validate(root, actions):
    sources, destinations = set(), set()
    for item in actions:
        if harness_entry(item["path"]) or harness_entry(item.get("target", "")):
            raise ValueError(f"{item['path']} belongs to SparkACEHarness. Remove this row from the plan.")
        source = inside(root, item["path"])
        if source in sources or not source.is_file():
            raise ValueError("Source is duplicated or missing: " + item["path"])
        sources.add(source)
        if item["action"] not in ("keep", "delete", "rename"):
            raise ValueError("Action must be keep, delete, or rename: " + item["path"])
        if item["action"] == "rename":
            target = inside(root, item["target"])
            if (target.parent == source.parent and target.name == source.name) or target in destinations:
                raise ValueError("Target is duplicated or equals the source: " + item["target"])
            # A new folder is made when the plan runs; only a file standing where a folder must go blocks it.
            blocker = next((part for part in [target.parent, *target.parent.parents] if part.is_relative_to(root) and part != root and part.exists() and not part.is_dir()), None)
            if blocker:
                raise ValueError(f"Cannot place {item['target']} inside {blocker.relative_to(root).as_posix()}: it is a file")
            destinations.add(target)
    moving = {inside(root, a["path"]) for a in actions if a["action"] == "rename"}
    for target in destinations:
        if target.exists() and target not in moving:
            raise FileExistsError("Target is occupied by a retained file: " + str(target))


SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")
COLUMNS = {"path": ("原路径", "路径", "文件", "path"), "action": ("操作", "动作", "处理", "action"),
           "target": ("新路径", "目标路径", "target"), "name": ("新文件名", "新名称", "新名", "name"),
           "reason": ("依据", "原因", "理由", "说明", "reason")}
ACTIONS = {"keep": "keep", "保留": "keep", "delete": "delete", "删除": "delete", "永久删除": "delete",
           "rename": "rename", "重命名": "rename", "改名": "rename",
           # How people label a preview (PC-01, round 5, wrote 可清理 and lost the plan). Anything
           # undecided keeps the file: a preview never deletes more than it clearly says.
           "可清理": "delete", "清理": "delete", "可删除": "delete", "需删除": "delete", "待删除": "delete",
           "移除": "delete", "需保留": "keep", "不清理": "keep", "不删除": "keep", "待核对": "keep",
           "待确认": "keep", "暂不处理": "keep", "不处理": "keep", "跳过": "keep",
           "更名": "rename", "需重命名": "rename", "待重命名": "rename"}


def cells(line):
    line = line.strip().removeprefix("|")
    line = line[:-1] if line.endswith("|") and not line.endswith("\\|") else line
    return [cell.strip().replace("\\|", "|").strip("`") for cell in re.split(r"(?<!\\)\|", line)]


def column_index(headers):
    """Which header is which column. Exact names first; then a header that contains one of the names,
    when only one unclaimed header does (a model writes "photos原路径" or "原文件路径" as often as 原路径)."""
    names = [str(header).strip().strip('"').casefold() for header in headers]
    index = {key: next((i for i, h in enumerate(names) if h in aliases), None) for key, aliases in COLUMNS.items()}
    for key, aliases in COLUMNS.items():
        if index[key] is not None:
            continue
        claimed = {i for i in index.values() if i is not None}
        found = [i for i, h in enumerate(names) if i not in claimed and any(alias in h for alias in aliases)]
        if len(found) == 1:
            index[key] = found[0]
    return index


def table_actions(text, data=None, base=None):
    """The plan as a table, one row per file: its path, keep/delete/rename (or 保留/删除/重命名), the new
    path or new file name, and the reason. Written either as the Markdown table the model writes for
    its preview anyway (a JSON action list failed validation in 2 of 3 plan calls, PC-01), or as a
    ```sql block over the registry and other tables in data: new names that depend on sorting, time
    zones and numbering are then computed, not worked out by hand (PC-02 got 2 of 22 right by hand)."""
    match = re.search(r"```\s*sql\s*\n(.*?)\n\s*```", text, re.S | re.I)
    if match:
        if not data:
            from tabular import missing_tables
            raise missing_tables(text, base or ".")
        from tabular import connect, load_tables, query_rows
        with connect() as connection:
            tables, _ = load_tables(connection, data, Path(base))
            headers, _, rows = query_rows(connection, tables, match.group(1))
        rows = [["" if value is None else str(value) for value in row] for row in rows]
    else:
        lines = [line for line in text.strip().splitlines() if line.strip().startswith("|")]
        if len(lines) < 3 or not SEPARATOR.match(lines[1].strip()):
            raise ValueError("Set spec to a Markdown table with path, action, target, and reason, or a fenced SQL query returning those columns.")
        headers, rows = cells(lines[0]), [cells(line) for line in lines[2:]]
    index = column_index(headers)
    if index["path"] is None or index["action"] is None:
        form = "Use AS to rename the SQL result columns" if match else "Rename the table headers"
        raise ValueError(f"{form}. Required: path and action. For renames, use the relative target path or the legacy new-file-name column. reason is optional. Current headers: {list(headers)}.")
    actions = []
    for number, row in enumerate(rows, 1):
        value = lambda key: row[index[key]].strip() if index[key] is not None and index[key] < len(row) and row[index[key]] else ""
        action = ACTIONS.get(value("action").casefold())
        if action is None:
            raise ValueError(f"Row {number}: action {value('action')!r} must be keep, delete, or rename.")
        item = {"path": Path(value("path")).as_posix(), "action": action, "reason": value("reason")}
        if action == "rename":
            if value("target"):
                target = Path(value("target"))
            elif value("name"):
                target = Path(item["path"]).with_name(value("name"))
            else:
                raise ValueError(f"Row {number}: rename requires a target path or a new file name")
            item["target"] = target.as_posix()
            # A row whose new path is its old path changes nothing: it is kept, not a refusal of the
            # whole plan (PC-02 round 2 lost the plan to its first row, then left the skill).
            if item["target"] == item["path"]:
                item = {"path": item["path"], "action": "keep", "reason": f"{item['reason']} (target equals source; kept)"}
        actions.append(item)
    return actions


LABELS = {"keep": "Keep", "delete": "Delete", "rename": "Rename"}
LISTED_CHANGES = 50


def describe(item):
    return f"Rename {item['path']} → {item['target']}" if item["action"] == "rename" else f"{LABELS[item['action']]} {item['path']}"


def write_preview(preview, actions):
    wb = Workbook()
    ws = wb.active
    ws.title = "操作预览"
    ws.append(["原路径", "操作", "新路径", "依据", "字节数"])
    for item in actions:
        ws.append([item["path"], {"keep": "保留", "delete": "永久删除", "rename": "重命名"}[item["action"]],
                   item.get("target", item["path"]) if item["action"] != "delete" else "", item["reason"], item["bytes"]])
    for row in ws:
        for cell in row:
            if isinstance(cell.value, str):
                cell.data_type = "s"
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="365F91")
    for column, width in enumerate([40, 12, 40, 48, 14], 1):
        ws.column_dimensions[get_column_letter(column)].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Microsoft YaHei")
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    preview.parent.mkdir(parents=True, exist_ok=True)
    wb.save(preview)


def plan(root, spec, plan_file, preview=None, *, data=None, base=None):
    """The plan is the tool's own record (plan_file, a fixed place): what apply executes is exactly
    what was planned, without the model carrying paths or digests between the calls. The changes
    come back with the call, so the model can show them; preview writes them as an Excel table."""
    root = Path(root).resolve(strict=True)
    actions = table_actions(spec, data, base)
    validate(root, actions)
    for item in actions:
        file = inside(root, item["path"])
        item["sha256"] = digest(file)
        item["bytes"] = file.stat().st_size
    plan_file = Path(plan_file).resolve()
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    plan_file.write_text(json.dumps({"root": str(root), "actions": actions}, ensure_ascii=False, indent=2), encoding="utf-8")
    if preview is not None:
        write_preview(Path(preview).resolve(), actions)
    counts = {label: sum(item["action"] == key for item in actions) for key, label in LABELS.items()}
    changes = [describe(item) for item in actions if item["action"] != "keep"]
    result = {"counts": counts, "changes": changes[:LISTED_CHANGES]}
    if len(changes) > LISTED_CHANGES:
        result["changes_omitted"] = len(changes) - LISTED_CHANGES
    return result


def apply(file, journal):
    """Executes the latest plan once. The user's confirmation is SparkACEHarness's own prompt before this runs."""
    file, journal = Path(file), Path(journal).resolve()
    plan_sha256 = digest(file)
    if journal.exists():
        last = json.loads(journal.read_text(encoding="utf-8"))
        if last["plan_sha256"] == plan_sha256:
            if all(record["status"] in ("deleted", "renamed", "kept") for record in last["records"]):
                raise ValueError("This plan already ran. Use files_plan to create a new one.")
            raise ValueError("The last apply attempt stopped partway through. Completed actions will not be repeated. Rescan with files_scan and create a new plan.")
    spec = json.loads(file.read_text(encoding="utf-8"))
    root = Path(spec["root"]).resolve(strict=True)
    actions = spec["actions"]
    validate(root, actions)
    for item in actions:
        if digest(inside(root, item["path"])) != item["sha256"]:
            raise ValueError(f"{item['path']} changed after the plan was created. Regenerate the plan with files_plan.")
    records = [{"path": a["path"], "action": a["action"], "target": a.get("target"),
                "sha256_before": a["sha256"], "status": "pending"} for a in actions]
    journal.parent.mkdir(parents=True, exist_ok=True)

    def save():
        journal.write_text(json.dumps({"plan_sha256": plan_sha256, "root": str(root), "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    save()
    # 先把全部重命名源移至同目录唯一中间名，支持 A→B、B→A；出错保留现场与日志。
    for item, record in zip(actions, records):
        if item["action"] == "rename":
            temporary = inside(root, item["path"]).with_name(".sparkaceharness-rename-" + uuid4().hex)
            record["temporary"] = str(temporary)
            save()
            inside(root, item["path"]).rename(temporary)
            record["status"] = "staged"
            save()
    for item, record in zip(actions, records):
        source = inside(root, item["path"])
        if item["action"] == "delete":
            source.unlink()
            record["status"] = "deleted"
        elif item["action"] == "rename":
            target = inside(root, item["target"])
            if target.exists():
                raise FileExistsError("Another program created the target during execution: " + str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            Path(record["temporary"]).rename(target)
            if digest(target) != item["sha256"]:
                raise ValueError("File hash changed after rename")
            record.update(status="renamed", sha256_after=item["sha256"])
        else:
            after = digest(source)
            if after != item["sha256"]:
                raise ValueError("A retained file changed during execution: " + item["path"])
            record.update(status="kept", sha256_after=after)
        save()
    done = {status: sum(record["status"] == status for record in records) for status in ("deleted", "renamed", "kept")}
    return {"journal": str(journal), **done}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("scan")
    sub.add_argument("root")
    sub = commands.add_parser("plan", help="Markdown table describing one action per row")
    sub.add_argument("root")
    sub.add_argument("spec", help="UTF-8 file containing a Markdown table")
    sub.add_argument("plan_file")
    sub.add_argument("--preview")
    sub = commands.add_parser("apply")
    sub.add_argument("plan_file")
    sub.add_argument("journal")
    args = parser.parse_args()
    if args.command == "scan":
        result = scan(args.root)
    elif args.command == "plan":
        result = plan(args.root, Path(args.spec).read_text(encoding="utf-8"), args.plan_file, args.preview)
    else:
        result = apply(args.plan_file, args.journal)
    print(json.dumps(result, ensure_ascii=False, indent=2))
