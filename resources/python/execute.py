"""Structured skill execution. No shell, code generation, guessing or output truncation."""
import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from jsonschema import Draft202012Validator, ValidationError


PREVIEW_CHARS = 6000


def sha(file):
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(value, exclude=()):
    """A file's digest, or a directory's file digests. exclude names the operation's own outputs: a
    scan or plan of the whole workspace writes into the directory it reads, and that write is not a
    change of its source (a delete-everything request failed twice on exactly this)."""
    path = Path(value).resolve(strict=True)
    if path.is_dir():
        files, own = {}, set(exclude)
        for file in sorted(path.rglob("*")):
            # One stray symlink no longer breaks the scan: links are skipped (never followed).
            if file.is_symlink() or file.is_junction():
                continue
            if file.is_file() and str(file) not in own:
                files[file.relative_to(path).as_posix()] = sha(file)
        return {"path": str(path), "files": files}
    return {"path": str(path), "sha256": sha(path)}


def without_trailing_commas(text):
    """Drops a comma directly before ] or } outside strings: the one JSON slip small models make
    that has a single unambiguous reading."""
    out, in_string, escaped = [], False, False
    for index, char in enumerate(text):
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        if char == "," and text[index + 1:].lstrip()[:1] in ("]", "}"):
            continue
        out.append(char)
    return "".join(out)


def load_json(path):
    """JSON written by the model: trailing commas and extra closing brackets after a complete value
    are accepted; anything else is reported with the broken spot so the next write can fix it."""
    text = without_trailing_commas(path.read_text(encoding="utf-8"))
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        if error.msg == "Extra data" and not text[error.pos:].strip().strip("]}"):
            return json.loads(text[:error.pos])
        line = text.splitlines()[error.lineno - 1] if text.splitlines() else ""
        near = line[max(0, error.colno - 41):error.colno + 19]
        raise ValueError(f"{path.name} is invalid JSON. Check brackets, quotes, or commas near “{near}” on line {error.lineno}, column {error.colno}.") from None


def placeholder(value):
    """Context offload leaves "[已卸载：…]" where a written deliverable's content was; that is a
    pointer, never content to write again."""
    if isinstance(value, str) and value.startswith(("[Offloaded:", "[已卸载：")):
        raise ValueError("An argument contains an offloaded placeholder. Rewrite the full content to revise a deliverable, or use read to recover the text from the file.")
    for item in value.values() if isinstance(value, dict) else value if isinstance(value, list) else []:
        placeholder(item)


class NeedRead(Exception):
    def __init__(self, path):
        self.path = str(path)


def prepare(request):
    manifest = Path(request["manifest"]).resolve(strict=True)
    contract = json.loads(manifest.read_text(encoding="utf-8"))
    operation = contract["operations"][request["operation"]]
    params = request["parameters"]
    Draft202012Validator(operation["parameters"]).validate(params)
    placeholder(params)
    cwd = Path(request["directory"]).resolve(strict=True)
    # Defaults the schema declares take effect here, so reads, approvals and receipts include them.
    for key, schema in operation["parameters"].get("properties", {}).items():
        if key not in params and "default" in schema:
            params[key] = schema["default"]
    # Records a tool keeps for itself (a plan between preview and execution, the journal of what it
    # did) live at fixed places it owns. The model never names, copies or protects them.
    managed = operation.get("managed", {})
    for key, item in managed.items():
        if key in operation["reads"] and not (cwd / item["path"]).exists():
            raise FileNotFoundError(item["missing"])
        params[key] = item["path"]
    allowed = set(request.get("authorized_reads", []))
    reads, mutates = {}, []
    # A write declared with a suffix gets it: 交接SOP.md for a Word output made a .md file holding
    # .docx bytes (ET-01, 5090 round). The file the tool makes decides the extension, not the model.
    for key in operation["writes"]:
        suffix = operation["parameters"]["properties"].get(key, {}).get("suffix")
        if suffix and params.get(key) is not None and Path(params[key]).suffix.lower() != suffix:
            current = Path(params[key])
            known = {".md", ".txt", ".csv", ".json", ".docx", ".xlsx", ".pptx", ".pdf", ".html"}
            # report.v2 keeps its .v2 stem: append the suffix instead of replacing a non-extension dot.
            params[key] = str(current.with_suffix(suffix)) if current.suffix.lower() in known else str(current.with_name(current.name + suffix))
    # Outputs are known before anything is read: a directory read excludes the operation's own writes.
    writes = [str((cwd / params[key]).resolve()) for key in operation["writes"] if params.get(key) is not None]

    def read(value):
        path = (cwd / value).resolve()
        if str(path) not in allowed:
            raise NeedRead(path)
        reads[str(path)] = snapshot(path, exclude=writes)
        return path

    def data(value):
        return load_json(read(value))

    # Data files a query names by table but the model did not list are found in the workspace,
    # then declared like listed ones: reads, approval and the receipt cover them the same way.
    for declaration in operation.get("discover", []):
        text = params.get(declaration["from"])
        if isinstance(text, str):
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from tabular import discover
            found = discover(text, cwd, params.get(declaration["parameter"]) or [])
            if found:
                params[declaration["parameter"]] = found
    for key in operation["reads"]:
        if key in params:
            read(params[key])

    def select(value, parts):
        if not parts:
            return [value]
        part, *rest = parts
        if part == "*":
            values = value.values() if isinstance(value, dict) else value
            return [item for child in values for item in select(child, rest)]
        return select(value[part], rest)

    for declaration in operation.get("dependencies", []):
        if declaration["parameter"] not in params:
            continue
        inline = declaration.get("inline", False)
        source = None if inline else (cwd / params[declaration["parameter"]]).resolve()
        document = params[declaration["parameter"]] if inline else data(source)
        for value in select(document, declaration["pointer"].strip("/").split("/")):
            base = source.parent if declaration["relative"] == "parent" else cwd
            read(base / value)
    for declaration in operation.get("mutates", []):
        # Without a pointer the parameter names the file the operation changes in place (a
        # workbook edited where it is); with one, a JSON document lists the files it changes.
        if "pointer" not in declaration:
            mutates.append(str((cwd / params[declaration["parameter"]]).resolve()))
            continue
        for value in select(data(params[declaration["parameter"]]), declaration["pointer"].strip("/").split("/")):
            mutates.append(str((cwd / value).resolve()))

    def binding(rule):
        value = params.get(rule["parameter"], rule.get("default"))
        kind = rule.get("read")
        if kind == "inline":
            return value
        if kind == "json":
            return data(value)
        if kind == "text":
            return read(value).read_text(encoding="utf-8")
        if kind == "path":
            return str(read(value))
        if kind == "cwd":
            return str(cwd)
        if kind == "parent":
            return str((cwd / value).resolve().parent)
        return value

    if len(writes) != len(set(writes)) or any(file in reads for file in writes):
        raise ValueError("Output paths are duplicated or overlap the input sources")
    args = [binding(rule) for rule in operation["args"]]
    kwargs = {key: binding(rule) for key, rule in operation.get("kwargs", {}).items()}
    script = (manifest.parent / operation.get("script", contract["script"])).resolve(strict=True)
    if not script.is_relative_to(manifest.parent):
        raise ValueError("The script is outside the skill directory")
    own = [str((cwd / item["path"]).resolve()) for key, item in managed.items() if key in operation["writes"]]
    return {"operation": operation, "args": args, "kwargs": kwargs, "script": str(script),
            "reads": list(reads.values()), "writes": writes, "mutates": mutates, "managed": own,
            "executor": [snapshot(manifest), snapshot(script), snapshot(__file__), snapshot(Path(__file__).resolve().parent / "tabular.py")]}


def overwrite_allowed(request, plan):
    """An existing output is the run's own work when it changed after the run started: the model
    regenerates it at the same path, with no flag to remember. A file that predates the run (the
    user's) is replaced only with an explicit replace: true. A tool's own records are always its own."""
    since = request.get("overwrite_since")
    for file in plan["writes"]:
        path = Path(file)
        if not path.exists() or request["parameters"].get("replace", False) or file in plan["managed"]:
            continue
        if since is None or path.stat().st_mtime < since:
            raise FileExistsError(f"{path.name} predates this task. Set \"replace\": true to update it, or choose a new output path.")
    return True


def execute(request, plan, overwrite=False):
    # The exact prepared bytes are approved; changes during a permission wait must be exposed.
    expected = request["prepared"]
    if plan != expected:
        raise ValueError("The input or execution contract changed while awaiting approval. Review the operation again.")
    if overwrite and "replace_existing" in plan["kwargs"]:
        plan = {**plan, "kwargs": {**plan["kwargs"], "replace_existing": True}}
    # Skill scripts may import the runtime's shared modules (tabular: tables and SQL over them).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    spec = importlib.util.spec_from_file_location("sparkaceharness_skill_operation", plan["script"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, plan["operation"]["function"])
    args = plan["args"]
    # pathlib semantics belong to the executor, not the model.
    for index, rule in enumerate(plan["operation"]["args"]):
        if rule.get("read") in ("parent", "cwd", "path"):
            args[index] = Path(args[index])
    result = function(*args, **plan["kwargs"])
    result_file = request["parameters"].get(plan["operation"].get("result_file"))
    if result_file is not None:
        target = Path(result_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
    unchanged = [item for item in plan["reads"] if item["path"] not in plan["mutates"]]
    for item in unchanged:
        if snapshot(item["path"], exclude=plan["writes"]) != item:
            raise ValueError("A source changed during execution: " + item["path"])
    receipt = {"version": 1, "inputs": unchanged, "outputs": [snapshot(p) for p in plan["writes"]],
               "executor": plan["executor"], "operation": request["operation"], "parameters": request["parameters"],
               "mutations": [{"before": item, "after": snapshot(item["path"])} for item in plan["reads"] if item["path"] in plan["mutates"]]}
    # Large data remain in artifacts. In-memory read results are explicitly paginated by the skill.
    summary = {"artifacts": plan["writes"]} if plan["writes"] else result
    if plan["writes"] and isinstance(result, dict):
        summary.update({key: result[key] for key in plan["operation"].get("summary_fields", []) if key in result})
        limit = plan["operation"].get("summary_preview")
        if limit and result.get("sheets"):
            # The first rows come back with the call, so checking a result needs no extra read.
            sheet, rows = result["sheets"][0], []
            for row in sheet["rows"][:limit]:
                if len(json.dumps(rows + [row], ensure_ascii=False)) > PREVIEW_CHARS:
                    break
                rows.append(row)
            summary["preview"] = {"columns": sheet["headers"], "rows": rows, "total": len(sheet["rows"]),
                                  "next_offset": len(rows) if len(rows) < len(sheet["rows"]) else None}
    return {"result": summary, "receipt": receipt}


def missing_path(error, cwd):
    """A path that does not exist, with what does: a small model copies an example's path or guesses
    one (PC-02 scanned the example's 资料 twice, then gave up on the skill), and a bare
    FileNotFoundError gives it nothing to correct the path with."""
    if not error.filename:
        return error
    path = Path(error.filename)
    try:
        shown = path.resolve().relative_to(cwd).as_posix()
    except ValueError:
        shown = str(path)
    entries = []
    for level in range(4):
        for item in sorted(cwd.glob("/".join(["*"] * (level + 1)))):
            if not any(part.startswith(".") for part in item.relative_to(cwd).parts):
                entries.append(item)
        if len(entries) > 400:
            break
    same = [item for item in entries if item.name == path.name]
    if same:
        hint = "Matching file names: " + "、".join(item.relative_to(cwd).as_posix() for item in same[:5])
    else:
        folders = [item.relative_to(cwd).as_posix() + "/" for item in entries if item.is_dir()][:15]
        hint = "Workspace folders: " + ("、".join(folders) if folders else "(no subdirectories)")
    return FileNotFoundError(f"{shown} does not exist. {hint}. Use a path relative to the workspace.")


def main():
    request = json.load(sys.stdin)
    try:
        try:
            plan = prepare(request)
            if request["command"] == "prepare":
                result = {"prepared": plan}
            elif request["command"] == "execute":
                result = execute(request, plan, overwrite_allowed(request, plan))
            else:
                raise ValueError("Unknown execution stage")
        except FileNotFoundError as error:
            raise missing_path(error, Path(request["directory"]).resolve()) from None
    except NeedRead as needed:
        if request["command"] != "prepare":
            raise
        result = {"needs_read": needed.path}
    print(json.dumps(result, ensure_ascii=False))


def file_in_use(error):
    """Another program holds the file. Replacing a file that Word or Excel has open fails with
    WinError 5, like a real permission error; only a sharing violation on opening the target
    for deletion tells the two apart."""
    code = getattr(error, "winerror", None)
    if code in (32, 33):
        return True
    if code != 5 or not error.filename2:
        return False
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                     wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    # DELETE access, every share mode, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS.
    handle = kernel32.CreateFileW(str(error.filename2), 0x00010000, 7, None, 3, 0x02000000, None)
    if handle == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error() in (32, 33)
    kernel32.CloseHandle(handle)
    return False

if __name__ == "__main__":
    try:
        main()
    except ValidationError as error:
        print(json.dumps({"error": "INVALID_ARGUMENTS", "path": list(error.absolute_path), "message": error.message}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
    except KeyError as error:
        # A bare KeyError prints only the key; name it as a missing field so the model can add it.
        print(json.dumps({"error": "KeyError", "message": f"Missing required field {error.args[0]!r}"}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        # Anything else still comes back as one structured line, never a traceback: the model
        # needs the exception and where it happened, and a long traceback buries both (HR-01's
        # three DuckDB parser errors reached the model as tracebacks cut before the exception).
        if file_in_use(error):
            print(json.dumps({"error": "FILE_IN_USE", "message": "The file is in use. Close it in the other program and retry.",
                              "path": error.filename, "target": error.filename2, "winerror": error.winerror}, ensure_ascii=False), file=sys.stderr)
            sys.exit(1)
        frame = traceback.extract_tb(error.__traceback__)[-1]
        message = str(error)
        hint = message.find("Available tables and columns:")
        if len(message) > 800:
            # Keep the schema hint whole: clipping it hides the table/column list a small model needs.
            message = message[:800] + ("\n…\n" + message[hint:] if hint >= 800 else "…")
        print(json.dumps({"error": type(error).__name__, "message": message,
                          "at": f"{Path(frame.filename).name}:{frame.lineno} {frame.name}"}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
