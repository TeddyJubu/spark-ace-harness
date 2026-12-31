"""Check case submissions without installing dependencies or fetching URLs."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory


CASE_ROOT = Path(__file__).resolve().parents[1] / "cases"
CASE_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
MODEL_REVISION = re.compile(r"[0-9a-f]{40}")
FIELDS = ("title", "harness_version", "model_id", "model_revision", "discussion_url")
SECTIONS = (
    "Task",
    "Environment and reproduction",
    "Run and verification",
    "Results and limitations",
    "Attribution",
)
WEIGHT_SUFFIXES = {
    ".bin", ".ckpt", ".ggml", ".gguf", ".onnx", ".pt", ".pth", ".safetensors"
}


def validate_metadata(path):
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        return [f"{path}: {error}"]
    if not isinstance(metadata, dict):
        return [f"{path}: expected a JSON object"]

    for field in FIELDS:
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip() or "REPLACE_ME" in value:
            return [f"{path}: fill in {field}"]

    model = metadata["model_id"]
    if not MODEL_ID.fullmatch(model):
        return [f"{path}: model_id must be the Hugging Face namespace/model"]
    if not MODEL_REVISION.fullmatch(metadata["model_revision"]):
        return [f"{path}: model_revision must be a full 40-character lowercase commit SHA"]
    prefix = f"https://huggingface.co/{model}/discussions/"
    if not re.fullmatch(re.escape(prefix) + r"[1-9][0-9]*", metadata["discussion_url"]):
        return [f"{path}: discussion_url must be a direct Discussion under {model}"]
    return []


def validate_readme(path):
    try:
        readme = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        return [f"{path}: {error}"]

    errors = []
    if "REPLACE_ME" in readme:
        errors.append(f"{path}: replace every REPLACE_ME marker")
    _, *sections = re.split(r"^## (.+)$", readme, flags=re.MULTILINE)
    bodies = dict(zip(sections[::2], sections[1::2], strict=True))
    for heading in SECTIONS:
        if not bodies.get(heading, "").strip():
            errors.append(f"{path}: complete the '{heading}' section")
    return errors


def validate_cases(root):
    if not root.is_dir():
        return [f"{root}: case directory is missing"]

    errors = []
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink():
            errors.append(f"{entry}: symlinks are forbidden in cases")
        elif entry.is_file() and entry.suffix.lower() in WEIGHT_SUFFIXES:
            errors.append(f"{entry}: link to the model revision instead of committing weights")

    for folder in sorted(root.iterdir()):
        if folder.is_symlink():
            continue
        if folder.name == "README.md" and folder.is_file():
            continue
        if folder.name == "TEMPLATE" and folder.is_dir():
            continue
        if not folder.is_dir() or not CASE_ID.fullmatch(folder.name):
            errors.append(f"{folder}: expected a case folder named with lowercase letters, numbers and hyphens")
            continue
        for filename, validator in (("case.json", validate_metadata), ("README.md", validate_readme)):
            path = folder / filename
            if not path.is_symlink():
                errors.extend(validator(path))
    return errors


def self_test():
    metadata = {
        "title": "Fixture",
        "harness_version": "v0.1.0",
        "model_id": "example/Spark-derivative-GGUF",
        "model_revision": "a" * 40,
        "discussion_url": "https://huggingface.co/example/Spark-derivative-GGUF/discussions/3",
    }
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "TEMPLATE").mkdir()
        case = root / "test-case"
        case.mkdir()
        readme = case / "README.md"
        readme.write_text("\n".join(f"## {section}\nFixture text\n" for section in SECTIONS), encoding="utf-8")
        manifest = case / "case.json"
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        if errors := validate_cases(root):
            raise AssertionError(errors)

        metadata["model_revision"] = "main"
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        if not any("commit SHA" in error for error in validate_cases(root)):
            raise AssertionError("A branch name was accepted as a model revision")

        metadata["model_revision"] = "a" * 40
        metadata["discussion_url"] = "https://huggingface.co/example/another-model/discussions/3"
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        readme.write_text("REPLACE_ME", encoding="utf-8")
        assets = case / "assets"
        assets.mkdir()
        (assets / "model.GGUF").touch()
        errors = validate_cases(root)
        for expected in ("direct Discussion", "replace every REPLACE_ME", "complete the 'Task'", "committing weights"):
            if not any(expected in error for error in errors):
                raise AssertionError(f"Missing validation error: {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Also run the validator's fixture checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    errors = validate_cases(CASE_ROOT)
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Case validation passed.")


if __name__ == "__main__":
    main()
