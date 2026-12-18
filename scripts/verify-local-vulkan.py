"""Replay the recorded Vulkan experiment against the packaged Windows runtime."""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Directory containing dspark-ab and replay")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation-only", action="store_true")
    mode.add_argument("--fixed-only", action="store_true")
    mode.add_argument("--kv-only", action="store_true", help="Compare ordinary Q8 with V8, without DSpark")
    args = parser.parse_args()
    if not args.kv_only and not args.draft:
        parser.error("--draft is required unless using --kv-only")

    experiment = args.experiment.resolve()
    spec = importlib.util.spec_from_file_location("replay", experiment / "dspark-ab" / "experiment.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.BASE = experiment
    replay.ROOT = args.output.resolve()
    replay.RAW = replay.ROOT / "raw"
    replay.RAW.mkdir(parents=True, exist_ok=True)
    replay.run.ROOT, replay.run.LOG = replay.ROOT, replay.RAW
    replay.BIN = Path(__file__).resolve().parents[1] / "resources/local-model/runtime/win32-x64"
    replay.run.MODEL = args.model.resolve()
    if args.draft:
        replay.DRAFT = args.draft.resolve()
    # The packaged runtime enumerates/selects its adapter without experimental overrides.
    replay.run.environment = lambda _: {
        key: value for key, value in os.environ.items() if not key.startswith(("GGML_", "LLAMA_", "VK_"))
    }
    fixture = json.loads((experiment / "dspark-ab" / "fixture.json").read_bytes())
    replay.fixture = lambda: fixture
    if args.kv_only:
        replay.save(replay.ROOT / "runtime.json", json.loads((replay.BIN / "runtime-manifest.json").read_bytes()))
        groups = replay.ordering({name: replay.GROUPS[name] for name in ("A", "C")})
        short_hashes = {}
        for name, packed, depth in groups:
            short_hashes[name] = []
            label = f"short-{name}"
            start = time.perf_counter()
            with replay.engine(label, packed, depth) as proc:
                replay.record("startup.jsonl", {"label": label, "ready_ms": (time.perf_counter() - start) * 1000})
                for rep in range(args.rounds):
                    body = dict(replay.SAMPLE, messages=[{
                        "role": "user", "content": "List three practical ways to reduce household waste."
                    }], seed=replay.SEEDS[rep], max_tokens=64, ignore_eos=True, cache_prompt=False, stream=True)
                    row = replay.collect(body, f"{label}-r{rep + 1}", name, proc)
                    assert row["cache_n"] == 0 and row["predicted_n"] == 64, row
                    short_hashes[name].append(row["sha256"])
            if packed:
                log = (replay.RAW / f"{label}.server.log").read_text(encoding="utf-8", errors="replace")
                assert "dispatched VPLANE_PACK_V8" in log and "dispatched flash_attn_vplane_q8" in log
        assert short_hashes["A"] == short_hashes["C"]
        pairs = replay.long_run(groups, range(args.rounds), "history")
        for depth in replay.DEPTHS:
            for q8, v8 in zip(pairs["A"][depth], pairs["C"][depth]):
                assert q8["sha256"] == v8["sha256"], (q8, v8)
        return
    replay.manifest()
    groups = replay.ordering({name: replay.GROUPS[name] for name in ("A", "C", "D")})
    collect = replay.collect

    def collect_fixed(body, label, variant, proc, native=False):
        fixed = "-fixed-" in label
        if fixed:
            body = dict(body, max_tokens=1024, ignore_eos=True)
        result = collect(body, label, variant, proc, native)
        if fixed:
            assert result["predicted_n"] == 1024, result
        return result

    replay.collect = collect_fixed
    if args.fixed_only:
        for rep in range(args.rounds):
            for name, packed, draft_depth in groups[rep % len(groups):] + groups[:rep % len(groups)]:
                label = f"replay-r{rep + 1}-{name}"
                with replay.engine(label, packed, draft_depth) as proc:
                    for case in ("fixed-QA-02", "fixed-EX-02"):
                        original = json.loads((experiment / "replay" / f"{case}.json").read_bytes())
                        body = dict(original, **replay.SAMPLE, seed=replay.SEEDS[rep], cache_prompt=False)
                        replay.collect(body, f"{label}-{case}", name, proc)
        return
    replay.validation({"D": replay.GROUPS["D"]}, check_greedy=args.validation_only)
    if not args.validation_only:
        replay.long_run(groups, range(args.rounds), "history")
        replay.replay(groups, range(args.rounds), "replay")


if __name__ == "__main__":
    main()
