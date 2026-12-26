#!/usr/bin/env python3
"""Modal-free runner for Colab / Kaggle / any CUDA or CPU box (T4-safe fp16 fallback).

Stages: optional base-model download, CPU llama-quantize build, precision check, structured
pruning, recovery (sft or kl_distill), GGUF Q4_K_M export + size gate, and val-NLL report.
Put --work-dir on a Google Drive mount (e.g. /content/drive/MyDrive/spark-pruning/run1) so every
checkpoint (pruned_hf, adapter/, adapter_best_combined/, merged_hf, GGUF) survives a Colab cutoff.

Example (T4):
  python scripts/pruning/colab_runner.py run \
    --work-dir /content/drive/MyDrive/spark-pruning/ffn5632-sft-real \
    --data-dir scripts/pruning/data \
    --mode sft --target-intermediate-size 5632 \
    --epochs 3.0 --lr 1.5e-4 --lora-r 32 --lora-alpha 64 --lora-dropout 0.10 \
    --train-all-families --precision-check
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASE_REPO = "XHToken/Spark-X2.6-1.7B"
LLAMA_REPO = "https://github.com/XHToken/llama.cpp.git"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], *, cwd: Path | None = None, timeout: int | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log("+ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, timeout=timeout, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
    return proc


def install_deps() -> None:
    pkgs = [
        "transformers==4.57.1",
        "trl==0.21.0",
        "peft==0.22.0",
        "accelerate==1.10.1",
        "datasets",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "openpyxl",
        "python-docx",
        "python-pptx",
        "pypdf",
        "reportlab",
        "pillow",
        "requests",
    ]
    run([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def ensure_base_hf(base_hf: Path, download: bool) -> Path:
    if (base_hf / "config.json").is_file():
        return base_hf
    if not download:
        raise FileNotFoundError(f"Base HF model missing at {base_hf}; pass --download-base")
    from huggingface_hub import snapshot_download

    log(f"Downloading {BASE_REPO} -> {base_hf}")
    base_hf.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=BASE_REPO, local_dir=str(base_hf))
    if not (base_hf / "config.json").is_file():
        raise RuntimeError(f"Downloaded base model has no config.json at {base_hf}")
    return base_hf


def ensure_quantize_binary(llama_dir: Path, build: bool, *, quantize_bin: str | Path | None = None) -> Path:
    if quantize_bin:
        custom = Path(quantize_bin).expanduser().resolve()
        if not custom.is_file():
            raise FileNotFoundError(f"Saved llama-quantize binary missing at {custom}")
        return custom
    quant = llama_dir / "build" / "bin" / "llama-quantize"
    if quant.is_file():
        return quant
    alt = llama_dir / "build-t4" / "bin" / "llama-quantize"
    if alt.is_file():
        return alt
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        if not build:
            raise FileNotFoundError(f"llama.cpp missing at {llama_dir}; pass --build-quantize")
        llama_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", LLAMA_REPO, str(llama_dir)])
    if not build:
        raise FileNotFoundError(f"llama-quantize missing at {quant}; pass --build-quantize")
    jobs = str(max(1, min(8, os.cpu_count() or 4)))
    run(
        [
            "cmake",
            "-S",
            str(llama_dir),
            "-B",
            str(llama_dir / "build"),
            "-DGGML_CUDA=OFF",
            "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DLLAMA_BUILD_UI=OFF",
        ],
        timeout=300,
    )
    run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j", jobs], timeout=1800)
    if not quant.is_file():
        raise RuntimeError(f"llama-quantize build produced no binary at {quant}")
    return quant


def precision_check(base_hf: Path, train_data: Path) -> dict[str, Any]:
    """Run 3 LoRA training steps in the auto-selected dtype (fp16 on T4) and check finite loss/grads."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from scripts.pruning.prune_spark import single_device_map
    from scripts.pruning.recover_and_export import encode_sft_records, select_compute_dtype

    dtype = select_compute_dtype()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log(f"Precision check: device={device}, dtype={dtype}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    tok = AutoTokenizer.from_pretrained(base_hf, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_hf,
        torch_dtype=dtype,
        device_map=single_device_map(),
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_k_v_proj", "out_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    with tempfile.TemporaryDirectory(prefix="precision-check-") as td:
        sample = Path(td) / "sample.jsonl"
        row = {
            "id": "precision-probe",
            "family": "probe",
            "split": "train",
            "messages": [
                {"role": "system", "content": "You are a precise office assistant."},
                {"role": "user", "content": "Return the JSON object {\"ok\": true}."},
                {"role": "assistant", "content": "{\"ok\": true}"},
            ],
        }
        sample.write_text(json.dumps(row) + "\n", encoding="utf-8")
        enc = encode_sft_records(sample, tok, max_seq=256)
    if not enc:
        raise RuntimeError("Precision check could not encode sample row")
    ids = torch.tensor([enc[0]["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([enc[0]["labels"]], dtype=torch.long, device=device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    losses: list[float] = []
    grads_ok = True
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=labels)
        loss = out.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Precision check failed: non-finite loss {loss.item()} at step {step} (dtype={dtype})")
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all():
                grads_ok = False
                raise RuntimeError(f"Precision check failed: non-finite grad in {name} at step {step} (dtype={dtype})")
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(round(float(loss.item()), 5))
    result = {"passed": True, "device": device, "dtype": str(dtype), "losses": losses, "grads_finite": grads_ok}
    log(f"Precision check passed: {json.dumps(result)}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def resolve_data_paths(
    data_dir: Path,
    mode: str,
    *,
    train_data: str = "",
    val_data: str = "",
) -> dict[str, Path]:
    train_sft = data_dir / "train_sft.jsonl"
    val_sft = data_dir / "val_sft.jsonl"
    train_mixed = data_dir / "train_real_mixed_sft.jsonl"
    train_real = data_dir / "train_real_sft.jsonl"
    val_real = data_dir / "val_real_sft.jsonl"
    if not train_sft.is_file() or not val_sft.is_file():
        raise FileNotFoundError(f"Missing train_sft.jsonl / val_sft.jsonl in {data_dir}")
    if mode == "sft" and val_real.is_file():
        train_pick = train_mixed if train_mixed.is_file() else (train_real if train_real.is_file() else train_sft)
        base = {"train_sft": train_sft, "val_sft": val_sft, "train_recovery": train_pick, "val_recovery": val_real}
    else:
        base = {"train_sft": train_sft, "val_sft": val_sft, "train_recovery": train_sft, "val_recovery": val_sft}
    if train_data:
        tp = Path(train_data).expanduser().resolve()
        if not tp.is_file():
            raise FileNotFoundError(f"Missing --train-data {tp}")
        base["train_recovery"] = tp
    if val_data:
        vp = Path(val_data).expanduser().resolve()
        if not vp.is_file():
            raise FileNotFoundError(f"Missing --val-data {vp}")
        base["val_recovery"] = vp
    return base


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    from scripts.pruning.prune_spark import run_pruning_pipeline
    from scripts.pruning.recover_and_export import (
        COT_PROBE_MAX_NEW_TOKENS,
        PYTHON_SANITY_MAX_NEW_TOKENS,
        RecoveryGuardError,
        evaluate_non_overlapping_val_nll,
        export_gguf,
        recover_kl_distill,
        recover_lora,
    )

    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).expanduser().resolve()
    paths = resolve_data_paths(data_dir, args.mode, train_data=args.train_data, val_data=args.val_data)
    base_hf = ensure_base_hf(Path(args.base_hf).expanduser().resolve(), args.download_base)
    llama_dir = Path(args.llama_dir).expanduser().resolve()
    quant_bin = ensure_quantize_binary(
        llama_dir,
        args.build_quantize,
        quantize_bin=getattr(args, "llama_quantize", "") or None,
    )

    report_path = work / "PRUNING_REPORT.json"
    report: dict[str, Any] = {
        "run_name": args.run_name,
        "mode": args.mode,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "work_dir": str(work),
        "data": {k: str(v) for k, v in paths.items()},
        "args": vars(args),
    }

    def save_report() -> None:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    t0 = time.monotonic()
    try:
        if args.precision_check_only:
            args.precision_check = True
        if args.precision_check:
            report["precision_check"] = precision_check(base_hf, paths["train_recovery"])
            save_report()
            if args.precision_check_only:
                report["status"] = "precision_check_only"
                report["elapsed_seconds"] = round(time.monotonic() - t0, 2)
                save_report()
                return report

        pruned_hf = work / "pruned_hf"
        if args.skip_prune and (pruned_hf / "config.json").is_file():
            log(f"Reusing existing pruned_hf at {pruned_hf}")
            report["pruning"] = {"reused": True, "output_dir": str(pruned_hf)}
        else:
            report["pruning"] = run_pruning_pipeline(
                base_model_dir=base_hf,
                calibration_data=paths["train_sft"],
                output_dir=pruned_hf,
                target_intermediate_size=args.target_intermediate_size,
                drop_swa_layers=args.drop_swa_layers,
                method=args.method,
                max_seq_len=8192,
                max_samples=64,
                dtype="auto",
            )
            save_report()

        adapter_dir = work / "adapter"
        merged_hf = work / "merged_hf"
        if args.skip_recover and (merged_hf / "config.json").is_file():
            log(f"Reusing existing merged_hf at {merged_hf}")
            report["recovery"] = {"reused": True, "merged_dir": str(merged_hf)}
        elif args.mode == "sft":
            report["recovery"] = recover_lora(
                pruned_dir=pruned_hf,
                train_data=paths["train_recovery"],
                val_data=paths["val_recovery"],
                adapter_dir=adapter_dir,
                merged_dir=merged_hf,
                epochs=args.epochs,
                lr=args.lr,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
            )
            save_report()
        else:
            report["recovery"] = recover_kl_distill(
                base_hf_dir=base_hf,
                pruned_dir=pruned_hf,
                train_data=paths["train_recovery"],
                val_data=paths["val_recovery"],
                adapter_dir=adapter_dir,
                merged_dir=merged_hf,
                epochs=args.epochs,
                lr=args.lr,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                max_seq=args.max_seq,
                temperature=args.temperature,
                alpha_kl_task=args.alpha_kl_task,
                max_general_nll_regression=args.max_general_nll_regression,
                train_all_families=args.train_all_families,
                enable_cot_guard=not args.disable_cot_guard,
                min_cot_chars=args.min_cot_chars,
                cot_max_new_tokens=getattr(args, "cot_max_new_tokens", COT_PROBE_MAX_NEW_TOKENS),
                python_sanity_max_new_tokens=getattr(
                    args, "python_sanity_max_new_tokens", PYTHON_SANITY_MAX_NEW_TOKENS
                ),
                allow_rejected_export=bool(getattr(args, "allow_rejected_export", False)),
                eval_every=int(getattr(args, "eval_every", 0)),
            )
            save_report()

        # Refuse to export a rejected checkpoint even when --skip-recover reuses an earlier merged_hf.
        rec_meta_path = merged_hf / "recovery_meta.json"
        if not bool(getattr(args, "allow_rejected_export", False)) and rec_meta_path.is_file():
            rec_meta = json.loads(rec_meta_path.read_text(encoding="utf-8"))
            merged_from = str(rec_meta.get("merged_from") or "")
            if rec_meta.get("guard_passed") is False or merged_from.endswith("guard_not_met"):
                raise RecoveryGuardError(
                    f"Refusing to export rejected checkpoint ({merged_from or 'guard_not_met'}) at {merged_hf}; "
                    "pass --allow-rejected-export to override.",
                    meta=rec_meta,
                )

        pruned_gguf = work / "pruned-Q4_K_M.gguf"
        if args.skip_export and pruned_gguf.is_file():
            log(f"Reusing existing GGUF at {pruned_gguf}")
            report["pruned_gguf"] = {"gguf_path": str(pruned_gguf), "reused": True, "gguf_bytes": pruned_gguf.stat().st_size}
        else:
            report["pruned_gguf"] = export_gguf(
                hf_dir=merged_hf,
                llama_dir=llama_dir,
                gguf_out=pruned_gguf,
                quant_type="Q4_K_M",
                llama_quantize_bin=quant_bin,
                enforce_size_gate=True,
            )
            save_report()

        if not args.skip_val_nll:
            report["val_nll"] = evaluate_non_overlapping_val_nll(
                base_hf=base_hf,
                train_data=paths["train_recovery"],
                val_data=paths["val_recovery"],
                out_json=work / "val_nll.json",
                pruned_hf=pruned_hf,
                merged_hf=merged_hf,
                train_all_families=args.train_all_families,
                cot_max_new_tokens=getattr(args, "cot_max_new_tokens", COT_PROBE_MAX_NEW_TOKENS),
                python_sanity_max_new_tokens=getattr(
                    args, "python_sanity_max_new_tokens", PYTHON_SANITY_MAX_NEW_TOKENS
                ),
            )
            save_report()

        report["status"] = "succeeded"
        report["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        save_report()
        log(f"DONE status=succeeded elapsed={report['elapsed_seconds']}s report={report_path}")
        return report
    except RecoveryGuardError as exc:
        if exc.meta:
            report["recovery"] = exc.meta
        report["pruned_gguf"] = {"skipped": True, "reason": str(exc)}
        report["status"] = "failed_guard"
        report["error"] = repr(exc)
        report["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        save_report()
        raise
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        report["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        save_report()
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Run pruning/recovery/export/val-NLL on this machine")
    r.add_argument("--work-dir", required=True, help="Output dir (use Google Drive mount on Colab)")
    r.add_argument("--data-dir", default=str(REPO_ROOT / "scripts" / "pruning" / "data"))
    r.add_argument("--train-data", default="", help="Override SFT train JSONL (e.g. scripts/pruning/data/train_mac_admin_mixed_sft.jsonl)")
    r.add_argument("--val-data", default="", help="Override SFT val JSONL (e.g. scripts/pruning/data/val_mac_admin_sft.jsonl)")
    r.add_argument("--base-hf", default="/content/base_hf")
    r.add_argument("--llama-dir", default="/content/llama.cpp")
    r.add_argument("--llama-quantize", default="", help="Optional path to prebuilt llama-quantize binary")
    r.add_argument("--run-name", default="ffn5632-l28-sft-real")
    r.add_argument("--mode", choices=("sft", "kl_distill"), default="sft")
    r.add_argument("--target-intermediate-size", type=int, default=5632)
    r.add_argument("--drop-swa-layers", type=int, default=0)
    r.add_argument("--method", default="wanda")
    r.add_argument("--epochs", type=float, default=3.0)
    r.add_argument("--lr", type=float, default=1.5e-4)
    r.add_argument("--lora-r", type=int, default=32)
    r.add_argument("--lora-alpha", type=int, default=64)
    r.add_argument("--lora-dropout", type=float, default=0.10)
    r.add_argument("--max-seq", type=int, default=4096)
    r.add_argument("--temperature", type=float, default=2.0)
    r.add_argument("--alpha-kl-task", type=float, default=0.85)
    r.add_argument("--max-general-nll-regression", type=float, default=0.15)
    r.add_argument("--min-cot-chars", type=int, default=120)
    r.add_argument("--cot-max-new-tokens", type=int, default=1024)
    r.add_argument("--python-sanity-max-new-tokens", type=int, default=256)
    r.add_argument("--disable-cot-guard", action="store_true")
    r.add_argument("--allow-rejected-export", action="store_true")
    r.add_argument("--eval-every", type=int, default=0)
    r.add_argument("--train-all-families", action="store_true")
    r.add_argument("--download-base", action="store_true")
    r.add_argument("--build-quantize", action="store_true")
    r.add_argument("--install-deps", action="store_true")
    r.add_argument("--precision-check", action="store_true")
    r.add_argument("--precision-check-only", action="store_true")
    r.add_argument("--skip-prune", action="store_true")
    r.add_argument("--skip-recover", action="store_true")
    r.add_argument("--skip-export", action="store_true")
    r.add_argument("--skip-val-nll", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.install_deps:
        install_deps()
    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    report = run_pipeline(args)
    print(json.dumps({k: v for k, v in report.items() if k not in ("pruning", "recovery", "val_nll")}, indent=2))


if __name__ == "__main__":
    main()
