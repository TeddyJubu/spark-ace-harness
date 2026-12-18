# Spark-X2.6-1.7B finetune package (OfficeBench SFT)

Prepared while AgentRun partner GPU access is being sorted out. Nothing here runs in CI or spends credits by itself.

## Hold-out policy and contamination

- **Train:** 14 OfficeBench V1.1 tasks (gold deliverables from `参考成果/`). 15 trajectories (one per xlsx/docx deliverable; all sheets of a workbook in one spec, real output path).
- **Hold-out eval:** the 6 smoke tasks (`QA-01`, `PC-02`, `DOC-01`, `ET-01`, `MT-01`, `HR-01`) so the local 6-task smoke remains a clean measure.
- The gold folder is labelled `评测专用_不提供给模型`; training on the 14 tasks means any later **full 20-task OfficeBench score is contaminated** — only the 6 held-out tasks stay clean. Benchmark marker lines (`业务标准结果参考…`, `不得提供给被测模型`) are stripped from specs. **Do not commit `train.jsonl`** (generated into `/tmp`, and `scripts/finetune/*.jsonl` is gitignored).

## 1. Build the training set (local, $0, ~2 s)

```sh
~/.sparkaceharness/runtime/python/bin/python scripts/finetune/build_dataset.py --out /tmp/m5-finetune/train.jsonl
```

Each line is an OpenAI chat-format tool-use trajectory: `user` query → `skills_op_edge_evidence_read` (input digest from the edge-evidence extractor) → `skills_op_edge_tables_excel` / `skills_op_edge_word_markdown` spec derived from the reference deliverable → `artifact` publish → short final reply. 15 trajectories from the 14 training tasks (only xlsx/docx gold deliverables map to the two spec skills).

## 2. Train on a CUDA GPU (QLoRA)

Base weights: HF-format `XHToken/Spark-X2.6-1.7B` (the local catalog only pins the GGUF Q4_K_M; export the BF16 base from ModelScope to a GPU host directory).

```sh
pip install -r scripts/finetune/requirements.txt   # pins transformers==4.57.1 (model card), peft 0.22.0, trl 1.20.0
python scripts/finetune/train_qlora.py --base /models/Spark-X2.6-1.7B \
  --data /tmp/m5-finetune/train.jsonl --out /tmp/m5-finetune/adapter --epochs 4 --lr 1e-4 --grad-accum 2
python scripts/finetune/train_qlora.py --base /models/Spark-X2.6-1.7B \
  --adapter /tmp/m5-finetune/adapter --merge-to /tmp/m5-finetune/merged
```

Notes: LoRA targets Spark's fused projections `q_k_v_proj`, `out_proj`, `gate_proj`, `up_proj`, `down_proj` (Spark has no `q_proj`/`k_proj`/`v_proj`/`o_proj`). `SFTConfig(assistant_only_loss=True)` masks loss to assistant turns (tool calls included) using the tokenizer's chat template; tool-call `arguments` are dicts in the dataset.

## 3. Quantize and evaluate

```sh
python llama.cpp/convert_hf_to_gguf.py /tmp/m5-finetune/merged --outfile spark-ft-f16.gguf
./llama-quantize spark-ft-f16.gguf spark-ft-Q4_K_M.gguf Q4_K_M
```

Swap `Spark-X2.6-1.7B-Q4_K_M.gguf` in `~/.sparkaceharness/local-model/models/spark-x2.6-1.7b/` (keep a copy of the original), update `catalog.json`/`local-models.json` size+sha256 if validating integrity, and re-run the local 6-task smoke on the same machine. Compare wall time, KV hit, deliverables and prohibited deliveries against the baseline numbers in the M5 Phase 1 report.

## Where it runs

The connected AgentRun workspace is not entitled to GPU computers (`POST /v2/agents` with a Daytona GPU returns 422 "This workspace can't run agents on GPU computers"). The trainer is delegated to the Orca **GPU Owner** bot (planned: one L4 on Modal via Fluid, quoted at $1.47/h, expected under $2 inside the approved $30 Modal cap). GPU Owner validates the data against the real Spark tokenizer before training.
