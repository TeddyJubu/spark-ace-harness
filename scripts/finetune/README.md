# Spark-X2.6-1.7B finetune package (OfficeBench SFT)

Prepared while AgentRun partner GPU access is being sorted out. Nothing here runs in CI or spends credits by itself.

## Hold-out policy

- **Train:** 14 OfficeBench V1.1 tasks (gold deliverables from `参考成果/`).
- **Hold-out eval:** the 6 smoke tasks (`QA-01`, `PC-02`, `DOC-01`, `ET-01`, `MT-01`, `HR-01`) so the local 6-task smoke remains a clean, uncontaminated measure of improvement.

## 1. Build the training set (local, $0, ~2 s)

```sh
~/.sparkaceharness/runtime/python/bin/python scripts/finetune/build_dataset.py --out /tmp/m5-finetune/train.jsonl
```

Each line is an OpenAI chat-format tool-use trajectory: `user` query → `skills_op_edge_evidence_read` (input digest from the edge-evidence extractor) → `skills_op_edge_tables_excel` / `skills_op_edge_word_markdown` spec derived from the reference deliverable → `artifact` publish → short final reply. 15 trajectories from the 14 training tasks (only xlsx/docx gold deliverables map to the two spec skills).

## 2. Train on a CUDA GPU (QLoRA)

Base weights: HF-format `XHToken/Spark-X2.6-1.7B` (the local catalog only pins the GGUF Q4_K_M; export the BF16 base from ModelScope to a GPU host directory).

```sh
pip install torch transformers peft trl datasets accelerate bitsandbytes
python scripts/finetune/train_qlora.py --base /models/Spark-X2.6-1.7B \
  --data /tmp/m5-finetune/train.jsonl --out /tmp/m5-finetune/adapter --epochs 4 --lr 1e-4
python scripts/finetune/train_qlora.py --base /models/Spark-X2.6-1.7B \
  --adapter /tmp/m5-finetune/adapter --merge-to /tmp/m5-finetune/merged
```

## 3. Quantize and evaluate

```sh
python llama.cpp/convert_hf_to_gguf.py /tmp/m5-finetune/merged --outfile spark-ft-f16.gguf
./llama-quantize spark-ft-f16.gguf spark-ft-Q4_K_M.gguf Q4_K_M
```

Swap `Spark-X2.6-1.7B-Q4_K_M.gguf` in `~/.sparkaceharness/local-model/models/spark-x2.6-1.7b/` (keep a copy of the original), update `catalog.json`/`local-models.json` size+sha256 if validating integrity, and re-run the local 6-task smoke on the same machine. Compare wall time, KV hit, deliverables and prohibited deliveries against the baseline numbers in the M5 Phase 1 report.

## Blocked on

The connected AgentRun server (`api.agentrun.ai`) currently reports every sandbox/GPU box provider (Daytona, Modal, Agent37, Render, Groundbox) as *not offered on this server*; its only runtime is the `runner` harness with managed inference models. No hosted training job can execute there until a GPU-capable sandbox/server is enabled or connected.
