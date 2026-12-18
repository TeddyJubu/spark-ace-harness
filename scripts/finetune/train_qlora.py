#!/usr/bin/env python3
"""QLoRA SFT for Spark-X2.6-1.7B on a CUDA partner GPU (run when GPU access is available).

Dependencies (GPU host): pip install torch transformers peft trl datasets accelerate bitsandbytes
Base weights: XHToken/Spark-X2.6-1.7B (BF16/FP16 HF-format checkpoint on ModelScope; export to a local
directory or pass --base <repo-or-path>). Training data: JSONL from build_dataset.py with OpenAI-style
`messages` + `tools` per line.

Example:
  python train_qlora.py --base /models/Spark-X2.6-1.7B --data /tmp/m5-finetune/train.jsonl \
      --out /tmp/m5-finetune/adapter --epochs 4 --lr 1e-4
Then merge and quantize:
  python train_qlora.py --base ... --adapter /tmp/m5-finetune/adapter --merge-to /tmp/m5-finetune/merged
  python llama.cpp/convert_hf_to_gguf.py /tmp/m5-finetune/merged --outfile spark-ft-f16.gguf
  ./llama-quantize spark-ft-f16.gguf spark-ft-Q4_K_M.gguf Q4_K_M
"""
import argparse
import json
from pathlib import Path


def load_records(path):
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        records.append({"messages": sample["messages"], "tools": sample.get("tools", [])})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="HF-format Spark-X2.6-1.7B checkpoint path or repo id")
    parser.add_argument("--data", default="/tmp/m5-finetune/train.jsonl")
    parser.add_argument("--out", default="/tmp/m5-finetune/adapter")
    parser.add_argument("--adapter", help="Existing LoRA adapter to merge (with --merge-to)")
    parser.add_argument("--merge-to", help="Merge adapter into a full HF checkpoint at this path")
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq", type=int, default=4096)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)

    if args.merge_to:
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
        model = PeftModel.from_pretrained(model, args.adapter)
        merged = model.merge_and_unload()
        merged.save_pretrained(args.merge_to, safe_serialization=True)
        tokenizer.save_pretrained(args.merge_to)
        print("merged checkpoint written to", args.merge_to)
        return

    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=quant, device_map="auto", trust_remote_code=True)
    model.config.use_cache = False

    records = load_records(args.data)

    def formatting(example):
        # Render the trajectory with the tokenizer's chat template; assistant turns carry loss.
        messages = example["messages"]
        try:
            text = tokenizer.apply_chat_template(messages, tools=example.get("tools") or None, tokenize=False, add_generation_prompt=False)
        except Exception:
            text = "\n".join(f"<|{m['role']}|>\n{m.get('content') or json.dumps(m.get('tool_calls') or [], ensure_ascii=False)}" for m in messages)
        return {"text": text}

    config = SFTConfig(
        output_dir=args.out, num_train_epochs=args.epochs, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, logging_steps=1,
        save_strategy="epoch", bf16=compute_dtype == torch.bfloat16, max_length=args.max_seq,
        gradient_checkpointing=True, report_to="none", dataset_text_field="text",
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=model, args=config, train_dataset=records, peft_config=lora, processing_class=tokenizer, formatting_func=formatting)
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print("adapter saved to", args.out)


if __name__ == "__main__":
    main()
