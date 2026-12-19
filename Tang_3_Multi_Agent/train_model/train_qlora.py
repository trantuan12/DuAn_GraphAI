"""Train a small QLoRA adapter from prepared GraphAI JSONL data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SYSTEM_PROMPT = (
    "Bạn là trợ lý phân tích rủi ro hóa đơn. Chỉ dùng finding và evidence_context. "
    "Trả JSON gồm decision, explanation_vi, cited_node_ids, cited_edge_ids, missing_evidence."
)


def _short(value):
    if isinstance(value, dict):
        return {key: _short(item) for key, item in list(value.items())[:12]}
    if isinstance(value, list):
        return [_short(item) for item in value[:6]]
    if isinstance(value, str):
        return value[:300]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=-1, help="Positive value enables a short smoke train")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA-enabled PyTorch installation")
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], use_fast=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.truncation_side = "left"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Save tokenizer before loading the model; Windows can run low on commit memory after QLoRA allocation.
    tokenizer.save_pretrained(str(args.output_dir))
    quantization = BitsAndBytesConfig(
        load_in_4bit=config["load_in_4bit"],
        bnb_4bit_quant_type=config["quant_type"],
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"], quantization_config=quantization, device_map="auto", dtype=torch.float16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config["gradient_checkpointing"])
    model = get_peft_model(model, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))

    dataset = load_dataset("json", data_files={
        name: str(args.data_dir / f"{name}.jsonl") for name in ("train", "validation", "test")
    })

    def tokenize(record):
        finding = record["input"]["finding"]
        evidence = record["input"]["evidence_context"]
        compact_input = {
            "finding": {key: finding.get(key) for key in (
                "finding_id", "rule_id", "risk_type", "severity", "risk_score", "companies", "invoices",
                "evidence", "explanation",
            ) if key in finding},
            "evidence_context": {
                "finding_id": evidence["finding_id"],
                "nodes": evidence.get("nodes", [])[:6],
                "edges": evidence.get("edges", [])[:8],
                "paths": evidence.get("paths", [])[:2],
                "missing_evidence": evidence.get("missing_evidence", []),
            },
        }
        compact_input = _short(compact_input)
        user = json.dumps(compact_input, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        target = json.dumps(record["target"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True,
        )
        target_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        if len(target_ids) >= config["max_sequence_length"]:
            raise ValueError("Target alone exceeds max_sequence_length")
        prompt_ids = tokenizer(
            prompt, truncation=True, max_length=config["max_sequence_length"] - len(target_ids),
            add_special_tokens=False,
        )["input_ids"]
        input_ids = prompt_ids + target_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + target_ids,
        }

    tokenized = dataset.map(tokenize, remove_columns=dataset["train"].column_names)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        num_train_epochs=config["epochs"],
        max_steps=args.max_steps,
        eval_strategy="epoch" if args.max_steps < 0 else "no",
        save_strategy="epoch" if args.max_steps < 0 else "no",
        logging_steps=1,
        fp16=True,
        gradient_checkpointing=config["gradient_checkpointing"],
        report_to="none",
        seed=config["seed"],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True),
    )
    model.print_trainable_parameters()
    result = trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    )
    (args.output_dir / "training_result.json").write_text(
        json.dumps(result.metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    trainer.save_model(str(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
