"""Standalone Grounded DPO (Direct Preference Optimization) trainer CLI for GraphAI Qwen3-4B v3."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

DEFAULT_BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = raw.strip()
        if not text:
            continue
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name}:{line_no} is not a JSON object")
        rows.append(obj)
    return rows


def validate_and_summarize_dpo_bundle(
    bundle_dir: Path,
) -> dict[str, Any]:
    """Validate DPO train/validation JSONL rows including multi-turn prompts and return statistics."""
    train_rows = load_jsonl(bundle_dir / "dpo_train.jsonl")
    val_rows = load_jsonl(bundle_dir / "dpo_validation.jsonl")
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    def _check_rows(rows: list[dict[str, Any]], split_name: str) -> tuple[Counter[str], int]:
        tasks: Counter[str] = Counter()
        multiturn_cnt = 0
        for idx, r in enumerate(rows):
            prompt = r.get("prompt")
            chosen = r.get("chosen")
            rejected = r.get("rejected")
            if not isinstance(prompt, list) or not prompt:
                raise ValueError(f"{split_name}[{idx}] invalid prompt list")
            if not isinstance(chosen, list) or not chosen or not str(chosen[0].get("content", "")).strip():
                raise ValueError(f"{split_name}[{idx}] invalid chosen response")
            if not isinstance(rejected, list) or not rejected or not str(rejected[0].get("content", "")).strip():
                raise ValueError(f"{split_name}[{idx}] invalid rejected response")
            if chosen[0]["content"].strip() == rejected[0]["content"].strip():
                raise ValueError(f"{split_name}[{idx}] chosen equals rejected")
            if len(prompt) >= 5:
                multiturn_cnt += 1
            tasks[str(r.get("task") or "unknown")] += 1
        return tasks, multiturn_cnt

    train_tasks, train_mt = _check_rows(train_rows, "dpo_train")
    val_tasks, val_mt = _check_rows(val_rows, "dpo_validation")

    return {
        "bundle_dir": str(bundle_dir),
        "schema_version": manifest.get("schema_version", "unknown"),
        "train_count": len(train_rows),
        "validation_count": len(val_rows),
        "train_multiturn_count": train_mt,
        "validation_multiturn_count": val_mt,
        "train_task_counts": dict(sorted(train_tasks.items())),
        "validation_task_counts": dict(sorted(val_tasks.items())),
        "v3_target_tasks_present": {
            t: train_tasks.get(t, 0) + val_tasks.get(t, 0)
            for t in (
                "dpo_multiturn_unanswerable_refusal",
                "dpo_vn_legal_rag_citation_grounding",
                "dpo_vn_legal_no_context_refusal",
                "dpo_web_missing_state_anti_hallucination",
            )
        },
    }


def _format_chat_dpo_row(row: dict[str, Any], tokenizer: Any) -> dict[str, str]:
    prompt_str = tokenizer.apply_chat_template(
        row["prompt"],
        tokenize=False,
        add_generation_prompt=True,
    )
    eos = getattr(tokenizer, "eos_token", "") or "<|im_end|>"
    return {
        "prompt": prompt_str,
        "chosen": str(row["chosen"][0]["content"]) + eos,
        "rejected": str(row["rejected"][0]["content"]) + eos,
    }


def run_dpo_training(args: argparse.Namespace) -> dict[str, Any]:
    summary_stats = validate_and_summarize_dpo_bundle(args.bundle_dir)
    if args.dry_run:
        result = {
            "mode": "dry_run",
            "status": "validated",
            "config": {
                "base_model": args.base_model,
                "adapter_path": str(args.adapter_path) if args.adapter_path else None,
                "beta": args.beta,
                "lr": args.lr,
                "epochs": args.epochs,
                "max_steps": args.max_steps,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "max_length": args.max_length,
                "max_prompt_length": args.max_prompt_length,
                "loss_type": args.loss_type,
                "precompute_ref_log_probs": bool(args.precompute_ref_log_probs),
                "seed": args.seed,
            },
            "bundle_summary": summary_stats,
        }
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "dpo_training_summary.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return result

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            f"Thieu thu vien huan luyen DPO ({exc.name}). "
            "Cai dat `trl datasets accelerate bitsandbytes` hoac chay Notebook v3 tren Colab/Kaggle GPU "
            "voi `GRAPHAI_RUN_MODE=DPO_ONLY_FROM_ADAPTER`."
        ) from exc

    if args.output_dir is None:
        raise ValueError("--output-dir la bat buoc khi chay huan luyen that.")

    train_rows = load_jsonl(args.bundle_dir / "dpo_train.jsonl")
    val_rows = load_jsonl(args.bundle_dir / "dpo_validation.jsonl")

    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    tok_src = str(args.adapter_path) if args.adapter_path else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = None
    if use_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto" if use_cuda else None,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    if args.adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, str(args.adapter_path), is_trainable=True)
        peft_cfg = None
    else:
        peft_cfg = LoraConfig(
            r=32,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            use_rslora=True,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = base_model

    train_ds = Dataset.from_list([_format_chat_dpo_row(r, tokenizer) for r in train_rows])
    val_ds = Dataset.from_list([_format_chat_dpo_row(r, tokenizer) for r in val_rows])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.lr,
        "beta": args.beta,
        "loss_type": args.loss_type,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
        "precompute_ref_log_probs": bool(args.precompute_ref_log_probs),
        "gradient_checkpointing": True,
        "fp16": bool(use_cuda and not use_bf16),
        "bf16": use_bf16,
        "optim": "paged_adamw_8bit" if use_cuda else "adamw_torch",
        "logging_steps": 10,
        "eval_strategy": "steps",
        "eval_steps": 50,
        "save_strategy": "steps",
        "save_steps": 100,
        "save_total_limit": 2,
        "seed": args.seed,
        "report_to": "none",
    }
    valid_cfg = set(inspect.signature(DPOConfig.__init__).parameters)
    dpo_args = DPOConfig(**{k: v for k, v in cfg_kwargs.items() if k in valid_cfg})

    dpo_sig = set(inspect.signature(DPOTrainer.__init__).parameters)
    tok_kw = {"processing_class": tokenizer} if "processing_class" in dpo_sig else {"tokenizer": tokenizer}
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "ref_model": None,
        "args": dpo_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        **tok_kw,
    }
    if peft_cfg is not None and "peft_config" in dpo_sig:
        trainer_kwargs["peft_config"] = peft_cfg

    trainer = DPOTrainer(**trainer_kwargs)
    train_out = trainer.train()

    final_dir = args.output_dir / "final_dpo_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    result = {
        "mode": "trained",
        "status": "completed",
        "final_adapter_dir": str(final_dir),
        "metrics": dict(getattr(train_out, "metrics", {}) or {}),
        "bundle_summary": summary_stats,
    }
    (args.output_dir / "dpo_training_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True, help="Directory containing dpo_train.jsonl & dpo_validation.jsonl")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-path", type=Path, default=None, help="Optional LoRA adapter from SFT/v2 to continue DPO training")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to store checkpoints, adapter, and summary JSON")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-prompt-length", type=int, default=1536)
    parser.add_argument("--loss-type", choices=("sigmoid", "ipo"), default="sigmoid")
    parser.add_argument("--precompute-ref-log-probs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate DPO v3 bundle & formatting without GPU or trl")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        res = run_dpo_training(args)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
