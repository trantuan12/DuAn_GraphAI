"""Evaluate a trained adapter on held-out JSONL cases."""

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


def _compact(record: dict) -> dict:
    finding = record["input"]["finding"]
    evidence = record["input"]["evidence_context"]
    return _short({
        "finding": {key: finding.get(key) for key in (
            "finding_id", "rule_id", "risk_type", "severity", "risk_score", "companies", "invoices",
            "evidence", "explanation",
        ) if key in finding},
        "evidence_context": {
            "finding_id": evidence["finding_id"], "nodes": evidence.get("nodes", [])[:6],
            "edges": evidence.get("edges", [])[:8], "paths": evidence.get("paths", [])[:2],
            "missing_evidence": evidence.get("missing_evidence", []),
        },
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    peft_config = PeftConfig.from_pretrained(str(args.adapter))
    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter), use_fast=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        peft_config.base_model_name_or_path,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="auto", dtype=torch.float16,
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    records = [json.loads(line) for line in args.test_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        records = records[:args.limit]
    details = []
    for index, record in enumerate(records, 1):
        print(f"Evaluating {index}/{len(records)}: {record['case_id']}", flush=True)
        prompt = tokenizer.apply_chat_template([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(_compact(record), ensure_ascii=False, sort_keys=True)},
        ], tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=160, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        parsed, schema_ok, citations_ok = None, False, False
        try:
            parsed = json.loads(raw)
            required_keys = {
                "decision", "explanation_vi", "cited_node_ids", "cited_edge_ids", "missing_evidence"
            }
            schema_ok = (
                set(parsed) == required_keys
                and
                parsed.get("decision") in {"REVIEW", "HOLD", "ESCALATE"}
                and isinstance(parsed.get("explanation_vi"), str)
                and all(isinstance(parsed.get(key), list) for key in (
                    "cited_node_ids", "cited_edge_ids", "missing_evidence"
                ))
            )
            node_ids = {item["id"] for item in record["input"]["evidence_context"].get("nodes", [])}
            edge_ids = {item["id"] for item in record["input"]["evidence_context"].get("edges", [])}
            citations_ok = schema_ok and set(parsed["cited_node_ids"]) <= node_ids and set(parsed["cited_edge_ids"]) <= edge_ids
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
        details.append({
            "case_id": record["case_id"], "expected": record["target"]["decision"],
            "predicted": parsed.get("decision") if isinstance(parsed, dict) else None,
            "schema_ok": schema_ok, "citations_ok": citations_ok, "raw": raw,
        })
    total = len(details)
    labels = ("REVIEW", "HOLD", "ESCALATE")
    f1_scores = []
    for label in labels:
        true_positive = sum(item["predicted"] == label and item["expected"] == label for item in details)
        false_positive = sum(item["predicted"] == label and item["expected"] != label for item in details)
        false_negative = sum(item["predicted"] != label and item["expected"] == label for item in details)
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(2 * true_positive / denominator if denominator else 0.0)
    report = {
        "cases": total,
        "decision_accuracy": sum(item["predicted"] == item["expected"] for item in details) / total,
        "macro_f1_three_classes": sum(f1_scores) / len(f1_scores),
        "schema_pass_rate": sum(item["schema_ok"] for item in details) / total,
        "citation_pass_rate": sum(item["citations_ok"] for item in details) / total,
        "evidence_coverage_rate": sum(
            bool(json.loads(item["raw"]).get("cited_node_ids") or json.loads(item["raw"]).get("cited_edge_ids"))
            for item in details if item["schema_ok"]
        ) / total,
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
