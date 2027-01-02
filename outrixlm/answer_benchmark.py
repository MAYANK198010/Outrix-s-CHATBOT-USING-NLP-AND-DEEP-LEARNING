"""Score actual, deterministic model responses on an independent public suite."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import torch

from outrixlm.inference import SamplingConfig, generate_ids, load_model, prompt_ids
from outrixlm.instruction_data import MAX_ROW, SPLITS, manifest_info, normalized_row, prompt_text
from outrixlm.instruction_mix import CATEGORIES
from outrixlm.training_data import sha256

DEFAULT_SUITE = "data/instruction_curriculum/benchmark.jsonl"
MAX_CASES = 500


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def exact_form(text):
    # Only normalize case, spaces and terminal sentence punctuation.
    # Do not extract a number from an arbitrary explanation or wrong equation.
    return normalize(text).rstrip(".!?").rstrip()


def load_suite(path):
    path = Path(path)
    if path.stat().st_size > 2_000_000:
        raise ValueError("Benchmark suite exceeds size limit")
    raw = path.read_bytes()
    cases, ids, prompts = [], set(), set()
    for line in raw.splitlines():
        if len(line) > MAX_ROW or len(cases) >= MAX_CASES:
            raise ValueError("Oversized benchmark suite")
        case = json.loads(line)
        if not isinstance(case, dict):
            raise ValueError("Expected benchmark object")
        for name in ("id", "prompt", "reference"):
            if not isinstance(case.get(name), str) or not case[name].strip() or len(case[name]) > 4096:
                raise ValueError("Missing benchmark text field")
        prompt_text(case["prompt"])
        key = normalize(case["prompt"])
        if (case["id"] in ids or key in prompts or case.get("category") not in CATEGORIES
                or case.get("split") not in ("dev", "final") or case.get("kind") not in ("exact", "rubric")):
            raise ValueError("Duplicate or invalid benchmark case")
        def valid_terms(terms):
            return (isinstance(terms, list) and 1 <= len(terms) <= 20 and
                    all(isinstance(t, str) and t.strip() and len(t) <= 128 for t in terms))
        if case["kind"] == "exact":
            if not valid_terms(case.get("aliases")) or any(not exact_form(t) for t in case["aliases"]):
                raise ValueError("Invalid exact answer aliases")
        else:
            groups = case.get("required_groups")
            if not isinstance(groups, list) or not 1 <= len(groups) <= 12 or not all(valid_terms(g) for g in groups):
                raise ValueError("Invalid rubric term groups")
        ids.add(case["id"])
        prompts.add(key)
        cases.append(case)
    if not cases:
        raise ValueError("Empty benchmark suite")
    return cases, hashlib.sha256(raw).hexdigest()


def score(case, response):
    if case["kind"] == "exact":
        passed = exact_form(response) in {exact_form(a) for a in case["aliases"]}
        return {"passed": passed}
    response = normalize(response)
    matched = [any(re.search(r"(?<!\w)" + re.escape(normalize(term)) + r"(?!\w)", response)
                   for term in group) for group in case["required_groups"]]
    return {"passed": all(matched), "matched_groups": matched,
            "note": "Keyword screen only; manually review factual correctness and contradictions."}


def verify_disjoint(cases, directories):
    """Refuse exact normalized prompt leakage from any declared prepared split."""
    # Match both the benchmark's normalization and the existing dataset digest.
    prompt_keys = {normalize(c["prompt"]) for c in cases}
    audits = []
    for directory in directories:
        manifest, manifest_hash = manifest_info(directory)
        for split in SPLITS:
            digestor, count = hashlib.sha256(), 0
            with (Path(directory) / f"{split}.jsonl").open("rb") as stream:
                while raw := stream.readline(MAX_ROW + 1):
                    if len(raw) > MAX_ROW:
                        raise ValueError("Oversized dataset row in overlap audit")
                    digestor.update(raw)
                    row = normalized_row(json.loads(raw))
                    if row["split"] != split:
                        raise ValueError("Dataset split mismatch in overlap audit")
                    if normalize(row["user"]) in prompt_keys:
                        raise ValueError("Benchmark prompt overlaps a declared instruction dataset")
                    count += 1
            if digestor.hexdigest() != manifest["sha256"][split] or count != manifest["splits"][split]:
                raise ValueError("Instruction split hash/count mismatch during audit")
        audits.append({"manifest_sha256": manifest_hash})
    return audits


def summarize(results):
    def counts(items):
        n = len(items)
        passed = sum(r["passed"] for r in items)
        return {"cases": n, "passed": passed, "rate": passed / n if n else None}
    by_kind = {kind: counts([r for r in results if r["kind"] == kind]) for kind in ("exact", "rubric")}
    by_category = {category: {"exact": counts([r for r in results if r["category"] == category and r["kind"] == "exact"]),
                              "rubric": counts([r for r in results if r["category"] == category and r["kind"] == "rubric"])}
                   for category in CATEGORIES if any(r["category"] == category for r in results)}
    return {"by_kind": by_kind, "by_category": by_category}


def benchmark(models, tokenizer, directories, suite=DEFAULT_SUITE, split="dev",
              threads=4, window=128, max_new_tokens=48, limit=None):
    if (not directories or not models or len(models) > 4 or split not in ("dev", "final")
            or type(threads) is not int or not 1 <= threads <= 64
            or type(window) is not int or not 1 <= window <= 256
            or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 128
            or (limit is not None and (type(limit) is not int or not 1 <= limit <= MAX_CASES))):
        raise ValueError("Invalid benchmark settings")
    cases, suite_hash = load_suite(suite)
    audits = verify_disjoint(cases, directories)
    cases = [c for c in cases if c["split"] == split]
    if not cases:
        raise ValueError("No cases for the requested benchmark split")
    total_cases = len(cases)
    if limit is not None:
        cases = cases[:limit]
    sampling = SamplingConfig(max_new_tokens=max_new_tokens, temperature=0, top_k=0,
                              top_p=1, repetition_penalty=1, repetition_window=0)
    tokenizer_hash = sha256(tokenizer)
    labels = set()
    reports = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        for label, path in models:
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", label) or label in labels:
                raise ValueError("Model labels must be unique and simple")
            labels.add(label)
            loaded = load_model(path, tokenizer, torch.device("cpu"))
            if loaded.identity["tokenizer_sha256"] != tokenizer_hash:
                raise ValueError("Tokenizer changed during benchmark")
            if window > loaded.model.config.context_length:
                raise ValueError("Common benchmark window exceeds model context")
            if loaded.identity.get("objective") is not None:
                if window > loaded.identity["training"]["sequence_length"]:
                    raise ValueError("Common window exceeds tuned model training sequence")
                if loaded.identity["instruction_manifest_sha256"] not in {a["manifest_sha256"] for a in audits}:
                    raise ValueError("Declare the prepared instruction dataset of every tuned checkpoint")
            results = []
            for case in cases:
                ids = prompt_ids(loaded.tokenizer, prompt_text(case["prompt"]))
                budget = min(max_new_tokens, window - len(ids) + 1)
                if budget < 1:
                    raise ValueError(f"Prompt {case['id']} exceeds common window")
                generated = generate_ids(loaded, ids, replace(sampling, max_new_tokens=budget))
                results.append({"id": case["id"], "category": case["category"], "kind": case["kind"],
                                "prompt": case["prompt"], "reference": case["reference"],
                                "response": generated["text"], "stop_reason": generated["stop_reason"],
                                "generated_tokens": generated["generated_tokens"], **score(case, generated["text"])})
            reports.append({"label": label, "checkpoint_sha256": loaded.checkpoint_sha256,
                            "checkpoint_step": loaded.step, "parameters": loaded.model.parameter_count(),
                            "summary": summarize(results), "cases": results})
            del loaded
    finally:
        torch.set_num_threads(old_threads)
    return {"suite_sha256": suite_hash, "split": split, "case_count": len(cases),
            "available_cases": total_cases, "partial": len(cases) != total_cases,
            "tokenizer_sha256": tokenizer_hash, "audited_instruction_datasets": audits,
            "scoring": "Exact answers and separate heuristic rubric pass rates; no generated code executed.",
            "note": "Public development/final prompts; exact prompt overlap audit only. "
                    "Rubrics do not prove semantic correctness; human inspection remains necessary.",
            "window": window, "max_new_tokens": max_new_tokens, "models": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="label=checkpoint (repeatable)")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--dataset", action="append", required=True, help="Every tuned model's prepared dataset")
    parser.add_argument("--suite", default=DEFAULT_SUITE)
    parser.add_argument("--split", choices=("dev", "final"), default="dev")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--limit", type=int, help="Partial smoke test only")
    parser.add_argument("--output", help="Optional new JSON report path; never overwrite")
    args = parser.parse_args()
    try:
        models = [tuple(item.split("=", 1)) for item in args.model]
        if any(len(m) != 2 for m in models):
            raise ValueError("Use --model label=checkpoint")
        if args.output and Path(args.output).exists():
            raise FileExistsError("Choose a new benchmark report path")
        result = benchmark(models, args.tokenizer, args.dataset, args.suite, args.split,
                           args.threads, args.window, args.max_new_tokens, args.limit)
        serialized = json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="\n") as out:
                out.write(serialized)
        print(serialized, end="")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Answer benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
