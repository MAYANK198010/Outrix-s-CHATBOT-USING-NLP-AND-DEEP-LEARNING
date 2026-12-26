"""Generate original deterministic educational practice examples without external models."""
import argparse
import json
from pathlib import Path
import random
import shutil
import tempfile

from outrixlm.instruction_data import source_metadata
from outrixlm.storage import publish_directory
from outrixlm.training_data import sha256

MAX_EXAMPLES = 20_000


def example(index):
    """Exact, mechanically calculated answers; inputs never execute as code."""
    a, b = index + 11, (index * 17) % 89 + 2
    family = index % 12
    items = [a, b, -b, a + 1]
    text = f"item{a}"
    tasks = (
        (f"Calculate {a} + {b}.", f"{a} + {b} = {a+b}."),
        (f"Calculate {a} - {b}.", f"{a} - {b} = {a-b}."),
        (f"Calculate {a} * {b}.", f"{a} times {b} equals {a*b}."),
        (f"What is the remainder when {a} is divided by {b}?", f"The remainder is {a%b}."),
        (f"Evaluate the Python expression {a} // {b}.", str(a//b)),
        (f"What does Python print with print({a} % 2 == 0)?", str(a%2==0)),
        (f"In Python, what is {items}[2]?", str(items[2])),
        (f"Find the greatest value in {items}.", str(max(items))),
        (f"What is the sum of {items}?", str(sum(items))),
        (f'What does len("{text}") return in Python?', str(len(text))),
        (f'What does "{text}".upper() return?', f'"{text.upper()}"'),
        (f"Given x = {a}, what is x after the statement x += {b}?", str(a+b)),
    )
    user, assistant = tasks[family]
    return {"group": f"practice-input-{index}", "user": user, "assistant": assistant}


def generate(output, train_count=5000, validation_count=500, test_count=500, seed=42,
             starter_manifest=None):
    counts = {"train": train_count, "validation": validation_count, "test": test_count}
    if (any(type(n) is not int or n < 1 for n in counts.values()) or
            sum(counts.values()) > MAX_EXAMPLES or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Use positive split counts totaling at most 20,000 and a uint32 seed")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new instruction source directory")
    starters = list(source_metadata(starter_manifest)) if starter_manifest else []
    indices = list(range(sum(counts.values())))
    random.Random(seed).shuffle(indices)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".practice-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        path = stage / "practice.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as out:
            offset = 0
            for split, count in counts.items():
                for i in indices[offset:offset + count]:
                    out.write(json.dumps({"split": split, **example(i)}, ensure_ascii=False) + "\n")
                offset += count
        manifest = [{"id": "outrix-practice-v2", "path": path.name, "license": "CC0-1.0",
                     "origin": f"Original deterministic arithmetic/Python practice templates; seed {seed}",
                     "attribution": "OutrixLM contributors; generated educational examples",
                     "license_evidence": "docs/phase8.3.md (original practice exercises supplied under CC0-1.0)",
                     "reviewed": True, "sha256": sha256(path)}]
        for i, (meta, source) in enumerate(starters):
            if meta["id"] == manifest[0]["id"]:
                raise ValueError("Duplicate practice source ID")
            dest = stage / f"starter-{i}.jsonl"
            shutil.copyfile(source, dest)
            if sha256(dest) != meta["sha256"]:
                raise ValueError("Starter source changed while copying")
            manifest.append({**meta, "path": dest.name, "reviewed": True})
        (stage / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        list(source_metadata(stage / "sources.json"))
        report = {"generated_examples": sum(counts.values()), "generated_splits": counts, "seed": seed,
                  "sources": len(manifest), "note": "Narrow synthetic practice, not broad instruction knowledge. "
                  "Splits have disjoint parameter groups but share task templates."}
        (stage / "generation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        publish_directory(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-count", type=int, default=5000)
    parser.add_argument("--validation-count", type=int, default=500)
    parser.add_argument("--test-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--starter-manifest")
    parser.add_argument("--accept-synthetic", action="store_true")
    args = parser.parse_args()
    if not args.accept_synthetic:
        parser.error("Review docs/phase8.3.md and acknowledge the narrow synthetic dataset with --accept-synthetic")
    try:
        print(json.dumps(generate(args.output, args.train_count, args.validation_count,
                                  args.test_count, args.seed, args.starter_manifest), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Instruction generation failed: {exc}\n")


if __name__ == "__main__":
    main()
