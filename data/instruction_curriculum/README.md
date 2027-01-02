# OutrixLM Phase 8.5 instruction curriculum and public benchmarks

The original AI-assisted educational text in `concepts.jsonl`, `applied.jsonl` and `benchmark.jsonl` is dedicated under [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/). These are newly authored examples, not downloaded instruction corpora. The `reviewed: true` source metadata records a source-level eligibility decision and automated checks, not individual independent human fact-checking. Please inspect answers and report errors before relying on the model.

- **Concepts:** 264 distinct explanatory questions (24 per category).
- **Applied:** 88 distinct short exercises (8 per category).
- **Combined:** 352 questions across 11 categories, 264/44/44 train/validation/test. Equal category counts in each split. Each card has an explicit group and a category. Do not move related paraphrases into different splits.
- **Independent public benchmark:** 44 questions (22 development / 22 final), never included in the training sources manifest. Exact-answer and keyword-rubric scores are reported separately. The prompts are public, not a hidden test; reserve the final split until a checkpoint is selected on development/validation.

The 14,000-example expansion goal is not met by this initial curriculum. This is an intentionally compact, distinct seed dataset with a mechanism for importing additional reviewed licensed local JSONL sources. Do not inflate the count with near-duplicate templates. Do not train on the benchmark prompts or use its final split for checkpoint selection.
