# Phase 7 original starter data

The two JSONL files contain 40 original English explanations and 40 original
programming explanations/examples. See LICENSE.txt. These are small AI-assisted
fixtures for integration testing, **not an external or large pretraining corpus**.
Git enforces LF line endings for these JSONL files because sources.json pins the
exact bytes. Use the explicit seed outrix-corpus-starter for a smoke run with
both categories represented in all three splits.

sources.template.json is a deliberately unapproved example manifest for your own
data/raw directory. Its placeholders and reviewed:false must be resolved after
you review the actual source and license. Do not use it as a license assertion.
