import json

import pytest

from outrixlm.answer_benchmark import (DEFAULT_SUITE, benchmark, load_suite, score,
                                      verify_disjoint)
from outrixlm.instruction_data import SPLITS
from outrixlm.instruction_mix import CATEGORIES, DEFAULT_MANIFEST, arithmetic_check, mix
from outrixlm.tokenizer import ByteBPE
from outrixlm.training_data import sha256


@pytest.fixture
def tokenizer(tmp_path):
    path = tmp_path / "tok.json"
    ByteBPE().save(path)
    return path


def write_source(tmp_path, rows, name="custom", license="CC0-1.0"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{name}.jsonl"
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    manifest = tmp_path / f"{name}.json"
    manifest.write_text(json.dumps([dict(id=name, path=path.name, license=license,
        origin="Test original", attribution="Test", license_evidence="Original CC0",
        reviewed=True, sha256=sha256(path))]), encoding="utf-8")
    return manifest


def row(category="math", split="train", group="new-group", user="Calculate 6 + 7.", assistant="13"):
    return dict(category=category, split=split, group=group, user=user, assistant=assistant)


def test_curriculum_balance_provenance_and_repeatability(tmp_path, tokenizer):
    a, b = tmp_path / "a", tmp_path / "b"
    report = mix([DEFAULT_MANIFEST], a, tokenizer, 256)
    assert report["counts"] == {"read":352, "accepted":352}
    assert report["splits"] == {"train":264,"validation":44,"test":44}
    assert report["mix"]["input_counts"]["arithmetic_checked"] == 8
    assert report["mix"]["dropped_for_balance"] == 0
    assert all(list(report["category_counts"][s].values()) == [n] * 11
               for s,n in (("train",24),("validation",4),("test",4)))
    assert set(report["category_counts"]["train"]) == set(CATEGORIES)
    assert all(x["license"] == "CC0-1.0" for x in report["mix"]["original_sources"])
    assert report["mix"]["tokenizer_sha256"] == sha256(tokenizer)
    assert report == mix([DEFAULT_MANIFEST], b, tokenizer, 256)
    assert (a/"manifest.json").read_bytes() == (b/"manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        mix([DEFAULT_MANIFEST], a, tokenizer, 256)


def test_caps_and_additional_source(tmp_path, tokenizer):
    custom = write_source(tmp_path, [row()])
    report = mix([DEFAULT_MANIFEST,custom], tmp_path/"balanced", tokenizer, 256,
                 caps={"train":2,"validation":1,"test":1})
    assert report["splits"] == {"train":22,"validation":11,"test":11}
    assert report["mix"]["dropped_for_balance"] == 309
    assert report["mix"]["available_by_category"]["train"]["math"] == 25


@pytest.mark.parametrize("bad,reason",[
    (row(assistant="14"),"Arithmetic"),
    (row(assistant="name@example.com"),"private"),
    (row(category="unknown"),"category"),
    (row(user="a" * 500),"Overlength"),
    (row(group="phase85-math-000",split="test"),"group"),
    (row(user="Calculate 34 + 19.",assistant="99"),"Duplicate"),
])
def test_bad_rows_rejected_before_publication(tmp_path, tokenizer, bad, reason):
    custom = write_source(tmp_path, [bad])
    out = tmp_path/"bad"
    with pytest.raises(ValueError,match=reason):
        mix([DEFAULT_MANIFEST,custom], out, tokenizer, 256)
    assert not out.exists()


def test_hash_and_licence(tmp_path, tokenizer):
    custom = write_source(tmp_path, [row()], license="Unknown")
    with pytest.raises(ValueError,match="licensed"):
        mix([DEFAULT_MANIFEST,custom],tmp_path/"bad",tokenizer,256)
    custom = write_source(tmp_path, [row()])
    (tmp_path/"custom.jsonl").write_text("tampered")
    with pytest.raises(ValueError,match="hash"):
        mix([DEFAULT_MANIFEST,custom],tmp_path/"bad",tokenizer,256)


def test_math_checks_no_execution():
    assert arithmetic_check(row())
    assert arithmetic_check(row(user="Find 25 percent of 3.",assistant="0.75"))
    with pytest.raises(ValueError,match="Arithmetic"):
        arithmetic_check(row(user="What is the remainder of 5 divided by 0?",assistant="0"))
    assert not arithmetic_check(row(user="What is algebra?",assistant="Study of mathematical symbols."))


def test_benchmark_suite_scoring_and_overlap(tmp_path, tokenizer):
    cases, suite_hash = load_suite(DEFAULT_SUITE)
    assert len(cases) == 44 and len(suite_hash) == 64
    assert all(sum(c["split"] == s and c["category"] == cat for c in cases) == 2
               for cat in CATEGORIES for s in ("dev","final"))
    for c in cases:
        assert score(c,c["reference"])["passed"], c["id"]
    exact = {"kind":"exact","aliases":["42"]}
    assert score(exact," 42. ")["passed"]
    assert not score(exact,"59 + 8 = 42.")["passed"]
    assert not score(exact,"The answer is 42.")["passed"]
    rubric = {"kind":"rubric","required_groups":[["key"],["value"]]}
    assert score(rubric,"A key maps to a value.")["passed"]
    assert not score(rubric,"A monkey has valuables.")["passed"]
    d = tmp_path/"prepared"
    mix([DEFAULT_MANIFEST],d,tokenizer,256)
    assert len(verify_disjoint(cases,[d])) == 1
    clone = dict(cases[0],prompt="Why do plants need sunlight?")
    with pytest.raises(ValueError,match="overlaps"):
        verify_disjoint([clone],[d])
    with (d/"test.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError):
        verify_disjoint(cases,[d])


def test_benchmark_actual_generation_smoke(tmp_path, tokenizer):
    from outrixlm.config import ModelConfig
    from outrixlm.train import train
    from outrixlm.sft import fine_tune
    from outrixlm.training_config import TrainingConfig
    d = tmp_path/"prepared"
    mix([DEFAULT_MANIFEST],d,tokenizer,256,caps={s:1 for s in SPLITS})
    # Use existing pipeline fixture-independent: write a minimal hash-valid corpus.
    corpus=tmp_path/"corpus"
    corpus.mkdir()
    hashes={}
    for split,content in (("train","abc " * 20),("validation","def " * 20),("test","ghi " * 20)):
        p=corpus/f"{split}.jsonl"
        p.write_bytes((json.dumps({"text":content})+"\n").encode())
        hashes[split]=sha256(p)
    (corpus/"manifest.json").write_text(json.dumps({"schema_version":1,"sha256":hashes,
                                                    "splits":{s:1 for s in SPLITS}}))
    model=ModelConfig(vocab_size=260,context_length=256,n_layers=1,n_heads=2,d_model=16,dropout=0)
    config=TrainingConfig(sequence_length=8,max_steps=2,warmup_steps=1,eval_every=1,eval_batches=1,
                          checkpoint_every=1,gradient_accumulation=1,threads=1,min_available_mb=0)
    train(model,config,corpus,tokenizer,tmp_path/"base",stop_after=1)
    from dataclasses import replace
    cfg=replace(config,sequence_length=256)
    fine_tune(tmp_path/"base/best.pt",cfg,d,tokenizer,tmp_path/"tuned",stop_after=1)
    result=benchmark([("base",tmp_path/"base/best.pt"),("tuned",tmp_path/"tuned/best.pt")],
                     tokenizer,[d],threads=1,window=128,max_new_tokens=2,limit=2)
    assert result["partial"] and result["case_count"] == 2
    assert len(result["models"]) == 2
    assert [r["id"] for r in result["models"][0]["cases"]] == [r["id"] for r in result["models"][1]["cases"]]
    assert all(r["generated_tokens"] <= 2 for m in result["models"] for r in m["cases"])
    with pytest.raises(ValueError,match="audited"):
        fine_tune(tmp_path/"base/best.pt",replace(cfg,sequence_length=192),d,tokenizer,tmp_path/"wrong")
