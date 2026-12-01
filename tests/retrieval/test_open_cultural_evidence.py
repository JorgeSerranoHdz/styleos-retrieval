"""Verify citations, arm isolation and selective routing without a model."""

import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
study = importlib.import_module("compare_cultural_evidence")
source = importlib.import_module("open_cultural_evidence")


def test_evidence_requires_two_verbatim_spans_from_separate_hosts():
    span = "regularly chose long linen coats"
    pages = [
        {"url": f"https://{host}/a", "passages": [f"The painter {span} for travel."]}
        for host in ("x.test", "y.example")
    ]
    cue = {
        "cue": "linen coats",
        "evidence": [{"page": i, "quote": span} for i in (1, 2)],
    }
    raw = json.dumps({"cues": [cue]})
    assert study.supported(raw, pages) == [cue]
    assert not study.supported(raw, [pages[0], pages[0]])
    assert not study.supported(
        raw, [pages[0], {**pages[1], "passages": ["A different wardrobe."]}]
    )
    assert not study.supported(raw.replace(span, span[:-1]), pages)


def test_generic_reformulation_and_control_bypass():
    assert source.search_text("Clothes inspired by Lantern Circle style").startswith(
        '"Lantern Circle"'
    )
    assert source.search_text("A knitted wool jumper") == ""
    assert source.search_text("Something for a long flight") == ""


def test_unrelated_named_person_is_not_enough_for_passage_selection():
    assert (
        source.select_paragraphs(
            "Unrelated topic",
            ["This particular author always travelled in a red jacket."],
            "The Painter",
            ["jacket"],
        )
        == []
    )


def test_cross_batch_review_is_rejected(tmp_path):
    evaluator = importlib.import_module("evaluate_cultural_evidence")

    fake_dir = tmp_path / "official"
    fake_dir.mkdir()
    (fake_dir / "manifest.json").write_text('{"batch":"expected","artifacts":{}}')
    (fake_dir / "inputs.json").write_text(
        json.dumps(
            {
                str(evaluator.SPEC.relative_to(evaluator.ROOT)): evaluator.checksum(
                    evaluator.SPEC
                )
            }
        )
    )
    with pytest.raises(ValueError, match="does not match"):
        evaluator.summarize({"mode": "official", "batch": "other"}, fake_dir)
