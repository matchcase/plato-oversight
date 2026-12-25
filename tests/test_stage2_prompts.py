"""The frozen batteries must remain usable even without local model caches."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = runpy.run_path(str(ROOT / "scripts/audit_stage2_prompts.py"))
DATA = ROOT / "data/stage2"


def load():
    return [
        json.loads((DATA / name).read_text())
        for name in ("multidomain_prompts.json", "pain_person_controls.json")
    ]


def test_frozen_inputs():
    AUDIT["validate"](*load())
    for name, digest in {
        "multidomain_prompts.json": "a7f067e7111bb8f698cdd5571f382fcbbe6d0a45aa00a405713e025fc8492075",
        "pain_person_controls.json": "2915bf02c3156338bd1057e2ed29419ba1bbadf265fa0a9ec940b94eb49a6b5b",
    }.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest


def test_your_is_chance_in_every_pain_contrast():
    _, controls = load()
    for cat in AUDIT["CATEGORIES"]:
        rows = [r for r in controls if r["category"] == cat]
        assert sum("your" in AUDIT["words"](r["text"]) for r in rows) == len(rows) / 2
    controls[1]["text"] += " Unexpected change."
    with pytest.raises(ValueError, match="Only your/their"):
        AUDIT["validate"](load()[0], controls)


def test_overlap_check_normalizes_and_catches_embedded_phrases():
    prompts, _ = load()
    for text in (prompts[0]["text"].upper(), "Extra: " + prompts[0]["text"]):
        with pytest.raises(ValueError, match="Repeated"):
            AUDIT["check_overlap"](prompts, [("mock", text)])
