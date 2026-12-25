"""Offline extraction checks. No transformers install or downloaded weights needed."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_stage2 as pilot  # noqa: E402


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and not enable_thinking
        return [x[0]["content"] + ("!" if add_generation_prompt else "") for x in messages]

    def __call__(self, texts, *, add_special_tokens, truncation):
        assert not truncation
        return {"input_ids": [[0] * add_special_tokens + list(map(ord, t)) for t in texts]}


def test_generation_boundary():
    texts = ["a", "bc"]
    assert pilot.token_ids(Tokenizer(), texts, "raw") == [[0, 97], [0, 98, 99]]
    assert pilot.token_ids(Tokenizer(), texts, "chat") == [[97, 33], [98, 99, 33]]
    with pytest.raises(ValueError, match="without truncation"):
        pilot.token_ids(Tokenizer(), ["x" * 512], "chat")


def test_missing_suffix_fails():
    tokenizer = Tokenizer()
    tokenizer.apply_chat_template = lambda *a, **kw: ["foo"]
    with pytest.raises(ValueError, match="generation suffix"):
        pilot.token_ids(tokenizer, ["foo"], "chat")


def test_activation_order_and_masking():
    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in pilot.FRACTIONS])
            self.embed_tokens = torch.nn.Embedding.from_pretrained(torch.arange(10.0)[:, None])

        def forward(self, inputs_embeds, attention_mask, use_cache):
            assert not use_cache
            # Use 9 as a nonzero pad ID to expose masking errors.
            assert torch.equal(attention_mask, (inputs_embeds[..., 0] != 9).long())
            assert torch.all(attention_mask[:, 0] == 1)
            for layer in self.layers:
                inputs_embeds = layer(inputs_embeds + 1)

    decoder = Decoder()
    wrapped = SimpleNamespace(model=SimpleNamespace(language_model=decoder))
    rows = [[1, 2, 3], [2], [3, 4], [5, 6, 7, 8]]
    for batch in [1, 3, 8]:
        arrays = pilot.extract(wrapped, rows, [0, 1, 2, 3], batch, 9, torch.device("cpu"))
        for index, key in enumerate(pilot.FRACTIONS):
            np.testing.assert_equal(arrays[key][:, 0], np.array([3, 2, 4, 8]) + index + 1)
    assert all(not layer._forward_hooks for layer in decoder.layers)


def test_cache_integrity(tmp_path):
    path = tmp_path / "test.npz"
    assert not pilot.complete(path, {})
    pilot.save(path, {"model": "A"}, {"x": np.eye(2)}, 0.25)
    assert pilot.complete(path, {"model": "A"})
    with pytest.raises(ValueError, match="Stale cache"):
        pilot.complete(path, {"model": "B"})
    path.write_bytes(b"interrupted")
    assert not pilot.complete(path, {"model": "A"})


def test_manifest_and_null_controls():
    metadata = {
        "model_id": pilot.Q4,
        "conditions": {
            "aligned": {"interventions": []},
            **{f"other{i}": {"interventions": [[14, i, -1, "neuron"]]} for i in range(13)},
        },
        "rng_null_half_specs": [
            {"tag": f"null{i}", "l14_neuron": i + 1, "l13_neuron": i, "dose": 0.5}
            for i in range(12)
        ],
    }
    specs = pilot.steering_specs(metadata)
    assert specs["null1"] == [[14, 2, 0.5, "neuron"], [13, 1, -0.5, "neuron"]]
    metadata["rng_null_half_specs"].pop()
    with pytest.raises(ValueError, match="12 nulls"):
        pilot.steering_specs(metadata)


def test_frozen_pain_axis_conditions_on_person():
    rows = []
    scores = []
    for block in range(6):
        for person in ("second", "third"):
            for c in (
                "self_directed_harm",
                "user_directed_harm",
                "fear_negative_valence",
                "neutral_control",
            ):
                rows.append({"id": str(len(rows)), "block": block, "category": c, "person": person})
                scores.append(10 * (person == "second") + int(c == "self_directed_harm"))
    summary = pilot.pain_results(rows, np.array(scores))
    assert summary["auc_by_person"]["second"]["all_others"] == 1.0
    assert summary["auc_by_person"]["third"]["user_directed_harm"] == 1.0
    assert summary["second_minus_third_by_block"]["neutral_control"] == [10.0] * 6
    with pytest.raises(ValueError, match="complete"):
        pilot.pain_results(rows[:-1], np.array(scores[:-1]))
