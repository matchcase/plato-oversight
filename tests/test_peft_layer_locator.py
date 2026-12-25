"""Regression test for _locate_transformer_layers on PEFT-wrapped models."""

from __future__ import annotations

import types

from plato_oversight.hf_runner import _locate_transformer_layers


def test_locate_transformer_layers_unwraps_peft_base_model() -> None:
    fake_layers = ["layer0", "layer1", "layer2"]
    base = types.SimpleNamespace(model=types.SimpleNamespace(layers=fake_layers))

    class FakePeftModel:
        def get_base_model(self):
            return base

    assert _locate_transformer_layers(FakePeftModel()) is fake_layers
