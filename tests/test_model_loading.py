# tests/test_model_loading.py
"""Latin BERT loads under transformers 4 and 5: its hub config names no model_type, so retexo hands one over."""

from __future__ import annotations

import transformers

from retexo.formulations.pair_encoding import from_pretrained


class _FakeAuto:
    calls: list = []

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        cls.calls.append((name, kwargs))
        return "model"


def test_latin_bert_gets_a_bert_config_and_other_models_load_as_they_are(monkeypatch):
    monkeypatch.setattr(
        transformers.BertConfig,
        "from_pretrained",
        classmethod(lambda cls, name, **kwargs: f"bert config of {name}"),
    )
    latin_bert = "ashleygong03/bamman-burns-latin-bert"
    assert from_pretrained(_FakeAuto, latin_bert) == "model"
    assert _FakeAuto.calls[-1] == (latin_bert, {"config": f"bert config of {latin_bert}"})
    from_pretrained(_FakeAuto, "bowphs/LaBerta", reference_compile=False)
    assert _FakeAuto.calls[-1] == ("bowphs/LaBerta", {"reference_compile": False})
