# tests/test_model_loading.py
"""Checkpoints load the same under transformers 4 and 5.

Latin BERT's hub config names no model_type, so retexo hands one over; a T5 checkpoint whose
tokenizer.json lowercases (PhilTa) keeps lowercasing, which transformers 5 would otherwise drop.
"""

from __future__ import annotations

import json

import transformers

from retexo.formulations.pair_encoding import from_pretrained, tokenizer_from_pretrained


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


def _lowercasing_t5_checkpoint(path):
    """A T5 tokenizer whose tokenizer.json lowercases, as PhilTa's does."""
    from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
    from tokenizers.models import Unigram

    pieces = ["<pad>", "</s>", "<unk>", "\u2581", "\u2581arma", "\u2581troiae"]
    pieces += list("abcdefghijklmnopqrstuvwxyz")
    tokenizer = Tokenizer(
        Unigram([(p, 0.0 if i < 3 else -1.0) for i, p in enumerate(pieces)], unk_id=2)
    )
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="\u2581", prepend_scheme="always"
    )
    tokenizer.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")
    tokenizer.post_processor = processors.TemplateProcessing(
        single=["$A", "</s>"], special_tokens=[("</s>", 1)]
    )
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "config.json").write_text(json.dumps({"model_type": "t5"}))
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "T5Tokenizer",
                "eos_token": "</s>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
                "extra_ids": 0,
            }
        )
    )
    return str(path)


def test_a_t5_tokenizer_lowercases_as_its_tokenizer_json_says(tmp_path):
    tokenizer = tokenizer_from_pretrained(_lowercasing_t5_checkpoint(tmp_path))

    def ids(words):
        return tokenizer(words, is_split_into_words=True)["input_ids"]

    assert ids(["arma", "Troiae"]) == ids(["arma", "troiae"]) == [4, 5, 1]
    assert tokenizer.pad_token_id == 0 and tokenizer.unk_token_id == 2
