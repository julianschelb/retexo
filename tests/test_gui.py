# tests/test_gui.py
"""The Gradio demo starts where a pip install leaves it: no corpus, no checkpoint."""

from __future__ import annotations

import pytest

from retexo_gui.app import Engine, build, load_examples
from retexo_gui.theme import theme_kwargs


def test_the_fallback_example_fills_every_column_of_the_examples_table(tmp_path, monkeypatch):
    monkeypatch.setenv("RETEXO_HOME", str(tmp_path))
    examples = load_examples()
    assert examples
    assert all(len(example) == 3 for example in examples)


def test_the_demo_builds_with_the_symbolic_teacher_alone(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("RETEXO_HOME", str(tmp_path))
    app = build(Engine())
    assert app is not None


def test_the_theme_goes_to_exactly_one_of_the_two_calls():
    pytest.importorskip("gradio")
    assert len(theme_kwargs("blocks")) + len(theme_kwargs("launch")) == 1
