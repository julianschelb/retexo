# retexo_gui/theme.py
"""The apps' Gradio theme, handed over where the installed Gradio reads it.

Gradio 6 moved ``theme`` from the ``gr.Blocks`` constructor to ``launch()`` and ignores it in the
old place with a warning. The ``gui`` extra allows Gradio 5 and 6, so both apps ask here which
of the two calls takes it.
"""

from __future__ import annotations

from typing import Any, Dict


def theme_kwargs(call: str) -> Dict[str, Any]:
    """The ``theme`` keyword for ``call`` (``"blocks"`` or ``"launch"``), or nothing.

    Example:
        ```python
        with gr.Blocks(title="Demo", **theme_kwargs("blocks")) as app:
            ...
        app.launch(**theme_kwargs("launch"))
        ```
    """
    import gradio as gr

    gradio_6 = int(gr.__version__.split(".")[0]) >= 6
    if (call == "launch") == gradio_6:
        return {"theme": gr.themes.Soft()}
    return {}
