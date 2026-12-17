# Changelog

## v0.2.0 (unreleased)

- Python 3.11 or later. Python 3.10 reached its end of life in October 2026; pip keeps installing retexo 0.1.0 there.
  Tested on Python 3.11 to 3.14.
- `retexo-gui` starts on a plain install. It raised `IndexError` wherever the labelled corpus was not under
  `$RETEXO_HOME`, names the `gui` extra when Gradio is missing, and hands its theme to `launch()` under Gradio 6.
- The `lexical` extra keeps pyarrow below 26 before Python 3.13, where CLTK holds NumPy below 2; with pyarrow 26
  `import datasets`, the README quick start and the parquet export failed.
- Without CLTK's Latin models, which the `lexical` extra does not download, retexo warns once with the command that
  fetches them and works without lemmas, instead of failing on the first pair; the docs describe the download.
- The paper's operations of 2026-10-09 at every boundary, while the code keeps its own spelling inside:
  - `retexo.operations.unlinked` derives the words without a link (`INS` or `NEW` for a reuse word, `MARK` in a
    citing formula, `DEL` or `OUT` for a source word, split by the reused stretch from the first to the last linked
    word) and the patterns `QUOTE`, `REORDER` and `DISPERSE`; tests reproduce the paper's Table 1 on the annotation.
  - `retexo export` writes `SCHEMA_VERSION` 2: `mark` instead of `frame`, the relation `DERIV` instead of `POS`,
    `insertions` / `new_text`, `deletions` / `not_taken_up`, and `patterns`.
  - The record codec reads both revisions of the annotation (`MARK` spans and `DERIV` relations map to the code's
    `FRAME` and `POS`) and writes a record of the revised annotation back unchanged, with its `unlinked` words and
    `patterns`; the default annotation is `gold_2026-10-12`.
  - The demo app shows MARK, INS/NEW and DEL/OUT; the annotation app shows INFLECT, DERIV and MARK and still saves
    corrections in the code's spelling.
- The largest modules are split into packages (`retexo.datasets.synthetic`, `retexo.formulations.typed_pointer`,
  `retexo.formulations.change_detector`, `retexo.baselines.span_pair`); every import path of 0.1.0 still works.

## v0.1.0 (2026-10-04)

- Initial package, taken from the experiment repository: the stretch-and-link pointer, the synthetic-pair generator,
  the active-learning loop, the baselines it is compared with, and the scorer.
- `retexo export` writes the predicted edit scripts in the released format.
- Documentation and an interactive demo page, published with GitHub Pages.
