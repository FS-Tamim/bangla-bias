# Paper (ACL/ARR LaTeX)

`main.tex` is generated from the paper doc; edit the doc, then regenerate:

    # save the doc XML as paper/doc.xml (Claude Docs read), then
    python doc2tex.py doc.xml main.tex
    cat anth.bib extra.bib > references.bib
    python check_tex.py          # citation keys, refs, TODOs

Files
- `acl.sty`, `acl_natbib.bst` — official style files (github.com/acl-org/acl-style-files), `[review]` mode on
- `preamble.tex` — preamble template used by `doc2tex.py` (fonts, packages)
- `fig_pipeline.tex` — Figure 1 in TikZ
- `figures/` — PDFs copied from `../figures/` (regenerate there with `src/make_figures.py`)
- `fonts/` — Noto Serif Bengali (SIL Open Font License) for the Bangla examples
- `anth.bib` — BibTeX downloaded from the ACL Anthology; `extra.bib` — other sources, checked on arXiv / publisher pages

Compile with **XeLaTeX** (needed for Bangla script): on Overleaf upload `overleaf.zip`, then
Menu → Compiler → XeLaTeX. Locally: `xelatex main && bibtex main && xelatex main && xelatex main`.
