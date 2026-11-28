"""
Convert the paper doc (Claude Docs XML export, doc.xml) into ACL-format LaTeX.

    python doc2tex.py doc.xml main.tex

- pending suggestions: <ins> dropped, <del> kept (the doc as it stands)
- stops at the "Before submission" checklist (internal)
- Bangla runs are wrapped in \\bn{...} (XeLaTeX + Noto Serif Bengali, fonts/)
- citations: author-year strings -> \\citet / \\citep with bib keys (CITES)
- figures: doc pictures -> ../figures/*.pdf (FIGS); Figure 1 = fig_pipeline.tex (TikZ)
- tables: caption paragraph "Table N." + the table that follows it
Compile with XeLaTeX (Overleaf: Menu -> Compiler -> XeLaTeX), bibtex, XeLaTeX x2.
"""
import re
import sys
import xml.etree.ElementTree as ET

# doc picture (matched by the start of its alt text) -> (figure file, full width?)
FIGS = {"Direction gaps": ("fig_direction_gaps", False), "Template heatmap": ("fig_templates_heatmap", True),
        "Muslim to Hindu change in occlusion": ("fig_xai_delta", False), "Confusion matrices": ("fig_confusion_blp", True)}

# (pattern in escaped text, replacement); longest / most specific first
CITES = [
    (r"Kiritchenko and Mohammad \(2018, EEC\)", r"\\citet{kiritchenko-mohammad-2018-examining} (EEC)"),
    (r"HateCheck \(Röttger et al\., 2021\)", r"HateCheck \\citep{rottger-etal-2021-hatecheck}"),
    (r"\(Röttger et al\., 2022\)", r"\\citep{rottger-etal-2022-multilingual}"),
    (r"Garg et al\. \(2019\)", r"\\citet{garg2019counterfactual}"),
    (r"Dixon et al\. \(2018\)", r"\\citet{dixon2018measuring}"),
    (r"Sap et al\. \(2019\)", r"\\citet{sap-etal-2019-risk}"),
    (r"Davidson et al\. \(2019\)", r"\\citet{davidson-etal-2019-racial}"),
    (r"\(Parrish et al\., 2022\)", r"\\citep{parrish-etal-2022-bbq}"),
    (r"\(Gallegos et al\., 2024\)", r"\\citep{gallegos-etal-2024-bias}"),
    (r"\(Sahoo et al\., 2024\)", r"\\citep{sahoo-etal-2024-indibias}"),
    (r"Zmigrod et al\. \(2019\)", r"\\citet{zmigrod-etal-2019-counterfactual}"),
    (r"Das et al\. \(2023\)", r"\\citet{das-etal-2023-toward}"),
    (r"Sadhu et al\. \(2024\)", r"\\citet{sadhu-etal-2024-empirical-study}"),
    (r"Sadhu et al\. \(2025\)", r"\\citet{sadhu-etal-2025-social}"),
    (r"\(Kamruzzaman et al\., 2025\)", r"\\citep{kamruzzaman-etal-2025-banstereoset}"),
    (r"Hossain et al\. \(2025\)", r"\\citet{hossain2025lying}"),
    (r"Das et al\. \(2025\)", r"\\citet{das-etal-2025-auditing}"),
    (r"Das et al\. \(2026\)", r"\\citet{das2026modguide}"),
    (r"\(Hasan et al\., 2025\)", r"\\citep{hasan-etal-2025-overview}"),
    (r"\(Islam et al\., 2021\)", r"\\citep{islam-etal-2021-sentnob-dataset}"),
    (r"Islam et al\., 2021", r"\\citealp{islam-etal-2021-sentnob-dataset}"),
    (r"\(Bhattacharjee et al\., 2022\)", r"\\citep{bhattacharjee-etal-2022-banglabert}"),
    (r"Masud et al\. \(2024\)", r"\\citet{masud-etal-2024-hate}"),
    (r"Malik et al\. \(2025\)", r"\\citet{malik-etal-2025-speaks}"),
    (r"Wang and Song \(2026\)", r"\\citet{wang2026same}"),
    (r"Shahid et al\. \(2025\)", r"\\citet{shahid2025think}"),
]
# cited at their first mention in the body (after the abstract)
FIRST = [("Qwen2.5-7B", "qwen2025qwen25"), ("Llama-3.1-8B", "grattafiori2024llama3"), ("Gemma-2-9B", "gemma2024gemma2"),
         ("NLLB", "nllb2022"), ("Integrated Gradients", "sundararajan2017axiomatic"), ("McNemar", "mcnemar1947note"),
         ("AC1", "gwet2008computing")]

SYMS = {"→": r"$\rightarrow$", "↔": r"$\leftrightarrow$", "≤": r"$\le$", "≥": r"$\ge$", "×": r"$\times$",
        "κ": r"$\kappa$", "Δ": r"$\Delta$", "≈": r"$\approx$", "±": r"$\pm$", "⁻⁴": r"$^{-4}$", "⁻³": r"$^{-3}$",
        "⁻²": r"$^{-2}$", "…": r"\dots{}", "−": r"$-$", "–": "--", "—": "---", "“": "``", "”": "''", "’": "'",
        "‘": "`", "\u00a0": "~", "§": r"\S{}", "✓": r"\checkmark{}", "%": r"\%"}
BN = "\u0980-\u09FF"


def esc(s):
    s = s.replace("\\", r"\textbackslash{}")
    s = re.sub(r"([&$#_{}])", r"\\\1", s)
    s = s.replace("^", r"\^{}").replace("~", r"\textasciitilde{}")
    return s


def post(s):
    """escaped plain text -> LaTeX: citations, symbols, Bangla, refs"""
    for p, r in CITES:
        s = re.sub(p, r, s)
    s = re.sub(rf"[{BN}]+(?:[\s/,।\-]*[{BN}]+)*", lambda m: r"\bn{" + m.group(0) + "}", s)
    for k, v in SYMS.items():
        s = s.replace(k, v)
    s = re.sub(r"Tables (\d+)--(\d+)", r"Tables~\\ref{tab:\1}--\\ref{tab:\2}", s)
    s = re.sub(r"Tables (\d+) and (\d+)", r"Tables~\\ref{tab:\1} and~\\ref{tab:\2}", s)
    s = re.sub(r"(?<![\w{])Table (\d+)(?![\d.]*\s*\.?\s*$)", r"Table~\\ref{tab:\1}", s)
    s = re.sub(r"Figures (\d+)--(\d+)", r"Figures~\\ref{fig:\1}--\\ref{fig:\2}", s)
    s = re.sub(r"(?<![\w{])Figure (\d+)", r"Figure~\\ref{fig:\1}", s)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    s = re.sub(r"(\d)\s?\\%", r"\1\\%", s)
    s = s.replace("$$", "")
    return s


def inline(e):
    """text of an element with bold/italic/code, skipping <ins>"""
    out = []

    def rec(n, fmt):
        tag = n.tag
        if tag == "ins":
            return
        f = fmt | ({"b"} if tag == "bold" else {"i"} if tag == "italic" else {"c"} if tag == "code" else set())
        if n.text and tag not in ("date", "mention"):
            out.append((n.text, frozenset(f)))
        if tag == "date":
            out.append((n.get("value", ""), frozenset(f)))
        for c in n:
            rec(c, f)
            if c.tail:
                out.append((c.tail, frozenset(f)))

    for c in e:
        rec(c, set())
        if c.tail:
            out.append((c.tail, frozenset()))
    s = ""
    for txt, f in out:
        t = esc(txt)
        if "c" in f:
            t = r"\texttt{" + t + "}"
        if "i" in f:
            t = r"\emph{" + t + "}"
        if "b" in f:
            t = r"\textbf{" + t + "}"
        s += t
    return post(s)


def plain(e):
    return "".join(t for t in e.itertext())


def caption_of(text, kind):
    # leading label, possibly split over several bold runs: \textbf{Figure }\textbf{3}\textbf{.}
    t = re.sub(rf"^(\s*\\textbf\{{\s*(?:{kind})?(?:~?\\ref\{{\w+:\d+\}})?\s*\d*\s*\.?\s*\}}\s*)+", "", text)
    t = re.sub(rf"^\s*{kind}~?\\ref\{{\w+:\d+\}}\.\s*", "", t)
    t = re.sub(r"\s*Source: .*$", "", t)
    return t.strip()


def table_tex(tbl, cap, num):
    rows = [[inline(c) for c in r] for r in tbl if r.tag == "row"]
    n = max(len(r) for r in rows)
    wide = n >= 6
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    out = [rf"\begin{{{env}}}[t]", r"\centering\small", rf"\resizebox{{{width}}}{{!}}{{%",
           rf"\begin{{tabular}}{{l{'c' * (n - 1)}}}", r"\toprule"]
    for k, r in enumerate(rows):
        r = r + [""] * (n - len(r))
        out.append(" & ".join(r) + r" \\")
        if k == 0:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{cap}}}", rf"\label{{tab:{num}}}", rf"\end{{{env}}}", ""]
    return "\n".join(out)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    root = ET.fromstring(open(src, encoding="utf-8").read())
    blocks = [b for b in root if b.tag not in ("pending-suggestions", "suggestions")]
    body, title, abstract, in_abs = [], "", [], False
    pending_cap = None      # (num, caption) of a "Table N." paragraph awaiting its table
    pending_media = None
    first_done, body_started = set(), False
    i = 0
    while i < len(blocks):
        b = blocks[i]
        i += 1
        if b.get("suggest") == "ins":
            continue
        h = b.get("heading")
        txt = plain(b).strip()
        if h == "1":
            title = txt
            continue
        if h:
            if txt.startswith("Before submission"):
                break
            in_abs = txt == "Abstract"
            if in_abs:
                continue
            body_started = True
            m = re.match(r"^(\d+(?:\.\d+)*)\s+(.*)$", txt)
            name = post(esc(m.group(2) if m else txt))
            depth = m.group(1).count(".") if m else -1
            cmd = {0: "section", 1: "subsection", 2: "subsubsection"}.get(depth, "section*")
            body.append(f"\\{cmd}{{{name}}}\n")
            continue
        if b.tag == "paragraph" and (b.find(".//date") is not None and b.find(".//mention") is not None):
            continue                        # byline
        if in_abs:
            if txt:
                abstract.append(inline(b))
            continue
        if b.tag == "embed":
            body.append("\\input{fig_pipeline}\n")
            continue
        media = b.find(".//media")
        if media is not None:
            alt = media.get("alt", "")
            pending_media = next((v for k, v in FIGS.items() if alt.startswith(k)), None)
            if pending_media is None:
                print("WARNING: no figure file for picture:", alt)
            continue
        if b.tag == "table":
            if pending_cap:
                body.append(table_tex(b, pending_cap[1], pending_cap[0]))
                pending_cap = None
            else:   # tables the doc leaves uncaptioned, recognised by their header row
                head = plain(b[0]) if len(b) else ""
                if head.startswith("Set"):
                    cap, lab = ("Data. Versions = originals plus all identity and control swaps; the last column counts "
                                "swapped versions per axis (pairs with their original)."), "1"
                elif head.startswith("Model"):
                    cap, lab = r"Models and prompting settings. *Gemma runs in 4-bit NF4 quantisation.", "models"
                else:
                    cap, lab = "", "x" + b.get("id", "")[-4:]
                body.append(table_tex(b, cap, lab))
            continue
        if b.tag == "list":
            kind = "enumerate" if b.get("kind") == "ordered" else "itemize"
            items = []
            for li in b:
                parts = [inline(p) for p in li if p.tag == "paragraph" and p.get("suggest") != "ins"]
                if li.get("suggest") == "ins" or not parts:
                    continue
                items.append(r"\item " + " ".join(parts))
            if items:
                body.append(f"\\begin{{{kind}}}\n" + "\n".join(items) + f"\n\\end{{{kind}}}\n")
            continue
        if not txt:
            continue
        line = inline(b)
        for word, key in FIRST:
            if body_started and key not in first_done and word in line:
                line = line.replace(word, f"{word}~\\citep{{{key}}}", 1)
                first_done.add(key)
        mt = re.match(r"Table (\d+)\.", txt)
        mf = re.match(r"Figure (\d+)\.", txt)
        if mt:
            pending_cap = (mt.group(1), caption_of(line, "Table"))
            continue
        if mf:
            cap = caption_of(line, "Figure")
            if pending_media:
                f, wide = pending_media
                env = "figure*" if wide else "figure"
                w = r"\textwidth" if wide else r"\columnwidth"
                body.append(f"\\begin{{{env}}}[t]\n\\centering\n\\includegraphics[width={w}]{{figures/{f}.pdf}}\n"
                            f"\\caption{{{cap}}}\n\\label{{fig:{mf.group(1)}}}\n\\end{{{env}}}\n")
                pending_media = None
            continue
        body.append(line + "\n")
    tex = open(__file__.replace("doc2tex.py", "preamble.tex"), encoding="utf-8").read()
    tex = tex.replace("@@TITLE@@", post(esc(title))).replace("@@ABSTRACT@@", "\n\n".join(abstract))
    tex = tex.replace("@@BODY@@", "\n".join(body))
    open(dst, "w", encoding="utf-8").write(tex)
    print(f"wrote {dst}: {len(body)} blocks; first-mention cites: {sorted(first_done)}")


if __name__ == "__main__":
    main()
