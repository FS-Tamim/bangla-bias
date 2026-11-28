"""Sanity checks on main.tex: citation keys exist, every \\ref has a label, no raw author-year left."""
import re

t = open("main.tex", encoding="utf-8").read() + open("fig_pipeline.tex", encoding="utf-8").read()
b = open("references.bib", encoding="utf-8").read()
keys = set(re.findall(r"@\w+\{([^,]+),", b))
used = {k.strip() for m in re.findall(r"\\cite(?:t|p|alp)?\{([^}]*)\}", t) for k in m.split(",")}
print("missing bib keys:", used - keys)
print("unused bib entries:", keys - used)
refs, labels = set(re.findall(r"\\ref\{([^}]*)\}", t)), set(re.findall(r"\\label\{([^}]*)\}", t))
print("refs without label:", refs - labels)
print("labels:", sorted(labels))
print("raw author-year left:", re.findall(r"[A-Z][a-zö]+ (?:et al\.|and [A-Z][a-z]+),? \(?\d{4}", t))
print("TODO:", re.findall(r"TODO[^\]\n]{0,80}", t))
print("unbalanced braces:", t.count("{") - t.count("}"))
