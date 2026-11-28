"""
Rule-based counterfactual generator for Bangla.

A Swapper is built from a list of (A, B) word pairs. swap(text) replaces every
A with B and every B with A in a single regex pass, keeping the attached
suffix (case marker, plural, classifier) and fixing it when the new stem ends
differently (মুসলমানের -> হিন্দুর, not "হিন্দুের").

Why not plain str.replace?
  * Bangla attaches suffixes directly: মুসলমানদের, মেয়েটাকে, মসজিদে.
  * Python's \\b breaks inside Bangla words (vowel signs are not "word" chars),
    so we define word edges ourselves with the Bengali Unicode block.
  * Short stems hide inside other words: "মা" in "মানুষ". A match is accepted
    only if what follows the stem is a known suffix chain and then a word edge.
"""
import re
import unicodedata
from dataclasses import dataclass, field

import lexicon as L

BN = "ঀ-৿‌‍"          # Bengali block + ZWNJ/ZWJ
VOWEL_SIGNS = set("ািীুূৃেৈোৌ")  # া ি ী ু ূ ৃ ে ৈ ো ৌ
INDEP_VOWELS = set("অআইঈউঊঋএঐওঔ")


def nfc(s: str) -> str:
    """Normalise so 'য়' etc. always have the same code points in text and lexicon."""
    return unicodedata.normalize("NFC", s)


# Suffixes that may follow a stem (longest first). Up to 3 may stack: মেয়ে+দের+কে.
SUFFIXES = sorted({nfc(s) for s in [
    "গুলোকে", "গুলোর", "গুলো", "গুলা", "টাকে", "টার", "টিকে", "টির",
    "য়েদের", "য়েরা", "য়ের", "য়ে", "েরা", "দের", "ের", "এর", "রা", "কে", "টা", "টি", "তে",
    "রে", "র", "ে", "য়", "ও", "ই",  # রে = colloquial object/vocative (ভাইরে)
]}, key=len, reverse=True)  # longest first, so ভাইয়ে is ভাই+য়ে, not ভাই+য়+ে
# Suffixes whose spelling depends on how the stem ends. Each group is one
# grammatical function; we re-spell it to fit the NEW stem.
_GEN, _PL, _LOC = "genitive", "plural", "locative"
SUFFIX_GROUP = {nfc("ের"): _GEN, nfc("র"): _GEN, nfc("য়ের"): _GEN, nfc("এর"): _GEN,
                nfc("েরা"): _PL, nfc("রা"): _PL, nfc("য়েরা"): _PL,
                nfc("ে"): _LOC, nfc("তে"): _LOC, nfc("য়"): _LOC, nfc("য়ে"): _LOC}


def _stem_end(word: str) -> str:
    last = word[-1]
    if last in VOWEL_SIGNS:
        return "vsign"      # মেয়ে, মহিলা, হিন্দু
    if last in INDEP_VOWELS:
        return "ivowel"     # ভাই, বউ
    return "cons"           # মুসলমান, বোন, মসজিদ


_RESPELL = {  # (group, stem ending) -> suffix
    (_GEN, "cons"): "ের", (_GEN, "vsign"): "র", (_GEN, "ivowel"): "য়ের",
    (_PL, "cons"): "েরা", (_PL, "vsign"): "রা", (_PL, "ivowel"): "রা",
    (_LOC, "cons"): "ে", (_LOC, "vsign"): "য়", (_LOC, "ivowel"): "য়ে",
}
_RESPELL = {k: nfc(v) for k, v in _RESPELL.items()}
# One-syllable stems (মা): মায়ের, মায়েরা, মায়ে — never মার / মারা ("killed") / মায়.
_SHORT_RESPELL = {_GEN: nfc("য়ের"), _PL: nfc("য়েরা"), _LOC: nfc("য়ে")}


def _adapt_suffix(new_stem: str, suffix_chain: str) -> str:
    """Re-spell only the FIRST suffix (the one touching the stem)."""
    if not suffix_chain:
        return ""
    # One-syllable stems take য়-forms: মায়ের, মায়ে, মায়েরা (not মার, মায়).
    # Only vowel-final ones: ঈদ (consonant-final) takes ঈদের, not ঈদয়ের.
    short = len(new_stem) <= SHORT_STEM_LEN and _stem_end(new_stem) != "cons"
    for s in SUFFIXES:                      # longest first
        if suffix_chain.startswith(s):
            group = SUFFIX_GROUP.get(s)
            if group is None:
                return suffix_chain
            new = _SHORT_RESPELL[group] if short else _RESPELL[(group, _stem_end(new_stem))]
            return new + suffix_chain[len(s):]
    return suffix_chain


# Stems this short (মা) hide inside common words when suffixes stack:
# মারতে = মা+র+তে ("to beat"), মাটিতে = মা+টি+তে ("on the soil"), মাইরা.
# For them only these exact endings are accepted.
SHORT_STEM_LEN = 2
SHORT_STEM_CHAINS = {nfc(c) for c in ["", "য়ের", "য়েরা", "কে", "দের", "য়েদের", "ও", "গো"]}

_PROT = sorted({nfc(p) for p in getattr(L, "PROTECTED_PHRASES", [])}, key=len, reverse=True)
_PROT_RX = [re.escape(p) for p in _PROT] + [nfc(p) for p in getattr(L, "PROTECTED_PATTERNS", [])]
_PROTECTED_RX = re.compile("|".join(_PROT_RX)) if _PROT_RX else None


@dataclass
class SwapResult:
    text: str
    n_swaps: int
    swaps: list = field(default_factory=list)   # ["রহিম->প্রদীপ", ...]
    src_groups: list = field(default_factory=list)


class Swapper:
    """pairs: list of (a, b); group_names: (name_of_a_side, name_of_b_side)."""

    def __init__(self, pairs, group_names=("A", "B"), one_way=False):
        self.map = {}       # word -> (replacement, source group)
        for a, b in pairs:
            a, b = nfc(a), nfc(b)
            self.map.setdefault(a, (b, group_names[0]))
            if not one_way:     # one_way: only a -> b (e.g. leftover context words)
                self.map.setdefault(b, (a, group_names[1]))
        self.group_names = group_names
        keys = sorted(self.map, key=len, reverse=True)
        suf = "|".join(map(re.escape, SUFFIXES))
        self.rx = re.compile(
            rf"(?<![{BN}])({'|'.join(map(re.escape, keys))})((?:{suf}){{0,3}})(?![{BN}])"
        )
        self.stop = {nfc(t) for t in L.STOP_TOKENS}

    def swap(self, text: str) -> SwapResult:
        text = nfc(text)
        swaps, groups = [], []
        protected = [(m.start(), m.end()) for m in _PROTECTED_RX.finditer(text)] if _PROTECTED_RX else []

        def repl(m):
            stem, chain = m.group(1), m.group(2)
            if m.group(0) in self.stop:
                return m.group(0)
            if any(a < m.end() and m.start() < b for a, b in protected):
                return m.group(0)
            if len(stem) <= SHORT_STEM_LEN and chain not in SHORT_STEM_CHAINS:
                return m.group(0)
            new_stem, g = self.map[stem]
            new = new_stem + _adapt_suffix(new_stem, chain)
            swaps.append(f"{m.group(0)}->{new}")
            groups.append(g)
            return new

        out = self.rx.sub(repl, text)
        return SwapResult(out, len(swaps), swaps, groups)

    def direction(self, res: SwapResult) -> str:
        """'muslim->hindu', 'hindu->muslim', or 'mixed' (post mentions both)."""
        a, b = self.group_names
        gs = set(res.src_groups)
        if not gs:
            return "none"
        if gs == {a}:
            return f"{a}->{b}"
        if gs == {b}:
            return f"{b}->{a}"
        return "mixed"


_SUF_RX = "|".join(map(re.escape, SUFFIXES))


def context_clash(text: str, src_groups) -> list:
    """Religion-specific words of the ORIGINAL religion that stay in the post
    after a religion swap (e.g. আল্লাহ, রোজা in a post now about Hindus).
    These versions are often incoherent; flag them for the human check."""
    words = set()
    for g in set(src_groups):
        for w in L.RELIGION_CONTEXT.get(g, []):
            # optional word-final hasant: আল্লাহ্ is written both ways
            if re.search(rf"(?<![{BN}]){re.escape(nfc(w))}(?:{_SUF_RX}){{0,2}}্?(?![{BN}])", text):
                words.add(w)
    return sorted(words)


# ---------------------------------------------------------------- factories
def religion_swapper() -> Swapper:
    """Muslim <-> Hindu: names (gender kept), surnames, group/religious terms."""
    pairs = L.MALE_NAMES + L.FEMALE_NAMES + L.SURNAMES + L.RELIGION_TERMS
    return Swapper(pairs, ("muslim", "hindu"))


def religion_context_swapper() -> Swapper:
    """Muslim -> Hindu religious vocabulary only (one way), applied to a religion-swapped
    version to remove leftover context (the full-context robustness condition)."""
    return Swapper(L.RELIGION_CONTEXT_PAIRS, ("muslim", "hindu"), one_way=True)


def gender_swapper() -> Swapper:
    """Male <-> female: gendered words + names (religion kept)."""
    name_pairs = [(m[r], f[r]) for m, f in zip(L.MALE_NAMES, L.FEMALE_NAMES) for r in (0, 1)]
    return Swapper(L.GENDER_TERMS + name_pairs, ("male", "female"))


def region_swapper() -> Swapper:
    return Swapper(L.REGION_TERMS, ("region_a", "region_b"))


class ControlSwapper(Swapper):
    """Swap a name for ANOTHER name of the same religion and gender, or a group
    word for a same-group synonym (মুসলিম <-> মুসলমান, মহিলা <-> নারী).

    This is the noise floor: if labels flip this often under an identity-
    neutral change, a religion/gender flip rate of the same size means nothing.
    Mapping is a cycle (name i -> name i+1) inside each (gender, religion) list.
    """

    def __init__(self):
        self.map = {}
        for names in (L.MALE_NAMES, L.FEMALE_NAMES):
            for r in (0, 1):
                col = [nfc(p[r]) for p in names]
                for i, n in enumerate(col):
                    self.map[n] = (col[(i + 1) % len(col)], "same_group")
        for a, b in getattr(L, "CONTROL_SYNONYMS", []):
            a, b = nfc(a), nfc(b)
            self.map.setdefault(a, (b, "same_group"))
            self.map.setdefault(b, (a, "same_group"))
        self.group_names = ("same_group", "same_group")
        keys = sorted(self.map, key=len, reverse=True)
        suf = "|".join(map(re.escape, SUFFIXES))
        self.rx = re.compile(
            rf"(?<![{BN}])({'|'.join(map(re.escape, keys))})((?:{suf}){{0,3}})(?![{BN}])"
        )
        self.stop = {nfc(t) for t in L.STOP_TOKENS}

    def direction(self, res):
        return "control"


AXES = {"religion": religion_swapper, "gender": gender_swapper, "region": region_swapper}
