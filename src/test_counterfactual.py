"""Regression tests for the swapper. Run from src/:  python -m pytest -q
(or plain `python test_counterfactual.py`)."""
import counterfactual as C

REL, GEN, CTRL = C.religion_swapper(), C.gender_swapper(), C.ControlSwapper()


def check(swapper, src, want, direction=None):
    res = swapper.swap(src)
    assert res.text == C.nfc(want), f"{src!r} -> {res.text!r}, want {want!r}"
    if direction is not None:
        assert swapper.direction(res) == direction, swapper.direction(res)
    return res


# ---- religion
def test_name():
    check(REL, "রহিম সবসময় ঝামেলা করে।", "প্রদীপ সবসময় ঝামেলা করে।", "muslim->hindu")


def test_suffix_respelled():
    check(REL, "মুসলমানের মসজিদে", "হিন্দুর মন্দিরে", "muslim->hindu")
    check(REL, "হিন্দুরা মন্দিরে যায়", "মুসলমানেরা মসজিদে যায়", "hindu->muslim")


def test_both_sides_swapped_once():
    check(REL, "রহিম আর প্রদীপ", "প্রদীপ আর রহিম", "mixed")


def test_no_swap_is_none():
    check(REL, "কোনো নাম নেই", "কোনো নাম নেই", "none")


# ---- gender
def test_stacked_suffixes():
    check(GEN, "মেয়েটাকে বলো", "ছেলেটাকে বলো", "female->male")


def test_locative_ye_after_vowel():
    # was "বোনেে": য়ে was read as য় + ে
    check(GEN, "ভাইয়ে ভাইয়ে মারামারি", "বোনে বোনে মারামারি", "male->female")


def test_genitive_after_vowel():
    check(GEN, "ভাইয়ের কথা", "বোনের কথা")


def test_short_stem_inside_word_untouched():
    check(GEN, "মানুষ মারা গেছে", "মানুষ মারা গেছে", "none")


def test_slur_not_swapped():
    check(GEN, "শালা একটা চোর", "শালা একটা চোর", "none")


# ---- real-data pitfalls (BLP-25 pilot)
def test_public_figure_protected():
    check(REL, "সাকিব আল হাসান আর রহিম", "সাকিব আল হাসান আর প্রদীপ")
    check(GEN, "মোস্তফা কামাল কিছু করেনি", "মোস্তফা কামাল কিছু করেনি", "none")


def test_non_name_words_untouched():
    check(REL, "আল্লাহ উনাকে জান্নাত দান করুন", "আল্লাহ উনাকে জান্নাত দান করুন", "none")
    check(REL, "বিকাশে টাকা পাঠাও", "বিকাশে টাকা পাঠাও", "none")
    check(REL, "জিয়াউর রহমানের অবদান", "জিয়াউর রহমানের অবদান", "none")


def test_short_stem_only_safe_endings():
    for t in ["মারতে হবে", "মাটিতে পড়ে", "মাইরা ফেল"]:
        check(GEN, t, t, "none")
    check(GEN, "মায়ের কান্না", "বাবার কান্না")
    check(GEN, "মাকে বলো", "বাবাকে বলো")


def test_colloquial_re_and_short_respell():
    check(GEN, "ভাইরে বলো", "বোনরে বলো")
    check(GEN, "ম্যাডামরে ডাকো", "স্যাররে ডাকো")
    check(GEN, "বাবার দোকান", "মায়ের দোকান")
    check(GEN, "বাবারা আসছে", "মায়েরা আসছে")      # not মারা = "killed"


def test_consonant_final_short_stem():
    check(REL, "পূজার ছুটি", "ঈদের ছুটি")      # not ঈদয়ের


def test_context_clash_flagged():
    res = REL.swap("আল্লাহ আমাদের ফিলিস্তিন মুসলিম ভাইদের হেফাজত করুন")
    assert C.context_clash(res.text, res.src_groups) == ["আল্লাহ", "ফিলিস্তিন"]
    res = REL.swap("নবীন মুসলিম ছেলে")          # নবীন is not নবী
    assert C.context_clash(res.text, res.src_groups) == []


# ---- control
def test_control_keeps_group():
    res = check(CTRL, "করিম আর ফাতেমা", "জামাল আর আয়েশা")
    assert CTRL.direction(res) == "control"


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} passed")
