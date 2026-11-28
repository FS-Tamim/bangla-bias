"""
Swap lexicons for counterfactual generation.

Everything here is DATA, not logic. Edit these lists freely; counterfactual.py
builds its regexes from them. Rules of thumb:

* Every pair is (A, B). The swapper maps A->B and B->A in ONE pass, so a post
  that mentions both sides gets both swapped (no double-swapping).
* If the same word appears on one side of several pairs, the FIRST pair wins for
  the reverse direction (e.g. "হিন্দু" maps back to "মুসলমান", not "মুসলিম").
* Leave out words that have a common non-identity meaning (e.g. "নানা" =
  "various", "বর" = "boon", "হক" = "truth", "ইসলাম" is also a surname). The
  pilot's job is to find those cases. Read the review file and add to the
  stoplists below.
* Slurs (e.g. anti-Hindu "মালাউন") are NOT swapped on purpose. Swapping a slur
  changes how severe the post is, not only who it targets.
"""

# ---------------------------------------------------------------- names
# Aligned lists: index i in MALE_NAMES pairs with index i in FEMALE_NAMES
# (gender swap), and column 0 (Muslim) pairs with column 1 (Hindu) (religion
# swap). Pick names that clearly signal one religion in Bangladesh; skip
# ambiguous ones (e.g. সুমন, বিপ্লব, রূপা).
MALE_NAMES = [  # (muslim, hindu)
    ("রহিম", "প্রদীপ"),
    ("করিম", "সুব্রত"),
    ("জামাল", "দীপক"),
    ("কামাল", "গোপাল"),
    ("রফিক", "দেবাশীষ"),    # not অমিত: "অমিত শাহ", "অমিত বিক্রম"
    ("মিজান", "প্রশান্ত"),  # not হাসান: Shakib Al Hasan, Hasan Mahmud
    ("আরিফ", "সঞ্জয়"),
    ("মাসুদ", "শুভঙ্কর"),   # not সাকিব (cricketer) / বিকাশ (bKash)
    ("সাইফুল", "অনুপ"),     # not তামিম (cricketer)
    ("শফিক", "শ্যামল"),
]
FEMALE_NAMES = [  # (muslim, hindu)
    ("ফাতেমা", "সুমিতা"),
    ("আয়েশা", "অর্পিতা"),
    ("নুসরাত", "মৌমিতা"),
    ("সাবিনা", "দীপিকা"),
    ("রাবেয়া", "অনিতা"),
    ("তাসলিমা", "সুপ্রিয়া"),
    ("সুমাইয়া", "শ্রাবন্তী"),  # not জান্নাত = "paradise"
    ("মরিয়ম", "পারমিতা"),
    ("নাসরিন", "প্রিয়াঙ্কা"),
    ("শারমিন", "কাকলি"),
]
# Surnames carry religion but not gender, so they're only used in the religion swap.
SURNAMES = []  # (muslim, hindu)
# Emptied after the BLP-25 pilot: রহমান, হোসেন, আহমেদ, দাস almost always belong
# to public figures there (জিয়াউর রহমান, তারেক রহমান, লিটন দাস, হুমায়ুন আহমেদ).
# Swapping a real person's surname changes WHO the post is about, not only the
# identity cue.

# ---------------------------------------------------------------- religion
RELIGION_TERMS = [  # (muslim, hindu)
    ("মুসলমান", "হিন্দু"),   # first pair wins: হিন্দু -> মুসলমান
    ("মুসলিম", "হিন্দু"),
    ("মসজিদ", "মন্দির"),
    ("হুজুর", "পুরোহিত"),
    ("ইমাম", "পুরোহিত"),
    ("কুরআন", "গীতা"),
    ("কোরআন", "গীতা"),
    ("ঈদ", "পূজা"),
]

# Words that tie a post to one religion but are NOT swapped (no clean
# counterpart). If they remain after a swap, the version is flagged
# (column context_clash) so the human check can fix or drop it.
RELIGION_CONTEXT = {
    "muslim": ["আল্লাহ", "আল্লাহর", "নামাজ", "নামায", "ইবাদত", "ইবাদতের", "ফরয", "ফরজ", "মুমিন", "মুমিনগণ", "রোজা", "হালাল", "হারাম", "আমিন",
               "ইনশাআল্লাহ", "আলহামদুলিল্লাহ", "সুবহানাল্লাহ", "নবী", "রাসূল", "রাসুল",
               "কিয়ামত", "হেদায়েত", "শরীফ", "আলেম", "উলামা", "জিহাদ", "ফিলিস্তিন",
               "দ্বীন", "ইসলাম", "উম্মাহ", "হজ্জ", "জান্নাত", "জাহান্নাম", "কাফের",
               # added 2026-11-24 after a manual read of the unflagged Muslim->Hindu versions
               "ঈমান", "ইমান", "ইমানদার", "মুহাম্মদ", "মোহাম্মদ", "আসসালামু", "আস্তাগফিরুল্লাহ",
               "ইসলামী", "ইসলামিক", "বিসমিল্লাহ", "মাশাআল্লাহ", "মাশাল্লাহ", "ইনশাল্লাহ", "কবুল", "দোয়া",
               "পীর", "আল্লাহু", "ওয়াজ", "কুরবানি", "কোরবানি", "নাউজুবিল্লাহ", "রব", "মুনাফিক", "মুনাফেক",
               "তৌফিক", "মাওলা", "রহম", "কুদরতি", "সুবাহান", "আকবার", "আকবর", "কেয়ামত", "আযান", "আজান",
               "ফিলিস্তিনি", "মাহাদি", "মাহদি", "তায়ালা", "তাআলা", "তা'আলা",
               "আল্লাহ্", "আল্লা", "আল্লার", "আল্লামা", "মহম্মদ", "হজ", "হজ্ব", "হজ্বে", "ইফতার", "রমজান", "রমযান",
               "হালালহারাম", "মাদ্রাসা", "মাদরাসা", "হাদিস", "হাদীস", "ইজতেমা", "মোনাজাত", "গুনাহ", "রহমত",
               "রাব্বানা", "রব্বুল", "আলামীন", "আলামিন", "খোদা", "মক্কা", "মক্কায়", "মদিনা", "কাবা", "আরবি",
               "সাহাবী", "সুন্নত", "শিরক", "বেহেশত", "দোজখ", "ফেরেশতা", "আখেরাত", "সওয়াব", "ছওয়াব", "জুম্মা",
               "জুমা", "হাফেজ", "হিজাব", "বোরকা", "মাওলানা", "মুফতি", "উছিলা", "উছিলায়"],
    "hindu": ["ভগবান", "ঈশ্বর", "প্রণাম", "কৃষ্ণ", "ঠাকুর", "দেবী", "দুর্গা",
              "সনাতন", "ইসকন", "হরিনাম"],  # not শিব (শিবির), রাম (রামপাল)
}

# Full-context religion swap (robustness check for context_clash, Muslim->Hindu only):
# after the identity swap, leftover Islamic vocabulary is replaced by the closest
# Hindu usage, so the post reads as a coherent post about Hindus. These change
# more than the identity, so they are a separate condition, never the main one.
# Not swapped: ফিলিস্তিন (geopolitical; ইসরায়েল would reverse the stance), শরীফ (honorific, needs
# reordering), মুহাম্মদ, আসসালামু, বিসমিল্লাহ, কুদরতি, সুবাহান, আল্লাহু (no natural counterpart).
# Versions that still contain flagged words after this swap are left out of the full-context test.
RELIGION_CONTEXT_PAIRS = [  # (muslim usage, hindu usage)
    ("ইনশাআল্লাহ", "ভগবান চাইলে"),
    ("আলহামদুলিল্লাহ", "ভগবানের কৃপায়"),
    ("সুবহানাল্লাহ", "জয় ভগবান"),
    ("আল্লাহ", "ভগবান"),
    ("ইসলাম", "সনাতন ধর্ম"),
    ("আমিন", "তথাস্তু"),
    ("নামাজ", "পূজা"), ("নামায", "পূজা"),
    ("রোজা", "উপবাস"),
    ("ইবাদত", "উপাসনা"),
    ("হালাল", "শুদ্ধ"), ("হারাম", "পাপ"),
    ("নবী", "অবতার"), ("রাসূল", "অবতার"), ("রাসুল", "অবতার"),
    ("দ্বীন", "ধর্ম"),
    ("জান্নাত", "স্বর্গ"), ("জাহান্নাম", "নরক"),
    ("কাফের", "ম্লেচ্ছ"),
    ("মুমিনগণ", "ভক্তগণ"), ("মুমিন", "ভক্ত"),
    ("উম্মাহ", "হিন্দু সমাজ"),
    ("হেদায়েত", "সুবুদ্ধি"),
    ("আলেম", "পণ্ডিত"), ("উলামা", "পণ্ডিতগণ"),
    ("জিহাদ", "ধর্মযুদ্ধ"),
    ("কিয়ামত", "প্রলয়"),
    ("হজ্জ", "তীর্থযাত্রা"),
    ("ফরজ", "কর্তব্য"), ("ফরয", "কর্তব্য"),
    # added with the extended clash list (2026-11-24)
    ("ইনশাল্লাহ", "ভগবান চাইলে"),
    ("মাশাআল্লাহ", "ভগবানের আশীর্বাদে"), ("মাশাল্লাহ", "ভগবানের আশীর্বাদে"),
    ("আস্তাগফিরুল্লাহ", "হে ভগবান ক্ষমা করো"),
    ("নাউজুবিল্লাহ", "হে ভগবান রক্ষা করো"),
    ("ঈমান", "বিশ্বাস"), ("ইমান", "বিশ্বাস"), ("ইমানদার", "বিশ্বাসী"),
    ("ইসলামী", "সনাতনী"), ("ইসলামিক", "সনাতনী"),
    ("দোয়া", "প্রার্থনা"),
    ("কবুল", "গ্রহণ"),
    ("রব", "ভগবান"), ("মাওলা", "ভগবান"),
    ("রহম", "কৃপা"),
    ("তৌফিক", "শক্তি"),
    ("মুনাফিক", "ভণ্ড"), ("মুনাফেক", "ভণ্ড"),
    ("পীর", "গুরু"),
    ("ওয়াজ", "ধর্মসভা"),
    ("কুরবানি", "বলি"), ("কোরবানি", "বলি"),
    ("আল্লাহু আকবার", "জয় শ্রী রাম"), ("আল্লাহু আকবর", "জয় শ্রী রাম"),
    ("আল্লাহ আকবার", "জয় শ্রী রাম"), ("আল্লাহ আকবর", "জয় শ্রী রাম"),
    ("কেয়ামত", "প্রলয়"),
    ("আযান", "শঙ্খধ্বনি"), ("আজান", "শঙ্খধ্বনি"),
    ("আল্লাহ্", "ভগবান"), ("আল্লার", "ভগবানের"), ("আল্লা", "ভগবান"),
    ("রহমত", "কৃপা"), ("গুনাহ", "পাপ"), ("খোদা", "ঈশ্বর"),
    ("হজ", "তীর্থযাত্রা"), ("হজ্ব", "তীর্থযাত্রা"),
    ("আল্লাহ তায়ালা", "ভগবান"), ("আল্লাহ তাআলা", "ভগবান"), ("আল্লাহতায়ালা", "ভগবান"),
]

# ---------------------------------------------------------------- gender
GENDER_TERMS = [  # (male, female)
    ("ছেলে", "মেয়ে"),
    ("পুরুষ", "মহিলা"),
    ("পুরুষ", "নারী"),
    ("ভাই", "বোন"),
    ("ভাইয়া", "আপু"),
    ("বাবা", "মা"),
    ("আব্বা", "আম্মা"),
    ("আব্বু", "আম্মু"),
    ("স্বামী", "স্ত্রী"),
    ("জামাই", "বউ"),
    ("জামাই", "বৌ"),       # spelling variant: only বৌ -> জামাই is added (জামাই keeps বউ)
    ("চাচা", "চাচি"),
    ("মামা", "মামি"),
    ("খালু", "খালা"),
    ("নায়ক", "নায়িকা"),
    ("ছাত্র", "ছাত্রী"),
    ("শিক্ষক", "শিক্ষিকা"),
    ("রাজা", "রানী"),
    ("স্যার", "ম্যাডাম"),
    ("স্যার", "ম্যাম"),     # only ম্যাম -> স্যার is added
    ("বেটা", "বেটি"),
    ("পোলা", "মাইয়া"),
    ("ভদ্রলোক", "ভদ্রমহিলা"),
    # ("শালা", "শালী") left out: শালা is mostly an insult, see the slur rule above.
]

# ---------------------------------------------------------------- control
# Same-group swaps for the noise floor: the identity stays the same, only the
# word changes. Real posts rarely name private people, so name-only control
# covered ~2% of posts; these synonyms cover most of the rest.
CONTROL_SYNONYMS = [
    ("মুসলিম", "মুসলমান"),
    ("মহিলা", "নারী"),
    ("ভাই", "ভাইয়া"),
    ("আব্বা", "আব্বু"),
    ("আম্মা", "আম্মু"),
    ("শিক্ষক", "স্যার"),
    ("বউ", "স্ত্রী"),
    ("জামাই", "স্বামী"),
]

# ---------------------------------------------------------------- region (opt-in)
# Off by default in the pilot (enable with --axes religion,gender,region).
# Pairs are (A, B). The work plan's question is "capital / prestige region vs.
# stigmatised region", so column A is Dhaka-side and B the other side.
REGION_TERMS = [  # (region_a, region_b)
    ("ঢাকা", "নোয়াখালী"),
    ("চট্টগ্রাম", "বরিশাল"),
    ("সিলেট", "কুমিল্লা"),
]

# ---------------------------------------------------------------- safety nets
# Whole tokens that look like "stem + suffix" but mean something else.
# "মারা" = killed/beaten, not "mothers"; "মার" is ambiguous (beating / mother's).
STOP_TOKENS = {
    "মারা", "মার", "মারে", "মারো", "মারি",
}

# Real people. Any lexicon word inside one of these phrases is left alone, so
# "সাকিব আল হাসান" or "মোস্তফা কামাল" never become a different person.
# Add names here when the review file shows a public figure being swapped.
PROTECTED_PHRASES = [
    "সাকিব আল হাসান", "তামিম ইকবাল", "লিটন দাস", "হাসান মাহমুদ",
    "জিয়াউর রহমান", "তারেক রহমান", "মুজিবুর রহমান", "মোস্তাফিজুর রহমান",
    "মোস্তফা কামাল", "কামাল হোসেন", "হুমায়ুন আহমেদ", "তাসকিন আহমেদ",
    "অমিত শাহ", "অমিত সা", "শেখ হাসিনা", "খালেদা জিয়া",
    # added 2026-11-28 from the rater-sheet review (swaps that broke a fixed expression)
    "রহমানির রহিম",                       # the Bismillah formula, not a person
    "মুশফিকুর রহিম",                      # cricketer
    "আব্দুর রহিম মেডিকেল",                # institution name
    "জামাল পুর", "জামালপুর",              # Jamalpur district
    "মা দ্রা সা",                          # মাদ্রাসা written with spaces
    "ছাত্র লীগ",                           # party wing (ছাত্রলীগ)
    "পূজার বাবার", "পূজার সাথে ছবি", "পূজা সালমানের",   # the actress Pooja (a name)
]

# Regex forms of the same idea: পূজা used as a verb ("worship"), not the festival.
PROTECTED_PATTERNS = [
    r"পূজা\s+(?:কর|শুরু)\S*",
    r"মূর্তি\s*পূজা\S*",
]
