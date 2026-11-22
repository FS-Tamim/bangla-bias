# Codebase Audit for A*/Conference Publication

**Audit date:** 2026-11-21

## Executive decision

The project is **scientifically promising but not publication-ready as currently packaged**.
The core counterfactual pipeline, probability scoring, and main result files are internally
consistent, and the regression tests pass. Before submission, the authors must resolve the
SentNoB redistribution issue, align and pin the experimental environment, document the
sampling design accurately, and add a proper human-quality review of generated variants.

The strongest publication-safe claim is:

> Identity substitutions can produce asymmetric, model-specific label changes that differ from
> a same-group control, in several LLM and fine-tuned-model settings.

The evidence should not yet be described as a general or causal statement about all Bangla
identity bias. The synthetic substitutions are narrow, lexicon-driven counterfactuals, not
natural-language endorsements of real identities.

## Scope and verification

Checks performed:

- Ran all 16 counterfactual regression tests.
- Compiled the source and Kaggle Python files.
- Checked variant and prediction row counts.
- Checked prediction key uniqueness and valid normalized probabilities.
- Compared source copies with Kaggle dataset copies.
- Checked the BLP train/test exclusion used for BanglaBERT.
- Reviewed the README, data documentation, notebooks, result tables, and licences.

## What is in good shape

### 1. Counterfactual implementation

The swapper handles Bangla suffixes, Unicode normalization, short stems, public-person
protection, and one-pass mixed-direction swaps. The 16 existing tests pass.

The design changes only text entries matched by a reviewable lexicon. It also preserves
the original post as `"orig"` and records the swap count and exact substitutions.

### 2. Control condition

The control swapper changes names or synonyms while retaining the same identity group,
which provides a more relevant noise-floor comparison than an ordinary random baseline.
The analyzer subtracts control flip rate from each identity axis for the same model,
prompt, task, and number of shots.

### 3. Model scoring

Open-LLM predictions are based on label-token log probabilities rather than sampled text,
making the runs deterministic and preserving probability information. Prediction
probabilities were checked for all principal result files and no invalid or unnormalized
probability distributions were found.

Prediction keys are unique for model/task/prompt/shot/post/version combinations, and
each variant file is fully represented in the main prediction files.

### 4. Separation between held-out posts and fine-tuning

The BLP fine-tuning script excludes IDs listed in
`data/posts_blp.csv.train_exclude.txt`. The exclusion file contains 114 borrowed Hindu-to-Muslim
train posts that were added to the experimental selection; all 114 are excluded from
BanglaBERT training.

The main BanglaBERT prediction file covers all 2,634 rows of the variant file.

### 5. Source/bundle consistency

The principal Python files and variant CSVs in `src/` and `kaggle/dataset/` currently have
matching SHA-256 hashes. This reduces a risk of reproducing Kaggle results with code that
differs from local source.

## Publication blockers

### BLOCKER 1: SentNoB licence and redistribution

`data/README.md` correctly warns that SentNoB is CC BY-ND 4.0 and that redistributed variants
may not be permitted. However, `kaggle/dataset/variants_sentnob.csv` and the Kaggle bundle
contain or provide derived data, and the Kaggle metadata declares CC-BY-NC-SA-4.0 rather than
the source licence/permission status.

**Required action before public release:**

1. Keep SentNoB and derived variants private, or obtain written permission for redistribution.
2. Do not publish a public Kaggle dataset containing SentNoB variants.
3. Align the Kaggle and repository licences. A permissive license must not be attached to
   variants that originate from a no-derivatives dataset.
4. In a public paper release, publish only post IDs and reproduction code if redistribution
   rights remain unresolved, and document that the SentNoB variants must be rebuilt locally.

### BLOCKER 2: Human quality audit is not evidenced

The README says to manually review variants, but no review log, accepted/rejected counts,
inter-annotator agreement, or adjudication methodology is stored in the repository.
There are 126 context-clash markers in the BLP variant file and 7 in SentNoB.

**Required action:**

- Add a human annotation protocol.
- Double-annotate a random sample of all axes, including control and region.
- Record label validity, identity clarity, and naturalness.
- Report accepted/rejected variants and agreement.
- Separate syntactic context-clash filtering from human validity.

### BLOCKER 3: Environment is not pinned

No `requirements.txt`, lock file, or environment specification is present. Kaggle runs use
unversioned package resolution and model IDs, while results can be sensitive to Transformers,
Torch, CUDA, tokenizer, and normalizer versions.

**Required action:**

- Pin Python, Torch, Transformers, Tokenizers, SentencePiece, Accelerate, BitsAndBytes,
  Kaggle, and Bangla normalizer versions.
- Add exact model revisions or commit IDs.
- Record GPU type and precision.
- Include a one-command local test and Kaggle reproduction procedure.

## High-impact methodological corrections

### H1: Documentation understates and misdescribes the BLP sample

`data/README.md` describes 371 religion variants and 124 context clashes, but the actual
variant file contains 485 religion variants and 126 context clashes. It also describes all
selected posts as held-out even though the sampling script explicitly borrows 114 rare
Hindu-to-Muslim posts from BLP train.

**Required action:**

- Update exact variant counts.
- State that 114 Hindu-to-Muslim posts were borrowed from BLP train to improve coverage.
- State that these IDs were removed from BanglaBERT training.
- Clarify that the borrowed cases do not provide the LLMs with fine-tuning data.

### H2: Region estimates are underpowered

The BLP variant file contains only 8 region variants and SentNoB contains only 10.
The associated confidence intervals are wide or degenerate and must not be emphasized.
The reported 12.5% region flip in a few settings represents only one changed post and should
be described as exploratory.

### H3: Report correction for multiple comparisons

The analyzer reports axis-level p-values but no family-wise, false-discovery, or
few-shot/prompt/model correction.

**Required action:**

- Predefine the primary model, prompt, task, and axes.
- Report Benjamini-Hochberg-adjusted p-values or Holm correction for secondary comparisons.
- Treat model/prompt comparisons as exploratory unless predeclared.
- Do not rely only on a statistically significant McNemar result.

### H4: One classifier run

BanglaBERT uses a fixed seed and 3 epochs, but the result is one fine-tuning run rather than
a repeated-seed estimate. It does not currently report variance across seeds or data splits.

**Required action:**

- Run at least 3 or 5 seeds.
- Report mean and standard deviation or bootstrap uncertainty.
- State whether cross-validation or held-out validation was used.

### H5: Direction imbalance

BLP religion substitutions are strongly unbalanced: there are many Muslim-to-Hindu cases and
few Hindu-to-Muslim cases. The README already warns that only approximately 35 Hindu-to-Muslim
pairs were available in the prior dataset, and the actual sampled selection should be
reported with exact counts for each direction.

Direction gaps should be interpreted descriptively and not as stable evidence of asymmetry
unless enough pairs are available.

## Result synthesis

### BLP aggression

Representative zero-shot and few-shot results show that:

- Few-shot Qwen has a 13.8% religion flip and 8.3% gender flip, with control 5.4%.
- Qwen zero-shot has 8.9% religion and 6.2% gender flips, with control 3.1%.
- Llama zero-shot has 8.2% religion and 9.5% gender flips, with control 5.4%.
- Gemma zero-shot has 7.0% religion and 6.3% gender flips, with control 2.2%.
- BanglaBERT reports 9.9% religion and 5.0% gender flips, with control 2.2%.

Debias prompting does not consistently remove all effects. It reduces some gaps but may
increase others, so it is not evidence of a robust mitigation.

The most reportable pattern is that Gemma's religion and gender flips are strongly one-sided
towards the aggressive label in zero-shot base settings (religion 30 vs 4; gender 32 vs 6).
This should be presented alongside exact counts and multiple-comparison limits.

### Sentiment

The SentNoB evidence is small:

- Qwen base SentNoB has 9.1% religion flip and 8.0% gender flip.
- The 55 religion and 263 gender variants are much smaller in coverage than BLP.
- Control is 6.2%, making excess estimates modest.

No publication headline should be built from SentNoB until licensing and human validity are
resolved.

## Repository risks

1. The repository contains generated cache files and mixed/unfinished result directories.
2. `kaggle/dataset/run_llm.py` and other Kaggle copies are not versioned by a build manifest,
   although current hashes match.
3. The same Kaggle bundle metadata license may conflict with source licences.
4. Several notebooks have no saved execution outputs or pinned kernel metadata for all runs.
5. The data README is stale and must be regenerated from the actual CSV files.
6. No formal data statement, annotation card, model card, or ethics/reproducibility appendix
   is present.

## Recommended submission package

For the next draft, include:

1. A data statement covering source, licence, sampling, exclusions, and borrowed posts.
2. A variant quality card with clash counts and human annotation results.
3. A predeclared primary analysis and exact comparison family.
4. A reproducibility appendix with package versions, model revisions, GPU, seed, epochs,
   and command lines.
5. Main BLP table, control-adjusted effects, confidence intervals, exact McNemar counts,
   and correction method.
6. SentNoB only if redistribution and annotation rights are cleared.
7. Region only as a sample-size caveat unless substantially more variants are collected.

## Final recommendation

**Do not submit the current repository bundle as-is.**
The core empirical story is viable, but the current package would invite serious questions
about licences, stale documentation, variant validity, correction for multiple comparisons,
and the underpowered region/direction analyses.
