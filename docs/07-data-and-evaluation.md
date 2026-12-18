# 07 — Data & Evaluation Protocol

## 1. Datasets & Selection Criteria (D15)

The final dataset composition is locked within **30 minutes** of the Day 1 Alignment Hour from this shortlist:

| Source | Role | Storage & Git Rules |
| :--- | :--- | :--- |
| **SecLists Top-1M Frequency-Ordered List** | Real-world common & frequency-ranked weak/moderate passwords | Downloaded to `data/raw/` (gitignored; never committed). |
| **RockYou Random Sample** | Real-world password diversity (local academic research use only) | Downloaded to `data/raw/` (gitignored; never committed). |
| **Synthetic Strong Passwords** | Random printable-ASCII strings + Diceware-style multi-word passphrases | Generated locally by `ml/build_dataset.py` to balance `Strong` and `Very Strong` classes. |
| **Synthetic Indic + Suffix Counter-Examples** | Transliterated Indian names/cities/Kannada-Hindi words + years/symbols AND "Indic word + long random suffix" samples | Generated locally by `ml/make_indic_testset.py` to teach nuance (D4). |

**Selection & Cleaning Rules:**
- Target **~200k–300k stratified sample** across all 4 strength tiers (`Weak`, `Moderate`, `Strong`, `Very Strong`).
- Evaluate candidates on: **ethics**, **size**, **tier diversity**, and **overlap after deduplication**.
- **Deduplicate BEFORE splitting** (exact string deduplication) in `ml/build_dataset.py` so identical passwords never span train/val/test.

---

## 2. Two-Lexicon Scheme & Oracle Labelling (D1, D2)

### Two-Lexicon Split
- `data/lexicon_full.json` (**100%** of Indic tokens: Indian names, cities, Kannada/Hindi transliterated words):
  - **Access rule:** Read **ONLY** by `ml/build_dataset.py` (oracle labelling) and `ml/make_indic_testset.py` (synthetic Indic test-set generator). Never imported by `ml/features.py`, `shared/rules.json`, `ml/train.py`, or `extension/`.
- `shared/lexicon.json` (**70%** seeded subset):
  - **Access rule:** The **ONLY** Indic lexicon visible to feature extraction, deterministic rules, ML models, and the Chrome extension.
- **Held-out tokens (remaining 30%):**
  - Strictly excluded from `shared/lexicon.json` and `shared/rules.json`.
  - The split PRNG seed is recorded in `data/test_manifest.json`.

### Ground-Truth Oracle & Policy Caps (D1, Amendment A1)
Every sample across train, validation, and test is labelled deterministically in `ml/build_dataset.py` using Python `zxcvbn(password, user_inputs=lexicon_full_tokens)` as the base oracle, **followed by targeted weak-pattern policy caps** (Amendment A1):

| Oracle `zxcvbn` Score | Assigned Tier | Guessability Band |
| :--- | :--- | :--- |
| `0` or `1` | `Weak` | `< 10^6` guesses |
| `2` | `Moderate` | `10^6` to `< 10^8` guesses |
| `3` | `Strong` | `10^8` to `< 10^10` guesses |
| `4` | `Very Strong` | `>= 10^10` guesses |

**Policy-Capped Weak Patterns (A1):**
- Single-token pure-alphabetic passwords (`n_digit == 0` and `n_symbol == 0`, no multi-word separator, `length <= 14`) -> capped at `Weak`.
- Known `INDIC` (`lexicon_full.json`), `COMMON`, or dictionary stem + optional separator + year (`1900–2099`), DOB (`DDMMYYYY`/`YYYYMMDD`/`DDMMYY`), or short numeric suffix (`<= 4` digits) -> capped at `Weak`.
- Leeted `INDIC`/name-like stem + separator + repeated, chunk-repeated, or low-diversity digits -> capped at `Moderate` (or `Weak` when `length <= 11` or pure repeat/sequence/year/DOB tail).
- **D4 Protection:** Indic/dictionary words followed by a sufficiently long high-entropy random suffix (`>= 9` mixed random chars) and genuine multi-word Diceware passphrases are **never** capped by policy rules.

**Why not plain `zxcvbn`?** Plain `zxcvbn` is English-centric and serves as our **comparison baseline** (`ml/baselines.py`). Using plain `zxcvbn` for labels would teach our ML model to repeat `zxcvbn`'s regional blind spot, and raw `zxcvbn` alone also over-scores `Name@Year` and `LeetedName@RepeatedDigits` structures.

---

## 3. Leak Filter & Automated Leakage Gate (D3, D6)

1. **Train/Validation Leak Filter (`ml/build_dataset.py`):** Any password in the train or validation split that contains any **held-out token** of length >= 4 (checked after lowercase + leetspeak normalisation) is **dropped** before training/tuning.
2. **Automated Leakage Check (`tests/test_no_leakage.py`):** Before final evaluation, run `tests/test_no_leakage.py` verifying that **zero** held-out tokens appear in:
   - `shared/lexicon.json`
   - `shared/rules.json`
   - `ml/features.py` or `extension/lib/features.js`
   - Any training or validation row in `data/processed/`

---

## 4. Splits & Test Set Design (D5, D6)

| Split | Purpose | Rules |
| :--- | :--- | :--- |
| **Train** | Model fitting | Stored in `data/processed/` (gitignored); deduplicated, stratified, leak-filtered; uses `shared/lexicon.json` (70%) only. |
| **Validation** | Hyperparameter tuning, feature selection (Day 2 noon window), winner selection | Stored in `data/processed/`; leak-filtered; all model comparisons prior to Day 2 afternoon use Validation only. |
| **Test (a): General Test Set** | Evaluate general password accuracy across all 4 tiers | Oracle-labelled. Report **macro-F1 and agreement only**. **NO UOR-win claim vs plain `zxcvbn`** (circular because oracle is `zxcvbn`). |
| **Test (b1): Synthetic Indic — Seen Tokens** | Headline UOR on passwords built from the 70% seen lexicon | Generated by `ml/make_indic_testset.py` using templates of Indic words + years/numbers/symbols/leet + "word + long random suffix" counter-examples. |
| **Test (b2): Synthetic Indic — Held-Out Tokens** | Headline UOR proving generalization beyond memorized dictionary words | Built exclusively from the 30% held-out tokens never seen by features, rules, or model. |
| **Test (c): Weak-by-Frequency (Optional)** | Independent check against top-ranked real leak passwords | High-frequency passwords from frequency-ordered list; strictly excluded from train/val via the split. |

### Frozen Test Set Protocol & Git-Tracked In-Place Revisions (D6, Amendment A2)
1. Commit test split seeds + SHA256 file hashes in `data/test_manifest.json` on **Day 1 evening**.
2. Evaluation script (`ml/evaluate.py` / `tests/test_frozen_split.py`) verifies the SHA256 hashes on startup and aborts on mismatch.
3. Frozen test sets are **NEVER** used for training, tuning, or threshold picking. Feature selection (including Phase 4/v2 candidate feature ablation per Amendment A3) is performed strictly on `val.csv` and a small, non-training **Curated Sanity Benchmark** (`60–100` hand-verified cases).
4. **In-Place Revision Protocol (Amendment A2):** When expanding `data/lexicon_full.json`, do **not** create permanent duplicate `v1`/`v2` datasets or scripts. Record the pre-revision Git baseline commit (`3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3` on `main`, which preserves prior evaluation results and prior test-set hashes), update existing splits/test sets and `data/test_manifest.json` in place, and verify `tests/test_frozen_split.py` and `tests/test_no_leakage.py` before running final evaluation.
5. Once the JS golden-test parity gate passes (`tests/golden_parity.test.js`), Member 3 runs `ml/evaluate.py` on the frozen test sets **ONCE** per reported model (`rule-based`, `plain zxcvbn`, `ML winner`, `hybrid`). Any unexpected results are reported honestly—never silently tuned and re-run.

---

## 5. Evaluation Metrics & Formulas

### Primary Headline Metric
$$\text{UOR} = \frac{\text{Weak passwords rated Strong}}{\text{Total genuine Weak passwords}} \times 100\%$$

- **"rated Strong"** = model/meter predicts `Strong` or `Very Strong` *(confirm operationalization in Day 1 alignment hour)*.
- **"genuine Weak"** = oracle ground-truth label is `Weak`.
- **Direction:** Lower is better.

### Secondary Metrics
1. **Over-Conservative Rate** (safety-vs-usability balance check):
   $$\text{Over-Conservative Rate} = \frac{\text{Genuine Strong or Very Strong passwords rated Weak}}{\text{Total genuine Strong or Very Strong passwords}} \times 100\%$$
   *(Lower is better; guards against trivially predicting `Weak` for everything.)*
2. **Macro F1:** Unweighted mean of F1 across all 4 tiers (`Weak`, `Moderate`, `Strong`, `Very Strong`).
3. **Per-Class Precision & Recall** and **4x4 Confusion Matrix** per model and test subset.
4. **Client-Side Inference Latency (ms):** Median & p95 execution time of `analyze(pw)` in Chrome/JS.
5. **Serialized Model Size (MB):** Byte size of `shared/model.json` (must be `< ~3 MB`).

---

## 6. Mandatory Report Disclosure Requirements

Per [09-report-and-qa.md](09-report-and-qa.md), all evaluation tables and the final report MUST disclose:
1. Exactly how the synthetic Indic test set was constructed (templates, token split seed, oracle labelling + Amendment A1 weak-pattern policy caps).
2. That ground truth combines `zxcvbn` with `data/lexicon_full.json` and deterministic weak-pattern policy caps, measuring agreement with an Indic-aware attacker policy rather than real-world GPU cracking logs.
3. Why plain `zxcvbn` vs. our model on the General Test Set is reported for macro-F1/agreement only (non-circularity discipline).
4. Lexicon size limits, transliteration spelling variations (e.g., `namaskara` vs `namaskaraa` / `namaskar`), and the recorded Git baseline commit (`3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3`) for any lexicon-expansion dataset revision.
