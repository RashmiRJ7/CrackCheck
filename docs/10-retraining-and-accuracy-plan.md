# 10 — Model Accuracy Diagnosis, Retraining & Hybrid Fix Plan

> **Status Legend:**
> - `[ ]` Not started
> - `[x]` Completed & verified
> - `[-]` Deferred / skipped (document reason inline)
>
> **How to use this document:** Work strictly phase by phase in order. Do not skip verification gates between phases, and do not modify frozen test sets until Phase 7. Update checkboxes (`[ ]` -> `[x]`) as each item is verified.

---

## 1. Executive Summary & Observed Failures

Live testing of the current Chrome extension build (`XGBoost`, `30` features, `12` feature groups) revealed severe under-detection of weak Indian names, name+symbol+year patterns, leetspeak+repeated/patterned-digit structures, and pure-alphabetic words.

### Diagnosed Failure Cases (Observed on Current Build)

| Test Password | Expected Rating | Current Extension / ML Output | Current `zxcvbn` (`lexicon_full`) Oracle | Key Observed Root Causes |
| :--- | :--- | :--- | :--- | :--- |
| `Mekhala` | **Weak** | **Moderate** (`82.3%`, `[0.169, 0.823, 0.002, 0.006]`) | Score `2` (**Moderate**, `10,000,001` guesses) | Missing from `data/lexicon_full.json` & `shared/dict_ranks.json`; `indic_trigram_llr = 1.811` flagged Indic phonetics, but no pure-alpha rule or oracle cap exists. |
| `Vidhyadeesh` | **Weak** | **Very Strong** (`44.0%`, `[0.099, 0.109, 0.345, 0.447]`) | Score `4` (**Very Strong**, `6.48e10` guesses) | Missing from `data/lexicon_full.json` & `shared/dict_ranks.json`; `indic_trigram_llr = -0.005` (neutral due to tiny 608-token trigram table); `length = 11` + `n_classes = 2` inflated `est_log10_guesses = 15.773`. |
| `Rohit@2010` | **Weak** | **Strong** (`[0.183, 0.208, 0.600, 0.009]`) | Score `2` (**Moderate**, `42,810,000` guesses) | `rohit` IS matched (`has_indic_token = 1.0`, `ends_with_year = 1.0`, `word_plus_suffix = 1.0`), yet `est_log10_guesses = 9.282` ignored `shared/lexicon.json`; oracle scored it `2`; `shared/rules.json` is empty (`rules: []`). |
| `R0h1t@55558989` | **Weak** / **Moderate** | **Very Strong** (`67.3%`, `[0.081, 0.059, 0.186, 0.673]`) | Score `4` (**Very Strong**, `1.51e10` guesses) | `has_indic_token = 1.0`, `leet_count = 2.0`, `max_repeat_run = 4.0` (`5555`), yet `word_plus_suffix = 0.0` (breaks on leet digits), `8989` chunk repeat is undetected, `est_log10_guesses = 15.036`, and `shared/rules.json` is empty. |

---

## 2. Systemic Root Causes

1. **Hybrid Rules Layer Is Inactive & Broken in JS:**
   - [shared/rules.json](../shared/rules.json) (and `extension/data/rules.json`) is still an empty placeholder (`"rules": []`).
   - [ml/hybrid.py](../ml/hybrid.py) is a 6-line stub, and [reproducibility/rules_prototype/rules_candidate.json](../reproducibility/rules_prototype/rules_candidate.json) was never integrated.
   - [extension/lib/rules.js](../extension/lib/rules.js) returns `ruleCap` as a string (`"Weak"`, `"Moderate"`), whereas [extension/lib/analyze.js](../extension/lib/analyze.js) checks `Number.isInteger(ruleResult.ruleCap)`—preventing any rule cap from applying. `analyze.js` also double-wraps `ruleReasons` (`{ source: "rule", text: { source: "rule", text: ... } }`) and `rules.js` lacks `feature_regex_cap` support.
2. **Tiny Indic Lexicon (`869` Tokens Total):**
   - [data/lexicon_full.json](../data/lexicon_full.json) has only `155` `indian_names`, `156` `indian_cities`, `230` `kannada_words`, and `328` `hindi_words` (`608` total in `shared/lexicon.json`).
   - Common Indian names (`mekhala`, `vidhyadeesh`, etc.) are absent, starving both exact matching and [shared/indic_trigrams.json](../shared/indic_trigrams.json), causing held-out Indic macro-F1 to drop to `0.5365` (`UOR = 22.13%`) in [reproducibility/final_eval_results.json](../reproducibility/final_eval_results.json).
3. **Oracle Misalignment (`D1`):**
   - Plain `zxcvbn(..., user_inputs=lexicon_full)` multiplies symbol separators, leetspeak, 4-digit years, and repeated digits into `10^7–10^10` guesses (`Moderate`–`Very Strong`) even for textbook weak passwords (`Rohit@2010`, `R0h1t@55558989`).
   - An ML model trained solely on raw `zxcvbn` scores learns to over-rate these patterns unless the labelling policy and deterministic rules enforce realistic caps.
4. **Feature Gaps (`ml/features.py` & `extension/lib/features.js`):**
   - `est_log10_guesses` does not use `shared/lexicon.json` (`INDIC` / `COMMON`) as low-rank tokens.
   - `word_plus_suffix` fails whenever leetspeak digits (`0`, `1`, `3`, `4`, `5`, `7`) or `@`/`$` appear inside the stem.
   - Missing signals for: pure-alphabetic passwords (`n_digit == 0 && n_symbol == 0`), DOB formats (`DDMMYYYY`, `DDMMYY`, `YYYYMMDD`, separated dates), digit chunk repetition (`8989`, `1212`), low digit variety (`55558989`), class-transition counts, sliding-window Indic trigram scores (compound names like `Vidhyadeesh`), and consonant-vowel pronounceability.

---

## 3. Important Decisions to Finalize Before Editing (Amendments to `D1`–`D17`)

Per `AGENTS.md` Rule 7, append formal amendments to [docs/06-decisions.md](06-decisions.md) before modifying code. Decide and check off each policy below:

- [x] **Decision A1 (Amend `D1` — Oracle + Policy-Capped Ground Truth):**
  - Keep `zxcvbn(pw, user_inputs=lexicon_full)` as the base guessability oracle, **AND** define deterministic policy caps applied during dataset labelling (`ml/build_dataset.py`) so weak patterns are consistently labelled `Weak` or `Moderate` (never `Strong`/`Very Strong`):
    - Pure-alphabetic single words (`n_digit == 0 && n_symbol == 0`, no multi-word separator) with length `<= 14` -> cap at **`Weak`**.
    - Known `INDIC`/`COMMON`/`dict` stem + separator + year (`1900–2099`) or DOB or `<= 4` digits -> cap at **`Weak`**.
    - Leeted `INDIC`/name-like stem + separator + repeated/patterned digits (e.g. `R0h1t@55558989`) -> cap at **`Moderate`** (`Weak` when `length <= 11` or tail is pure repeat/sequence/year/DOB).
    - **Clarification (D4 Guardrail):** Distinguish genuinely weak name-based passwords from strong passwords containing an Indic word followed by a sufficiently long high-entropy random suffix (`>= 9` mixed random chars) and multi-word Diceware passphrases—avoid overly broad rules.
- [x] **Decision A2 (Amend `D2` & `D6` — Lexicon Expansion & Git-History In-Place Revision):**
  - Expand `data/lexicon_full.json` from `869` tokens to a comprehensive `[a-z]{4,}` Indic corpus (`indian_names`, `indian_cities`, `kannada_words`, `hindi_words`).
  - **Clarification (No Duplicate Files; Git Baseline):** Use Git history as the baseline rather than creating permanent duplicate `v1`/`v2` datasets or scripts.
    - **Recorded Pre-Revision Git Baseline Commit (`main`):** `3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3`
    - Prior evaluation results (`reproducibility/final_eval_results.json`, `reproducibility/frozen_results.json`, `reproducibility/rules_prototype/phase5_eval_results.json`) and prior test-set SHA256 hashes remain preserved and recoverable in Git history.
    - Update `shared/lexicon.json`, existing splits/test sets, and `data/test_manifest.json` **in place** in their current locations, documenting the revision and new hashes.
- [x] **Decision A3 (Amend `D17` / `docs/08-contracts.md` — Candidate Feature Spec v1.2):**
  - Define the expanded `39`-feature (`13`-group) specification as a **candidate specification**.
  - **Clarification (Validation Ablation Gate):** Validate every new/modified feature through **ablation testing on `val.csv`** (macro-F1, UOR, OCR, and sanity check) rather than assuming more features improve accuracy; prune features that hurt or add no net gain.
- [x] **Decision A4 (Confirm `D10` & `D11` Constraints):**
  - Maintain strictly **downgrade-only** rules (`final_tier = min(ML_tier, rule_cap)`, `confidence = null` on downgrade), avoid overly broad rules, and maintain strict Python/JS parity (`ml/hybrid.py` <-> `extension/lib/rules.js` + `extension/lib/analyze.js`, `Math.fround()`).
  - Confirm exported model stays pure JSON (`shared/model.json`, `< 3 MB`, `max_depth <= 12`, `n_estimators <= 60`).

---

## 4. Phased Implementation & Retraining Roadmap

### Phase 1 — Documentation & Contract Updates (No Code Edits Yet)
**Goal:** Lock the updated oracle policy, feature specification, and rule schema before touching Python or JS.
**Primary Owners:** All Members (`Member 1` data/lexicon, `Member 2` features/model, `Member 3` rules/eval, `Member 4` extension)

- [x] **1.1** Append Amendments `A1`–`A4` to [docs/06-decisions.md](06-decisions.md) with rationale, recorded Git baseline commit (`3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3`), impacted files, and circularity disclosures.
- [x] **1.2** Update [docs/08-contracts.md](08-contracts.md):
  - Document candidate **Feature Spec v1.2** (`39` candidate features / `13` groups, marked subject to `val.csv` ablation per `A3`).
  - Lock **Section 4 `shared/rules.json` schema** (`schema_version: "1.1.0"`, integer `max_tier_id`, `feature_regex_cap` + token rules, `D4` anti-overreach guardrails).
  - Document internal `CrackRules.evaluate` return contract (`ruleCapIndex`, `ruleCap`, flat `ruleReasons`) in **Section 1** and Git-tracked in-place manifest fields in **Section 7**.
- [x] **1.3** Update [docs/07-data-and-evaluation.md](07-data-and-evaluation.md) to document the expanded Indic lexicon, policy-capped labelling rules (`A1` with `D4` protection), Git-history in-place revision protocol (`A2`), and validation ablation gating (`A3`).

**Phase 1 Exit Gate:** All amendments and contract definitions are written and internally consistent across `docs/06-decisions.md`, `docs/07-data-and-evaluation.md`, and `docs/08-contracts.md`. *(Pending user review before Phase 2.)*

---

### Phase 2 — Indic Lexicon Expansion & Auxiliary Artifacts
**Goal:** Fix the root vocabulary blind spot (`Mekhala`, `Vidhyadeesh`, etc.) and strengthen phonetic generalization.
**Primary Owners:** `Member 1` (lexicon & split) + `Member 2` (`dict_ranks` & `indic_trigrams`)

- [x] **2.1** Curate and clean an expanded [data/lexicon_full.json](../data/lexicon_full.json) (all lowercase `[a-z]{4,}`, deduplicated):
  - `indian_names`: target 8,000–20,000+ common male/female first names & surnames across North, South, East, West India (including variants like `mekhala`, `vidhyadeesh`, `vidyadheesh`, `rohit`, etc.).
  - `indian_cities`: target 1,500–4,000+ cities, towns, districts, states.
  - `kannada_words` & `hindi_words` (plus common transliterated Indian words/greetings/festival words): target 3,000–6,000+ tokens.
- [x] **2.2** Re-run [ml/split_lexicon.py](../ml/split_lexicon.py) with a recorded `lexicon_split_seed` to generate the new 70% [shared/lexicon.json](../shared/lexicon.json) and verify the 30% held-out partition has zero overlap.
- [x] **2.3** Rebuild [shared/dict_ranks.json](../shared/dict_ranks.json) and [shared/indic_trigrams.json](../shared/indic_trigrams.json) via [ml/build_feature_data.py](../ml/build_feature_data.py):
  - Verify `dict_ranks.json` strips 100% of the new 30% held-out Indic tokens (both exact and substring after `normalise_leet`, keeping `A'-substr` 0-leak guarantee).
  - Fit `indic_trigrams.json` on the expanded 70% `shared/lexicon.json` vs real-leak background words so unseen Indian names (e.g., `vidhyadeesh` held-out test cases) receive strong positive LLR scores.
- [x] **2.4** Verify size budgets (`shared/lexicon.json` + `shared/dict_ranks.json` + `shared/indic_trigrams.json` remain compact for fast browser lazy-loading).

**Phase 2 Exit Gate:** `tests/test_no_leakage.py` passes with 0 held-out tokens in `shared/lexicon.json`, `shared/dict_ranks.json`, and `shared/indic_trigrams.json`.

---

### Phase 3 — Feature Engineering & Strict Python/JS Parity
**Goal:** Eliminate feature blind spots on leeted stems, DOBs, chunk repeats, pure-alpha words, and compound Indic names, with 100% `float32` / `Math.fround()` parity.
**Primary Owners:** `Member 2` (`ml/features.py`, `extension/lib/features.js`)

#### 3A. Fixes to Existing Features
- [x] **3.1** **Integrate `shared/lexicon.json` into `compute_dict_and_estimator`:**
  - During Pass 1 & Pass 2 dictionary scanning, treat tokens in `INDIC` (`shared/lexicon.json`) and `COMMON` (`common_tokens`) as known low-rank dictionary entries (e.g., effective rank `<= 1000` if missing or higher-ranked in `dict_ranks`), so `Rohit@2010` and `R0h1t@...` get realistic low `est_log10_guesses` and `dict_best_log10_rank`.
- [x] **3.2** **Fix `word_plus_suffix` for leetspeak stems (`norm_word_plus_suffix`):**
  - Keep original `word_plus_suffix` (or add `norm_word_plus_suffix`) computed on `norm` / `_norm_leet_single_digits` (or scanning `[A-Za-z]` + leet chars flanked by letters) followed by non-letter suffix to end—so `R0h1t@55558989` and `P@ssw0rd!123` are detected as stem+suffix (`1.0`).

#### 3B. New Features to Add
- [x] **3.3** `is_alpha_only`: `1.0` if `n > 0 && n_digit == 0 && n_symbol == 0` else `0.0` (explicitly flags `Mekhala`, `Vidhyadeesh`).
- [x] **3.4** `has_dob_pattern`: `1.0` if password contains a valid 6- or 8-digit date (`DDMMYYYY`, `YYYYMMDD`, `DDMMYY` with day `01–31`, month `01–12`, year `1940–2029`) or separated date (`DD/MM/YYYY`, `DD-MM-YY`, `DD.MM.YYYY`), else `0.0`.
- [x] **3.5** `digit_unique_ratio`: `(distinct ASCII digits in raw) / n_digit` (`0.0` if `n_digit == 0`) — catches low-diversity digit tails like `55558989` (`3/8 = 0.375`), `11112222` (`0.25`), `99990000` (`0.25`).
- [x] **3.6** `max_chunk_repeat`: longest character coverage of a repeated 2- or 3-char contiguous pattern (`abab`, `8989`, `123123`), returning total chars covered (e.g., `4` for `8989`, `6` for `123123`) — catches `55558989` alongside `max_repeat_run`.
- [-] **3.7** `alpha_stem_coverage`: `longest_alpha_run_len / n` — pruned per Amendment `A3` ablation (`a1_preview_val` F1 `+0.0015`, masked-Indic F1 `+0.0104` when removed).
- [x] **3.8** `n_class_transitions`: count of adjacent character-class changes (`lower`, `upper`, `digit`, `symbol`) divided by `max(1, n - 1)` — distinguishes `Rohit@2010` / `R0h1t@55558989` (low transitions, clustered blocks) from genuinely mixed random strings (`K9#mP2$xQ7!v`).
- [x] **3.9** `indic_trigram_max_window_llr`: maximum mean trigram LLR over sliding windows (e.g., lengths `5..8`) inside `best_run` — catches compound or longer Indian names (e.g., `Vidhya` + `deesh`) where edge/junction trigrams dilute the whole-word mean.
- [x] **3.10** `pronounceability_cv_ratio`: fraction of `best_run` participating in consonant-vowel alternations (or vowel density / max consonant cluster indicator) — separates pronounceable unseen names from random consonant-heavy strings (`xkqzvptm`).

#### 3C. Python / JS Parity Verification
- [x] **3.10a** **Candidate Feature Ablation Gate on `val.csv` (`A3`):** Run leave-one-out / incremental ablation on `val.csv` (and the curated sanity benchmark) for every fix/new candidate (`3.1`–`3.10`) before freezing the final exported feature list; prune any feature that hurts or adds zero validation gain.
- [x] **3.11** Mirror every retained change identically in [ml/features.py](../ml/features.py) and [extension/lib/features.js](../extension/lib/features.js), applying `Math.fround()` / `np.float32` on every feature and preserving exact ASCII range checks (`0x20–0x7E`, no `\w`/`\d`).
- [x] **3.12** Update [tests/test_features.py](../tests/test_features.py) and [tests/js_features_parity_check.js](../tests/js_features_parity_check.js) with edge-case tests covering `Mekhala`, `Vidhyadeesh`, `Rohit@2010`, `R0h1t@55558989`, DOBs (`15081999`, `15-08-99`), chunk repeats (`8989`), and random mixed passwords.

**Phase 3 Exit Gate:** `pytest tests/test_features.py` passes AND JS vs Python feature parity across 5,000+ diverse strings shows max diff `<= 1e-6` (`0` mismatches).

---

### Phase 4 — Dataset Rebuild, Policy-Aligned Labelling & Hard Negatives
**Goal:** Ensure training/validation ground truth accurately reflects real-world weakness of names, DOBs, leeted stems, and patterned numeric tails while preserving `Strong`/`Very Strong` on genuinely mixed passwords.
**Primary Owners:** `Member 1` (`ml/build_dataset.py`, `ml/make_indic_testset*.py`) + `Member 2` (feature cache)

- [x] **4.1** Implement policy-aligned labelling helper in [ml/build_dataset.py](../ml/build_dataset.py) (per Decision `A1`):
  - Compute base `zxcvbn(pw, user_inputs=full_tokens)` score -> base tier.
  - Apply deterministic labelling policy caps (using `lexicon_full` + structural patterns) so weak Indian-name/DOB/patterned-digit structures are not mislabelled `Strong`/`Very Strong`.
- [x] **4.2** Expand synthetic pattern families in [ml/make_indic_testset.py](../ml/make_indic_testset.py) (and train/val `synthetic_indic` pool) to include:
  - Pure-alpha names (lower, Title-case, compound names, `6–14` chars).
  - `Name + symbol + year` (`Rohit@2010`, `Priya_1998`).
  - `Name + symbol + DOB` (`Ananya@15082001`, `Kiran#120599`).
  - `Leeted_name + symbol + repeated/chunked_digits` (`R0h1t@55558989`, `V1k@s_112233`).
  - **Hard Strong/Very Strong counter-examples (D4):** `Indic_word + >= 9 mixed random chars` (`Namaskara#9fK2!qZ8m`), multi-word passphrases (`4+` uncorrelated words with separators), and pure random 12–20 char mixed-class strings.
- [x] **4.3** Re-run [ml/build_dataset.py](../ml/build_dataset.py) to update `train.csv`, `val.csv`, `test_general.csv`, `test_freq_weak.csv` **in place** (no duplicate `v1`/`v2` files), and regenerate `common_tokens` in `shared/lexicon.json`.
- [x] **4.4** Re-run [ml/make_indic_testset.py](../ml/make_indic_testset.py) to update `test_indic_seen.csv` and `test_indic_heldout.csv` **in place**, verify zero overlap across all splits, preserve prior baseline commit `3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3`, and update `data/test_manifest.json` with the new SHA256 hashes.
- [x] **4.5** Create a fixed **Curated Sanity Benchmark** (`data/processed/sanity_benchmark.csv` or test fixture — strictly excluded from training) containing 60–100 hand-verified cases across all 4 tiers:
  - Must-be-`Weak`: `Mekhala`, `Vidhyadeesh`, `Rohit@2010`, `Priya@15081999`, `qwerty@123`, `Password@2024`, etc.
  - Must-be-`Weak`/`Moderate`: `R0h1t@55558989`, `M3kh@l@1234`, `S1ddh@rth_9988`, etc.
  - Must-be-`Strong`/`Very Strong`: truly random mixed passwords (`X9$kL2#mP7!qR4`, `vT8&nW3@zB6^yH2`), long multi-word passphrases, and D4 counter-examples (`Mekhala_8xQ!4kZ9#mP2`).
- [x] **4.6** Rebuild feature cache via [ml/cache_features.py](../ml/cache_features.py).

**Phase 4 Exit Gate:** `tests/test_no_leakage.py` and `tests/test_frozen_split.py` pass; tier distribution in `train.csv`/`val.csv` is balanced (no tier `< 10%` or `> 45%`); zero overlap between splits.

---

### Phase 5 — Model Retraining, Ablation & JSON Export
**Goal:** Train and select the best-calibrated model on `val.csv` within D11 complexity/size caps, avoiding over-reliance on token memorization without losing precision.
**Primary Owners:** `Member 2` (`ml/train_models.py`, `ml/train_final.py`, `ml/export_model.py`, `ml/make_golden_tests.py`)

- [x] **5.1** Benchmark candidate model families (Logistic Regression, Decision Tree, Random Forest, XGBoost) on `val.csv` using the expanded v1.2 features.
- [x] **5.2** Sweep token-dropout augmentation strength (`0x`, `1x`, `2x`, `3x`) in [ml/train_final.py](../ml/train_final.py) and measure **both** `val.csv` macro-F1 and unseen-token generalization (using masked-fold validation on `val.csv`):
  - Verify token-dropout does **not** weaken known-token predictions (`Rohit@2010` must stay `Weak`, not jump to `Strong` when `has_indic_token = 1`).
- [x] **5.3** Tune hyperparameters within D11 caps (`max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf / min_child_weight >= 10–20`) optimizing:
  - Validation `macro-F1`
  - Validation `UOR` (`Weak` rated `Strong`/`Very Strong`)
  - Validation `OCR` (`Strong`/`Very Strong` rated `Weak`)
  - Calibration / probability margins on borderline `Moderate` vs `Strong` cases.
- [x] **5.4** Export winning model to [shared/model.json](../shared/model.json) via [ml/export_model.py](../ml/export_model.py) using exact `float32` (9 sig figs) and verify serialized size `< 3,000,000` bytes (target `< 2,000,000` bytes) and `0` prediction flips vs live Python model on 2,000+ validation rows.
- [x] **5.5** Regenerate ~300+ parity test cases in [shared/golden_tests.json](../shared/golden_tests.json) (include edge cases, Indic seen tokens, leetspeak, DOBs, chunk repeats, and strong random passwords).

**Phase 5 Exit Gate:** Exported `shared/model.json` is `< 3 MB`, matches live Python predictions with `0` flips, and `pytest tests/test_golden_parity.py` passes 100%.

---

### Phase 6 — Hybrid Rules Engine & Extension Integration Fixes
**Goal:** Deploy deterministic, downgrade-only safety rules in `shared/rules.json`, fix the JS bugs in `rules.js` / `analyze.js`, and implement `ml/hybrid.py` with identical Python/JS behavior.
**Primary Owners:** `Member 3` (`shared/rules.json`, `ml/hybrid.py`) + `Member 4` (`extension/lib/rules.js`, `extension/lib/analyze.js`, `extension/sync_shared.js`)

- [x] **6.1** **Fix [extension/lib/rules.js](../extension/lib/rules.js) & [extension/lib/analyze.js](../extension/lib/analyze.js):**
  - Return `{ ruleCapIndex, ruleCap, ruleReasons }` from `CrackRules.evaluate(password, rulesJson, lexiconJson, features)` where `ruleCapIndex` is an integer (`0..3`) and `ruleReasons` items are plain `{ source: "rule", text: "..." }` objects.
  - Fix `analyze.js` to pass `features` into `CrackRules.evaluate(...)`, check `Number.isInteger(ruleResult.ruleCapIndex)`, and push `ruleResult.ruleReasons` directly without double-wrapping `{ text: reason }`.
  - Support both token-based rules and `feature_regex_cap` rules using `Math.fround()` threshold comparisons.
- [x] **6.2** **Populate [shared/rules.json](../shared/rules.json)** with high-precision, zero-held-out-leakage downgrade rules (using `shared/lexicon.json`, `features`, and regexes):
  - `R01_KNOWN_TOKEN_SIMPLE` (`max_tier: "Weak"`, `max_tier_id: 0`): Known `INDIC` or `COMMON` token (`len >= 4` after `normalise_leet`) alone OR with separator + year (`1900–2099`) / DOB / `<= 4` digits / `<= 2` symbols -> **Weak** (catches `Rohit@2010`, `Belagavi@2005`, `Namaskara@123`).
  - `R02_PURE_ALPHA_SHORT_OR_INDIC` (`max_tier: "Weak"`, `max_tier_id: 0`): Pure letters (`is_alpha_only == 1.0`) with `length <= 14` and no multi-word separator -> **Weak** (catches `Mekhala`, `Vidhyadeesh`).
  - `R03_LEET_OR_NAME_PATTERNED_TAIL` (`max_tier: "Moderate"`, `max_tier_id: 1`, or `"Weak"` if short/low-tail): Known or high-LLR/pronounceable stem + separator + repeated/chunked digits or short suffix (`digit_unique_ratio <= 0.5` or `max_repeat_run >= 3` or `max_chunk_repeat >= 4` or `trailing_digit_len <= 4`) -> **Moderate** / **Weak** (catches `R0h1t@55558989`).
  - `R04_YEAR_OR_DOB_LOW_RANDOM` (`max_tier: "Moderate"` / `"Strong"`, never `"Very Strong"`): Contains year/DOB (`has_year_anywhere == 1` or `has_dob_pattern == 1`), `max_repeat_run >= 4`, `longest_keyboard_walk >= 4`, or `longest_sequence_run >= 4` without sufficient uncovered random entropy -> cap at **Moderate** or **Strong** (prevents false `Very Strong` ratings).
  - Verify **every** rule respects D4 counter-examples (`uncovered_bruteforce_bits` / high-entropy suffix checks) so genuine `Very Strong` passphrases and `Indic + long random suffix` passwords are **not** downgraded.
- [x] **6.3** **Implement [ml/hybrid.py](../ml/hybrid.py)** to evaluate the exact same `shared/rules.json` specification (`final_tier = min(ML_tier, rule_cap)`), matching `extension/lib/rules.js` bit-for-bit.
- [x] **6.4** **Sync shared assets into extension:** Run `node extension/sync_shared.js` so `extension/data/` receives the updated `model.json`, `rules.json`, `lexicon.json`, `dict_ranks.json`, and `indic_trigrams.json`.

**Phase 6 Exit Gate:** Python `ml/hybrid.py` and JS `CrackAnalyze.analyze()` produce identical `tier`, `mlTier`, `confidence`, and `ruleReasons` across all golden tests and the sanity benchmark.

---

### Phase 7 — Full Verification, Frozen Evaluation & Browser Validation
**Goal:** Prove accuracy, low UOR, low OCR, and live browser correctness end-to-end.
**Primary Owners:** `Member 3` (eval & SHAP) + `Member 4` (extension E2E) + `Member 1` (live-site checks)

- [x] **7.1** **Automated Parity & Leakage Gates:**
  - [x] `pytest tests/test_no_leakage.py` (0 held-out tokens in `shared/`, `features`, `rules`, `train.csv`, `val.csv`)
  - [x] `pytest tests/test_frozen_split.py` (SHA256 hashes match `data/test_manifest.json`)
  - [x] `pytest tests/test_golden_parity.py` (`68 passed` across full `pytest` suite)
  - [x] `node tests/js_model_parity_check.js` (`311/311` passed, tolerance `<= 1e-6`, `11,818/11,818` bit-equal features) + `436/436` Python-vs-JS hybrid parity (`0` mismatches)
  - [ ] *(Gap noted)* `node tests/golden_parity.test.js`: `tests/golden_parity.test.js` is currently an unimplemented 5-line JSDoc header stub (`exits 0` with zero assertions); not equivalent to `tests/js_model_parity_check.js`.
- [x] **7.2** **Sanity Benchmark Verification (Before & After Comparison):**
  - Confirm `Mekhala` -> **Weak**
  - Confirm `Vidhyadeesh` -> **Weak**
  - Confirm `Rohit@2010` -> **Weak**
  - Confirm `R0h1t@55558989` -> **Moderate** (never `Strong` / `Very Strong`)
  - Confirm genuine random mixed passwords (`K9#mP2$xQ7!vR4`, long passphrases, D4 counter-examples) -> **Strong** / **Very Strong** (`0/42` Strong/VS OCR, `0` rule downgrades on D4/passphrases).
- [x] **7.3** **One-Time Final Test Evaluation ([ml/evaluate.py](../ml/evaluate.py)):**
  - Run once for all four systems (`rule_based`, `plain_zxcvbn`, `ml_only`, `hybrid`) across all `7` frozen splits preserved in [reports/frozen_eval_results.json](../reports/frozen_eval_results.json):
    - `test_general.csv` (`n=12,088`, macro-F1 & agreement only; no circular UOR-win claim per D5)
    - `test_general_v2.csv` (`n=18,725`, `Hybrid F1=0.9274`, `OCR=2.55%`)
    - `test_indic_seen.csv` (`n=3,000`, `Hybrid UOR=1.07%`, `OCR=5.20%`: `74` `Strong -> Weak` + `4` `Very Strong -> Weak`; breakdown documented in [docs/09-report-and-qa.md](09-report-and-qa.md))
    - `test_indic_heldout.csv` (`n=3,000`, headline unseen `Hybrid UOR=10.67%` [`80/750`], `OCR=1.53%`), `test_indic_heldout_v2.csv` (`UOR=10.93%`), `test_indic_heldout_v3.csv` (`UOR=9.60%`)
    - `test_freq_weak.csv` (`n=2,000`, `99.10% Weak`, `0.30% UOR`)
- [x] **7.4** **Global SHAP & Reports ([ml/explain.py](../ml/explain.py)):**
  - Regenerated offline SHAP summary plots on `3,000` validation samples into `reports/` (`shap_summary.json`, `shap_top_features_bar.png`, `shap_summary_beeswarm.png`, `shap_group_importance.png`).
- [ ] **7.5** **Chrome Extension E2E Verification (`Local Done` / `D14 Live Sites Incomplete`):**
  - [x] Verified unpacked MV3 extension in headless Google Chrome via CDP (`id=bfjookahaimjjcbgaiejcockjpoagjgp`) with `offline=true` on [extension/test_signup.html](../extension/test_signup.html) and [extension/popup.html](../extension/popup.html) (`9/9` inputs matched hybrid expectations, `0` console errors, `0` network calls, show/hide toggle & empty-hide verified, saved in [reports/chrome_e2e_results.json](../reports/chrome_e2e_results.json)).
  - [ ] **INCOMPLETE — D14 Live Third-Party Website Matrix:** [docs/03-architecture.md](03-architecture.md) lines `161–165` still list `*Site 1 (TBD Day 1)*`–`*Site 5 (TBD Day 1)*` (`[ ] Pending`); external live third-party websites were not named or tested in Chrome.
- [x] **7.6** Updated [docs/09-report-and-qa.md](09-report-and-qa.md) and `README.md` Quick Start / results tables with final metrics, failure breakdowns, incomplete D14 status, and mandatory disclosures.

**Phase 7 Exit Gate Status:** Automated gates (`pytest`, `js_model_parity_check.js`), frozen evaluation across all 7 splits, SHAP analysis, offline Chrome E2E on local `test_signup.html`/`popup.html`, and final docs are complete; **D14 external 5-live-site compatibility testing** and implementing/retiring the empty `tests/golden_parity.test.js` stub remain **incomplete**.

---

## 5. Master Progress Tracker

| Phase | Scope | Owner(s) | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Amendments (`D1`, `D2`, `D6`, `D10`, `D17`) & Contract Specs | All Members | `[x]` |
| **Phase 2** | Expand `lexicon_full.json`, 70/30 Split, Rebuild `dict_ranks` & `indic_trigrams` | Member 1, Member 2 | `[x]` |
| **Phase 3** | Fix & Add Features + Python/JS `float32` Parity | Member 2 | `[x]` |
| **Phase 4** | Policy-Aligned Labelling, Dataset Rebuild & Sanity Benchmark | Member 1, Member 2 | `[x]` |
| **Phase 5** | Retrain/Tune Models, Export `shared/model.json` & `golden_tests.json` | Member 2 | `[x]` |
| **Phase 6** | Populate `shared/rules.json`, Fix `rules.js` / `analyze.js`, Implement `ml/hybrid.py` | Member 3, Member 4 | `[x]` |
| **Phase 7** | Verification Gates, Frozen Test Evaluation, SHAP & Chrome E2E *(D14 external live sites & `golden_parity.test.js` stub incomplete)* | Member 1, Member 3, Member 4 | `[ ]` |

---

## 6. Known Follow-Ups & Tracked Defects

1. **D4 / Greedy Dictionary Segmentation Bug (`@Be` Splitting `Bengaluru` in `uncovered_bruteforce_bits`):**
   - **Observed on:** `Meena@Bengaluru#8xQ2!vP9` (Sanity Benchmark).
   - **Mechanism:** In `ml/features.py` (`compute_dict_and_estimator` Pass 2), `extension/lib/features.js`, and `ml/build_dataset.py` (`_uncovered_bits_with_full_lex`), left-to-right greedy longest-first scanning applies `LEET_MAP` (`@ -> a`) at index `5` and matches `abe` (`@Be`, rank `694` in `shared/dict_ranks.json`, span `[5:8]`) before reaching `Bengaluru` at index `6` (`Bengaluru` is held-out in `shared/lexicon.json` and stripped from `shared/dict_ranks.json`). This splits `Bengaluru` (`[6:15]`), leaves `"n"` and `"ru"` uncovered around `"galu"`, and inflates `uncovered_bruteforce_bits` by `+19.71` bits (`59.13` -> `78.84` bits).
   - **Current status:** On `Meena@Bengaluru#8xQ2!vP9`, the random suffix `#8xQ2!vP9` independently satisfies D4 (`52.56–59.13` bits, `19.57 log10` guesses in `zxcvbn`), so classification stays `Very Strong`. Fix in a post-v1.2 or Phase 6/rule-guardrail follow-up (e.g., token-boundary-aware or DP/best-coverage segmentation before computing uncovered remainder bits, ensuring `extension/lib/features.js`, `ml/features.py`, and `docs/08-contracts.md` remain in strict parity).
2. **Phase 6 Hybrid Rules Coverage (`shared/rules.json`):**
   - Ensure Phase 6 deterministic rules catch edge cases outside `apply_a1_policy_caps`'s strict stem-prefix/trailing-digit anchor: trailing leeted symbols (`K@v1t@_123456`), prefix/infix/trailing punctuation around year (`@Rohit2010`, `2010@Rohit`, `Rohit2010!`), separated invalid-DOB+year combinations (`Priya_32/13/1998`), and two-name+year patterns (`rohit.sharma_1999`).
   - Also complete `tests/golden_parity.test.js` (currently a 5-line header stub alongside `tests/js_features_parity_check.js` and `tests/js_model_parity_check.js`) during Phase 5/7 parity consolidation if needed.
