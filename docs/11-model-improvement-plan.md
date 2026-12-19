# 11 — CrackCheck Model Performance & Efficiency Improvement Plan

> **Purpose:** Self-contained, step-by-step engineering specification for any AI coding agent or contributor to diagnose and fix CrackCheck's remaining accuracy, generalization, rule-coverage, and runtime efficiency gaps.
>
> **Primary Goal:** Accurately predict all 4 strength tiers (**Weak**, **Moderate**, **Strong**, **Very Strong**) across **general**, **seen Indic**, and **unseen (held-out) Indic** passwords—eliminating `Weak → Strong/Very Strong` overestimation (UOR), fixing `Strong → Very Strong` collapse on held-out Indic stems, reducing `Strong → Weak` over-conservatism (OCR), and eliminating per-keystroke JS overhead.

---

## 0. Non-Negotiable Agent Rules (Read First)

Before editing any file, read [AGENTS.md](../AGENTS.md) and [docs/06-decisions.md](06-decisions.md):
1. **No new ML paradigms or network calls:** Keep the pure-JSON XGBoost + deterministic downgrade-only rules architecture (`D10`, `D11`: `shared/model.json < 3 MB`, `max_depth <= 12`, `n_estimators <= 60`). No neural nets, Markov/PCFG, ONNX, or HIBP APIs.
2. **Zero data leakage (`D2`):** Never read `data/lexicon_full.json` inside `ml/features.py`, `shared/rules.json`, `ml/train*.py`, or `extension/`. Only use `shared/lexicon.json` (70% split), `shared/dict_ranks.json` (held-out-stripped), and `shared/indic_trigrams.json`.
3. **Never tune on test splits (`D5`, `D7`):** Tune features, thresholds, and hyperparameters strictly on `data/processed/val.csv` (and `data/processed/sanity_benchmark.csv`). Run `ml/evaluate.py` on frozen test splits **only once** at the very end.
4. **Strict Python / JS `float32` parity (`D12`):** Every change to `ml/features.py` MUST be mirrored identically in `extension/lib/features.js` using `Math.fround()` and ASCII bounds (`0x20–0x7E`), and every change to `ml/hybrid.py` / `shared/rules.json` MUST be mirrored in `extension/lib/rules.js` and `extension/lib/analyze.js`.

---

## 1. Diagnosed Problems in Current `v1.2` Build

All metrics below are from [reports/frozen_eval_summary.md](../reports/frozen_eval_summary.md) and [reports/frozen_eval_results.json](../reports/frozen_eval_results.json).

### Problem 1: Severe Generalization Drop on Unseen (Held-Out) Indic Passwords
- **Observed Metrics:**
  - `test_indic_seen` (`n=3,000`): Hybrid Macro-F1 = `0.8724`, Accuracy = `87.63%`, UOR = `1.07%`.
  - `test_indic_heldout` (`n=3,000`): Hybrid Macro-F1 = **`0.7534`**, Accuracy = **`77.30%`**, UOR = **`10.67%`**, OverEst = **`20.50%`**.
  - `test_indic_heldout_v2` (`n=3,000`): Hybrid Macro-F1 = **`0.7523`**, UOR = **`10.93%`**.
  - `test_indic_heldout_v3` (`n=3,000`): Hybrid Macro-F1 = **`0.7569`**, UOR = **`9.60%`**.
- **Confusion Matrix Root Cause (`test_indic_heldout`, 750 rows/class):**
  - `Weak` row: `[635, 35, 37, 43]` → **80 / 750 (10.67%)** `Weak` passwords are predicted as `Strong` or `Very Strong`.
  - `Strong` row: `[21, 32, 237, 460]` → **460 / 750 (61.3%)** `Strong` passwords are misclassified as `Very Strong` (`464 / 750` in `v3`).
- **Mechanism:** When an Indic token is in the 30% held-out set, `has_indic_token = 0`, `indic_coverage = 0`, and `dict_char_coverage = 0` (since held-out tokens are stripped from `shared/dict_ranks.json`). In `ml/features.py`, `est_log10_guesses` and `uncovered_bruteforce_bits` fall back to full `log2(26^L)` brute-force math on the unseen alphabetic stem, inflating a medium-entropy `Strong` password (`unseen_Indic_word + medium_suffix`) past `10^10` guesses (`Very Strong`) and letting `Weak` (`unseen_Indic_word + year/short_digits`) slip through.

### Problem 2: Deterministic Rules in `shared/rules.json` Fail on Unseen or Leeted Indic Stems
- **`R01_KNOWN_TOKEN_SIMPLE`** requires `"exact_known_token": 1.0`, so it never fires on unseen Indic names or leetspeak stems.
- **`R02_KNOWN_TOKEN_SHORT_NUMERIC`** requires `"uncovered_bruteforce_bits" < 25.0`, which fails on unseen stems because `uncovered_bruteforce_bits` treats the unseen stem as uncovered random letters.
- **`R04_LEET_OR_NAME_PATTERNED_TAIL`** caps only at `Moderate` (`max_tier_id: 1`) and requires `trailing_digit_len >= 3`, missing shorter patterned tails.
- Only `R03_PURE_ALPHA_SHORT` uses phonetic fallback (`indic_trigram_llr`, `indic_trigram_max_window_llr`, `pronounceability_cv_ratio`), and only when `is_alpha_only == 1.0`.

### Problem 3: Over-Conservatism (OCR) on `test_indic_seen`
- **Observed Metrics:** Hybrid OCR (`Strong/VS → Weak`) is **`5.20%`** on `test_indic_seen` (`74` `Strong` + `4` `Very Strong` downgraded to `Weak`), compared to `1.53%` on `test_indic_heldout` and `1.03%` on `test_general`.
- **Mechanism:** Seen Indic tokens trigger `has_indic_token = 1.0` and low `uncovered_bruteforce_bits` aggressively, occasionally overpowering medium/strong suffixes.

### Problem 4: Greedy Left-to-Right Segmentation Bug in `uncovered_bruteforce_bits`
- As documented in [docs/10-retraining-and-accuracy-plan.md](10-retraining-and-accuracy-plan.md#L250-L253), greedy left-to-right scanning in `compute_dict_and_estimator` (`ml/features.py` / `extension/lib/features.js`) can match a short leetspeak substring (e.g., `@be` in `Meena@Bengaluru...`) across a separator boundary, splitting an Indic/dictionary word and inflating `uncovered_bruteforce_bits`.

### Problem 5: Browser Runtime Lag & Asset Weight in Chrome Extension
- **Unnecessary Per-Call Re-Parsing (`extension/lib/analyze.js` lines 30–36):** `analyze(password, assets)` caches `assets.preparedModel`, **but** calls `prepareLexicon(assets.lexicon)`, `prepareDictRanks(assets.dictRanks)`, and `prepareIndicTrigrams(assets.indicTrigrams)` on **every** invocation. In `extension/lib/features.js` (lines 184–251), those functions are not memoized—they rebuild `Set` and `Map` objects across all entries in `dict_ranks.json` (`1.3 MB`), `lexicon.json` (`325 KB`), and `indic_trigrams.json` (`103 KB`) on every evaluation.
- **Asset Size (`3.4 MB` total in `shared/`):** `dict_ranks.json` (`1.3 MB`) and `model.json` (`1.2 MB`) dominate load time.
- **Incomplete Verification Stub:** `tests/golden_parity.test.js` is an empty 5-line stub (`exits 0` with no assertions).

---

## 2. Step-by-Step Improvement Plan

Execute these phases **in order**. Do not skip the verification gate at the end of each phase.

---

### Phase 0 — Data, Lexicon & Training Split Improvements (`data/lexicon_full.json`, `ml/split_lexicon.py`, `ml/build_feature_data.py`, `ml/build_dataset.py`)

**Goal:** Improve phonetic/trigram coverage across Indian naming variants and ensure `train.csv` / `val.csv` have balanced boundary examples (`Weak` vs `Moderate` vs `Strong` vs `Very Strong`) without touching frozen test splits unless explicitly regenerating them.

1. **Expand `data/lexicon_full.json` with Spelling Variants & Surnames:**
   - Audit `data/lexicon_full.json` (`indian_names`, `indian_cities`, `kannada_words`, `hindi_words`) for missing regional surnames, compound name stems, and common transliteration variants (`aa`/`a`, `ee`/`i`, `oo`/`u`, `th`/`t`, `dh`/`d`, `sh`/`s`, `v`/`w`).
   - Keep all tokens strictly lowercase `[a-z]{4,}` and deduplicated.
2. **Re-run 70/30 Lexicon Split & Rebuild Feature Assets:**
   - Re-run `python ml/split_lexicon.py --force` to regenerate `shared/lexicon.json` (70% seen) while keeping the 30% held-out partition disjoint.
   - Re-run `python ml/build_feature_data.py --force` to rebuild `shared/indic_trigrams.json` (richer phonetic LLR table) and `shared/dict_ranks.json` (100% stripped of 30% held-out tokens).
   - *(Optional asset size optimization)* In `ml/build_feature_data.py`, cap or prune ultra-rare tail entries in `shared/dict_ranks.json` (currently `1.3 MB`) if needed to keep total `shared/` JSON assets compact for browser lazy-loading, verifying on `val.csv` that Macro-F1 does not drop.
   - Run `pytest tests/test_no_leakage.py -v` to confirm `0` held-out tokens leaked into `shared/`.
3. **Balance Boundary Cases in `train.csv` / `val.csv` (`ml/build_dataset.py`):**
   - Ensure `ml/build_dataset.py` includes sufficient training examples at the exact confusion boundaries observed in `v1.2`:
     - **True `Strong`:** `Indic_word + medium random suffix` (so the model learns the `Strong` vs `Very Strong` boundary instead of defaulting to `Very Strong`).
     - **True `Weak`:** `Leeted/unseen Indic_word + symbol + year/DOB/short digits` (so the model learns `Weak` without relying solely on `has_indic_token == 1`).
     - **`D4` Hard Negatives (`Strong` / `Very Strong`):** `Indic_word + >= 9 mixed random chars` and `4+` uncorrelated multi-word passphrases.
   - **Important (`D7` Frozen Test Rule):** Only regenerate `train.csv` and `val.csv` (or keep frozen test CSVs untouched and verify `pytest tests/test_frozen_split.py -v` passes). If `data/lexicon_full.json` was modified in Step 1 and test sets must remain comparable, keep the existing frozen test CSVs (`test_general*`, `test_indic_*`, `test_freq_weak`) unchanged and verify zero overlap with the updated `train.csv` / `val.csv`.

---

### Phase A — Fix Feature Estimator & Segmentation Blind Spots (`ml/features.py` + `extension/lib/features.js`)

**Goal:** Stop `est_log10_guesses` and `uncovered_bruteforce_bits` from treating phonetic/pronounceable unseen Indic stems as high-entropy random characters, and fix greedy cross-boundary leet matching.

1. **Boundary-Aware Dictionary/Lexicon Segmentation:**
   - In `ml/features.py` (`compute_dict_and_estimator`) and `extension/lib/features.js`, avoid matching a short leetspeak token (`len <= 4`) across a separator boundary (`@`, `$`, `_`, `-`, `.`) when the un-leeted alphabetic segment immediately following the separator is longer or matches a known/pronounceable stem.
   - Prefer segment-level (split on non-alphanumeric separators first, then match within each segment) or best-coverage dynamic programming over naive left-to-right greedy scanning.

2. **Phonetic / Pronounceable Stem Discount in `est_log10_guesses` & `uncovered_bruteforce_bits`:**
   - When an alphabetic run (`len >= 5`) is **not** matched in `shared/lexicon.json` or `shared/dict_ranks.json`, check its phonetic Indic likeness:
     - `indic_trigram_max_window_llr >= 0.5` (or `indic_trigram_llr >= 0.4`) **AND** `pronounceability_cv_ratio >= 0.5`.
   - When this holds, do **not** score that run at full random brute-force (`log2(26^L)` ≈ `4.7 * L` bits). Instead, cap its effective guess/bit contribution to an unseen-dictionary-word prior (e.g., `~12–16` bits / `~3.6–4.8` `log10` guesses, scaled mildly with length), while leaving non-pronounceable random runs (`xkqzvptm`) at full brute-force bits.
   - **Why this fixes `Strong → Very Strong`:** An unseen Indic word + medium random suffix will no longer jump from `Strong` (`10^8–10^10`) to `Very Strong` (`>= 10^10`), and an unseen Indic word + year/DOB will no longer look like `> 30` bits of random entropy.

3. **Verify Strict Python / JS Parity:**
   - Update `ml/features.py` and `extension/lib/features.js` identically using `np.float32` / `Math.fround()`.
   - Run:
     ```bash
     pytest tests/test_features.py -v
     node tests/js_features_parity_check.js
     ```
   - **Phase A Gate:** `0` mismatches and max float diff `<= 1e-6` across all parity cases.

---

### Phase B — Upgrade Deterministic Rules & Fix Seen/Unseen Balance (`shared/rules.json` + `ml/hybrid.py` + `extension/lib/rules.js`)

**Goal:** Catch unseen/leeted Indic + year/DOB/short-suffix passwords without over-downgrading `Strong` passwords on `test_indic_seen` (`OCR <= 2.5%`) or touching `D4` passphrases (`0` downgrades).

1. **Add Phonetic Fallback to `R01` / `R02` / `R06` in `shared/rules.json`:**
   - Allow `R01_KNOWN_TOKEN_SIMPLE` and `R02_KNOWN_TOKEN_SHORT_NUMERIC` to trigger either via `exact_known_token == 1.0` **OR** via a guarded phonetic condition:
     - `alpha_segment_count == 1.0`
     - `is_multiword_passphrase == 0.0`
     - `indic_trigram_max_window_llr >= 0.6` and `pronounceability_cv_ratio >= 0.55`
     - **Guardrail (`D4`):** Only when `trailing_random_len` / `uncovered_bruteforce_bits` (after Phase A's phonetic discount) confirms no long random suffix is present.
2. **Tighten `R04_LEET_OR_NAME_PATTERNED_TAIL`:**
   - If `norm_word_plus_suffix == 1.0`, `alpha_segment_count == 1.0`, and `trailing_digit_len <= 4` (or `digit_unique_ratio <= 0.25` / `max_chunk_repeat >= 4`), cap at `Weak` (`max_tier_id: 0`) when `length <= 12` or `n_symbol <= 1`, and `Moderate` (`max_tier_id: 1`) otherwise.
3. **Audit `test_indic_seen` OCR (`5.20%` → `< 2.5%`):**
   - Run rule-ablation on `val.csv` (never on test splits) to identify which rule (`R01`, `R02`, `R04`, or `R06`) is downgrading true `Strong` seen-Indic passwords to `Weak`. Raise the `uncovered_bruteforce_bits` / `n_class_transitions` guard on that rule so `Strong` suffixes are preserved.
4. **Sync & Verify Hybrid Parity:**
   - Ensure `ml/hybrid.py` and `extension/lib/rules.js` support any new condition keys identically.
   - Run `node extension/sync_shared.js`.

---

### Phase C — Strengthen Token-Dropout Training & Class Calibration (`ml/cache_features.py`, `ml/train_final.py`, `ml/export_model.py`)

**Goal:** Train XGBoost so it generalizes to unseen Indic stems instead of over-relying on `has_indic_token == 1`, and calibrate `Strong` vs `Very Strong` and `Weak` vs `Strong`.

1. **Rebuild Feature Cache:**
   - Run `python ml/cache_features.py --force` so `X_train` / `X_val` reflect the Phase A feature fixes.
2. **Expand Token-Dropout Augmentation in `ml/train_final.py`:**
   - Ensure `build_augmented_copies(..., force=True)` generates masked copies (where `has_indic_token`, `indic_coverage`, `longest_indic_token_len`, and `dict_ranks` hits are masked out-of-fold) specifically balanced across **all 4 classes** (`Weak`, `Moderate`, `Strong`, `Very Strong`), especially `Strong` (`Indic + medium random suffix`) and `Weak` (`Indic + year/DOB/digits`).
   - Optionally include a **masked validation slice** (`val_masked`) alongside `val.csv` during hyperparameter selection in `train_final.py` so model selection optimizes *both* seen and unseen Indic Macro-F1 and UOR.
3. **Penalize Unsafe Overestimation Without Hurting `Strong` Recall:**
   - Tune `XGB_08_PARAMS` (`max_depth <= 12`, `n_estimators <= 60`, `min_child_weight`, `reg_lambda`) and optional class/sample weights on `val.csv` + `val_masked` to minimize:
     - `Weak → Strong/Very Strong` (UOR)
     - `Strong → Very Strong` confusion
     - `Strong → Weak` over-conservatism (OCR)
4. **Export & Regenerate Golden Tests:**
   ```bash
   python ml/train_final.py --force-aug
   python ml/export_model.py --force
   python ml/make_golden_tests.py
   node extension/sync_shared.js
   ```
   - **Phase C Gate:** `shared/model.json` is `< 3 MB`, `val.csv` Macro-F1 improves over the `v1.2` baseline, and `val_masked` Macro-F1 improves significantly with reduced UOR.

---

### Phase D — Fix Browser Extension Runtime Overhead (`extension/lib/analyze.js` + `extension/lib/features.js`)

**Goal:** Eliminate redundant `Map`/`Set` reconstruction on every keystroke and reduce lazy-load payload.

1. **Memoize Prepared Assets in `extension/lib/analyze.js`:**
   - Right after caching `assets.preparedModel` (lines 24–26), also cache the prepared feature lookups once on `assets`:
     ```js
     if (!assets.preparedLexicon) {
       assets.preparedLexicon = root.CrackFeatures.prepareLexicon(assets.lexicon);
     }
     if (!assets.preparedDictRanks) {
       assets.preparedDictRanks = root.CrackFeatures.prepareDictRanks(assets.dictRanks || {});
     }
     if (!assets.preparedIndicTrigrams) {
       assets.preparedIndicTrigrams = root.CrackFeatures.prepareIndicTrigrams(assets.indicTrigrams || {});
     }
     ```
   - Pass `assets.preparedLexicon`, `assets.preparedDictRanks`, and `assets.preparedIndicTrigrams` into `CrackFeatures.extract(...)`.
   - Benchmark before/after using `node reproducibility/js_latency_bench.js` to confirm per-password `analyze()` latency drops.
2. **Consolidate JS Parity Tests:**
   - Implement `tests/golden_parity.test.js` (currently an empty stub) to run the same assertions as `tests/js_model_parity_check.js` so `node tests/golden_parity.test.js` is a real verification gate.

---

### Phase E — Final Verification & One-Shot Frozen Evaluation

Run **all** gates in order after all edits are complete:

```bash
# 1. Sync shared assets to extension/data/
node extension/sync_shared.js

# 2. Leakage, frozen-split integrity, and Python/JS parity gates
pytest tests/test_no_leakage.py tests/test_frozen_split.py tests/test_golden_parity.py tests/test_features.py -v
node tests/js_features_parity_check.js
node tests/js_model_parity_check.js

# 3. One-shot frozen test evaluation across all 7 splits
python ml/evaluate.py

# 4. Offline global SHAP report & JS latency benchmark
python ml/explain.py --n-sample 3000 --seed 42
node reproducibility/js_latency_bench.js

# 5. Chrome Extension E2E (local + D14 live 5-site check)
# Verify unpacked extension/ in Chrome on extension/test_signup.html and 5 live signup pages (0 console errors, 0 network calls)
```

### Target Acceptance Criteria (vs. `v1.2` Baseline)
| Metric | `v1.2` Baseline | Target After Plan |
| :--- | :--- | :--- |
| `test_indic_heldout` (`v1`/`v2`/`v3`) Macro-F1 | `0.752–0.757` | **`>= 0.84`** |
| `test_indic_heldout` (`v1`/`v2`/`v3`) UOR (`Weak → S/VS`) | `9.60%–10.93%` | **`<= 3.5%`** |
| `test_indic_seen` OCR (`Strong/VS → Weak`) | `5.20%` | **`<= 2.5%`** |
| `test_general` / `test_general_v2` Macro-F1 | `0.9396` / `0.9274` | **`>= 0.939`** / **`>= 0.927`** (no regression) |
| `D4` & Passphrase OCR (`n=1,353` + `42` sanity) | `0.00%` | **`0.00%`** (0 rule downgrades) |
| Python ↔ JS Feature & Hybrid Parity | `0` mismatches | **`0` mismatches** (`<= 1e-6` float diff) |

---

## 3. Implementation & Validation Notes (Pre-Phase E Audit — Amendment A5)

> Original plan specifications and target acceptance criteria above are preserved verbatim. This section records actual deviations, regressions discovered on `data/processed/val.csv`, and applied fixes prior to Phase E one-shot evaluation.

- **Phase 0:** Preserved the frozen 70/30 lexicon split via `--preserve-from` / `--prev-full` (`26,351 → 26,996` total; `18,897` seen / `8,099` held-out) and rebuilt `train.csv` (`111,107`) / `val.csv` (`13,710`) via `--train-val-only` leaving all 7 frozen test CSVs untouched.
- **Phase A Phonetic Threshold Deviation:** Tightened the per-run phonetic discount trigger to `(mean_llr >= 0.45 or (mean_llr >= 0.25 and max_win_llr >= 0.9)) and cv_ratio >= 0.5` (looser literal thresholds triggered on `14.4%` of random lowercase strings). Measured false-discount rates: `6.60%` (fixed `len=10`), `9.15%` (`len=5..12`, affecting `13/2,000` ML and `9/2,000` Hybrid tiers), and `0.90%` (mixed `len=12`).
- **Phase B `v1.2.0` Regression Root Causes (Fixed in `rules.json v1.2.1`):**
  1. **`R04B_LEET_OR_NAME_SHORT_PATTERNED_TAIL` (`Weak`)** conflicted with Amendment A1 Policy Cap 3 (`Moderate` for leeted Indic repeated/chunked tails with `length > 11` and `>= 2` distinct digits), causing `40/41` `IND` `Moderate → Weak` rule downgrades (`IND` Hybrid F1 `0.9136 → 0.8712`) and matching alphabetic prefix chunks (`'anan'`, `'roro'`, `'vfvf'`). **Fix:** disabled (`enabled: false`).
  2. **`R02_KNOWN_TOKEN_SHORT_NUMERIC`** leaked `phonetic_ok` (`38/39` `GEN S/VS → Weak` hits) into non-phonetic `B1_indic` (substring match, `ind=[]`), `B2_common`, and `B3_dict` branches without `n_upper <= 1` or `n_symbol == 1` on the phonetic branch. **Fix:** added `whole_indic_token` / `whole_common_token` in `ml/hybrid.py` and `extension/lib/rules.js`, removed `B3_dict`, enforced `n_upper <= 1` and `n_symbol <= 1`, and required `n_symbol == 1` on `B4_phonetic` (`llr >= 0.75`, `max_win >= 1.1`, `cv >= 0.55`, `tdl <= 4`, `uncov < 48`).
  3. **`R05_DOB_LOW_RANDOM`** dropped `n_lower == 0` exception (`n_upper <= 1` now required).
- **Validated Impact (`data/processed/val.csv` `n=13,710`, `aug_val_cache.npz` `n_masked=3,099`, `sanity_benchmark.csv` `n=119`):**
  - `ALL` Hybrid F1: `0.9194 → 0.9289` (`OCR 2.31% → 1.86%`, `UOR 0.54%`)
  - `GEN` Hybrid F1: `0.9248 → 0.9324` (`OCR 2.08% → 1.54%`; `R02` rule-added `GEN S/VS → Weak: 22 → 0`, `GEN M → W: 65 → 9`)
  - `IND` Hybrid F1: `0.8712 → 0.9070` (`UOR 0.26%`, `OCR 2.89%`, vs. `v1.2` Hybrid `0.8582` / `0.86%` / `4.86%`)
  - `MASK` Hybrid F1: `0.8734 → 0.8998` (`UOR 1.70%`, `OCR 1.65%`)
  - Protected `sanity_benchmark.csv` `Strong/VS` downgrades: **`0`**
- **Remaining Trade-offs:**
  - `GEN` ML-only F1 on identical `val.csv` is `0.9377` vs. `v1.2` ML-only `0.9471` (`-0.0094`, `OCR 0.40% → 1.33%`), trading minor general-set conservatism (partly from `2x` token-dropout + Phase A phonetic discounting, including `R03` interaction on `6` pure-alpha foreign words) for `+0.0484` on `IND` ML-only (`0.8652 → 0.9136`).
  - Pure-rule `sanity_benchmark.csv` `Weak` misses rose `6 → 11` (leeted/multi-symbol cases like `M3kh@l@1234`, `P@ssw0rd!123`, `V1k@s@1999`, and `Vikram!7777777` capped at `Moderate` by `R04`).
  - `docs/11-model-improvement-plan.md` Phase E one-shot evaluation has **not** been run yet.
