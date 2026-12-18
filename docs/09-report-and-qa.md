# 09 — Final Report Outline & Judge Q&A

## 1. Final Report Outline (`reports/`)

1. **Title & Abstract** — Problem summary, hybrid local MV3 extension solution, headline UOR improvement, strict zero-transmission privacy.
2. **Introduction & Problem Statement** — Failures of naive character-class rules, `zxcvbn`'s English-centric regional blind spot (`Belagavi@2005`, `Namaskara@123`), and why neural models are too heavy/opaque for on-device extension inference.
3. **System Architecture** — Offline Python pipeline (`ml/`) vs. on-device MV3 JS pipeline (`extension/`) connected via `shared/*.json` contracts.
4. **Data, Two-Lexicon Scheme & Oracle Design** — Shortlisted datasets (dedupe before split), `data/lexicon_full.json` vs `shared/lexicon.json` (70/30 split + seed), Python `zxcvbn` oracle (`user_inputs=lexicon_full`), leak filter, counter-examples ("Indic word + long random suffix"), synthetic strong passwords.
5. **Feature Engineering & Model Selection** — Feature groups, LR / Decision Tree / Random Forest / XGBoost validation comparison under size caps (`max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf >= 20`, `< 3 MB`), winning model JSON export (`shared/model.json`), Python/JS `Math.fround()` parity & ~300 golden tests (`shared/golden_tests.json`).
6. **Hybrid Rules & Explainability** — Downgrade-only combination (`min(ML_tier, rule_cap)`), whole-token len >= 4 after leetspeak normalisation, offline global SHAP (`ml/explain.py`, 2–5k sample), on-device rule reasons + debounced feature-group ablation ("approximate influence").
7. **Chrome Extension (MV3) & Privacy** — Shadow DOM isolation, `MutationObserver`, `all_frames: true`, lazy loading, React/toggle support, 5-site + `extension/test_signup.html` acceptance matrix, zero network/storage/logging guarantees.
8. **Evaluation Results** — Unified table across Rule-Based, Plain `zxcvbn`, Winning ML, and Hybrid on General, Indic (Seen), Indic (Held-Out), and optional Frequency-Weak subsets; UOR, macro-F1, over-conservative rate, confusion matrices, latency (ms), model size (MB).
9. **Mandatory Disclosure: Synthetic Indic Test-Set Construction & Limitations** *(see Section 2 below)*.
10. **Conclusion & Future Work** — Summary of Phase 2 outcomes and safe post-project extensions.

---

## 2. Mandatory Section: Synthetic Indic Test-Set Construction & Limitations

> **Requirement:** Every final report and presentation deck MUST include these exact points transparently.

### How the Synthetic Indic Test Set Was Constructed
- **Templates (`ml/make_indic_testset.py`):** Composed systematically from transliterated Indian personal names, Indian cities, and common Kannada/Hindi words combined with common attacker patterns: years (`2005`, `1998`), short numeric suffixes (`123`, `007`), separator symbols (`@`, `_`, `!`), leetspeak substitutions (`@ -> a`, `0 -> o`, `3 -> e`, etc.), plus counter-examples ("Indic word + long random suffix") to verify non-over-conservative behaviour.
- **70/30 Token Split & Seed:** The full Indic lexicon (`data/lexicon_full.json`) was split using a fixed, recorded PRNG seed (`data/test_manifest.json`) into `shared/lexicon.json` (70% seen tokens visible to features/rules/model) and **30% held-out tokens** unseen by features, rules, and training/validation rows. Test cases are generated and reported separately for **seen-token** and **held-out-token** subsets.
- **Oracle Labelling:** Every test password is labelled by Python `zxcvbn` invoked with `user_inputs` containing `data/lexicon_full.json` (100% of Indic tokens), using standard `zxcvbn` guess-count thresholds (`Weak < 10^6`, `Moderate 10^6–10^8`, `Strong 10^8–10^10`, `Very Strong >= 10^10`).

### Honest Limitations to Disclose
1. **Synthetic & Author-Defined:** The Indic test set is generated from author-defined templates rather than harvested from a real regional breach corpus, so template diversity reflects anticipated user patterns rather than empirical breach distributions.
2. **Oracle-Derived Ground Truth:** Labels come from `zxcvbn` augmented with `data/lexicon_full.json`. Therefore, evaluation measures agreement with an **Indic-aware `zxcvbn` attacker model**, not actual offline GPU hash-cracking success rates (e.g., Hashcat/John rule attacks).
3. **Small Lexicon & Transliteration Spelling Variants:** A curated mini-project lexicon cannot cover every Indian language, regional slang, or romanized spelling variant (e.g., `namaskara` vs `namaskaara` vs `namaskar`).
4. **General Set Circularity Boundary:** Plain `zxcvbn` vs. our model on the General Test Set is circular because `zxcvbn` is the oracle there; accordingly, we report macro-F1/agreement only on the General set and make **no UOR-win claim** against `zxcvbn` on general non-Indic passwords.

---

## 3. Anticipated Judge Q&A (With Draft Answers)

### Q1: "Isn't evaluating against `zxcvbn` circular if `zxcvbn` generated your labels?"
- **Draft Answer:** "Good catch—that's exactly why we separate our evaluation into two regimes. On the **General Test Set**, we intentionally make **no UOR-win claim** against plain `zxcvbn`; we only report macro-F1/agreement to show our lightweight model matches `zxcvbn` well without using `zxcvbn` outputs as features. Where plain `zxcvbn` genuinely fails is **regional Indic vocabulary** (`Belagavi@2005`, `Namaskara@123`). Our ground-truth oracle augments `zxcvbn` with `data/lexicon_full.json` to represent an attacker who has an Indic dictionary, and we compare our model—which only sees 70% of that lexicon—against plain `zxcvbn` on both seen and **30% held-out** Indic tokens. We also disclose this oracle assumption explicitly in our report. Note that 4 of our 30 features use word lists derived from zxcvbn's own lists, and our independence study (docs/notes-independence.md) shows these account for most of the general-password gain, so general agreement partly reflects the shared dictionary."

### Q2: "How do you prevent data leakage between your Indic lexicon, rules, and test sets?"
- **Draft Answer:** "We enforce a strict two-lexicon separation and three safeguards: (1) `data/lexicon_full.json` is read *only* by `ml/build_dataset.py` and `ml/make_indic_testset.py`; `shared/lexicon.json` contains a seeded 70% split and the remaining 30% are held out from features, rules, and the extension. (2) A leak filter drops any train or validation password containing a held-out token (length >= 4 after lowercase and leetspeak normalisation), so general datasets like RockYou/SecLists don't leak Indian names like `ramesh123`. (3) An automated test suite (`tests/test_no_leakage.py`) checks before final evaluation that zero held-out tokens appear anywhere in `shared/`, feature code, or training rows, and our frozen test split hashes are saved in `data/test_manifest.json` on Day 1 evening and evaluated only once."

### Q3: "How can we trust that passwords never leave the browser?"
- **Draft Answer:** "Privacy is enforced architecturally (D8): the Manifest V3 extension makes **zero outbound network calls** (we even removed Have I Been Pwned k-anonymity lookups), never writes passwords to `chrome.storage`, `localStorage`, or `console.log`, and requires no extra `host_permissions` beyond the content script. `shared/model.json`, `shared/rules.json`, `shared/lexicon.json` (copied into `extension/data/`), and `zxcvbn` 4.4.x (`extension/vendor/`) are packaged locally inside the extension and loaded via `chrome.runtime.getURL`. You can verify this live in Chrome DevTools' Network tab while typing."

### Q4: "Why build a hybrid (rules + ML) instead of pure ML or pure rules?"
- **Draft Answer:** "Pure character-count rules are trivial to fool (`Password@123`), and even rich pattern rules miss subtle combinations of length, entropy, and character transitions across arbitrary passwords. Conversely, pure ML models occasionally miss sharp deterministic traps or overestimate an obvious pattern like an Indic city + birth year. Combining them with `final_tier = min(ML_tier, rule_cap)` gives us ML generalization on general and unseen tokens *plus* hard deterministic safety nets with plain-English explanations—while capping rules to whole tokens of length >= 4 and training on `Indic word + long random suffix` examples keeps our over-conservative rate low."

### Q5: "Why not run SHAP directly in the Chrome extension or use a neural model?"
- **Draft Answer:** "In a Manifest V3 content script, shipping a neural runtime (ONNX/WASM) or TreeSHAP solver adds heavy bundle weight, startup latency, and maintenance risk. Instead, we export our winning tree/linear model to pure JSON under 3 MB, compute global SHAP offline in Python (`ml/explain.py`) for feature validation and report figures, and provide fast on-device explanations using exact rule hits plus lightweight debounced (~100 ms) feature-group ablation—clearly labelled in the UI as approximate influence."

---

## 4. Final Phase 7 Results, SHAP Analysis & Chrome Extension Verification

### 4.1 System, Dataset & Model Summary (v1.2)
- **Indic Lexicon (`data/lexicon_full.json` vs `shared/lexicon.json`):** `26,351` `[a-z]{4,20}` tokens across 4 categories (`indian_names`: `13,630`, `indian_cities`: `1,506`, `kannada_words` Dravidian bucket: `5,758`, `hindi_words` Indo-Aryan bucket: `5,457`), split 70/30 (`seed=42`) into `18,446` seen + `7,905` held-out tokens (`710` `common_tokens`).
- **Datasets & Splits (`data/test_manifest.json` v2, Git baseline `3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3`):**
  - `train`: `90,747` | `val`: `11,399` | `test_general`: `12,088` | `test_freq_weak`: `2,000`
  - `test_indic_seen`: `3,000` (`750/tier`) | `test_indic_heldout`: `3,000` (`750/tier`) | `test_general_v2`: `18,725` | `test_indic_heldout_v2`: `3,000` | `test_indic_heldout_v3`: `3,000`
  - Fixed non-training `sanity_benchmark.csv`: `119` hand-curated examples (`0` exact/lowercase/leet overlap with all train/val/test CSVs).
- **Features & Exported Winning Model (`shared/model.json`):**
  - `38` IEEE-754 `float32` features across `13` contiguous groups (`v1.2`).
  - Winning model: `2x` token-dropout augmented XGBoost (`n_estimators=60`, `max_depth=10`, `learning_rate=0.15`, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`), exported at `1,156,694` bytes (`1.103 MB`, `0` val/2k-test flips, `max_prob_diff <= 2.29e-7`).
  - Hybrid rules (`shared/rules.json` v1.1.0): `7` downgrade-only rules with D4 `uncovered_bruteforce_bits` and multi-word passphrase guardrails; `436/436` Python-vs-JS hybrid parity (`0` mismatches, `311/311` golden parity via `node tests/js_model_parity_check.js`, `11,818/11,818` bit-equal `float32` features; note `tests/golden_parity.test.js` remains a 5-line comment stub).

### 4.2 Frozen Test Evaluation Results (One-Time Evaluation, ML-Only vs Hybrid)

Full metrics saved in `reports/frozen_eval_results.json` and `reports/frozen_eval_summary.md`:

| Split | `n` | Rule-Based F1 / UOR | Plain `zxcvbn` F1 / UOR | ML-Only F1 / Acc / UOR / OCR | **Hybrid F1 / Acc / UOR / OCR** |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `test_general` | `12,088` | `0.5308` / `18.99%` | `0.8175` / `27.39%` | `0.9433` / `95.91%` / `0.73%` / `0.93%` | **`0.9396`** / `95.66%` / `0.62%` / `1.03%` |
| `test_general_v2` | `18,725` | `0.5088` / `34.09%` | `0.7964` / `39.38%` | `0.9324` / `94.75%` / `1.26%` / `2.38%` | **`0.9274`** / `94.40%` / `1.11%` / `2.55%` |
| `test_freq_weak` | `2,000` | `96.95% Weak` / `0.15%` | `100.0% Weak` / `0.00%` | `99.10% Weak` / `0.30%` UOR | **`99.10% Weak`** / `0.30%` UOR |
| `test_indic_seen` | `3,000` | `0.3396` / `62.27%` | `0.2712` / `75.60%` | `0.8772` / `88.00%` / `1.33%` / `5.00%` | **`0.8724`** / `87.63%` / **`1.07%`** / `5.20%` |
| `test_indic_heldout` | `3,000` | `0.3221` / `63.87%` | `0.2358` / `77.73%` | `0.7547` / `77.23%` / `11.73%` / `1.53%` | **`0.7534`** / `77.30%` / **`10.67%`** / `1.53%` |
| `test_indic_heldout_v2` | `3,000` | `0.3235` / `67.20%` | `0.2491` / `78.40%` | `0.7564` / `77.27%` / `11.33%` / `1.53%` | **`0.7523`** / `77.07%` / **`10.93%`** / `1.53%` |
| `test_indic_heldout_v3` | `3,000` | `0.3073` / `66.93%` | `0.2350` / `79.60%` | `0.7589` / `77.40%` / `10.40%` / `1.60%` | **`0.7569`** / `77.43%` / **`9.60%`** / `1.60%` |

- **Held-out & Seen Indic Subgroup Analysis & Honest Weaknesses:**
  - On unseen held-out tokens (`test_indic_heldout`), Hybrid slashes UOR by `~7.3x` vs plain `zxcvbn` (`77.73% -> 10.67%`, or `80 / 750` missed `Weak` rows vs `88 / 750 = 11.73%` ML-Only) while maintaining `1.53%` OCR (`99.19%` acc / `0.81%` UOR on pure-alpha words, `99.22%` acc / `0.78%` UOR on DOB patterns, `0.00%` UOR on `word_year` and `word_leet_patterned_digits`). Similar UOR holds on frozen `test_indic_heldout_v2` (`10.93%`) and `test_indic_heldout_v3` (`9.60%`).
  - **Held-out Indic UOR (`10.67%` = `80 / 750` `Weak -> Strong/VS`) Failure Breakdown:** Unseen misses concentrate in three pattern families:
    - `two_token_combo`: `28 / 80` (all predicted `Very Strong`) — concatenating two unseen held-out words (optionally with camelCase/separators/digits, e.g. `AadalithaAvarodh`, `ArrahIlictronics_866`) causes sharp drops in `indic_coverage` / `dict_char_coverage` and inflates `est_log10_guesses`, bypassing both ML and token-membership rules.
    - `word_digits`: `28 / 80` (`21` `Strong`, `7` `Very Strong`) — short or unseen regional words with 1–4 non-year digits (e.g. `Arwal5618`, `Bangaon@7`, `Chalanachitragalalli.0`) yield `0.0` lexicon coverage, looking to XGBoost like random alphanumeric strings and not matching year/DOB/repeat rules.
    - `word_leet`: `21 / 80` (`14` `Strong`, `7` `Very Strong`) — leetspeak substitutions inside unseen tokens (e.g. `Da57ur-07`, `Grih@sthi`, `Jaggaiahpe7`) break exact lexicon matching while degrading character trigram log-likelihood.
    - Remaining tail (`3 / 80`): `1` `word_dob` (`anjai051195`), `1` `word_medium_suffix` (`kollamnhKHoLw`), `1` `word_only_or_cap` (`pramukhyateyannu`).
  - **Seen Indic OCR (`5.20%` = `78 / 1,500` `Strong/VS -> Weak`) Exact Breakdown (`test_indic_seen.csv`):** ML-Only accounts for `75 / 1,500` (`5.00%`: `71` `Strong -> Weak` + `4` `Very Strong -> Weak`), and Hybrid rules add `3` rule-downgraded `word_year` cases (`5.20%` = `74` `Strong -> Weak` + `4` `Very Strong -> Weak`). The **74 `Strong -> Weak`** rows break down into:
    - `two_token_combo`: `35 / 74` (`100%` ML-Only, `0` rule downgrades; e.g. `Avasaronnittinalli`, `Bandavaladatejpal`) — raw `zxcvbn` scored concatenated Indic words `3` (`Strong`), whereas `indic_coverage = 1.0`, `is_alpha_only = 1`, and `est_log10_guesses ~ 6.15` trigger conservative `Weak` predictions under A1-trained alpha patterns.
    - `word_year`: `23 / 74` (`20` predicted `Weak` directly by ML + `3` ML `Strong` downgraded to `Weak` by `R01`/`R02`, plus `2` additional `Very Strong -> Weak` ML-Only cases = `25` total `word_year` OCR errors; e.g. `Aswin1982@`, `kiounki1997#`, `Hosapete#1970#`) — raw `zxcvbn` scored these symbol-terminated word+year combinations `3` (`Strong`), whereas ML and rules `R01`/`R02` treat `[Indic stem][year][symbol]` as `Weak`.
    - `word_leet_patterned_digits`: `10 / 74` (`100%` ML `Weak` with `3` also matching `R03`/`R05`, `0` net flips; e.g. `1n1ppu_020202`, `rvindr@.999999`).
    - `word_leet`: `6 / 74` (`100%` ML-Only, `0` rule hits; e.g. `7hammamp4tt1@2004`, `7und1r4m2024`).
    - *(Remaining `4 / 78` `Very Strong -> Weak`: `word_year` `2`, `word_medium_suffix` `1` [`DheereXMquWAFD`], `two_token_combo` `1` [`dheemantaakat@2024`].)*
    - **100% Guardrail Preservation:** `0` rule downgrades and `0.00%` OCR occur across all `1,353` frozen `word_long_random_suffix` + `multiword_passphrase` cases and all `42` `Strong`/`Very Strong` sanity cases.

### 4.3 Global SHAP Explainability (`reports/shap_*.png`, `n=3,000` val sample)
- **Top features by global mean `|SHAP|`:** `length` (`1.0620`), `est_log10_guesses` (`0.5952`), `naive_entropy_bits` (`0.5615`), `shannon_entropy` (`0.4237`), `norm_word_plus_suffix` (`0.2746`), `is_alpha_only` (`0.2043`), `trailing_digit_len` (`0.1707`), `uncovered_bruteforce_bits` (`0.1199`), `n_symbol` (`0.1160`), `n_class_transitions` (`0.1004`).
- **Top feature groups:** `Length` (`1.6234`), `DictFrequency` (`0.8284`), `Structure` (`0.6505`), `Entropy` (`0.4237`), `CharClasses` (`0.3388`), `YearsSuffix` (`0.2676`), `IndicNameLikeness` (`0.1497`), `NumericPatterns` (`0.1189`).
- **Interpretation vs Real-World Strength:** SHAP measures how strongly each feature shifts the XGBoost model's class log-odds relative to `zxcvbn + A1` training labels; high SHAP attribution is an explanation of **model behavior**, **not** independent proof of resistance against real offline GPU cracking (e.g., Hashcat rule/mask attacks).

### 4.4 Chrome Extension E2E Verification (`reports/chrome_e2e_results.json`)
- Verified unpacked MV3 extension (`id=bfjookahaimjjcbgaiejcockjpoagjgp`) in real headless Google Chrome via CDP on `extension/test_signup.html` and `extension/popup.html` with `Network.emulateNetworkConditions(offline=true)`:
  - **Field detection:** Shadow DOM widget `.crackcheck-host` mounted on `#pw`, correctly skipped `#email` and confirmation field `#confirm`.
  - **Live classifications & rule downgrades:** `Mekhala` -> `Weak`, `Vidhyadeesh` -> `Weak`, `Rohit@2010` -> `Weak`, `@Rohit2010` -> `Weak` (rule downgrade verified with `"Model confidence: Not shown because a rule downgraded the prediction."`), `R0h1t@55558989` -> `Moderate`, `Vikram!7777777` -> `Weak`, `K@v1t@_123456` -> `Moderate`, `Mekhala_8xQ!4kZ9#mP2` -> `Very Strong` (`100.0%`), `mango.river.temple` -> `Very Strong` (`99.8%`).
  - **UI & privacy:** Empty input hides panel; clicking `#toggle` (`type="text"`) preserves live analysis; `0` external network requests and `0` console/runtime errors.
  - **Known E2E & Verification Scope Notes (Incomplete D14 Matrix):**
    - Automated Chrome E2E verified the local signup fixture (`extension/test_signup.html`) and popup (`extension/popup.html`) offline. The **D14 cross-site acceptance matrix (`docs/03-architecture.md` lines 161–165)** still lists `*Site 1 (TBD Day 1)*` through `*Site 5 (TBD Day 1)*` (`[ ] Pending`) and was **not completed** on external third-party signup websites.
    - `tests/golden_parity.test.js` is an unimplemented 5-line JSDoc header stub (`node tests/golden_parity.test.js` exits `0` with no assertions); the active 311-case Node parity gate is `tests/js_model_parity_check.js`.
    - Two tracked feature limitations remain recorded in `docs/10-retraining-and-accuracy-plan.md`: (1) non-ASCII Unicode passwords (`outside 0x20–0x7E`) are sanitized to `"?"` as out of domain, and (2) the `@Be` greedy-segmentation artifact (`abe` matching inside `Meena@Bengaluru#8xQ2!vP9`) remains recorded for post-v1.2 cleanup.
