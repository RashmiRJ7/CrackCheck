# 06 — Architecture & Project Decisions Log (ADR)

All decisions below (`D1`–`D17`) are **FROZEN** for the Phase 2 build. If a decision must be revisited, **append** an amendment at the bottom of this file with the reason, impacted files, and team consensus—never silently contradict an existing entry.

---

## Frozen Decisions (D1–D17)

### D1 — Ground-Truth Oracle & Baseline Separation
- **Decision:** Use one ground-truth oracle for **all** samples: Python `zxcvbn` called with `user_inputs` built from `data/lexicon_full.json` (100% of Indic tokens), representing password strength against an attacker who knows Indic vocabulary. Plain `zxcvbn` (no Indic `user_inputs`) is treated strictly as a **baseline** being compared against.
- **Rationale:** Plain `zxcvbn` labels would teach the ML model `zxcvbn`'s own Indic blind spot instead of fixing it. Using `zxcvbn(..., user_inputs=lexicon_full)` models a realistic informed attacker while keeping labels consistent and reproducible across general and Indic passwords.
- **Consequences:** All ground-truth labels come from a deterministic script (`ml/build_dataset.py`); report disclosures ([09-report-and-qa.md](09-report-and-qa.md)) must explicitly state that ground truth measures agreement with this informed `zxcvbn` oracle, not real-world GPU cracking experiments.

### D2 — Two-Lexicon Scheme (70/30 Seeded Split)
- **Decision:** Maintain two separate lexicon files:
  - `data/lexicon_full.json` (100% of Indic tokens): read **ONLY** by the offline labelling script (`ml/build_dataset.py`) and test-set generator (`ml/make_indic_testset.py`).
  - `shared/lexicon.json` (70% seeded subset): the **only** lexicon that feature code, deterministic rules, ML models, and the Chrome extension may access.
  - The remaining 30% are **held-out tokens**, hidden from everything except oracle labelling and the held-out test subset. Record the split seed in `data/test_manifest.json`.
- **Rationale:** If the model/rules saw 100% of tokens, evaluation could only measure dictionary memorization. Holding out 30% tests whether structural and character-pattern features generalize to unseen regional words.
- **Consequences:** Automated leakage tests (`tests/test_no_leakage.py`) must enforce that no held-out token appears in `shared/lexicon.json`, `shared/rules.json`, feature extractors, or extension assets.

### D3 — Leak Filter on Train & Validation Sets
- **Decision:** Drop from training and validation sets any password containing a held-out token (token length >= 4, after lowercase + leetspeak normalisation).
- **Rationale:** General password leak datasets (e.g., RockYou, SecLists) naturally contain common Indian names like `ramesh123`. Without filtering, a held-out token could leak into training rows and invalidate the held-out generalization test.
- **Consequences:** Slightly reduces train/val sample count around Indic names, documented transparently in dataset statistics.

### D4 — Class Balance & Counter-Examples ("Indic Word + Long Random Suffix")
- **Decision:** Include "Indic word + long random suffix" samples in training data (oracle-labelled, so they receive `Moderate` or `Strong`) alongside synthetic strong passwords (random strings and Diceware-style passphrases).
- **Rationale:** Without counter-examples, the ML model would learn a degenerate shortcut: *"any Indic word = Weak"*, causing an unacceptably high over-conservative rate on genuinely strong passphrases that happen to contain an Indic word.
- **Consequences:** Improves calibration and lowers over-conservative rate; synthetic strong passwords prevent minority-class collapse.

### D5 — Three-Part Test Set Structure & Non-Circular Claims
- **Decision:** Separate evaluation into three distinct test views:
  - **(a) General test set (oracle-labelled):** Report macro-F1 and per-class agreement only; **make NO UOR-win claim vs plain `zxcvbn` here**, because the oracle *is* `zxcvbn` (comparison on general non-Indic data would be circular).
  - **(b) Synthetic Indic test set (headline UOR):** Report metrics separately for **seen-token** (70%) and **held-out-token** (30%) subsets.
  - **(c) Optional "weak by frequency" subset:** Passwords ranking high in a frequency-ordered leak list as an independent real-world check, strictly excluded from training via the split.
- **Rationale:** Judges and reviewers immediately spot circular evaluation when a `zxcvbn`-labelled model claims superiority over `zxcvbn` on general English passwords. Separating general agreement from Indic blind-spot evaluation keeps claims scientifically honest.
- **Consequences:** Every results table must preserve separate columns/rows for General, Indic (Seen), Indic (Held-Out), and optional Frequency-Weak.

### D6 — Frozen Test Set Protocol & Automated Leakage Gate
- **Decision:** Commit the frozen test-set manifest and SHA256 file hashes in `data/test_manifest.json` on Day 1 evening. The evaluation script (`ml/evaluate.py` / `tests/test_frozen_split.py`) must verify the hash before running. Test sets are **never** used for training, hyperparameter tuning, or feature selection (tune on validation only). Final test evaluation runs **once** per reported model after the winning model is chosen and JS parity passes; any failures are reported honestly, never silently patched and re-run. Automated checks (`tests/test_no_leakage.py`) verify zero held-out token leakage.
- **Rationale:** Prevents test-set overfitting and p-hacking in a fast 3-day sprint.
- **Consequences:** Strict discipline: Member 3 cannot run final test evaluation until Day 2 afternoon parity gate passes.

### D7 — Pure Python Offline / Pure JSON + Vanilla JS Extension Architecture
- **Decision:** Use Python for offline data prep, training, SHAP, and evaluation; **JSON is the ONLY model export format**; use **plain JavaScript (no React)** for the Manifest V3 Chrome extension with local inference; use Streamlit (`ml/dashboard.py`) **only** for optional offline evaluation/visualization (never as the user-facing product).
- **Rationale:** Eliminates fragile runtime dependencies (ONNX/WASM/React build chains) in a 3-day project and guarantees inspectable, zero-dependency browser inference.
- **Consequences:** Model architectures are restricted to models easily serialized to and executed from JSON (linear weights + decision trees).

### D8 — Strict Local Privacy (No Network, No Storage, No Logging, No HIBP)
- **Decision:** Zero network calls, zero persistent or session storage of passwords, zero `console.log` of passwords, and no host permissions beyond what the content script requires. Have I Been Pwned (HIBP) lookup is **REMOVED**.
- **Rationale:** Password meters handle the user's most sensitive secret; any outbound request (even k-anonymity hashes) complicates privacy guarantees and adds offline failure modes during live judging.
- **Consequences:** Extension permissions remain minimal and auditable; live demo works even offline.

### D9 — Split Explainability (Offline SHAP + On-Device Rules & Ablation)
- **Decision:** Run SHAP **offline in Python only** (`ml/explain.py`, global plots for the report/dashboard using a 2–5k-row sample). In the Chrome extension (`extension/lib/analyze.js`), explain predictions via deterministic **rule-hit reasons** plus lightweight **feature-group ablation** (re-score with 1 of ~8–10 feature groups neutralised, debounced ~100 ms, explicitly labelled `"approximate influence"`). **Never claim SHAP runs in the extension.**
- **Rationale:** Computing exact TreeSHAP in vanilla JS inside a content script adds unnecessary complexity and latency, whereas grouped feature ablation gives intuitive, fast, honest local feedback.
- **Consequences:** `reasons[]` items carry `source: "rule" | "ablation"`, and UI copy clearly distinguishes exact rule matches from approximate feature-group influence.

### D10 — Downgrade-Only Hybrid Combination
- **Decision:** Compute `final_tier = min(ML_tier, rule_cap)`. Deterministic rules can **only downgrade** the ML tier, never upgrade it. Rules match **whole tokens** (length >= 4) after lowercase and leetspeak normalisation.
- **Rationale:** Rules catch unambiguous weak structures (e.g., `Belagavi@2005`) with 100% precision, while requiring whole tokens of length >= 4 avoids false downgrades when random strings accidentally contain short 2–3 character substrings. Never allowing rules to upgrade prevents a rule from accidentally promoting a weak password.
- **Consequences:** When a rule overrides the ML tier downward, `confidence` in `analyze(pw)` is set to `null` because the class probability no longer represents the final rule-capped decision.

### D11 — Candidate Models, Winner-Only Export & Size Caps
- **Decision:** Train and evaluate four model families: Logistic Regression, Decision Tree, Random Forest, and XGBoost. Export and implement in JS **only the single winning model**. If RF and XGBoost are close on validation metrics, prefer **RF** (simpler JSON export and JS traversal). Enforce model complexity/size caps: `max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf >= 20`, serialized JSON under **~3 MB**. Declare the winner by **Day 2 noon**.
- **Rationale:** Keeping one exported winner avoids maintaining 4 JS inference engines under a 3-day deadline while capping tree count/depth keeps extension load times and memory fast.
- **Consequences:** Member 4 implements only the winning model's inference format (`linear` vs `sklearn_trees` vs `xgb_trees`) in `extension/lib/model.js`.

### D12 — Python / JavaScript Parity & Golden-Test Gate
- **Decision:** Python (`ml/features.py`) and JS (`extension/lib/features.js`) must implement the identical feature specification:
  - Apply `Math.fround()` on every feature in JS (matching Python `float32` casting in sklearn/XGBoost).
  - Respect split operator differences: XGBoost uses `<` while scikit-learn trees use `<=`.
  - Entropy calculation tolerance <= `1e-6`.
  - Restrict input domain to printable ASCII with explicitly defined fallback behaviour for empty or non-ASCII characters.
  - Gate integration and final evaluation on **~300 golden tests** (`shared/golden_tests.json`: `password -> feature vector -> expected prediction`).
- **Rationale:** Subtle float64 vs float32 rounding or `<` vs `<=` boundary mismatches cause silent prediction divergence between offline Python metrics and the live Chrome extension.
- **Consequences:** No final test evaluation or release build proceeds until 100% of golden tests pass in JS (`tests/golden_parity.test.js`).

### D13 — `zxcvbn` Versions & Anti-Leakage Rule
- **Decision:** Use Python `zxcvbn` strictly for offline labelling and Python baseline evaluation, and the **original `zxcvbn` npm package (`4.4.x`)** bundled inside `extension/vendor/`—**NOT `zxcvbn-ts`**. `zxcvbn` outputs (scores, guesses, feedback) are **NEVER** used as ML input features.
- **Rationale:** `zxcvbn-ts` differs in dictionaries/scoring from Python `zxcvbn` 4.4.x semantics; using `zxcvbn` outputs as ML features would constitute direct label leakage against a `zxcvbn`-derived oracle.
- **Consequences:** `extension/vendor/` bundles `zxcvbn@4.4.x` offline; ML model operates solely on independent password + `shared/lexicon.json` features.

### D14 — Extension Scope & Cross-Website Compatibility
- **Decision:** Cross-website compatibility is the **primary** engineering goal. Render the meter inside a **Shadow DOM** overlay; use `MutationObserver` for dynamic DOMs; set `all_frames: true` for iframes; handle show-password toggles (`type="password"` -> `"text"`) and React-controlled inputs (`input` events); show the meter mainly on **new-password fields** (`autocomplete="new-password"` or confirm-password heuristics), not plain login forms; lazy-load `model.json`/`rules.json`/`lexicon.json` from `extension/data/` on the first password field.
  - **Acceptance bar:** Works on **5 named live websites + 1 local test signup page** (`extension/test_signup.html`). The local test page is strictly a **demo fallback**, not the product.
- **Rationale:** Real signup pages use Shadow-breaking global CSS, React synthetic events, dynamic modals, and iframes; showing the meter on login forms annoys users when typing existing passwords.
- **Consequences:** Member 4 prioritizes DOM resilience and lazy loading on Day 1–2; Member 1 tests 5 live sites on Day 3.

### D15 — Dataset Selection Protocol
- **Decision:** Final dataset mix is **not** hardcoded prior to Day 1; shortlist is: a SecLists top-1M frequency-ordered list, a RockYou random sample (local research only), and synthetic strong passwords. Target **~200–300k stratified sample**, deduplicate **before** splitting, and lock the final choice within **30 minutes** of the Day 1 alignment hour based on: ethics, size, tier diversity, and overlap after deduplication. Raw datasets are **never** committed.
- **Rationale:** Allows checking actual overlap and tier distribution before locking the corpus while preventing multi-hour data bikeshedding.
- **Consequences:** `.gitignore` strictly blocks `data/raw/*`, `data/processed/*`, and large `.txt`/`.csv` files under `data/`.

### D16 — `main`-Only Git Workflow
- **Decision:** Everyone commits directly to `main`; no per-member or feature branches (see [05-roles.md](05-roles.md)).
- **Rationale:** Over a 3-day sprint with clear file-level ownership per member, PR/branch overhead slows integration and creates stale divergence.
- **Consequences:** Members always `git pull --rebase` before pushing, make small frequent commits with standard prefixes, and never edit files they do not own without asking.

### D17 — Scope Freeze & Cut-Line
- **Decision:** Strict scope freeze: **NO** Markov/PCFG/extra neural models, **NO** ONNX/pkl, **NO** HIBP, **NO** React, **NO** new features beyond `docs/`.
  If behind schedule, cut strictly in this order:
  1. Optional Streamlit dashboard (`ml/dashboard.py`)
  2. On-device feature ablation
  3. Cross-site coverage reduced from 5 live sites to 3 live sites + local test page (`extension/test_signup.html`)
  4. Exporting/polishing non-winner models
  - **NEVER CUT:** Golden-test parity, frozen Indic test set, two-lexicon scheme.
- **Rationale:** Protects core scientific integrity and working end-to-end demo under a tight 3-day deadline.
- **Consequences:** Any proposed feature outside `docs/` is automatically rejected until post-Phase 2.

---

## Phase 1 Deck vs. Final Phase 2 Plan

This table reconciles earlier Phase 1 presentation slides with the frozen Phase 2 engineering plan:

| Topic | Phase 1 Deck (Superseded) | Final Phase 2 Plan (Authoritative) | Why Changed |
| :--- | :--- | :--- | :--- |
| **Product Delivery** | Client-side Streamlit web app | **Chrome Extension (Manifest V3, vanilla JS)**; Streamlit (`ml/dashboard.py`) is optional offline evaluation/visualization only | Judges and real users expect strength estimation directly on live signup forms, not in a standalone demo form. |
| **Model Serialization** | `.pkl` / ONNX export | **Pure JSON (`shared/model.json`) only** | Zero runtime dependencies in MV3, fast lazy-loading, inspectable, and trivial parity verification. |
| **On-Device Explainability** | SHAP computed on the user's device | **SHAP runs offline in Python only (`ml/explain.py`)**; extension uses **deterministic rule hits + lightweight feature-group ablation** ("approximate influence") | Full TreeSHAP in browser JS adds heavy dependencies and latency; grouped ablation + exact rules give fast, honest explanations. |
| **Breach Lookup** | Have I Been Pwned (HIBP) integration | **Removed completely** | Preserves strict zero-network-call privacy guarantee and offline demo reliability. |
| **Schedule** | Phase 1 six-week timeline | **3-day execution roadmap** (`Day 0`–`Day 3`, see [04-roadmap.md](04-roadmap.md)) | Phase 2 build window is ~3 days; tasks, gates, and cut-lines are scoped strictly to fit 3 days. |

---

## Amendments

### Amendment to D13 (Phase 3 — Cleaned Static Wordlists vs Forbidden `zxcvbn` Outputs)
- **Change:** `zxcvbn` **scoring outputs** (`score`, `guesses`, `feedback`) remain **strictly prohibited** as ML input features. However, `zxcvbn`'s static word frequency lists restricted to `[a-z]{3,}` and stripped of **100% of 30% held-out Indic tokens (`len >= 4`) by both exact and substring matching (lowercase and after `normalise_leet`: variant `A'-substr`, 807 entries removed, 81,118 kept, 0 held-out matches)** are permitted via `shared/dict_ranks.json`, alongside train-derived `shared/indic_trigrams.json`.
- **Rationale:** `M0` with the 24-feature spec hit a `0.8315` validation macro-F1 ceiling because 74.6% of its errors involved common English/name/password tokens missing from the 2,175-word `common_tokens` set. Stripping all held-out Indic tokens by exact and substring matching preserves a clean held-out Indic evaluation while unlocking rank and coverage signals in `DictFrequency`.
- **Required Circularity Disclosure:** *"While the ML model never consumes `zxcvbn` outputs (`score`, `guesses`, or `feedback`), its 4 dictionary-rank and segmentation features (`DictFrequency`) use a cleaned `[a-z]{3,}` rank lookup built from `zxcvbn`'s static frequency lists after removing every entry equal to or containing any held-out Indic token (`A'-substr`, 0 held-out tokens); gains on general non-Indic passwords therefore partially reflect shared dictionary coverage with the labelling oracle, whereas held-out Indic evaluation remains strictly disjoint."*

### Amendment to D17 (Phase 3 — 30-Feature Contract & Cleaned Feature Artifacts)
- **Change:** Expand the canonical feature vector from `24` features (`10` groups) to `30` features (`12` groups), adding `DictFrequency` (`dict_best_log10_rank`, `dict_char_coverage`, `est_log10_guesses`, `uncovered_bruteforce_bits`) and `IndicNameLikeness` (`indic_trigram_llr`, `longest_alpha_run_len`), backed by `shared/dict_ranks.json` (`505.9 KB` gz) and `shared/indic_trigrams.json` (`19.4 KB` gz). Model family (`XGB_08`), D11 complexity caps (`max_depth <= 12`, `n_estimators <= 60`), JSON-only export, and all non-feature scope boundaries remain frozen.
- **Consequences:** Feature cache, `ml/export_model.py`, `shared/model.json`, `shared/golden_tests.json`, and Python/JS parity suites expand to `30` features and `12` groups while retaining strict `Math.fround()` IEEE-754 float32 parity.

---

## Phase 4 Accuracy & Retraining Amendments (v2 Revision)

### Amendment A1 (Amending D1 — Policy-Capped Ground Truth Alongside `zxcvbn` Oracle)
- **Change:** Retain `zxcvbn(password, user_inputs=lexicon_full)` as the base guessability oracle in `ml/build_dataset.py`, **plus** deterministic labelling policy caps for unambiguous weak patterns that plain `zxcvbn` over-scores (e.g., `Mekhala`, `Vidhyadeesh`, `Rohit@2010`, `R0h1t@55558989`):
  - Single-token pure-alphabetic passwords (`n_digit == 0` and `n_symbol == 0`, no multi-word separator, `length <= 14`) -> cap at **`Weak`**.
  - Known `INDIC`, `COMMON`, or dictionary stem + optional separator + 4-digit year (`1900–2099`), DOB (`DDMMYYYY`/`YYYYMMDD`/`DDMMYY`), or short numeric suffix (`<= 4` digits) -> cap at **`Weak`**.
  - Leeted `INDIC`/name-like stem + separator + repeated, chunk-repeated, or low-diversity digits -> cap at **`Moderate`** (or **`Weak`** when `length <= 11` or the numeric tail is a pure repeat, sequence, year, or DOB).
- **Guardrail (D4 Protection):** Policy caps **must NOT** be overly broad. Passwords containing an Indic or dictionary word followed by a sufficiently long high-entropy random suffix (`>= 9` mixed random chars / high uncovered entropy) and genuine multi-word Diceware passphrases remain uncapped (`Strong` / `Very Strong`).
- **Consequences:** Training/validation ground truth distinguishes weak name-based patterns from genuinely strong passphrases; [docs/09-report-and-qa.md](09-report-and-qa.md) must disclose that labels combine the `lexicon_full`-informed `zxcvbn` oracle with deterministic weak-pattern policy caps.

### Amendment A2 (Amending D2 & D6 — Expanded Indic Lexicon & Git-History In-Place Revision)
- **Change:** Expand `data/lexicon_full.json` from `869` `[a-z]{4,}` tokens to a comprehensive Indian names, cities, and regional transliterated vocabulary, re-run the 70/30 seeded split (`shared/lexicon.json`), and regenerate `shared/dict_ranks.json`, `shared/indic_trigrams.json`, dataset splits, and frozen test sets **in place** in their existing file paths.
- **Git Baseline & Anti-Duplication Rule:** Do **not** create permanent duplicate `v1`/`v2` datasets or scripts. Use Git history as the authoritative baseline:
  - **Baseline Git Commit (`main`):** `3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3`
  - Prior evaluation outputs (`reproducibility/final_eval_results.json`, `reproducibility/frozen_results.json`, `reproducibility/rules_prototype/phase5_eval_results.json`) and prior test-set SHA256 hashes remain preserved and recoverable from this Git commit.
  - Record the new revision metadata, `git_baseline_commit`, and updated SHA256 hashes in `data/test_manifest.json`.
- **Consequences:** Preserves a clean flat repository layout while maintaining full scientific traceability and `tests/test_no_leakage.py` 0-held-out-leakage guarantees.

### Amendment A3 (Amending D17 — Candidate Feature Spec v1.2 Subject to Validation Ablation)
- **Change:** Define **Feature Spec v1.2** in [docs/08-contracts.md](08-contracts.md) as a **candidate specification** (`39` features across `13` groups), adding lexicon-aware rank/guess estimation, leet-aware `norm_word_plus_suffix`, and structural/numeric/phonetic signals (`is_alpha_only`, `alpha_stem_coverage`, `n_class_transitions`, `has_dob_pattern`, `digit_unique_ratio`, `max_chunk_repeat`, `indic_trigram_max_window_llr`, `pronounceability_cv_ratio`).
- **Validation Gate:** Every candidate fix and new feature **must** be validated through **ablation testing on `val.csv`** (macro-F1, UOR, OCR, and curated sanity checks). Any feature that does not improve or hurts validation performance will be pruned before locking the exported feature list in `shared/model.json`.
- **Consequences:** Prevents feature bloat while preserving strict IEEE-754 `float32` / `Math.fround()` Python/JS parity and `shared/golden_tests.json` verification.

### Amendment A4 (Confirming D10 & D11 — Downgrade-Only Hybrid Rules & JS/Python Contract)
- **Change:** Confirm `shared/rules.json` remains strictly **downgrade-only** (`final_tier = min(ML_tier, rule_cap)`, `confidence = null` on downgrade), avoids overly broad downgrades on D4 long-random-suffix counter-examples, and is evaluated identically by `ml/hybrid.py` and `extension/lib/rules.js` + `extension/lib/analyze.js` (using integer `ruleCapIndex` `0..3` and flat `{ source: "rule", text }` reasons). Model caps (`max_depth <= 12`, `n_estimators <= 60`, `shared/model.json < 3 MB`) remain unchanged.
- **Consequences:** Eliminates the JS `ruleCap` type mismatch and activates deterministic protection in both offline Python evaluation and the live Chrome extension.

### Amendment A5 (Post-`v1.2` Improvement Plan — Phase A Phonetic Discount & Phase B `rules.json` `v1.2.1` Revision)
- **Change:** Document implementation refinements and regression fixes made on `val.csv` before Phase E one-shot evaluation:
  - **Phase 0 (Frozen-split preservation):** `ml/split_lexicon.py` gained `--preserve-from` / `--prev-full` / `--force` so adding 645 curated tokens (`26,351 → 26,996`) preserved the exact existing 70/30 partition; `ml/build_dataset.py` gained `--train-val-only` so all 7 frozen test CSVs remained untouched.
  - **Phase A (DP segmentation + phonetic discount threshold deviation):** `ml/features.py` / `extension/lib/features.js` replaced greedy dictionary scanning with min-cost/max-coverage DP (`len <= 4` separator boundary guard) and per-run phonetic discounting using `(mean_llr >= 0.45 or (mean_llr >= 0.25 and max_win_llr >= 0.9)) and cv_ratio >= 0.5` (tightened from the plan's looser `max_win >= 0.5 or mean >= 0.4` because calibration showed `14.4%` random lowercase false discounts vs. `6.60%` fixed `len=10`, `9.15%` `len=5..12`, `0.90%` mixed; measured final tier impact on `len=5..12` random lowercase: `13/2,000` ML flips, `9/2,000` Hybrid flips, including `R03` interaction on pure-alpha foreign words).
  - **Phase B (`shared/rules.json` `v1.2.1` — `R02` decoupling & `R04B` disabled):**
    - `R04B_LEET_OR_NAME_SHORT_PATTERNED_TAIL` (`Weak`) was **disabled** because it directly contradicted Amendment A1 Policy Cap 3 (`Moderate` for leeted Indic repeated/chunked tails with `length > 11` and `>= 2` distinct digits), causing `40/41` `IND` `Moderate → Weak` downgrades (`IND` Hybrid F1 `-0.0352`) and firing on alphabetic prefix chunks (`'anan'`, `'roro'`, `'vfvf'`).
    - `R02_KNOWN_TOKEN_SHORT_NUMERIC` was fixed to add top-level `n_upper <= 1` and `n_symbol <= 1`, remove `B3_dict`, **decouple phonetic fallback from known-token branches** via derived whole-token keys (`whole_indic_token`, `whole_common_token` in `ml/hybrid.py` and `extension/lib/rules.js`), and require `n_symbol == 1` on the `B4_phonetic` branch (`llr >= 0.75`, `max_win_llr >= 1.1`, `cv >= 0.55`, `trailing_digit_len <= 4`, `uncov < 48`). Previously `38/39` `GEN` `S/VS → Weak` `R02` hits entered via `phonetic_ok` and leaked into `B1/B2/B3`.
    - `R05_DOB_LOW_RANDOM` tightened `n_upper <= 1` (removing the `n_lower == 0` exception that hit `SERU151208`).
- **Remaining Trade-offs (Honest Disclosure):**
  - On identical `data/processed/val.csv` (`n=13,710`), `2x` token-dropout + Phase A phonetic discounting lowers `GEN` ML-only Macro-F1 by `-0.0094` vs. `v1.2` (`0.9471 → 0.9377`, OCR `0.40% → 1.33%`) in exchange for `+0.0484` on `IND` ML-only (`0.8652 → 0.9136`, UOR `0.86% → 0.34%`, OCR `4.86% → 2.56%`).
  - `rules.json v1.2.1` restores `IND` Hybrid F1 (`0.8712 → 0.9070`, `UOR 0.26%`), `MASK` Hybrid F1 (`0.8734 → 0.8998`, `UOR 1.70%`), and `GEN` Hybrid F1 (`0.9248 → 0.9324`, `OCR 2.08% → 1.54%`; `R02` rule-added `GEN S/VS → Weak`: `22 → 0`, `GEN M → W`: `65 → 9`).
  - Pure-rule `sanity_benchmark.csv` `Weak` misses rose `6 → 11` (e.g., `M3kh@l@1234`, `P@ssw0rd!123`, `V1k@s@1999` with `n_symbol >= 2`, and `Vikram!7777777` capped at `Moderate` by `R04`), while protected `Strong/VS` downgrades remain `0`.

### Amendment A6 (Post-Phase-E `rules.json` `v1.2.2` — Long Pure-Alpha Known Indic Name Cap)
- **Change:** Added `R03B_PURE_ALPHA_KNOWN_LONG` (`max_tier: "Weak"`, `max_tier_id: 0`, `pattern_type: "pure_alpha_cap"`) to `shared/rules.json` (bumped `schema_version` to `"1.2.2"`) and synced to `extension/data/rules.json`:
  - Matches only `is_alpha_only == 1`, `is_multiword_passphrase == 0`, `alpha_segment_count == 1`, `length` between `15` and `20`, `n_upper <= 1`, `est_log10_guesses < 5.5`, `uncovered_bruteforce_bits < 10.0`, and `indic_coverage >= 0.85`.
  - No changes to `ml/features.py`, `ml/hybrid.py`, `extension/lib/rules.js`, `shared/model.json`, `shared/golden_tests.json`, or frozen test splits.
- **Rationale:** Fixes the post-Phase-E known issue where held-out long pure-alpha compound Indic names (e.g., `Lakshminarayana`, `len=15`, `indic_coverage=0.93`, `est_log10_guesses=4.82`, `uncovered_bruteforce_bits=4.7`) bypassed `R03_PURE_ALPHA_SHORT` (`length <= 14`) and were misclassified as `Strong` by XGBoost (due to `length` having `mean|SHAP|=1.0322` and `0` `Weak` `synthetic_indic` pure-alpha rows of length `15..20` in `train.csv`).
- **Validation (`val.csv` `n=13,710`, `sanity_benchmark.csv` `n=119`):**
  - Restricting to `indic_coverage >= 0.85` (excluding `dict_char_coverage`) avoided downgrading English/general multi-word concatenations (`harleyandtigger`, `vodkaandredbull`, `vironikakrasotka`), yielding **`0` regressions** on `val.csv` and **`0` protected `Strong/VS` downgrades** on `sanity_benchmark.csv`.
  - Newly caps `Lakshminarayana`, `Arunachaleshwara`, `Venkatasubramanian`, and `Sathyanarayanan` at `Weak`; leaves `Bhadrashreeoqrv`, `Dhaulakhandittbh`, and `correcthorsebatterystaple` untouched.
- **Disclosure:** Phase E's one-shot frozen test report (`reports/frozen_eval_summary.md`) was recorded under `rules.json v1.2.1` and was **not** re-run or tuned against.

### Amendment A7 (Post-Phase-E `rules.json` `v1.2.3` — No-Symbol Phonetic Branch in `R02`)
- **Change:** Added a dedicated no-symbol phonetic branch (`n_symbol == 0`, `norm_word_plus_suffix == 1`, `indic_trigram_llr >= 1.5`, `indic_trigram_max_window_llr >= 2.0`, `pronounceability_cv_ratio >= 0.5`, `trailing_digit_len <= 4`, `uncovered_bruteforce_bits < 36.0`, `est_log10_guesses < 7.5`) inside `R02_KNOWN_TOKEN_SHORT_NUMERIC` (`schema_version: "1.2.3"`) and synced to `extension/data/rules.json`. No changes to `ml/features.py`, `ml/hybrid.py`, `extension/lib/rules.js`, `shared/model.json`, `shared/golden_tests.json`, or frozen test splits.
- **Root Cause:** In `data/processed/train.csv` `synthetic_indic` (`word + 1..4 digits`, no symbol), `Capitalized` rows vastly outnumber `lowercase` rows (`503` vs `92` `Weak`), causing XGBoost to flip unseen lowercase Indic `name+12/123` passwords from `Weak` to `Strong`/`Very Strong` (`104/400` case inversions on a seeded held-out probe, e.g., `Tanushree12` `Weak` vs `tanushree12` `Strong`, `Srushti12` `Weak` vs `srushti12` `Strong`). `R02`'s existing phonetic branch (`B4`) required `n_symbol == 1.0`, leaving strictly weaker `n_symbol == 0` inputs uncapped.
- **Validation (`val.csv` `n=13,710`, `sanity_benchmark.csv` `n=119`, `400` held-out pairs):**
  - `ALL` Hybrid F1: `0.9289 → 0.9281` (`-0.0008`, `OCR 1.86% → 1.93%`); `GEN` F1: `0.9324 → 0.9314` (`new W=15, M=9, S/VS=5`); `IND` F1: `0.9070 → 0.9070` (`0` regressions); `sanity_benchmark.csv` protected `Strong/VS` downgrades: **`0`**.
  - On `400` held-out Indic `name+12/123` pairs: case inversions cut **`104 → 44`** (`-58%`) and lowercase `Weak` recall rose **`234 → 320 / 400`**.
  - Rejected alternative: runtime `lowercase <= TitleCase` monotonicity cap dropped `GEN` Hybrid F1 by `-0.0099` (`61` `GEN S/VS` downgrades, `+13 / -101` exact flips).
- **Remaining Limitation & Disclosure:** Some lower-LLR unseen lowercase examples (e.g., `namaskara12`, `mw=1.87 < 2.0`) remain in the `44/400` residual; permanently resolving the underlying case bias requires balancing `lowercase` vs `Capitalized` `synthetic_indic` rows in `ml/build_dataset.py` during a future retrain. Phase E's saved frozen report (`reports/frozen_eval_summary.md`) reflects `rules.json v1.2.1` and was not re-run.

### Amendment A8 (Post-Phase-E Retraining Cycle — `@` Word Boundaries, Trailing Symbol After Digits, College/Surname Lexicon & Case Balancing)
- **Changes (strictly Python/JS mirrored, frozen test splits untouched):**
  1. **Lexicon expansion (`data/lexicon_full.json`):** Added `+200` curated Indian college/institution tokens & regional surnames (incl. `gogte`, `rvce`, `bmsce`, `klsgogte`, `klsgit`, `visvesvaraya`; `46` English and `33` frozen-test substring collisions skipped → `27,196` total). Re-ran `ml/split_lexicon.py --preserve-from` (`19,037` seen / `8,159` held-out; `gogte`, `klsgogte`, `klsgit` randomly landed in held-out under `seed=42`, no cherry-picking).
  2. **`@`/`$` word-boundary fix:** `compute_norm_word_plus_suffix` (`ml/features.py` & `extension/lib/features.js`) preserves `@`/`$` as separators when flanked by `[a-z]` and `[A-Z]` (`lower@Upper`, e.g., `Godavari@AmberSky38`, `Channapatna@BlueFox81`), keeping leet (`P@ssword2025`, `Belagavi@2005`) intact. `compute_token_stats` (`ml/hybrid.py` & `extension/lib/rules.js`) splits on `([a-z])[@$]([A-Z])`.
  3. **Trailing single-symbol after `>= 2` digits:** `compute_trailing_random_len` (`ml/hybrid.py` & `extension/lib/rules.js`) and `apply_a1_policy_caps` Policy Cap 2 (`ml/build_dataset.py`) recognize one trailing punctuation char directly following a `>= 2`-digit run (`Belagavi2025!`, `Garden2025!`, `Kolhapur2025!`, `Sahyadri123!`, `RunFast2025!`).
  4. **Case balancing & hard negatives (`ml/build_dataset.py`):** Balanced `lowercase` vs `Capitalized` `synthetic_indic` patterns (`50/50`), added `word_short_digits`, `word_year` + trailing symbol, `len 15..18` compound pure-alpha Indic words, and TitleCase `word@WordDigits` D4 hard negatives. Rebuilt only `train.csv` (`108,258`) and `val.csv` (`13,379`) via `--train-val-only` (`44,813` frozen test passwords excluded).
  5. **Retrain & export:** Rebuilt `shared/dict_ranks.json` (`80,317`, `0` leaks) and `shared/indic_trigrams.json` (`19,037` Indic, `2,112` bg, `6,392` trigrams, `0` leaks), recached `features_cache.npz`, re-ran `ml/train_final.py --force-aug` (`2x`, `TUNE_02`: `n_estimators=60`, `max_depth=10`, `lr=0.15`, `mcw=10`, `reg_lambda=1.0`, `sw=uniform`, `joint=0.911981`), exported `shared/model.json` (`1,509,662` B = `1.440 MB`, `sha256: 844fb03af2e2...`), regenerated `shared/golden_tests.json` (`311` cases, `0` leaks), and synced `extension/data/`.
- **Verified Outcomes:**
  - `val.csv` (`n=13,379`): `ALL` ML F1 **`0.9364`** (`OCR=1.21%`), Hybrid F1 **`0.9302`** (`UOR=0.44%`, `OCR=1.64%`); `GEN` ML F1 **`0.9394`** (`OCR=0.87%`), Hybrid F1 **`0.9335`** (`UOR=0.41%`, `OCR=1.30%`); `IND` ML F1 **`0.9144`** (`OCR=2.32%`), Hybrid F1 **`0.9042`** (`UOR=0.52%`, `OCR=2.74%`).
  - `sanity_benchmark.csv` (`n=119`): **`0` protected `Strong/VS → Weak`**, **`0` `Weak` final misses**.
  - Parity & integrity: `69/69` pytest passed (all hashes verified, `0` leaks), `311/311` JS golden & model parity passed (`11,818/11,818` bit-equal, `max_prob_diff=2.987e-8`), `250/250` JS↔Python CSV parity (`0` mismatches).
  - External 250-case CSV audit: `192/250` (`190/247` ASCII-only, `96/97` ASCII `Weak` caught, `0` false `Weak` on `50/50` `Strong` rows; remaining `56` mismatches are `50` `Strong` rows with `zxcvbn >= 10^12` and `6` `Moderate` `9-char` rows with `zxcvbn = 10^9`, plus `1` `MyCoffee@8` and `1` sanitized Unicode `ಮೈಸೂರು@2024`).
- **Disclosure:** Phase E's saved one-shot frozen report (`reports/frozen_eval_summary.md`) reflects the pre-A8 baseline (`rules.json v1.2.1`) and was **not** re-run or tuned against. Held-out `gogte` remains outside `shared/lexicon.json` (`gogte12` and `gogte2005` predict `Moderate`; `Gogte12`, `gogte@123`, `Gogte@2005`, `rvce12`, and `bmsce12` predict `Weak`).
