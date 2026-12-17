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
