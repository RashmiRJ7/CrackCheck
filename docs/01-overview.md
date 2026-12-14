# 01 — Project Overview & Glossary

## 1. Context

This is a 5th-semester B.E. CSE mini-project (2 credits, two-phase evaluation). Phase 1 (problem framing and solution presentation) is complete. Phase 2 is a ~3-day build of the complete working product, evaluated via live demo and technical defense to judges and the project mentor.

---

## 2. Problem Statement

Password strength meters shown on signup forms today fail users in three connected ways:

1. **Unsafe overestimation by rule-based meters:** Traditional meters only check surface character-class composition (e.g., length >= 8, has uppercase, lowercase, digit, symbol). Predictable passwords such as `Password@123`, `Belagavi@2005` (city + birth year), or `Namaskara@123` (Kannada greeting + common suffix) pass every character-class rule and are falsely rated **"Strong"**.
2. **Regional blind spots in statistical meters:** Modern statistical estimators such as `zxcvbn` improve dramatically over character-count rules by matching dictionaries, dates, keyboard walks, and common substitutions. However, `zxcvbn` ships primarily with English/US-centric dictionaries (names, cities, common words), so transliterated Indian names, Indian cities, and Kannada/Hindi words appear to `zxcvbn` as high-entropy random strings and are overestimated.
3. **Opacity and footprint of neural approaches:** Deep-learning password models (e.g., RNN/Transformer guessers) can learn regional patterns if trained on them, but they are heavy to ship inside a browser extension and act as black boxes that cannot tell the user *why* a password is weak.

**Core Gap:** Users receive inflated strength ratings, no actionable human-readable explanation, and weak protection against attackers who include regional/Indic wordlists in their cracking dictionaries.

---

## 3. Proposed Solution

We build a **hybrid, explainable password strength and guessability estimator** delivered as a **Chrome (Manifest V3) browser extension** that runs 100% locally on the user's device:

1. **Deterministic Rules (`shared/rules.json`):** Fast, transparent pattern checks (after lowercase and leetspeak normalisation, matching whole tokens of length >= 4) catch high-confidence weak structures (e.g., Indic word + year, keyboard walk, repeated patterns) and enforce an upper cap on the strength tier. Rules can **only downgrade** the ML prediction, never upgrade it.
2. **Lightweight ML Classifier (`shared/model.json`):** Trained offline in Python (`ml/train.py`) on structural, character-distribution, entropy, and safe Indic-lexicon features (`shared/lexicon.json`, 70% split), comparing Logistic Regression, Decision Tree, Random Forest, and XGBoost. Only the winning model is exported to pure JSON and executed in JavaScript inside the extension (`extension/lib/model.js`).
3. **Explainable Output + Live Comparison:** For each typed password, the extension (`extension/lib/analyze.js`) outputs:
   - Final **strength tier** and **guessability band**
   - **Confidence** (model class probability, or `null` when overridden downward by a rule)
   - **Human-readable reasons** (triggered rules + approximate feature-group ablation impacts)
   - A live **side-by-side comparison with `zxcvbn` (`4.4.x`)** so users and judges can immediately see where plain `zxcvbn` overestimates regional passwords
4. **Local-First Privacy:** Zero network calls, zero password storage, zero console logging of passwords, and no Have I Been Pwned (HIBP) lookups.

---

## 4. Strength Classes (Guessability Tiers)

Strength tiers map directly to `zxcvbn` guess-count thresholds:

| Tier | Guessability Band (`guesses`) | `zxcvbn` Score | Meaning |
| :--- | :--- | :--- | :--- |
| **Weak** | `< 10^6` | `0` or `1` | Easily cracked by basic dictionary, rule, or fast-hash attacks. |
| **Moderate** | `10^6` to `< 10^8` | `2` | Offers limited resistance against targeted/GPU attacks. |
| **Strong** | `10^8` to `< 10^10` | `3` | Resists most practical online and moderate offline attacks. |
| **Very Strong** | `>= 10^10` | `4` | High resistance even against strong offline cracking rigs. |

---

## 5. Headline Metric

Verbatim from the Phase 1 deck:

$$\text{Unsafe Overestimation Rate (UOR)} = \frac{\text{Weak passwords rated Strong}}{\text{Total genuine Weak passwords}} \times 100\%$$

> **Clarification to confirm in Day 1 alignment hour:**
> - **"rated Strong"** = predicted tier is `Strong` or `Very Strong`.
> - **"genuine Weak"** = ground-truth label is `Weak` under the ground-truth oracle (see [D1 in 06-decisions.md](06-decisions.md)).
> - **Status:** *Confirm this operationalization in the Day 1 alignment hour and lock it before writing evaluation code.*

Secondary metrics (see [07-data-and-evaluation.md](07-data-and-evaluation.md)): macro F1, per-class precision/recall, confusion matrix, over-conservative rate (`Strong` / `Very Strong` passwords rated `Weak`), client-side inference latency (ms), and serialized model JSON size.

---

## 6. Glossary

| Term | Definition |
| :--- | :--- |
| **Guessability** | Estimated number of guesses an informed attacker needs to crack a password (expressed as a tier and guess-count band), rather than a naive character-type checklist score. |
| **Unsafe Overestimation Rate (UOR)** | Percentage of genuinely `Weak` passwords (per the oracle) that a meter wrongly classifies as `Strong` or `Very Strong`. Lower is better; this is our headline safety metric. |
| **Over-Conservative Rate** | Percentage of genuinely `Strong` or `Very Strong` passwords (per the oracle) that a meter wrongly classifies as `Weak`. Guards against "rate everything Weak" cheats. |
| **Ground-Truth Oracle** | Python `zxcvbn` invoked with `user_inputs` populated from `data/lexicon_full.json` (100% of Indic tokens). Represents password strength against an attacker who knows Indic vocabulary (see D1). |
| **Plain `zxcvbn` Baseline** | `zxcvbn` invoked *without* Indic `user_inputs`. Used as a baseline to demonstrate the regional blind spot—never used for training labels or as an ML feature. |
| **Full Lexicon (`data/lexicon_full.json`)** | 100% of collected transliterated Indian names, cities, and Kannada/Hindi words. Read **only** by the offline labelling and synthetic test-generation scripts (`ml/build_dataset.py`, `ml/make_indic_testset.py`). |
| **Shared Lexicon (`shared/lexicon.json`)** | A seeded 70% subset of `data/lexicon_full.json`. The **only** Indic lexicon that feature extractors, rules, models, and the Chrome extension are allowed to see. |
| **Held-Out Tokens** | The remaining 30% of `data/lexicon_full.json` excluded from `shared/lexicon.json`. Used only by the oracle labeller and the held-out Indic test subset to prove generalization beyond memorized words. |
| **Leak Filter** | Preprocessing step in `ml/build_dataset.py` that removes any train/validation password containing a held-out token (length >= 4 after lowercase + leetspeak normalisation) so the model cannot memorize held-out tokens from general leak datasets. |
| **Leetspeak Normalisation** | Deterministic character substitution (e.g., `@ -> a`, `0 -> o`, `1 -> i/l`, `3 -> e`, `$ -> s`, `5 -> s`, `7 -> t` — exact map locked on Day 1) applied before token matching so `N@m@sk@r@123` is recognised as containing `namaskara`. |
| **Hybrid Estimator** | Combined decision rule `final_tier = min(ML_tier, rule_cap)`: deterministic rules can downgrade an overly optimistic ML prediction, never upgrade a weak one. |
| **Feature-Group Ablation** | Lightweight on-device explanation method in `extension/lib/analyze.js`: re-score the password with one feature group (~8–10 groups) neutralised and rank groups by how much their removal changes the prediction. Labelled "approximate influence" in UI (SHAP runs offline only). |
| **Golden Tests (`shared/golden_tests.json`)** | ~300 fixed test passwords paired with their exact expected feature vectors and model predictions. Passing all golden tests in both Python (`tests/test_golden_parity.py`) and JavaScript (`tests/golden_parity.test.js`) is the mandatory parity gate. |
| **Cut-Line** | Pre-agreed priority order for dropping non-essential deliverables if the team runs behind schedule (see D17 and [04-roadmap.md](04-roadmap.md)). |
