> **SUPERSEDED:** This file documents the Phase 1–2 24-feature model (val macro-F1 0.8315). The shipped model is the 30-feature model described in docs/notes-member2-final.md and docs/notes-independence.md. Do not quote numbers from this file in the final report.

# Member 2 Report Notes — Features, Model Selection, Parity, Latency & Frozen ML Evaluation

> **Disclosures:** All ground-truth labels (`Weak`, `Moderate`, `Strong`, `Very Strong`) come from the offline `zxcvbn` oracle augmented with `data/lexicon_full.json` (100% Indic lexicon), measuring agreement with an Indic-aware `zxcvbn` attacker model rather than real-world GPU cracking experiments. Both `test_indic_seen.csv` and `test_indic_heldout.csv` are **synthetic** template-generated test sets. This document reports **ML-only** (`shared/model.json`, `XGB_08`) performance; deterministic hybrid rules (`shared/rules.json`) are currently a placeholder stub being built by Member 3.

---

## 1. Methodology Summary (10 Lines)

1. We sampled ~200k passwords across `seclists_top1m`, `rockyou_sample`, `seclists_common_10k`, `synthetic_strong`, and `synthetic_indic_counterexamples`, deduplicating exact strings before splitting.
2. Every row was oracle-labelled via Python `zxcvbn(..., user_inputs=lexicon_full)` (`869` Indic tokens) and stratified into `train` (`144,750`), `val` (`18,049`), `test_general` (`18,818`), and `test_freq_weak` (`2,000`).
3. Using a seeded `70/30` lexicon split (`seed=42`: `608` seen tokens in `shared/lexicon.json`, `261` held-out tokens), the D3 leak filter dropped `5,793` train and `769` val rows containing held-out tokens (`len >= 4` after `normalise_leet`).
4. `common_tokens` (`2,175` tokens) was extracted strictly from the `85,893` leak-filtered real-leak `train` rows at `min_doc_freq >= 3` with zero held-out tokens.
5. Independent balanced synthetic Indic test sets (`test_indic_seen.csv` and `test_indic_heldout.csv`, `n=3,000` each, `750` per tier) were generated disjointly and frozen alongside `test_general` and `test_freq_weak` via SHA256 hashes in `data/test_manifest.json`.
6. Automated gate tests (`tests/test_no_leakage.py` and `tests/test_frozen_split.py`) enforce zero held-out leakage and exact SHA256 integrity across all frozen splits.
7. Using `24` pure-ASCII `float32` features (`10` groups, `1 -> i` finalized in `LEET_MAP`, no feature tweak after Step F analysis), we tuned `49` configs across LR, DT, RF, and XGBoost on `val.csv` only under the `< 3 MB` / `max_depth <= 12` / `n_estimators <= 60` budget.
8. `XGB_08` (`val macro-F1 = 0.8315`, `std = 0.0005` across 5 seeds) beat `RF_05` (`0.8194`) by `+1.21` macro-F1 overall (`+4.06` macro-F1 and `3.92%` vs `23.53%` `Weak->Strong/VS` UOR on `val` `synthetic_indic`), exceeding D11's `~1`-point tie-break band.
9. We exported `XGB_08` from `model.save_model(format="json")` with exact `float32` (9 significant digits) thresholds/leaves, `tree_info`, and 4-element `base_score` into `shared/model.json` (`1,298,199` bytes / `1.238 MB`), avoiding 6-decimal rounding (which flipped `16` val predictions) and `get_dump` precision drift.
10. Python (`ml/features.py` + `tests/test_golden_parity.py`) and JS (`extension/lib/features.js` + `extension/lib/model.js` + `tests/js_model_parity_check.js`) passed `300/300` golden tests (`7,200/7,200` bit-equal `float32` features, `max_prob_diff = 2.974e-8`, `0` tier mismatches) and `18,049/18,049` (`0` flips) on full `val` before running the single frozen-test evaluation.

---

## 2. Final Measurement Tables

### 2.1 Model Size & JS Client Latency (`Node v24.22.1`, `1,000` warm-up + `10,000` timed `val` passwords)

- Timed length distribution (`n=10,000`): `min=3`, `p50=9`, `p95=27`, `max=46` (`1–7`: `2,774`, `8–12`: `3,714`, `13–20`: `2,132`, `21+`: `1,380`).
- **Note:** Browser (Chrome V8 content-script) timings can differ from Node due to message/DOM overhead.

| Metric | Value / Mean | p50 | p95 | p99 | Doc Budget |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `shared/model.json` raw size | `1,298,199 B` (`1.238 MB`) | — | — | — | `< 3.0 MB` (`3,000,000 B`) |
| `shared/model.json` gzip size | `346,650 B` (`338.5 KB`) | — | — | — | — |
| `JSON.parse` (5 runs) | `17.390 ms` (cold) | `17.390 ms` | — | — | Lazy-loaded once |
| `prepareModel` (5 runs) | `5.661 ms` (cold) | `4.436 ms` | — | — | Lazy-loaded once |
| `CrackFeatures.extract` | `0.0391 ms` | `0.0184 ms` | `0.0956 ms` | `0.1475 ms` | — |
| `CrackModel.predict` | `0.0565 ms` | `0.0374 ms` | `0.0772 ms` | `0.1431 ms` | — |
| **Combined (`extract + predict`)** | **`0.0956 ms`** | **`0.0716 ms`** | **`0.1434 ms`** | **`0.2781 ms`** | **`< 10 ms`** |
| **10-group ablation pass (`n=2,000`)** | **`0.3628 ms`** | **`0.3157 ms`** | **`0.7520 ms`** | **`1.0936 ms`** | **`~100 ms` debounce** |

### 2.2 Short On-Device Ablation (`val` `n=5,000`, `seed=42`, baseline macro-F1 = `0.8316`)

| Group | Macro-F1 Drop | Tier Changed | Moved Lower |
| :--- | ---: | ---: | ---: |
| `Length` | +0.6056 | 71.82% | 39.78% |
| `CommonTokens` | +0.0507 | 9.44% | 0.02% |
| `YearsSuffix` | +0.0495 | 7.98% | 1.28% |
| `Structure` | +0.0141 | 3.04% | 0.12% |
| `IndicLexicon` | +0.0114 | 1.38% | 0.00% |
| `CharClasses` | +0.0098 | 5.22% | 1.86% |
| `RepeatsSequences` | +0.0071 | 2.48% | 0.84% |
| `KeyboardWalk` | +0.0046 | 1.32% | 0.82% |
| `Entropy` | +0.0004 | 1.58% | 0.44% |
| `Leetspeak` | -0.0003 | 0.02% | 0.00% |

- **Sanity check on hand-picked examples (not validation) — 10/10 matched human expectation by max `|ΔE[tier]|`:** `password123` -> `CommonTokens`, `Th3Qu1ck!Brown` -> `Length`, `rahul1990` -> `YearsSuffix`, `qwertyuiop` -> `CommonTokens`, `k1ller2020` -> `CommonTokens`, `Xk9#mP2$vL7@` -> `Length`, `Belagavi@2005` -> `IndicLexicon`, `Namaskara@123` -> `IndicLexicon`, `aaaaaaaaaa` -> `RepeatsSequences`, `iloveyou!` -> `CommonTokens`.

### 2.3 Validation Model Selection & 5-Seed Stability (`val.csv`, `n=18,049`)

| Model | Val F1 (`seed=42`) | Val Acc | Val UOR | Val OCR | `synthetic_indic` F1 / UOR | 5-Seed F1 (`mean ± std`) | JSON MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LR_09` | 0.7883 | 0.8255 | 3.78% | 0.23% | 0.6694 / 11.76% | — | 0.002 |
| `DT_11` | 0.8151 | 0.8481 | 4.87% | 0.34% | 0.7396 / 23.53% | — | 0.021 |
| `RF_05` | 0.8194 | 0.8501 | 5.06% | 0.24% | 0.8017 / 23.53% | `0.8191 ± 0.0007` | 1.323 |
| **`XGB_08` (winner)** | **0.8315** | **0.8613** | **4.24%** | **0.31%** | **0.8423 / 3.92%** | **`0.8313 ± 0.0005`** | **1.238 (exported)** |

### 2.4 Frozen Test Set Results (ML-Only `XGB_08`, Single Evaluation)

| Test Set | `n` | Macro-F1 | Accuracy | UOR (`Weak->S/VS`) | OCR (`S/VS->Weak`) | Overestimate | Underestimate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_general` | 18,818 | 0.8303 | 0.8618 | 4.01% | 0.23% | 10.40% | 3.41% |
| `test_freq_weak` | 2,000 | —* | 0.8465 | 1.65% | N/A | 15.35% | 0.00% |
| `test_indic_seen` | 3,000 | 0.7640 | 0.7677 | 1.87% | 1.20% | 18.07% | 5.17% |
| `test_indic_heldout` | 3,000 | 0.5121 | 0.5333 | 26.00% | 0.07% | 46.13% | 0.53% |

*\*`test_freq_weak` contains only `Weak` rows (`n=2,000`, `100% Weak`), so 4-class macro-F1 is omitted; `XGB_08` predicted **84.65% `Weak`** (`1,693`), **13.70% `Moderate`** (`274`), and **1.65% `Strong`/`Very Strong`** (`UOR`: `27` `Strong` + `6` `Very Strong`).*

### 2.5 Frozen Test Model Comparison *(Majority / `LR_09` / `RF_05` reported, not used for selection)*

| Test Set | Model | Macro-F1 | Accuracy | UOR | OCR | Overestimate | Underestimate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_general` | Majority (`Very Strong`) | 0.1328 | 0.3618 | 100.00% | 0.00% | 63.82% | 0.00% |
| `test_general` | `LR_09` | 0.7880 | 0.8261 | 3.60% | 0.17% | 10.40% | 6.98% |
| `test_general` | `RF_05` | 0.8173 | 0.8513 | 4.68% | 0.21% | 11.29% | 3.58% |
| `test_general` | **`XGB_08` (winner)** | **0.8303** | **0.8618** | **4.01%** | **0.23%** | **10.40%** | **3.41%** |
| `test_freq_weak` | Majority (`Very Strong`) | — | 0.0000 | 100.00% | N/A | 100.00% | 0.00% |
| `test_freq_weak` | `LR_09` | — | 0.8590 | 1.20% | N/A | 14.10% | 0.00% |
| `test_freq_weak` | `RF_05` | — | 0.8370 | 1.85% | N/A | 16.30% | 0.00% |
| `test_freq_weak` | **`XGB_08` (winner)** | — | **0.8465** | **1.65%** | N/A | **15.35%** | **0.00%** |
| `test_indic_seen` | Majority (`Very Strong`) | 0.1000 | 0.2500 | 100.00% | 0.00% | 75.00% | 0.00% |
| `test_indic_seen` | `LR_09` | 0.7752 | 0.7790 | 1.47% | 0.20% | 19.00% | 3.10% |
| `test_indic_seen` | `RF_05` | 0.6485 | 0.6557 | 13.60% | 0.00% | 33.47% | 0.97% |
| `test_indic_seen` | **`XGB_08` (winner)** | **0.7640** | **0.7677** | **1.87%** | **1.20%** | **18.07%** | **5.17%** |
| `test_indic_heldout` | Majority (`Very Strong`) | 0.1000 | 0.2500 | 100.00% | 0.00% | 75.00% | 0.00% |
| `test_indic_heldout` | `LR_09` | 0.5174 | 0.5443 | 26.40% | 0.00% | 45.13% | 0.43% |
| `test_indic_heldout` | `RF_05` | 0.4827 | 0.5060 | 28.27% | 0.00% | 49.03% | 0.37% |
| `test_indic_heldout` | **`XGB_08` (winner)** | **0.5121** | **0.5333** | **26.00%** | **0.07%** | **46.13%** | **0.53%** |

*(On `test_freq_weak`, prediction shares `[Weak / Moderate / Strong+VS (UOR)]` are: `LR_09` `85.90% / 12.90% / 1.20%`, `XGB_08` `84.65% / 13.70% / 1.65%`, `RF_05` `83.70% / 14.45% / 1.85%`, `Majority` `0.00% / 0.00% / 100.00%`.)*

> **Selection Integrity Note:** `LR_09` scores slightly higher than `XGB_08` on the Indic sets (`test_indic_seen` macro-F1 `0.7752` vs `0.7640`; `test_indic_heldout` `0.5174` vs `0.5121`); the winning model (`XGB_08`) was selected strictly on validation (`val` macro-F1 `0.8315` vs `0.7883`; `val` `synthetic_indic` `0.8423` vs `0.6694`) before any frozen test file was opened, and was **not** changed afterwards.

---

## 3. Held-out Indic Generalisation (ML-Only)

- **Seen vs. Held-out Gap (`XGB_08`):** Moving from `test_indic_seen` (`n=3,000`) to `test_indic_heldout` (`n=3,000`), macro-F1 drops **`0.2519`** (`0.7640 -> 0.5121`), accuracy drops **`23.43 pp`** (`76.77% -> 53.33%`), and UOR (`Weak -> Strong/Very Strong`) jumps **`+24.13 pp`** (`1.87% -> 26.00%`, i.e., `195 / 750` genuine `Weak` rows predicted `Strong` or `Very Strong`).
- **Per-Pattern-Family Recall & UOR (`XGB_08`, ML-only):**
  *(Macro-F1 per family is omitted because several families only span 1–3 of the 4 tiers; overall family recall = accuracy on that family.)*

| Pattern Family | Tiers Present | Seen (`n`) | Seen Recall | Seen UOR | Held-out (`n`) | Held-out Recall | Held-out UOR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `two_token_combo` | All 4 tiers | 310 | 55.81% | 9.52% | 354 | 53.95% | **65.62%** |
| `word_year` | 3 tiers (`Weak`/`Mod`/`Strong`) | 511 | 69.08% | 1.79% | 532 | 35.53% | **50.00%** |
| `word_digits` | 3 tiers (`Weak`/`Mod`/`Strong`) | 601 | 79.37% | 2.33% | 566 | 23.67% | **39.60%** |
| `word_leet` | All 4 tiers | 531 | 81.17% | 1.69% | 523 | 55.83% | 15.61% |
| `word_only_or_cap` | **1 tier only** (`Weak`) | 221 | 99.10% | 0.90% | 175 | 84.57% | 5.71% |
| `word_medium_suffix` | 3 tiers (0 `Weak`: `Mod`/`Strong`/`VS`) | 458 | 61.57% | N/A | 483 | 57.76% | N/A |
| `word_long_random_suffix` | **1 tier only** (`Very Strong`) | 368 | 100.00% | N/A | 367 | 100.00% | N/A |

- **Why this happens (likely explanation, not separately tested):** By design (D2/D3), the 30% held-out Indic tokens never appear in `shared/lexicon.json` or `train`/`val`, so `has_indic_token` is `0` for every held-out row. Without a lexicon hit, ML-only relies on length and character-class features: short bare words (`word_only_or_cap`, `5.71%` UOR) are still caught as `Weak`, whereas longer mixed-class structures (`two_token_combo` `65.62%`, `word_year` `50.00%`, `word_digits` `39.60%`) resemble arbitrary passphrases/random strings to an ML classifier alone. Meanwhile, `word_long_random_suffix` retains `100.00%` recall (`0.00%` overestimate, `0.00%` OCR), confirming no "Indic word = Weak" shortcut.
- **ML-Only vs. Post-Hoc Hybrid Rules:** All numbers in this document are **ML-only** (`shared/model.json` alone); `shared/rules.json` is currently a placeholder stub and the deterministic hybrid rules are **being built by Member 3**. Any future hybrid-rule results will be reported separately and **explicitly labelled post-hoc** (designed after observing these ML-only held-out failure modes).

---

## 4. Limitations

1. **Synthetic Indic Test Data:** `test_indic_seen.csv` and `test_indic_heldout.csv` (`3,000` rows each) are constructed from 7 author-defined templates rather than a real Indian breach corpus, and our `869`-token lexicon cannot capture all regional languages or spelling variants.
2. **Validation Proxy vs. Frozen Seen Test Generator Mismatch:** The `val` `synthetic_indic` proxy (`XGB_08` macro-F1 `0.8423`) was easier than the frozen `test_indic_seen` (`0.7640`), because it came from a different generator (`data/raw/synthetic_indic_counterexamples.csv` vs. `ml/make_indic_testset.py`'s 7 balanced pattern families).
3. **Oracle Label Circularity Boundary:** Ground truth comes from `zxcvbn(..., user_inputs=lexicon_full)`, not real GPU cracking logs. On `test_general` (`macro-F1 = 0.8303`), we make no UOR-win claim against plain `zxcvbn` because `zxcvbn` generated the labels.
4. **Real-Leak Dictionary Coverage & Vocabulary Gaps:** Because `common_tokens` is capped to `2,175` `[a-z]{4,}` tokens (`min_doc_freq >= 3`) from `85,893` deduplicated train rows, `test_freq_weak` still sees `13.70%` `Weak -> Moderate` and `1.65%` `Weak -> Strong/VS` overestimates (`1,231` `Weak -> Moderate+` errors in `val` were mostly 7–10 char unmatched words/digits).
5. **Held-Out Indic Generalization Gap (ML-Only):** On `test_indic_heldout`, ML-only UOR rises from `1.87%` (seen) to `26.00%` (held-out), driven by `two_token_combo` (`65.62%`), `word_year` (`50.00%`), and `word_digits` (`39.60%`) where `has_indic_token = 0` leaves ML reliant on length/class features alone; any hybrid-rule evaluation addressing these failures is separate and post-hoc.

---

## 5. Likely Judge Q&A (12 Questions, Evidence-Backed)

1. **Why did you choose XGBoost (`XGB_08`) over Random Forest (`RF_05`) when D11 prefers RF if scores are close?**
   `XGB_08` beat `RF_05` on validation by `+1.21` macro-F1 (`0.8315` vs `0.8194`, well above 5-seed noise `std=0.0005`), and reduced `synthetic_indic` `Weak->Strong/VS` UOR from `23.53%` (`RF_05`) to `3.92%`. It is also smaller (`1.238 MB` vs `1.323 MB`) and ~4× faster (`0.585` vs `2.447 ms/1k` in Python).

2. **How do you know `shared/model.json` behaves identically in Chrome JavaScript as in Python?**
   Every JS feature uses `Math.fround()`, XGBoost splits use exact 9-sig-fig `float32` `<` comparisons from `model.save_model(format="json")`, and `300/300` golden cases passed in both Python and Node (`7,200/7,200` bit-equal features, `max_prob_diff = 2.974e-8`, `0` tier mismatches). Full `val` (`18,049` rows) also had `0` flips (`max_prob_diff = 2.191e-7`).

3. **Why did you avoid 6-decimal rounding or `get_dump` when exporting XGBoost?**
   `get_dump(dump_format="json")` prints extra decimal digits beyond shortest `float32` roundtrip (e.g. `0.692307711` vs `float32(9/13)=0.6923077`), which caused `505/18,049` val flips, while 6-decimal rounding flipped `16/18,049` (`max |Δprob| = 0.5497`). Exporting `save_model(format="json")` with 9-sig-fig `float32` eliminated all `18,049` val flips (`0` flips).

4. **Is a `1.24 MB` JSON model fast enough for keystroke-level browser feedback?**
   Yes: in Node `v24.22.1` across `10,000` mixed-length `val` passwords, `extract + predict` median latency is `0.0716 ms` (`p95 = 0.1434 ms`, `p99 = 0.2781 ms`), ~`70×` faster than the `10 ms` budget. The full 10-group leave-one-group-neutral ablation pass takes `0.3157 ms` (`p50`) / `0.7520 ms` (`p95`), easily fitting inside the `100 ms` debounce.

5. **Why is your `test_indic_heldout` ML-only UOR `26.00%` compared to `1.87%` on `test_indic_seen`?**
   On held-out tokens, `has_indic_token` is `0` by construction (never seen in training or `shared/lexicon.json`), so structural patterns like `word_year` (`50.00%` UOR) or `two_token_combo` (`65.62%` UOR) look like unfamiliar mixed strings to ML alone. That is why the planned hybrid architecture combines this ML model with deterministic structural rules (`shared/rules.json`, currently being built by Member 3) while keeping `word_long_random_suffix` `Over-Conservative Rate` at `0.00%`.

6. **Did the model simply learn "any Indic word = Weak"?**
   No: `Over-Conservative Rate` (`Strong`/`Very Strong` rated `Weak`) is `0.23%` on `test_general`, `1.20%` on `test_indic_seen`, and `0.07%` on `test_indic_heldout`. Specifically on `word_long_random_suffix` counter-examples, `OCR` and `Overestimate` are both `0.00%`.

7. **Why did you lower `min_doc_freq` for `common_tokens` from `20` to `3`?**
   Because `train.csv` contains deduplicated unique passwords (`85,893` real rows, max token DF `76`), `DF >= 20` yielded only `20` tokens. Lowering `min_doc_freq` to `3` produced `2,175` clean tokens (including `password`, `welcome`, `iloveyou`), boosting `smoke_train` macro-F1 on `standin_10k.csv` from `0.8486` (`docs/Member 2 Playbook Features & Models (CrackCheck).md` L127/L199, empty-lexicon baseline) to `0.8766` without touching any frozen test hashes.

8. **Why didn't you change any features during the Day 2 feature-tweak window?**
   In Step F error analysis, prototyping cross-row keyboard walks (`val F1 = 0.8313`, `-0.0002`) and bidirectional `word_plus_affix` (`0.8304`, `-0.0012`) failed to beat 5-seed noise (`std = 0.0005`). Keeping the frozen 24-feature spec avoided unnecessary JS/golden-test churn.

9. **Why did you keep `1 -> i` instead of `1 -> l` in `LEET_MAP`?**
   On `85,893` real `train` rows, `1 -> i` resolved `31` vs `4` flanked leetspeak words (`[a-z]1[a-z]`, e.g. `k1ller`, `ch1ldren`) and `20` vs `6` `shared/lexicon.json` tokens compared to `1 -> l`. Keeping `1 -> i` maximized true leetspeak recovery without false positives on trailing `name + 1` passwords.

10. **What proves you didn't overfit or tune on the frozen test sets?**
    `test_general`, `test_freq_weak`, `test_indic_seen`, and `test_indic_heldout` were SHA256-locked in `data/test_manifest.json` (`tests/test_frozen_split.py`) before model tuning, all `49` configs were tuned strictly on `val.csv` (`test_general` macro-F1 `0.8303` matches `val` `0.8315`), and `shared/model.json` was evaluated on the frozen tests exactly once.

11. **Why does `Length` dominate ablation (`+0.6056` macro-F1 drop) while `IndicLexicon` is `+0.0114`?**
    Across all `5,000` general validation rows, `Length` (`length` and `naive_entropy_bits` in `ml/features.py` `FEATURE_GROUPS`) governs baseline guess-space separation across all 4 tiers (`71.82%` of tiers change when neutralised). `IndicLexicon` targets the minority Indic subset (`~10%` of val), and in `scratch/step_h_ablation.py` neutralising it changes `Belagavi@2005` from `Moderate` to `Very Strong` (`|ΔE| = 1.418`) and `Namaskara@123` from `Moderate` to `Very Strong` (`|ΔE| = 1.591`).

12. **How reliable are on-device group ablation explanations compared to Python SHAP?**
    In a sanity check on 10 hand-picked examples (e.g., `password123`, `Belagavi@2005`, `aaaaaaaaaa`, `Xk9#mP2$vL7@`), the top leave-one-group-neutral feature group matched human intuition `10/10` times. This is a sanity check rather than formal validation; per `docs/08-contracts.md` and `docs/02-prd.md`, ablation reasons are required to be labelled `"approximate influence"` alongside the deterministic rule hits being built by Member 3, and we never claim SHAP runs in the browser.
