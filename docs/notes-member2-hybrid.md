# Member 2 Notes — Phase 5 Hybrid Cap Rules Evaluation (ML-Only vs Hybrid Prototype)

> **Status & Evaluation Hygiene Declaration**
> - **Development & Design Sets:** `train.csv` (fit ML model), `val.csv` (`18,049` rows, damage gate), `test_indic_heldout.csv` (v1, `3,000` rows, post-hoc development only), and `scratch/design_indic_31337.csv` (`6,000` rows: `3,000` seen + `3,000` held-out, generated at seed `31337` and disjoint from all frozen CSVs).
> - **Frozen Before Evaluation:** `scratch/rules_candidate.json` (SHA256 `3f42c187d6aad85fd19bc51b4703c1f25bd663624034a7be4e0b410a89e2f429`) and `scratch/hybrid_candidate.py` (SHA256 `90d49d3835511a26ac5fa84de6f0b8bfe0235f5f205947e3062226743a261fe2`) were frozen prior to opening any test file in Step 4 and left unmodified thereafter.
> - **CLEAN Primary Hybrid Result:** `test_indic_heldout_v3.csv` (`3,000` rows, seed `777`) was opened once for the first and only time in Step 4.
> - **SECOND LOOK Results:** `test_indic_heldout_v2.csv`, `test_indic_seen.csv`, `test_general_v2.csv`, `test_general.csv`, and `test_freq_weak.csv` had been evaluated once previously for Phase 4; they were never opened during rule design, and each was evaluated once here under strict `"SECOND_LOOK"` labelling.
> - **Labels & Architecture:** Labels originate from `zxcvbn` with `data/lexicon_full.json` as `user_inputs`. All 5 rules are word-list-free, downgrade-only (`final_tier = min(ML_tier, cap_tier)`), and use only the raw password string plus existing ML features `fv[0..29]`. Production implementation in `shared/rules.json` + `ml/hybrid.py` belongs to Member 3.

---

## 1. Frozen Rule Set (`scratch/rules_candidate.json`)

| ID | Pattern Addressed | Cap Tier | Key Conditions (No Word Lists) |
|---|---|---|---|
| `R1_unseen_name_year` | Unseen Indic-like name + 4-digit year | `Moderate` (1) | `^[A-Za-z]{4,10}(19\|20)[0-9]{2}$`, `has_indic_token == 0`, `indic_trigram_llr >= 0.2`, `dict_char_coverage < 0.6` |
| `R2_unseen_name_short_digits` | Unseen Indic-like stem + optional sep + 1–2 digits | `Moderate` (1) | `^[A-Za-z]{4,12}[^A-Za-z0-9]?[0-9]{1,2}$`, `has_indic_token == 0`, `n_symbol <= 1`, `n_digit in 1..2`, `length <= 13`, `longest_alpha_run_len >= 4`, `indic_trigram_llr >= 0.2`, `dict_char_coverage < 0.6` |
| `R3_pure_alpha_name_combo` | Concatenated pure-alpha Indic words | `Moderate` (1) | `^[A-Za-z]{8,16}$`, `indic_trigram_llr >= 0.5`, `dict_char_coverage < 0.85`, `(hasCamelSplit(pw) \|\| has_indic_token == 1)` |
| `R4_two_alpha_separator_combo` | Two alpha tokens joined by 1 separator, 0 digits | `Strong` (2) | `^[A-Za-z]{3,12}[_\-!@#$%^&*+=.? ][A-Za-z]{3,12}$`, `n_digit == 0`, `(has_indic_token == 1 \|\| indic_trigram_llr >= 0.2)` |
| `R5_unseen_short_leet` | Short unseen Indic-like leetspeak stem | `Moderate` (1) | `^[A-Za-z013457@!$]{4,11}([^A-Za-z0-9][0-9]{1,2})?$`, `has_indic_token == 0`, `leet_count >= 1`, `n_symbol <= 1`, `n_upper <= 2`, `n_digit in 1..4`, `length <= 11`, `longest_alpha_run_len >= 3`, `indic_trigram_llr >= 0.5`, `dict_char_coverage < 0.6` |

---

## 2. Development Damage Check & Design Marginals

### 2.1 Validation Set Damage Check (`data/processed/val.csv`, `n = 18,049`)

| Metric | ML-Only | Hybrid (5 Rules) | Delta | Gate Limit |
|---|---|---|---|---|
| Macro-F1 | `0.9189` | `0.9175` | `-0.0015` | Drop `<= 0.0020` (**PASS**) |
| Accuracy | `0.9391` | `0.9382` | `-0.0009` | — |
| UOR (`Weak -> Strong/VS`) | `0.63%` | `0.63%` | `+0.00 pp` | Not worse (**PASS**) |
| OCR (`Strong/VS -> Weak`) | `0.35%` | `0.35%` | `+0.00 pp` | Rise `<= +0.20 pp` (**PASS**) |
| Overestimate / Underestimate | `3.60%` / `2.49%` | `3.60%` / `2.58%` | `+0.00 pp` / `+0.09 pp` | — |
| Rows Downgraded | `0` | `18` (`0.10%`) | `18` harmful, `0` helpful | — |

### 2.2 Single-Rule Marginals & Leave-One-Out (`val.csv` + `scratch/design_indic_31337.csv`)

| Variant | Val ΔF1 | Val Chg | Design Seen F1 / UOR / Over | Design Held F1 / UOR / Over | v1 Dev Held UOR |
|---|---|---|---|---|---|
| `ML_ONLY` | `+0.0000` | `0` | `0.7189` / `4.67%` / `23.97%` | `0.5218` / `27.47%` / `44.03%` | `22.13%` |
| `R1_only` | `-0.0002` | `4` | `0.7189` / `4.67%` / `23.97%` | `0.5220` / `24.67%` / `43.93%` | `21.07%` |
| `R2_only` | `-0.0008` | `8` | `0.7189` / `4.67%` / `23.97%` | `0.5254` / `22.40%` / `43.67%` | `16.80%` |
| `R3_only` | `-0.0002` | `2` | `0.7227` / `2.53%` / `23.53%` | `0.5243` / `24.93%` / `43.70%` | `19.73%` |
| `R4_only` | `-0.0003` | `4` | `0.7460` / `4.67%` / `20.43%` | `0.5516` / `27.47%` / `40.73%` | `22.13%` |
| `R5_only` | `+0.0000` | `0` | `0.7189` / `4.67%` / `23.97%` | `0.5222` / `26.67%` / `43.97%` | `21.87%` |
| **`ALL_5` (Frozen)** | **`-0.0015`** | **`18`** | **`0.7501` / `2.53%` / `20.00%`** | **`0.5595` / `16.27%` / `39.87%`** | **`13.07%`** |
| `LOO_no_R1` | `-0.0012` | `14` | `0.7501` / `2.53%` / `20.00%` | `0.5589` / `19.07%` / `39.97%` | `14.13%` |
| `LOO_no_R2` | `-0.0007` | `10` | `0.7501` / `2.53%` / `20.00%` | `0.5553` / `21.33%` / `40.23%` | `18.40%` |
| `LOO_no_R3` | `-0.0013` | `16` | `0.7460` / `4.67%` / `20.43%` | `0.5566` / `18.80%` / `40.20%` | `15.47%` |
| `LOO_no_R4` | `-0.0012` | `14` | `0.7227` / `2.53%` / `23.53%` | `0.5287` / `16.27%` / `43.17%` | `13.07%` |
| `LOO_no_R5` | `-0.0015` | `18` | `0.7501` / `2.53%` / `20.00%` | `0.5590` / `17.07%` / `39.93%` | `13.33%` |

---

## 3. Final Evaluation: ML-Only vs Hybrid (Observed in `scratch/phase5_eval_results.json`)

Live XGBoost vs `shared/model.json` re-verified on `2,000` validation rows prior to evaluation: `0` flips, max probability diff `2.130e-07`.

### 3.1 Overall Table Across All 6 Frozen Test Sets

| Dataset | Status | `n` | Model | Macro-F1 | Accuracy | UOR | OCR | Overest. | Underest. | Rows Changed |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `test_indic_heldout_v3` | **CLEAN** | 3,000 | ML-Only | `0.5351` | `0.5517` | `24.40%` | `0.27%` | `43.33%` | `1.50%` | — |
| `test_indic_heldout_v3` | **CLEAN** | 3,000 | **Hybrid** | **`0.5777`** | **`0.5917`** | **`16.13%`** | `0.27%` | **`38.80%`** | `2.03%` | `221` |
| `test_indic_heldout_v2` | SECOND LOOK | 3,000 | ML-Only | `0.5465` | `0.5637` | `22.00%` | `0.33%` | `41.87%` | `1.77%` | — |
| `test_indic_heldout_v2` | SECOND LOOK | 3,000 | **Hybrid** | **`0.5916`** | **`0.6070`** | **`13.87%`** | `0.33%` | **`37.17%`** | `2.13%` | `220` |
| `test_indic_seen` | SECOND LOOK | 3,000 | ML-Only | `0.7182` | `0.7220` | `4.67%` | `0.40%` | `24.70%` | `3.10%` | — |
| `test_indic_seen` | SECOND LOOK | 3,000 | **Hybrid** | **`0.7546`** | **`0.7547`** | **`3.47%`** | `0.40%` | **`20.27%`** | `4.27%` | `180` |
| `test_general_v2` | SECOND LOOK | 18,000 | ML-Only | `0.9008` | `0.9229` | `1.32%` | `0.19%` | `5.58%` | `2.12%` | — |
| `test_general_v2` | SECOND LOOK | 18,000 | **Hybrid** | `0.8995` | `0.9221` | **`1.23%`** | `0.19%` | `5.55%` | `2.24%` | `29` |
| `test_general` | SECOND LOOK | 18,818 | ML-Only | `0.9123` | `0.9347` | `0.78%` | `0.27%` | `4.24%` | `2.29%` | — |
| `test_general` | SECOND LOOK | 18,818 | **Hybrid** | `0.9112` | `0.9340` | **`0.75%`** | `0.27%` | `4.23%` | `2.37%` | `20` |

- **`test_freq_weak` (SECOND LOOK, `n = 2,000`, all Weak):** ML-Only = `98.30%` Weak (`1,966`), `1.25%` Moderate (`25`), `0.45%` Strong/VS (`9`, UOR `0.45%`). Hybrid = identical (`98.30%` / `1.25%` / `0.45%`, `0` rows changed).

### 3.2 Paired 95% Bootstrap Confidence Intervals (`Hybrid minus ML-Only`, `1,000` resamples, seed `42`)

| Dataset | Status | Δ Macro-F1 (95% CI) | Δ Accuracy (95% CI) | Δ UOR (95% CI) |
|---|---|---|---|---|
| `test_indic_heldout_v3` | **CLEAN** | **`+0.0425`** (`+0.0350` to `+0.0503`) | **`+0.0400`** (`+0.0323` to `+0.0480`) | **`-8.27 pp`** (`-10.23 pp` to `-6.42 pp`) |
| `test_general_v2` | SECOND LOOK | `-0.0013` (`-0.0021` to `-0.0005`) | `-0.0008` (`-0.0013` to `-0.0003`) | **`-0.09 pp`** (`-0.18 pp` to `-0.02 pp`) |

### 3.3 CLEAN Primary Set Detail (`test_indic_heldout_v3`, `n = 3,000`)

**Per-Tier Metrics (750 support each):**
- **Weak:** ML P=`0.9528` R=`0.4040` F1=`0.5674` | Hybrid P=`0.9528` R=`0.4040` F1=`0.5674` (unchanged because caps are `Moderate`/`Strong`, never `Weak`)
- **Moderate:** ML P=`0.5069` R=`0.3907` F1=`0.4413` | Hybrid P=`0.4770` R=`0.4293` F1=`0.4519`
- **Strong:** ML P=`0.4046` R=`0.4267` F1=`0.4153` | Hybrid P=`0.4971` R=`0.5640` F1=`0.5284` (**+0.1131 F1**)
- **Very Strong:** ML P=`0.5628` R=`0.9853` F1=`0.7164` | Hybrid P=`0.6289` R=`0.9693` F1=`0.7629` (**+0.0465 F1**)

**Confusion Matrices (rows = true `[W, M, S, VS]`, cols = pred):**
- ML-Only: `[[303, 264, 141, 42], [11, 293, 321, 125], [4, 19, 320, 407], [0, 2, 9, 739]]`
- Hybrid:  `[[303, 326, 96, 25], [11, 322, 313, 104], [4, 23, 423, 300], [0, 4, 19, 727]]`

### 3.4 Indic Per-Pattern-Family Breakdown (Recall & UOR; noting subset-tier families)

| Pattern Family | Tiers Present | `v3` (CLEAN) Recall / UOR (ML → Hyb) | `v2` (2nd Look) Recall / UOR (ML → Hyb) | `seen` (2nd Look) Recall / UOR (ML → Hyb) |
|---|---|---|---|---|
| `two_token_combo` | All 4 (`W,M,S,VS`) | `42.8%→67.9%` / `89.7%→46.2%` | `43.7%→69.1%` / `86.5%→40.5%` | `47.7%→75.8%` / `66.7%→38.1%` |
| `word_digits` | 3 (`W,M,S`) | `34.6%→37.9%` / `30.2%→20.5%` | `33.4%→35.9%` / `30.5%→18.0%` | `63.9%→63.9%` / `4.7%→4.7%` |
| `word_leet` | All 4 (`W,M,S,VS`) | `63.4%→63.4%` / `14.1%→12.9%` | `61.1%→61.7%` / `13.0%→12.3%` | `81.7%→81.7%` / `2.5%→2.5%` |
| `word_long_random_suffix` | 1 (`VS` only) | `100.0%→99.7%` / `N/A` | `100.0%→100.0%` / `N/A` | `100.0%→99.2%` / `N/A` |
| `word_medium_suffix` | 3 (`M,S,VS`) | `55.6%→57.6%` / `N/A` | `59.2%→63.2%` / `N/A` | `58.5%→61.6%` / `N/A` |
| `word_only_or_cap` | 1 (`Weak` only) | `72.2%→72.2%` / `3.7%→2.8%` | `72.0%→72.0%` / `3.0%→1.5%` | `95.0%→95.0%` / `1.4%→0.0%` |
| `word_year` | 3 (`W,M,S`) | `44.3%→44.7%` / `36.1%→15.3%` | `49.8%→50.2%` / `26.6%→14.1%` | `69.3%→69.3%` / `3.6%→3.6%` |

---

## 4. Limitations
1. **Shared Synthetic Indic Generator Across Design and Clean `v3`:** Even though `test_indic_heldout_v3` was never opened prior to final evaluation, it was produced by the same synthetic pattern generator and 30% held-out lexicon pool as `v1`/`v2`/design. Rules calibrated on that family distribution may transfer differently to real-world Indic passwords.
2. **Oracle Circularity:** Ground-truth tiers come from `zxcvbn` with `lexicon_full.json` as `user_inputs`.
3. **Post-Hoc Calibration:** The 5 rules were designed after observing ML failures on `v1` held-out and `val`, so general sets (`test_general`, `test_general_v2`, `test_freq_weak`) and `test_indic_heldout_v2`/`seen` are second-look measurements. Only `test_indic_heldout_v3` is clean.
4. **Why `16.13%` Held-Out UOR Remains:** (a) No rule caps to `Weak`, because capping letters-only or word+digits to `Weak` triggered unacceptable false downgrades on `rockyou`/`seclists` (`OCR` & `macro-F1` gate failure on `val`); (b) lowercase concatenated `two_token_combo` without CamelCase or separators (`ambalasudha`) is not caught unless `has_indic_token == 1`; (c) held-out words followed by a symbol + digits (`Word@99`) or heavy leet (`ambal@@23`) are intentionally excluded by `R1`/`R2`/`R5` to protect `val` English/strong passwords (`Swapnil@123` is rated `Strong` by `zxcvbn`).

---

## 5. Judge Q&A (8 Questions, Grounded Strictly in Measured Numbers)

1. **Q: Do the hybrid rules leak or memorize the held-out Indic lexicon?**
   A: No. All 5 rules use zero word lists, dictionaries, or lexicons — only the ASCII password string and existing features (`has_indic_token`, `indic_trigram_llr`, `dict_char_coverage`, character counts, `length`, `longest_alpha_run_len`, `leet_count`), where `indic_trigram_llr` was trained exclusively on the 70% seen lexicon vs train English background.

2. **Q: How much did the rules help unseen Indic passwords on a clean test set?**
   A: On the untouched `test_indic_heldout_v3` (`n = 3,000`), Hybrid improved macro-F1 from `0.5351` to `0.5777` (`+0.0425`, 95% CI `[+0.0350, +0.0503]`), accuracy from `0.5517` to `0.5917` (`+4.00 pp`), and reduced UOR from `24.40%` to `16.13%` (`-8.27 pp`, 95% CI `[-10.23, -6.42] pp`), without changing OCR (`0.27%`).

3. **Q: Did the rules fix the Phase 4 regression on `two_token_combo` seen and held-out?**
   A: Substantially: on `test_indic_seen`, `two_token_combo` recall jumped from `47.7%` to `75.8%` and UOR fell from `66.7%` to `38.1%`; on clean `v3` held-out, recall rose from `42.8%` to `67.9%` and UOR dropped from `89.7%` to `46.2%` (`R4` alone downgraded `124` rows on `v3`).

4. **Q: What was the cost on general password distributions?**
   A: Negligible: on `test_general_v2` (`18,000` rows, second look), only `29` passwords (`0.16%`) changed tier, macro-F1 shifted by `-0.0013` (`0.9008 -> 0.8995`, 95% CI `[-0.0021, -0.0005]`), OCR stayed identical (`0.19%`), and UOR actually *improved* slightly from `1.32%` to `1.23%` (`-0.09 pp`, 95% CI `[-0.18, -0.02] pp`). On `test_freq_weak`, `0` rows changed (`98.30%` Weak, `0.45%` Strong/VS).

5. **Q: Why not add a rule capping unseen `Word@digits` or pure lowercase words to `Weak`?**
   A: During design on `val.csv`, capping pure letters-only words to `Weak` pushed `val` OCR above the `+0.20 pp` budget (`+0.22 pp`, `-0.0036` F1) on `rockyou` words like `thirummagal`, while capping `Word@digits`/`Word@year` to `Moderate` hit `72+` genuine `Strong`/`Very Strong` `synthetic_indic` validation rows (`zxcvbn` scores e.g. `Swapnil@123` as `Strong`).

6. **Q: Why cap `R4_two_alpha_separator_combo` to `Strong` rather than `Moderate`?**
   A: In our oracle distribution, two 3–12 letter words joined by a symbol are overwhelmingly `Strong` or `Very Strong`. Capping `R4` at `Strong` boosted `two_token_combo` `Strong`-tier recall from `9.7%` to `67.6%` on `v3` (`15.2% -> 74.8%` on `v2`) while dropping overall `val` F1 by only `-0.0003` (`4` rows).

7. **Q: Why is there zero `OCR` (`Strong/VS -> Weak`) impact from these rules?**
   A: None of the 5 frozen rules caps below `Moderate` (tier 1), so structurally no rule can ever downgrade a `Strong` or `Very Strong` password to `Weak` (`OCR` stayed `0.35%` on `val`, `0.27%` on `v3`, `0.19%` on `test_general_v2`).

8. **Q: Can Member 4 run these rules inside the browser extension cleanly?**
   A: Yes — each rule is one ASCII regex plus simple threshold checks (`<= 9` existing feature comparisons using `Math.fround()`) under ~10 lines of JavaScript per rule, zero external assets, and zero runtime overhead beyond `extract()` + `predict()`.
