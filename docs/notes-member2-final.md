# CrackCheck — Member 2 Final Technical & Evaluation Notes (Phase 4)

**Baseline Model (v1):** [reproducibility/baseline_v1/model.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/reproducibility/baseline_v1/model.json) (`24` features, `XGB_08`, `1,298,199` B, `sha256=75c029360fe37a3e0bd58e6cbc1bb21f3fcea38954ae7631ee59e1201aa49fc4`)  
**Final Model (Phase 3):** [shared/model.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/shared/model.json) (`30` features, `XGB_08`, `3x` token-dropout, `1,639,990` B, `sha256=5b6ae971b7521c4f1077134b4c7702945ea8f814df15240e264cab7d7f20f654`)  
**Evaluation Script & Artifact:** [reproducibility/eval_final.py](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/reproducibility/eval_final.py) -> [reproducibility/final_eval_results.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/reproducibility/final_eval_results.json)

---

## 1. Methodology Summary

CrackCheck estimates password strength across four ordinal tiers (`Weak`, `Moderate`, `Strong`, `Very Strong`) corresponding to informed `zxcvbn` guessability thresholds (`<10^6+5`, `<10^8+5`, `<10^10+5`, `>=10^10+5`), using Python `zxcvbn` supplied with `data/lexicon_full.json` (`869` Indic tokens) strictly offline for oracle labelling (`ml/build_dataset.py`). We partition the Indic lexicon with seed `42` into `70%` seen tokens (`608`, placed in `shared/lexicon.json`) and `30%` held-out tokens (`261`, strictly excluded from `shared/`, feature extraction, and rules); real-leak corpora (`seclists_top1m`, `rockyou`, `seclists_common_10k`) plus synthetic strong and synthetic Indic counter-examples are deduplicated before stratified splitting (`144,750` train / `18,049` val), leak-filtered against held-out tokens on train/val, and locked via SHA256 hashes in [data/test_manifest.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/data/test_manifest.json). To overcome the 24-feature ceiling (`0.8315` val macro-F1), Phase 3 adds 4 dictionary-rank/segmentation features backed by `shared/dict_ranks.json` (`A'-substr`: `zxcvbn` static `[a-z]{3,}` lists minus all `807` entries equal to or containing any held-out Indic token raw or after `normalise_leet`, leaving `81,118` entries with `0` held-out matches) and 2 Indic character-trigram name-likeness features (`shared/indic_trigrams.json`, fitted on the `70%` seen lexicon vs `train.csv` real-leak background). During training (`ml/train_final.py`), we split seen Indic tokens into 5 folds (seed `42`), mask active folds in both lookups and out-of-fold trigram tables across `3x` augmented copies (`175,869` total training rows) selected via a pre-registered validation rule over `2x`, export with exact `float32` 9-significant-digit serialization (`< 2` MB), and separate development checks (`v1` held-out) from our single-shot evaluation on fresh frozen `v2` sets while reserving `test_indic_heldout_v3.csv` (`seed 777`, unopened) for later hybrid-rule evaluation.

---

## 2. Final Evaluation Results (ML-Only, Exported Predictor)

*Disclosure: Ground-truth labels come from `zxcvbn` with `data/lexicon_full.json`. All `test_indic_*` sets are synthetic and `v2`/`v3` share the same template generator and `261`-token held-out pool with `v1`. `test_general_v2` has a different source mix than `test_general` (`seclists_common_10k` had `0` unused entries left), so v1 and v2 numbers are not directly comparable; compare Baseline vs Final on the same file only. Live XGBoost confirmation on `2,000` `test_general_v2` rows yielded `0` flips for both models (`max |Δprob| = 2.05e-7` Baseline, `1.88e-7` Final).*

### 2.1 Overall & Primary Confidence Intervals (`1,000` Bootstrap Resamples, Seed `42`)

| Split Group | Dataset (`n`) | Baseline F1 / Acc / UOR / OCR | Final F1 / Acc / UOR / OCR | Final 95% CI / Paired Diff (Final - Baseline) |
| :--- | :--- | :--- | :--- | :--- |
| **PRIMARY** *(unseen)* | `test_general_v2` (`18,000`) | `0.8142` / `0.8467` / `5.16%` / `0.16%` | **`0.9008`** / **`0.9229`** / **`1.32%`** / `0.19%` | F1 `[0.8958, 0.9057]`, ΔF1 **`+0.0866`** `[+0.0808, +0.0921]`; Acc `[0.9189, 0.9269]`; UOR `[1.03%, 1.63%]`, ΔUOR **`-3.84 pp`** `[-4.37, -3.31] pp` |
| **PRIMARY** *(unseen)* | `test_indic_heldout_v2` (`3,000`) | `0.5160` / `0.5377` / `26.80%` / `0.00%` | **`0.5465`** / **`0.5637`** / **`22.00%`** / `0.33%` | F1 `[0.5291, 0.5630]`, ΔF1 **`+0.0307`** `[+0.0194, +0.0420]`; Acc `[0.5457, 0.5807]`; UOR `[19.02%, 24.94%]`, ΔUOR **`-4.85 pp`** `[-6.70, -2.94] pp` |
| **SECONDARY** *(2nd look)* | `test_general` (`18,818`) | `0.8303` / `0.8618` / `4.01%` / `0.23%` | **`0.9123`** / **`0.9347`** / **`0.78%`** / `0.27%` | — |
| **SECONDARY** *(2nd look)* | `test_freq_weak` (`2,000`, all Weak) | Weak `84.65%`, Mod `13.70%`, S+VS (`UOR`) `1.65%` | **Weak `98.30%`**, Mod `1.25%`, S+VS (**`UOR`**) **`0.45%`** | — |
| **SECONDARY** *(2nd look)* | `test_indic_seen` (`3,000`) | **`0.7640`** / **`0.7677`** / **`1.87%`** / `1.20%` | `0.7182` / `0.7220` / `4.67%` / `0.40%` | — |
| **DEVELOPMENT** *(post-hoc)* | `test_indic_heldout` (`3,000`) | `0.5121` / `0.5333` / `26.00%` / `0.07%` | **`0.5365`** / **`0.5517`** / **`22.13%`** / `0.47%` | — |

### 2.2 Detailed Metrics, Over/Underestimate & Confusion Matrices (`[Weak, Moderate, Strong, Very Strong]`)

| Dataset | Model | Overestimate / Underestimate | Per-Tier F1 (`W / M / S / VS`) | Confusion Matrix (`rows=true, cols=pred`) |
| :--- | :--- | :---: | :---: | :--- |
| `test_general_v2` | Baseline | 11.97% / 3.36% | `0.838 / 0.743 / 0.721 / 0.955` | `[[4210,977,257,25],[355,2854,434,94],[13,111,1685,367],[1,1,124,6492]]` |
| `test_general_v2` | **Final** | **5.58% / 2.12%** | `0.939 / 0.867 / 0.822 / 0.976` | `[[4982,415,67,5],[147,3275,289,26],[16,129,1828,203],[1,2,87,6528]]` |
| `test_indic_heldout_v2` | Baseline | 45.90% / 0.33% | `0.559 / 0.358 / 0.435 / 0.712` | `[[292,257,164,37],[2,221,352,175],[0,6,352,392],[0,0,2,748]]` |
| `test_indic_heldout_v2` | **Final** | **41.87% / 1.77%** | `0.566 / 0.423 / 0.459 / 0.739` | `[[306,279,141,24],[21,282,322,125],[4,19,362,365],[1,4,4,741]]` |
| `test_general` | Baseline | 10.40% / 3.41% | `0.862 / 0.743 / 0.752 / 0.965` | `[[5026,1003,223,29],[337,2775,427,50],[20,105,1789,226],[1,1,178,6628]]` |
| `test_general` | **Final** | **4.24% / 2.29%** | `0.954 / 0.875 / 0.840 / 0.980` | `[[5886,346,45,4],[143,3160,270,16],[22,123,1878,117],[2,2,138,6666]]` |
| `test_indic_seen` | Baseline | 18.07% / 5.17% | `0.872 / 0.685 / 0.643 / 0.856` | `[[628,108,13,1],[44,483,207,16],[18,65,470,197],[0,5,23,722]]` |
| `test_indic_seen` | Final | 24.70% / 3.10% | `0.823 / 0.638 / 0.595 / 0.818` | `[[546,169,27,8],[25,454,235,36],[5,46,433,266],[1,5,11,733]]` |
| `test_indic_heldout` | Baseline | 46.13% / 0.53% | `0.591 / 0.335 / 0.415 / 0.707` | `[[316,239,169,26],[3,201,361,185],[1,9,336,404],[0,0,3,747]]` |
| `test_indic_heldout` | Final | 43.23% / 1.60% | `0.598 / 0.405 / 0.421 / 0.722` | `[[326,258,146,20],[8,262,346,134],[6,17,334,393],[1,7,9,733]]` |

### 2.3 `test_general_v2` Breakdowns (Source & Length Bin)

- **By Source (Macro-F1, Baseline -> Final):** `rockyou` (`n=4,827`): `0.7317 -> 0.8617` (`Acc 73.36% -> 86.39%`); `seclists_top1m` (`n=5,529`): `0.7772 -> 0.9053` (`Acc 81.75% -> 93.24%`); `synthetic_indic` (`n=2,378`): `0.5505 -> 0.6651` (`Acc 82.80% -> 86.33%`); `synthetic_strong` (`n=5,266`): `0.9710 -> 0.9844` (`Acc 98.96% -> 99.41%`).
- **By Length Bin (Error Rate, Baseline -> Final):** `1–7` (`n=4,768`): `11.49% -> 5.35%`; `8–12` (`n=6,525`): `27.97% -> 13.43%`; `13–20` (`n=4,247`): `8.99% -> 5.93%`; `21+` (`n=2,460`): `0.16% -> 0.16%`.

### 2.4 Synthetic Indic Per-Family Recall & UOR (`heldout_v2`, `indic_seen`, `heldout_v1`)

*(Note: `word_long_random_suffix` contains only `Very Strong` rows (`n_weak=0`), `word_medium_suffix` contains `Moderate/Strong/Very Strong` (`n_weak=0`), and `word_only_or_cap` contains only `Weak` rows (`100% Weak`).)*

| Pattern Family | `heldout_v2` Base -> Final (`Rec / UOR`) | `indic_seen` Base -> Final (`Rec / UOR`) | `heldout_v1` Base -> Final (`Rec / UOR`) |
| :--- | :--- | :--- | :--- |
| `word_only_or_cap` *(1 tier: W)* | `87.1% / 4.5%` -> `72.0% / 3.0%` | `99.1% / 0.9%` -> `95.0% / 1.4%` | `84.6% / 5.7%` -> `74.3% / 5.7%` |
| `word_digits` *(3 tiers: W/M/S)* | `24.8% / 38.7%` -> **`33.4% / 30.5%`** | `79.4% / 2.3%` -> `63.9% / 4.7%` | `23.7% / 39.6%` -> **`34.6% / 32.4%`** |
| `word_year` *(3 tiers: W/M/S)* | `39.7% / 46.9%` -> **`49.8% / 26.6%`** | `69.1% / 1.8%` -> `69.3% / 3.6%` | `35.5% / 50.0%` -> **`43.8% / 30.4%`** |
| `word_leet` *(4 tiers)* | `57.8% / 15.3%` -> **`61.1% / 13.0%`** | `81.2% / 1.7%` -> `81.7% / 2.5%` | `55.8% / 15.6%` -> **`58.7% / 13.9%`** |
| `two_token_combo` *(4 tiers)* | `51.0% / 70.3%` -> `43.7% / 86.5%` | `55.8% / 9.5%` -> `47.7% / 66.7%` | `54.0% / 65.6%` -> `41.0% / 78.1%` |
| `word_medium_suffix` *(M/S/VS)* | `59.0% / n/a` -> `59.2% / n/a` | `61.6% / n/a` -> `58.5% / n/a` | `57.8% / n/a` -> `57.3% / n/a` |
| `word_long_random_suffix` *(VS)* | `100.0% / n/a` -> `100.0% / n/a` | `100.0% / n/a` -> `100.0% / n/a` | `100.0% / n/a` -> `100.0% / n/a` |

---

## 3. Limitations

1. **Circularity (plain version):** Labels are zxcvbn tiers (with our full Indic lexicon as user_inputs). The model never receives zxcvbn scores, guesses or feedback, but 4 of its 30 features (DictFrequency, indices 24–27) use rank lists derived from zxcvbn's own word lists (cleaned of held-out Indic tokens, A'-substr). Our independence study (docs/notes-independence.md) shows these lists account for about 80–87% of the macro-F1 gain over the 24-feature model on general passwords (val 0.828 → 0.844 with a small train-derived dictionary → 0.920; test_general_v2 0.822 → 0.832 → 0.901); the ladder cannot separate dictionary size from alignment with the labeller. General-password accuracy therefore partly reflects agreement with zxcvbn, not independent validation against real attackers.
2. **Synthetic Indic Data & Shared Pool:** `test_indic_seen`, `test_indic_heldout`, `test_indic_heldout_v2`, and reserved `v3` share the same template generator (`ml/make_indic_testset.py`) and the same `261` held-out Indic token pool (though all password strings are pairwise disjoint across splits). Real-world regional passwords outside our lexicon and spelling variations remain out of sample.
3. **v1 vs v2 General Source Mix:** `seclists_common_10k` had `0` remaining unused clean rows after v1, and unused seen Indic rows were exhausted, so `test_general_v2` draws from `rockyou`, `seclists_top1m`, `synthetic_strong`, and unused `synthetic_indic` counter-examples; thus Baseline vs Final should only be compared within the same test file.
4. **Post-Hoc Feature & Augmentation Choices:** Dictionary cleaning (`A'-substr`), token-dropout augmentation (`3x`), and out-of-fold trigram fitting were selected on `val` plus `v1` held-out (`development, post-hoc`) before `v2` was ever opened, and `v1` Indic held-out subsequently confirmed similar `22.13%` vs `22.00%` (`v2`) UOR.
5. **Remaining Held-Out & Multi-Token Weakness:** Unseen Indic UOR improved from `26.80%` to `22.00%` on `v2` (`-4.85 pp`), yet `41.87%` of held-out Indic rows are still overestimated ML-only, and `two_token_combo` (`70.27% -> 86.49%` on `v2`) plus `test_indic_seen` (`1.87% -> 4.67%` UOR) degraded under `3x` token dropout. Member 3's downgrade rules (`shared/rules.json`, evaluated later on `v3`) address seen/structured Indic patterns deterministically.
6. **One-Time Dictionary Load Cost:** Parsing and building the `81,118`-entry JS `Map` takes `~582 ms` total once per lazy-loaded tab session (`137.68 ms` parse + `444.14 ms` prepare), though inference afterward is sub-millisecond.
7. **Known regressions:** test_indic_seen macro-F1 fell from 0.764 (baseline) to 0.718 (final, ML-only); two_token_combo is weak ML-only (the rules roughly halve its overestimation).
8. **Repeated and keyboard patterns:** the model overrates some repeated words and keyboard/number patterns that zxcvbn rates Weak (e.g. BecklesBeckles, 3579035790); there is no repeated-substring feature.
9. **Indic features:** on test_indic_heldout_v2 a 24-feature model with the same token-dropout (macro-F1 0.5795, UOR 20.5%) is not measurably worse than the shipped model (0.5465, 22.0%); confidence intervals overlap, so the dictionary and trigram features gave no measurable benefit on unseen Indic names. The v2 sets were evaluated as a second look; the shipped model was not changed because of this.

---

## 4. Latency & Serialized Size (Node `v24.22.1`, Phase 3 Benchmark)

| Artifact / Metric | Raw Size | Gzipped Size | Load Time (`JSON.parse` + `prepare`) | Per-Password (`extract + predict`) / Ablation |
| :--- | ---: | ---: | ---: | :--- |
| [shared/model.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/shared/model.json) | `1,639,990` B (`1.564` MB) | `463,062` B | `51.93 ms` + `15.70 ms` | Extract: mean `0.2395`, p50 `0.0947`, p95 `0.6281`, p99 `2.2911` ms |
| [shared/dict_ranks.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/shared/dict_ranks.json) | `1,289,794` B | `514,565` B (`518,004` B py) | `137.68 ms` + `444.14 ms` | Predict: mean `0.1602`, p50 `0.1025`, p95 `0.3124`, p99 `1.2359` ms |
| [shared/indic_trigrams.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/shared/indic_trigrams.json) | `87,922` B | `20,201` B (`19,846` B py) | `8.09 ms` + `9.19 ms` | Combined: mean `0.3996`, p50 `0.2427`, p95 `0.9554`, p99 `4.0337` ms *(budget `10 ms`)* |
| [shared/lexicon.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/shared/lexicon.json) | `39,770` B | `10,984` B | `2.51 ms` + `7.77 ms` | 12-group ablation: mean `0.8353`, p50 `0.7275`, p95 `1.7273`, p99 `2.4977` ms *(budget `100 ms`)* |

*(Browser extension timings may vary modestly from Node v24 CLI timings depending on site main-thread load.)*

---

## 5. Likely Judge Questions & Measured Answers

1. **Why did you use `3x` token-dropout augmentation?**  
   In Phase 3 we pre-registered a rule choosing `3x` masked copies over `2x` unless validation macro-F1 dropped below `0.91`, real-leak macro-F1 fell by `>0.005`, or validation OCR exceeded `0.8%`. All three checks passed (`0.9189` F1, `real-leak` gap `0.0006`, `0.35%` OCR), selecting `3x` (`175,869` training rows).
2. **Is your `0.9008` / `0.9123` macro-F1 just copying `zxcvbn`?**  
   Partly, and we say so. The labels are zxcvbn tiers, and 4 of our 30 features use word lists derived from zxcvbn's own lists. We measured it: 24 structural features alone give macro-F1 0.82 on test_general_v2; adding a small dictionary built only from our own training data gives 0.83; the zxcvbn-derived lists give 0.90. So most of the general-password gain comes from those lists, and 0.90 should be read as agreement with zxcvbn, not proof of real-world accuracy. What is independent: the model never sees zxcvbn scores or guesses, the train–validation gap is about 0.01, there is no exact password overlap, and its predictions correlate with breach-popularity rank (Spearman 0.40 without the lists, 0.53 with them). Where zxcvbn is blind (unseen Indic names) we add token-dropout training and deterministic rules, which reduce overestimation on our synthetic held-out sets but do not eliminate it.
3. **Why did unseen Indic UOR only drop to `22.00%` (instead of `<5%`)?**  
   Because once held-out Indic words are removed from every dictionary, the model has no lookup for them; it only sees length, structure and character-pattern cues. Token-dropout augmentation lowered UOR on v2 from 26.8% to 22.0%; a simpler 24-feature model with the same augmentation scores 20.5% (difference within noise), so the dictionary and trigram features gave no measurable extra benefit. The 5 hybrid rules cut it further on the clean v3 set (24.4% → 16.1%), but about 16% remains. All Indic test sets are synthetic and share one generator.
4. **Why not just bundle and call `zxcvbn` directly for classification?**  
   Plain `zxcvbn` is blind to Indian names, cities, and transliterated words (our core motivation), and doesn't learn numeric/structural risk or support fast 12-group feature ablation explanations. Our hybrid pipeline keeps plain `zxcvbn` strictly for baseline display while pairing learned `XGBoost` predictions with Member 3's downgrade rules.
5. **What happens to held-out Indic tokens inside `shared/dict_ranks.json` (`A'-substr`)?**  
   During `ml/build_feature_data.py`, every `[a-z]{3,}` word whose raw or leet-normalised form equals or contains any `>=4`-char held-out Indic token is removed (`807` entries removed out of `81,925`, including English collateral words like `martha` containing `artha` and `american` containing `meri`). Automated tests assert `0` exact or substring held-out leaks remain.
6. **Why did `two_token_combo` get worse (`70.3% -> 86.5%` UOR on `v2`) and `test_indic_seen` UOR rise (`1.87% -> 4.67%`)?**  
   `3x` token-dropout copies deliberately present Indian words with `has_indic_token = 0`, reducing tree reliance on seen lexicon flags and shifting predictions on long multi-word / two-token strings (`10–18` chars without year suffixes) toward `Strong`. This traded `seen` Indic UOR (`1.87% -> 4.67%`) for `-4.85 pp` better generalization on unseen Indic passwords (`26.80% -> 22.00%`).
7. **Why can't we directly compare `test_general` v1 (`0.9123`) against `test_general_v2` (`0.9008`)?**  
   The `seclists_common_10k` pool was completely consumed when building `v1`, and unused seen Indic rows were exhausted, giving `test_general_v2` a harder source composition (`4,827` RockYou, `5,529` Top-1M, `5,266` Strong, `2,378` counter-example Indic). All model comparisons must therefore contrast Baseline vs Final on the *identical* file.
8. **Why didn't you test `test_indic_heldout_v3` yet?**  
   `test_indic_heldout_v3.csv` (seed `777`, `3,000` rows, `750`/tier) was frozen cleanly with zero overlap across all 8 other splits and intentionally kept closed so Member 3 can perform one clean, uncontaminated evaluation of the combined hybrid (`ML + shared/rules.json`) system.
9. **Why store XGBoost thresholds/leaves as exact 9-digit `float32` instead of 6-decimal rounding?**  
   In Phase 1, 6-decimal rounding of XGBoost split thresholds caused `16/18,049` validation prediction flips (`max |Δprob| = 0.5497`) due to `<` boundary sensitivity. Exporting exact `float32` values from `save_model(format="json")` eliminates this: we observed `0` flips across all `18,049` val rows and `0` flips across the `2,000`-row test audit.
10. **How tightly do the Python and JavaScript implementations match?**  
    Using `Math.fround()` across all 30 features and strict `<` tree comparisons, JavaScript achieves `100%` IEEE-754 float32 bit-equality (`159,000/159,000` values over `5,300` cases and `9,060/9,060` over `302` golden tests), with `max |Δprob| = 2.967e-8` and `0` tier mismatches.
11. **Why not report 4-class macro-F1 on `test_freq_weak`?**  
    `test_freq_weak.csv` contains exclusively `2,000` `Weak` ground-truth rows (`0` Moderate/Strong/Very Strong support), making macro-F1 undefined for the absent classes. Reporting class shares (`98.30%` predicted Weak vs `84.65%` baseline) and UOR (`0.45%` vs `1.65%`) accurately measures frequent-leak capture.
12. **What is the memory/latency cost of `dict_ranks.json` and 12-group ablation in the extension?**  
    `dict_ranks.json` adds `514.6 KB` gzipped (`1.29 MB` raw) and takes `~582 ms` once (`JSON.parse` + `Map` construction) on the first password field interaction. Afterward, combined extraction + prediction averages `0.40 ms` (`0.96 ms` p95) and full 12-group ablation averages `0.84 ms` (`1.73 ms` p95, `58x` below the `100 ms` debounce).
13. **Why did continuous regression on `guesses_log10` lose to multiclass classification (`0.7819` vs `0.8315` in Phase 1)?**  
    Regressing `guesses_log10` with squared error spread tree capacity over extreme `20+`-digit `Very Strong` ranges, hurting separation across the narrow `Moderate` (`6–8`) and `Strong` (`8–10`) bands where `Strong` recall collapsed to `57.2%`. Multiclass XGBoost directly optimizes tier boundaries.
14. **Could out-of-fold trigram weights leak during inference?**  
    No. The five fold-masked trigram tables live strictly in offline memory during `ml/train_final.py` augmentation and are never saved or shipped. Inference reads only `shared/indic_trigrams.json`, which is fitted on the `70%` seen Indic lexicon vs `train.csv` real-leak background (`0` held-out tokens).

---

## 6. How the Model Developed (Report Paragraph)

We first built a 24-feature model from structural features (length, character classes, entropy, repeats, sequences, keyboard walks, years, leetspeak) plus our Indic lexicon and a small train-derived common-token list. It reached validation macro-F1 0.83 and served as the baseline. Error analysis showed 74.6% of its errors involved common English, name or password tokens missing from the 2,175-word common-token set. We therefore added four dictionary-rank features built from zxcvbn's static word lists (with every held-out Indic token removed), two Indic trigram features, and token-dropout augmentation. Validation macro-F1 rose to 0.92 and test_general_v2 macro-F1 to 0.90 (baseline 0.81). Because the labels come from zxcvbn, we then measured how much of this gain depends on zxcvbn's lists: most of it (about 80–87%), as reported in docs/notes-independence.md. The shipped model was selected on validation before the v2 test sets were used and was not changed afterwards.
