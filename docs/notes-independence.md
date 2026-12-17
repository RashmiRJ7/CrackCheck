# Independence & Memorisation Evidence Study (Member 2)

> **Purpose & Scope:** Quantifies how much of the shipped model's (`shared/model.json`, 30 features + 3x token-dropout) performance derives from independent structural/train features vs `zxcvbn`'s static frequency word lists (`A'-substr` in features `[24..27]`), tests rank correlation against raw breached-password popularity, audits large model-vs-oracle disagreements on validation, and checks train/val/test memorisation.
> - **Scripts:** [reproducibility/independence/source_b_features.py](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/reproducibility/independence/source_b_features.py), [reproducibility/independence/run_independence_study.py](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/reproducibility/independence/run_independence_study.py)
> - **Raw Results JSON:** [scratch/independence_results.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/scratch/independence_results.json)
> - **Eval Hygiene:** Models `(a)` and `(b)` were trained on `train.csv` and evaluated **once** on `test_general_v2.csv` and `test_indic_heldout_v2.csv` (`"reported, not used for selection"`). Model `(c)` test metrics are read from [reproducibility/final_eval_results.json](file:///c:/Users/rrjid/Desktop/Projects/CrackCheck/reproducibility/final_eval_results.json) without re-evaluation. `test_indic_heldout_v3`, `test_general`, `test_freq_weak`, and `test_indic_seen` were never opened.

---

## 1. Source B Construction & Exact Leave-One-Row-Out (LOO) Methodology

- **Dictionary Source B (`7,977` tokens, max length `14`, `63.96 KB` raw / `25.00 KB` gzipped):** Built exclusively from `train.csv` real-leak passwords (`source in {"rockyou", "seclists_top1m", "seclists_common_10k"}`) with zero `zxcvbn` word lists. Tokens are `[a-z]{3,}` runs extracted from both `lower(sanitize(pw))` and `normalise_leet(sanitize(pw))`, filtered to document frequency `DF >= 2`, and ranked by descending DF with ascending lexicographical tie-break `(-DF, token)`. Programmatically verified `0` held-out Indic tokens present.
- **Exact Leave-One-Row-Out (LOO) on Train & 3x Token-Dropout Copies:** To prevent in-sample label/frequency leakage on `train.csv`:
  1. For each original `train.csv` row `i` in `REAL_SOURCES`, its own token set `toks_i` is subtracted from global `df3` (`c_loo = df3[w] - 1` if `w in toks_i`, else `df3[w]`). Any token dropping below `c_loo < 2` is excluded for row `i`, and the exact LOO 1-based rank under `(-df_loo, token)` is computed via cumulative frequency buckets (`bisect_left` + adjustments for the other tokens in `toks_i`). Verified exact (`100/100` random real-leak rows) against brute-force full `Counter` re-sorting.
  2. For each 3x token-dropout masked copy `(i, fold_k)` (generated using the exact same `seed=42` 5-fold Indic assignment as `ml/train_final.py`), Source B applies BOTH LOO (`toks_i` subtracted) AND fold masking (`w not in fold_k` and `normalise_leet(w) not in fold_k`), matching how Model `(c)` masks `A'-substr` while keeping OOF F4 trigrams in `[28..29]`.
  3. Validation and test rows use the full `train`-built Source B rank table (`7,977` tokens) passed to `ml.features.compute_dict_and_estimator()` (exact same segmenter logic as `ml/features.py`).

---

## 2. Task 1 — Independence Ladder & Gain Decomposition

All three models share the identical `XGB_08` hyperparameters (`60` rounds, `max_depth=10`, `lr=0.1`, `min_child_weight=10`, `subsample=0.8`, `colsample=0.8`) and `3x` token-dropout augmentation.

### 2.1 Validation 5-Seed Summary (`n = 18,049`, seeds `1..5`, `mean ± std`)

| Model | Features | Val Macro-F1 | Val Accuracy | Val UOR |
|---|---|---:|---:|---:|
| **(a)** 24 orig + 3x dropout | `[0..23]` (0 dict, 0 trigram) | `0.8278 ± 0.0004` | `0.8585 ± 0.0003` | `4.14% ± 0.04%` |
| **(b)** Source B (LOO) + F4 + 3x | `[0..23] + Source B[24..27] + F4[28..29]` | `0.8442 ± 0.0007` | `0.8741 ± 0.0006` | `3.40% ± 0.04%` |
| **(c)** Shipped Final (`A'-substr`) + 3x | `[0..23] + A'-substr[24..27] + F4[28..29]` | `0.9196 ± 0.0007` | `0.9398 ± 0.0004` | `0.59% ± 0.02%` |

### 2.2 Clean v2 Test Sets (`seed 42`, `95%` bootstrap CI over `1,000` resamples — *reported, not used for selection*)

| Test File | Model | Macro-F1 `(95% CI)` | Accuracy `(95% CI)` | UOR `(95% CI)` |
|---|---|---|---|---|
| `test_general_v2` (`18,000`) | **(a)** 24 + 3x | `0.8220` `[0.8155, 0.8284]` | `0.8519` `[0.8467, 0.8572]` | `4.85%` `[4.29%, 5.40%]` |
| `test_general_v2` (`18,000`) | **(b)** Source B + F4 | `0.8322` `[0.8264, 0.8379]` | `0.8625` `[0.8576, 0.8673]` | `4.10%` `[3.58%, 4.60%]` |
| `test_general_v2` (`18,000`) | **(c)** Shipped *(stored)* | `0.9008` `[0.8958, 0.9057]` | `0.9229` `[0.9189, 0.9269]` | `1.32%` `[1.03%, 1.63%]` |
| `test_indic_heldout_v2` (`3,000`) | **(a)** 24 + 3x | `0.5795` `[0.5620, 0.5978]` | `0.5927` `[0.5747, 0.6100]` | `20.53%` `[17.74%, 23.44%]` |
| `test_indic_heldout_v2` (`3,000`) | **(b)** Source B + F4 | `0.5731` `[0.5555, 0.5906]` | `0.5873` `[0.5707, 0.6047]` | `20.93%` `[18.11%, 23.93%]` |
| `test_indic_heldout_v2` (`3,000`) | **(c)** Shipped *(stored)* | `0.5465` `[0.5291, 0.5630]` | `0.5637` `[0.5457, 0.5807]` | `22.00%` `[19.02%, 24.94%]` |

### 2.3 Gain Decomposition (`(a) → (c)` Breakdown)

| Metric | `(a)` | `(b)` | `(c)` | Total `(c−a)` | Indep. `(b−a)` | `zxcvbn` lists `(c−b)` | % Indep. | % `zxcvbn` lists |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` 5-seed Macro-F1 | `0.8278` | `0.8442` | `0.9196` | `+0.0918` | `+0.0164` | `+0.0754` | **`17.8%`** | **`82.2%`** |
| `test_general_v2` Macro-F1 | `0.8220` | `0.8322` | `0.9008` | `+0.0788` | `+0.0103` | `+0.0686` | **`13.0%`** | **`87.0%`** |
| `test_general_v2` UOR | `4.85%` | `4.10%` | `1.32%` | `-3.53 pp` | `-0.75 pp` | `-2.78 pp` | **`21.2%`** | **`78.8%`** |
| `test_indic_heldout_v2` Macro-F1 | `0.5795` | `0.5731` | `0.5465` | `-0.0330` | `-0.0064` | `-0.0266` | — | — |
| `test_indic_heldout_v2` UOR | `20.53%` | `20.93%` | `22.00%` | `+1.47 pp` | `+0.40 pp` | `+1.07 pp` | — | — |

Differences on `test_indic_heldout_v2` are within bootstrap noise (confidence intervals overlap), so no decomposition is claimed.

On general passwords about 80–87% of the lift from the 24-feature model comes from the 81,118-token zxcvbn-derived lists rather than the 7,977-token train-derived Source B. This ladder cannot separate dictionary SIZE from alignment with the labeller: Source B is a lower bound for what an independent dictionary could give, not a size-matched control. On unseen held-out Indic words, neither the dictionary features nor the trigram features gave a measurable benefit over the 24-feature model with token-dropout (macro-F1 0.5795 vs 0.5465, UOR 20.5% vs 22.0%, confidence intervals overlap). The Indic improvement over the first baseline (UOR 26.8% to about 22%) therefore appears to come mainly from token-dropout augmentation. Dictionary and trigram effects cannot be separated here because (b) adds both at once.

---

## 3. Task 2 — Popularity-Rank Check (Independent of `zxcvbn` Labels)

- **Matched Subset:** `5,818 / 5,818` (`100.0%`) of `val.csv` rows with `source == "seclists_top1m"` matched exact 1-based line positions in `data/raw/seclists_top1m.txt` (rank range `1` to `999,721`, median `273,796`).
- **Spearman Correlation (`log10(rank)` vs predicted expected tier `sum(p_t * t)` or oracle `guesses_log10`):**

| Target Variable | Spearman `rho` | `p`-value |
|---|---:|---|
| Model `(a)` `E[tier]` (`24 + 3x`) | `0.4036` | `6.47e-227` |
| Model `(b)` `E[tier]` (`Source B + F4 + 3x`) | `0.4323` | `1.12e-263` |
| Model `(c)` `E[tier]` (Shipped `30 + 3x`) | `0.5284` | `< 1e-300` |
| Oracle `zxcvbn` `guesses_log10` | `0.7876` | `< 1e-300` |

- **Caveats:**
  1. **Narrow rank range:** All `5,818` rows belong to `seclists_top1m` (already common leaked passwords; no tail random/long passphrases are in the ranking), which compresses dynamic range.
  2. **Partly by construction for Source B:** `Source B` was built from `train.csv` real-leak DF including `seclists_top1m`, so its `0.404 → 0.432` jump is partly frequency overlap with the same distribution. Even so, Model `(a)` (which uses zero `zxcvbn` word lists and zero Source B ranks) recovers a monotonic rank correlation (`rho = 0.404`), and adding `A'-substr` lifts it to `0.528`. The model's expected tier has only four levels while `zxcvbn`'s `guesses_log10` is continuous, so the `0.53` vs `0.79` comparison is not like-for-like; do not read it as the model being far worse than `zxcvbn`.

---

## 4. Task 3 — Validation Disagreement Audit (Shipped Model `(c)` vs Oracle Tier)

Out of `n = 18,049` validation rows:
- **Exact tier agreement:** `16,950` (`93.91%`)
- **1-tier disagreements:** `1,023` (`5.67%`) — of these, **`383 / 1,023` (`37.44%`)** fall within **`0.25` `log10` guesses** of a `zxcvbn` cut (`log10(1e6+5)`, `log10(1e8+5)`, `log10(1e10+5)`), and `605 / 1,023` (`59.14%`) fall within `0.50` `log10` guesses.
- **Disagreements of 2+ tiers:** **`76` (`0.42%`)** — `45` overestimates (`+2`/`+3`) and `31` underestimates (`-2`/`-3`), including `8` cases differing by `3` tiers.

**20 Examples of `>= 2`-Tier Disagreements on `val.csv` (`seed 42` deterministic sample across `+` and `-`):**

| Password | Source | Oracle Tier (`guesses_log10`) | Model `(c)` Tier | Diff | Pattern type (by inspection, unverified) |
|---|---|---|---:|---:|---|
| `BecklesBeckles` | `rockyou` | Weak (`5.640`) | Very Strong | `+3` | repeated unit |
| `4815162342LOST` | `seclists_top1m` | Weak (`4.417`) | Very Strong | `+3` | keyboard/number pattern |
| `021004andrew` | `rockyou` | Weak (`5.869`) | Strong | `+2` | date/year |
| `3579035790` | `rockyou` | Weak (`4.346`) | Strong | `+2` | repeated unit |
| `amtadriana` | `rockyou` | Weak (`5.997`) | Strong | `+2` | other |
| `dozerdozer2` | `rockyou` | Weak (`5.459`) | Strong | `+2` | repeated unit |
| `jaminayejaminaye` | `rockyou` | Moderate (`7.457`) | Very Strong | `+2` | repeated unit |
| `n25251325` | `rockyou` | Weak (`5.422`) | Strong | `+2` | keyboard/number pattern |
| `scarletscarlet` | `rockyou` | Weak (`3.480`) | Strong | `+2` | repeated unit |
| `123321qaZ` | `seclists_top1m` | Weak (`4.637`) | Strong | `+2` | keyboard/number pattern |
| `147258369` | `seclists_top1m` | Weak (`2.630`) | Strong | `+2` | keyboard/number pattern |
| `3rJs1la7qE` | `seclists_top1m` | Weak (`5.279`) | Strong | `+2` | other |
| `domainlock2005` | `seclists_top1m` | Weak (`3.917`) | Strong | `+2` | date/year |
| `quant4307s` | `seclists_top1m` | Weak (`3.837`) | Strong | `+2` | other |
| `yeksihwwhiskey` | `seclists_top1m` | Moderate (`6.737`) | Very Strong | `+2` | other |
| `0363603103636920` | `rockyou` | Very Strong (`12.442`) | Weak | `-3` | long digits |
| `20983379v` | `rockyou` | Strong (`8.395`) | Weak | `-2` | long digits |
| `loveaaron2` | `rockyou` | Strong (`8.001`) | Weak | `-2` | other |
| `ququqaqaqiqi` | `seclists_top1m` | Strong (`8.175`) | Weak | `-2` | repeated unit |
| `Humara2009` | `synthetic_indic` | Strong (`8.000`) | Weak | `-2` | date/year |

Large overestimates (model above oracle) are concentrated in repeated words and simple keyboard/number patterns (e.g. `BecklesBeckles`, `scarletscarlet`, `3579035790`, `147258369`), which `zxcvbn`'s repeat and spatial matchers rate Weak; the feature set has no repeated-substring feature. This is a known limitation.

---

## 5. Task 4 — Memorisation & String Overlap Checks

### 5.1 Train vs Val Macro-F1 Gap (`seed 42`)

| Model | Train F1 (Original `144,750`) | Train F1 (Full 3x Aug `175,869`) | Val F1 (`18,049`) | Gap (`Orig − Val`) | Gap (`Aug − Val`) |
|---|---:|---:|---:|---:|---:|
| **(a)** 24 + 3x | `0.8423` | `0.8435` | `0.8276` | `+0.0147` | `+0.0159` |
| **(b)** Source B + F4 + 3x | `0.8627` | `0.8671` | `0.8438` | `+0.0189` | `+0.0233` |
| **(c)** Shipped `30 + 3x` | `0.9327` | `0.9294` | `0.9189` | `+0.0137` | `+0.0105` |

### 5.2 Password & Lowercase-Stem Overlap vs `train.csv` (`144,750` unique rows; counts only)

| Split | `n` | Exact String Overlap | Lowercase Alpha-Only Stem (`len>=3`) Overlap | Lowercase Trailing-Stripped Stem (`len>=3`) Overlap |
|---|---:|---:|---:|---:|
| `val.csv` | `18,049` | `0` (`0.00%`) | `2,900` (`16.07%`) | `2,451` (`13.58%`) |
| `test_general_v2.csv` | `18,000` | `0` (`0.00%`) | `1,915` (`10.64%`) | `1,475` (`8.19%`) |

*(All splits are `0.00%` exact-duplicate disjoint from `train.csv`; stem overlap of `8%–16%` reflects shared English/Indic base stems with varying digits/symbols/casing across splits, and `train-val` F1 gaps stay tight at `1.05–1.37 pp` for the shipped model.)*

---

## Limitations of this study

- **(b) uses a much smaller dictionary than (c):** Source B has `7,977` train-derived tokens whereas `(c)` uses `81,118` `A'-substr` tokens, so `(b)` vs `(c)` cannot isolate vocabulary size from alignment with the labeller.
- **Single test evaluation for `(a)` and `(b)`:** Each model was evaluated once on the v2 test sets at seed `42` (no seed variation measured on test).
- **Coarse popularity correlation metric:** Expected tier `sum(p_t * t)` has only four discrete levels (`0..3`), unlike continuous `guesses_log10`.
- **Synthetic Indic sets:** The Indic test sets are synthetically generated and share a single template generator.
- **Oracle-derived labels:** Ground-truth labels come from `zxcvbn`, so nothing in this study directly measures real-world attacker cracking behaviour.
- **Local data required to rerun:** Reproducing these results requires local `data/` files that are not tracked in git (run `reproducibility/independence/run_independence_study.py` with the `.venv-ml` python).

---

## 6. Recommended Honest Wording for the Final Report

CrackCheck's labels are tiers computed by zxcvbn (with our full Indic lexicon supplied as user input); they are a proxy for strength, not measured cracking data. The model never receives zxcvbn scores, guesses or feedback. Twenty-six of its 30 features do not use zxcvbn's word lists (they do share the Indic lexicon, which the labeller also saw). Four features (DictFrequency, indices 24–27) use rank lists derived from zxcvbn's own word lists, cleaned of held-out Indic tokens. An ablation ladder shows these four features account for most of the general-password gain: validation macro-F1 0.828 (24 features) → 0.844 (adding a small 7,977-token dictionary built only from our training data) → 0.920 (zxcvbn-derived 81,118-token lists); on test_general_v2, 0.822 → 0.832 → 0.901. The ladder cannot separate the effect of dictionary size from alignment with the labeller. High general-password accuracy therefore partly reflects agreement with zxcvbn and should not be read as independent validation against real attackers. The model is not simply memorising: the train–validation gap is about 0.01, there is no exact password overlap, and even the dictionary-free model's predictions correlate with breach-popularity rank (Spearman 0.40; shipped model 0.53). On unseen (held-out) Indic names, the dictionary and trigram features gave no measurable benefit over the 24-feature model (macro-F1 0.58 vs 0.55, UOR 20.5% vs 22.0%, overlapping confidence intervals); the improvement over our first baseline appears to come mainly from token-dropout augmentation, with the deterministic rules providing the rest. The Indic test sets are synthetic and share a generator. A known weakness is repeated words and some keyboard or number patterns that zxcvbn rates Weak but the model rates Strong.
