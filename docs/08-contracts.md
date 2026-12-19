# 08 — Interfaces & Contracts

This document defines the canonical APIs and JSON schemas shared across Python (`ml/`), `shared/`, and JavaScript (`extension/`).

> **Alignment Rule:** Sections marked **`TO BE FILLED in Day 1 alignment hour`** are intentional stubs. They MUST be finalized during the Day 1 Alignment Hour and **frozen by Day 1 evening** (with one final feature-change window at Day 2 noon).

---

## 1. `analyze(pw)` Output Contract (`extension/lib/analyze.js` & `ml/hybrid.py`)

**Status:** **LOCKED** (Confirm details in Day 1 alignment hour)

Given a password string `pw`, the estimator returns:

```json
{
  "tier": "Weak",
  "band": "< 10^6 guesses",
  "confidence": 0.91,
  "reasons": [
    { "source": "rule", "text": "Contains an Indian city/greeting token followed by a 4-digit year." },
    { "source": "ablation", "text": "Approximate influence: low character-set diversity reduced strength." }
  ],
  "zxcvbnTier": "Strong"
}
```

### Field Specifications
| Field | Type | Rules & Allowed Values |
| :--- | :--- | :--- |
| `tier` | `string` | Final hybrid tier: `"Weak"`, `"Moderate"`, `"Strong"`, or `"Very Strong"`. Computed as `min(ML_tier, rule_cap)`. |
| `band` | `string` | Guessability band derived strictly from the **FINAL** `tier` (after rule downgrade): `"< 10^6"`, `"10^6 - 10^8"`, `"10^8 - 10^10"`, `">= 10^10"`. |
| `confidence` | `number \| null` | Predicted class probability for the chosen `tier` from `shared/model.json`, **OR `null` when a deterministic rule overrode (downgraded) the ML model's tier**. |
| `reasons` | `Array<{ source, text }>` | Non-empty human-readable explanation list. Each item has `source`: `"rule"` or `"ablation"`, and `text`: plain-English explanation (ablation items clearly framed as approximate influence). |
| `zxcvbnTier` | `string` | Output of plain `zxcvbn` (`4.4.x`) mapped identically from score: `0–1 -> "Weak"`, `2 -> "Moderate"`, `3 -> "Strong"`, `4 -> "Very Strong"`. |

> **Internal Rules Evaluator Contract (`CrackRules.evaluate` / `ml/hybrid.py`):** Accepts `(password, rulesJson, lexiconJson, features)` and returns `{ ruleCapIndex, ruleCap, ruleReasons }` where `ruleCapIndex` is an integer `0..3` (`3` = no cap), `ruleCap` is its corresponding tier string, and `ruleReasons` is a flat array of `{ source: "rule", text: string }` objects (never double-wrapped by `analyze.js`).

---

## 2. Feature Specification (`ml/features.py` & `extension/lib/features.js`)

> **Status: AGREED v1.1 (Phase 3) – extended from 24 to 30 features across 12 groups.**

### 2.1 Global Parity & Input Rules (D12)
- **Input Domain:** Printable ASCII `0x20`–`0x7E`.
- **Canonical Pipeline (in this exact order):**
  1. **SANITIZE:** Split the string into code points (Python: iterate `str`; JS: `Array.from(pw)`). Replace every code point outside `0x20`–`0x7E` (non-ASCII, emoji, control chars, tab, newline, DEL) with `"?"`. One code point becomes exactly one `"?"`.
  2. **CAP:** Truncate to the first `128` code points. This is done **AFTER** sanitizing. The result is `raw`. Case is preserved; `n = len(raw)`.
  3. **NORMALISE:** `norm = lowercase(raw)`, then apply the leet map char by char. This is length-preserving (`len(norm) == len(raw)`). Lowercase **only after** sanitizing (Unicode lowercasing differs between Python and JS).
- **Empty String & Guarded Division:** Empty string `""` produces `0` (`0.0`) for all 30 features (never `NaN` or `Infinity`). Every division is guarded: if the denominator is `0`, the result is `0`.
- **ASCII Range Checks Only:** Use explicit ASCII code-point range checks (`0x61`–`0x7A` for `[a-z]`, `0x41`–`0x5A` for `[A-Z]`, `0x30`–`0x39` for `[0-9]`). **NEVER** use `isalpha`/`isdigit`/`\w`/`\d` (which are Unicode-aware). `letter = [A-Za-z]`, `digit = [0-9]`, `symbol = any other sanitized char`, including space (`0x20`) and `"?"`.
- **Logarithm:** Use base-2 `log2` (`math.log2` / `Math.log2`), never `Math.log(x) / Math.log(2)`.
- **Precision (`float32` Parity):** All features are computed in `float64`, then cast to `float32` (Python: `numpy.float32`; JS: `Math.fround()` on **EVERY** feature). Ints and bools are emitted as `0.0`/`1.0` `float32` values in the final vector.
- **Entropy Tolerance:** Shannon entropy calculations in Python and JS must agree within `1e-6` (and with ascending code-point summation order should match bit-for-bit in `float32`).
- **Output Order:** Matches the `FEATURE_NAMES` order below. Feature groups are contiguous.
- **Out-of-Domain Dataset Rows:** Member 1 drops rows containing code points outside `0x20`–`0x7E` and rows longer than `128` code points (before labelling) from train/val/test, and records both dropped counts (`non-ASCII`, `>128`) separately in `data/test_manifest.json`. Unicode passwords are out of scope and must be disclosed in report limitations.
- **Leetspeak Map (single normaliser; Member 3's `shared/rules.json` MUST use the identical map):**
  - `@ -> a`, `4 -> a`, `0 -> o`, `1 -> i`, `3 -> e`, `$ -> s`, `5 -> s`, `7 -> t`
  - **Note:** `1 -> i` is **FINAL** (confirmed on `train.csv` real rows: `1 -> i` beat `1 -> l` 31–4 on flanked leetspeak and 20–6 on `shared/lexicon.json`). Not applied: `!`, `2`, `8`, `9` (deliberate).
- **Lexicon & Auxiliary Sources:** `IndicLexicon` and `CommonTokens` read only `shared/lexicon.json` (70% split). `DictFrequency` reads `shared/dict_ranks.json` (`A'-substr`, zero held-out substrings). `IndicNameLikeness` reads `shared/indic_trigrams.json` (fit from `shared/lexicon.json` + `train.csv`). Never read `data/lexicon_full.json` in inference/feature code.
- **Anti-Leakage Rule (D13 Amended):** `zxcvbn` scoring outputs (`score`, `guesses`, `feedback`) are never used as ML features; `est_log10_guesses` implements our own deterministic greedy segmenter over `shared/dict_ranks.json`.

### 2.2 Lexicon Matching Algorithm (Shared by `IndicLexicon` and `CommonTokens`)

```text
tokens = set of lexicon tokens (lowercase [a-z], length >= 4)   # sets, never order-dependent
maxTok = longest token length in the set (0 if empty)
i = 0; covered = 0; longest = 0
while i < n:
    found = 0
    for L from min(n - i, maxTok) down to 4:
        if norm[i:i+L] in tokens: found = L; break
    if found > 0: covered += found; longest = max(longest, found); i += found
    else: i += 1
```

- **Substring Semantics:** Matches are **SUBSTRING** matches on `norm`: non-overlapping, anchored at the earliest position, longest-first. `"password!"` still matches `"password"`. This is intentional for features. Whole-token semantics belong to `shared/rules.json` (D10) and must be stated there explicitly.
- **Independent Runs:** Run once per lexicon: `INDIC` set = union of all lists under `categories`; `COMMON` set = `common_tokens`. A word may fire both; that is fine.
- **Coverage:** `coverage = covered / n` (`0` if `n == 0`).

### 2.2a Dictionary Frequency, Greedy Guess Estimator & Indic Name-Likeness (Features 25–30)

- **Greedy Segmentation (`est_log10_guesses`) & Rank/Remainder (`dict_best_log10_rank`, `dict_char_coverage`, `uncovered_bruteforce_bits`):**
  ```text
  ranks = cleaned map [a-z]{3,} -> rank >= 1 (from shared/dict_ranks.json)
  pool_all = 26*(has_lower) + 26*(has_upper) + 10*(has_digit) + 33*(has_symbol)   # on raw
  bf_char = log10(max(2, pool_all))
  best_rank_log10 = 6.0   # DICT_RANK_SENTINEL if no >=3 dictionary substring matches

  # Pass 1: greedy left-to-right segmentation minimizing log10 guesses
  i = 0; est_seg = 0.0; n_segs = 0; uncovered_raw = []
  while i < n:
      best_gain = 0.0; best_len = 0; best_cost = 0.0   # strict '>' tie-break; candidate order:
      1) Year raw[i:i+4] in 1900..2099:
         cost = log10(200.0); gain = 4 * bf_char - cost
      2) Repeat run r_len >= 3 identical chars in raw:
         cost = log10(max(2, pool_all) * r_len); gain = r_len * bf_char - cost
      3) Monotonic ASCII letter/digit sequence s_len >= 3 in lower(raw) (step +1 or -1):
         cost = log10(26.0 * s_len); gain = s_len * bf_char - cost
      4) Dictionary substrings in ranks matching norm[i:i+L] for L = min(n-i, maxTok) down to 3:
         lr = log10(rank); best_rank_log10 = min(best_rank_log10, lr)
         pen = (0.45 if raw[i:i+L] mixes [A-Z] and [a-z] else 0.0) + (0.6 if any ch in raw[i:i+L] is in LEET_MAP else 0.0)
         cost = lr + pen; gain = L * bf_char - cost
      if best_len > 0: est_seg += best_cost; n_segs += 1; i += best_len
      else: uncovered_raw.append(raw[i]); i += 1
  if uncovered_raw:
      est_seg += len(uncovered_raw) * log10(max(2, pool(uncovered_raw))); n_segs += 1
  if n_segs > 1:
      est_seg += log10(factorial(min(n_segs, 6)))
  est_log10_guesses = min(est_seg, n * log10(max(2, pool_all)))

  # Pass 2: pure longest-first non-overlapping dictionary scan for coverage & remainder bits
  j = 0; covered = 0; f1_uncov = []
  while j < n:
      longest L in min(n-j, maxTok)..3 with norm[j:j+L] in ranks (updates best_rank_log10 too)
      if found L: covered += L; j += L else: f1_uncov.append(raw[j]); j += 1
  dict_char_coverage = covered / n
  uncovered_bruteforce_bits = len(f1_uncov) * log2(pool(f1_uncov))   # 0.0 if f1_uncov empty
  ```
- **Indic Trigram Name-Likeness (`indic_trigram_llr`, `longest_alpha_run_len`):**
  1. Lowercase `raw` and apply `LEET_MAP`, keeping consecutive `[0-9]` runs of length `>= 2` unchanged (`_norm_leet_single_digits`, preserving years/digit suffixes like `"1990"`).
  2. Scan left-to-right for maximal `[a-z]+` runs; keep `best_run` where strictly `len(run) > len(best_run)` (leftmost wins ties).
  3. `longest_alpha_run_len = len(best_run)` (`0` if none). If `len(best_run) < 2`, `indic_trigram_llr = 0.0`; else compute mean of `llr[tri]` (`default_llr = 0.0`) over all trigrams of `"^" + best_run + "$"`.

### 2.3 Feature Table (30 Features, 12 Groups)

| # | Feature | Definition / Formula | Group | Type | Edge Cases |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `length` | `n` (code-point count after sanitize and 128-char cap) | `Length` | `int` | Empty -> `0`; length > 128 capped at `128`. |
| 2 | `naive_entropy_bits` | `n * log2(pool)`, where `pool = 26*(n_lower>0) + 26*(n_upper>0) + 10*(n_digit>0) + 33*(n_symbol>0)` | `Length` | `float32` | `pool == 0` (empty) -> `0.0`; full printable ASCII `pool = 95`. |
| 3 | `n_lower` | Count of `[a-z]` (`0x61`–`0x7A`) in `raw` | `CharClasses` | `int` | Empty -> `0`; non-ASCII `"?"` is not counted. |
| 4 | `n_upper` | Count of `[A-Z]` (`0x41`–`0x5A`) in `raw` | `CharClasses` | `int` | Empty -> `0`. |
| 5 | `n_digit` | Count of `[0-9]` (`0x30`–`0x39`) in `raw` | `CharClasses` | `int` | Empty -> `0`. |
| 6 | `n_symbol` | `n - n_lower - n_upper - n_digit` (includes `" "` `0x20` and `"?"`) | `CharClasses` | `int` | Empty -> `0`. |
| 7 | `n_classes` | `(n_lower > 0) + (n_upper > 0) + (n_digit > 0) + (n_symbol > 0)` (`0..4`) | `CharClasses` | `int` | Empty -> `0`; symbols only -> `1`. |
| 8 | `shannon_entropy` | `-sum(p * log2(p))` over distinct chars of `raw` (case-sensitive), `p = count / n`; iterate distinct chars in ascending code-point order | `Entropy` | `float32` | Empty -> `0.0`; single repeated char -> `0.0`; Python/JS within `1e-6`. |
| 9 | `max_repeat_run` | Longest run of identical consecutive chars in `raw` (case-sensitive) | `RepeatsSequences` | `int` | Empty -> `0`; any non-empty string -> `>= 1`. |
| 10 | `unique_char_ratio` | `(number of distinct chars in raw, case-sensitive) / n` | `RepeatsSequences` | `float32` | Empty (`n == 0`) -> `0.0`; range `[0.0, 1.0]`. |
| 11 | `longest_sequence_run` | On `lowercase(raw)`: max length of a contiguous run where each adjacent pair is both `[a-z]` or both `[0-9]` with code-point step fixed at `+1` for the whole run or `-1` for the whole run (`abc`, `321`) | `RepeatsSequences` | `int` | Empty -> `0`; non-empty -> `>= 1`; symbols never extend a run; direction change (`aba`) starts a new run of len 2. |
| 12 | `longest_keyboard_walk` | On `lowercase(raw)`: rows `"1234567890"`, `"qwertyuiop"`, `"asdfghjkl"`, `"zxcvbnm"`; adjacent = same row and `abs(idx_diff) == 1`; walk keeps one fixed direction (`+1` or `-1`) for the whole run (`qwe`, `poi`) | `KeyboardWalk` | `int` | Empty -> `0`; non-empty -> `>= 1`; chars not on a row have no neighbours; same-row only in v0 (cross-row deferred to Day 2 noon). |
| 13 | `ends_with_year` | `1` if `n >= 4` and last 4 chars of `raw` are `[0-9]` and `1900 <= int(raw[-4:]) <= 2099`, else `0` | `YearsSuffix` | `bool` | `n < 4` -> `0`; years outside `[1900, 2099]` -> `0`. |
| 14 | `has_year_anywhere` | `1` if any sliding 4-char window `raw[i:i+4]` (`0 <= i <= n-4`) consists of `[0-9]` with `1900 <= int(window) <= 2099`, else `0` | `YearsSuffix` | `bool` | `n < 4` -> `0`; checks all 4-digit windows regardless of surrounding chars. |
| 15 | `trailing_digit_len` | Count of consecutive `[0-9]` chars at the very end of `raw` | `YearsSuffix` | `int` | Empty or ends with non-digit -> `0`. |
| 16 | `leet_count` | Count of indices `i` in `1..n-2` where `raw[i]` is in `{@,4,0,1,3,$,5,7}` AND both `raw[i-1]` and `raw[i+1]` are `[A-Za-z]` | `Leetspeak` | `int` | `n < 3` -> `0`; boundary chars (`0`, `n-1`) never counted; e.g. `p4ssw0rd` -> `2`, `Password@123` -> `0`, `word1` -> `0`. |
| 17 | `word_plus_suffix` | `1` if `raw` is `>= 1` `[A-Za-z]` followed by `>= 1` non-letters through the end (no `[A-Za-z]` after first non-letter), else `0`; implement without regex | `Structure` | `bool` | Empty, letters-only, or starts with non-letter -> `0`; `Password@123` -> `1`. |
| 18 | `capitalised_first_only` | `1` if `n >= 2` and `raw[0]` in `[A-Z]` and `n_upper == 1`, else `0` | `Structure` | `bool` | `n < 2` -> `0`; all-lowercase or >1 uppercase -> `0`. |
| 19 | `has_indic_token` | `1` if `longest_indic_token_len > 0`, else `0` | `IndicLexicon` | `bool` | Empty string or empty `INDIC` set -> `0`. |
| 20 | `indic_coverage` | `covered / n` from Section 2.2 using `INDIC` set (`categories` union) | `IndicLexicon` | `float32` | `n == 0` -> `0.0`; non-overlapping longest-first substring sum divided by `n`. |
| 21 | `longest_indic_token_len` | `longest` from Section 2.2 using `INDIC` set | `IndicLexicon` | `int` | Empty string or no match >= 4 -> `0`. |
| 22 | `has_common_token` | `1` if `longest_common_token_len > 0`, else `0` | `CommonTokens` | `bool` | Empty string or empty `COMMON` set -> `0`. |
| 23 | `common_coverage` | `covered / n` from Section 2.2 using `COMMON` set (`common_tokens`) | `CommonTokens` | `float32` | `n == 0` -> `0.0`; non-overlapping longest-first substring sum divided by `n`. |
| 24 | `longest_common_token_len` | `longest` from Section 2.2 using `COMMON` set | `CommonTokens` | `int` | Empty string or no match >= 4 -> `0`. |
| 25 | `dict_best_log10_rank` | Minimum `log10(rank)` over all dictionary substrings (`len >= 3`) on `norm` | `DictFrequency` | `float32` | Empty -> `0.0`; no match -> `6.0` (`DICT_RANK_SENTINEL`). |
| 26 | `dict_char_coverage` | `covered / n` from Section 2.2a longest-first non-overlapping scan (`len >= 3`) | `DictFrequency` | `float32` | Empty -> `0.0`; range `[0.0, 1.0]`. |
| 27 | `est_log10_guesses` | Greedy segmenter estimate in `log10` guesses (Section 2.2a) | `DictFrequency` | `float32` | Empty -> `0.0`; capped at `n * log10(max(2, pool_all))`. |
| 28 | `uncovered_bruteforce_bits` | `len(uncovered) * log2(pool(uncovered))` outside Pass 2 dictionary cover | `DictFrequency` | `float32` | Empty or fully covered -> `0.0`. |
| 29 | `indic_trigram_llr` | Mean character-trigram LLR (`shared/indic_trigrams.json`) on `^best_run$` | `IndicNameLikeness` | `float32` | `len(best_run) < 2` -> `0.0`; unseen trigrams default `0.0`. |
| 30 | `longest_alpha_run_len` | Length of leftmost longest `[a-z]+` run after single-digit leet normalisation | `IndicNameLikeness` | `int` | Empty or no `[a-z]` char -> `0`. |

### 2.4 Canonical `FEATURE_NAMES` Order

```json
[
  "length",
  "naive_entropy_bits",
  "n_lower",
  "n_upper",
  "n_digit",
  "n_symbol",
  "n_classes",
  "shannon_entropy",
  "max_repeat_run",
  "unique_char_ratio",
  "longest_sequence_run",
  "longest_keyboard_walk",
  "ends_with_year",
  "has_year_anywhere",
  "trailing_digit_len",
  "leet_count",
  "word_plus_suffix",
  "capitalised_first_only",
  "has_indic_token",
  "indic_coverage",
  "longest_indic_token_len",
  "has_common_token",
  "common_coverage",
  "longest_common_token_len",
  "dict_best_log10_rank",
  "dict_char_coverage",
  "est_log10_guesses",
  "uncovered_bruteforce_bits",
  "indic_trigram_llr",
  "longest_alpha_run_len"
]
```

### 2.5 Contiguous Feature Groups (0-Based Indices for Section 3 `feature_groups` & Ablation)

*(Note: `naive_entropy_bits` is deliberately placed in `Length` so that ablating `Length` removes the length signal, and `Entropy` contains only `shannon_entropy`.)*

| Group Name | 0-Based Indices | Features |
| :--- | :--- | :--- |
| `Length` | `[0, 1]` | `length`, `naive_entropy_bits` |
| `CharClasses` | `[2, 3, 4, 5, 6]` | `n_lower`, `n_upper`, `n_digit`, `n_symbol`, `n_classes` |
| `Entropy` | `[7]` | `shannon_entropy` |
| `RepeatsSequences` | `[8, 9, 10]` | `max_repeat_run`, `unique_char_ratio`, `longest_sequence_run` |
| `KeyboardWalk` | `[11]` | `longest_keyboard_walk` |
| `YearsSuffix` | `[12, 13, 14]` | `ends_with_year`, `has_year_anywhere`, `trailing_digit_len` |
| `Leetspeak` | `[15]` | `leet_count` |
| `Structure` | `[16, 17]` | `word_plus_suffix`, `capitalised_first_only` |
| `IndicLexicon` | `[18, 19, 20]` | `has_indic_token`, `indic_coverage`, `longest_indic_token_len` |
| `CommonTokens` | `[21, 22, 23]` | `has_common_token`, `common_coverage`, `longest_common_token_len` |
| `DictFrequency` | `[24, 25, 26, 27]` | `dict_best_log10_rank`, `dict_char_coverage`, `est_log10_guesses`, `uncovered_bruteforce_bits` |
| `IndicNameLikeness` | `[28, 29]` | `indic_trigram_llr`, `longest_alpha_run_len` |

### 2.6 Worked Examples (Features 1–18, `float32` Output)

| # | Feature | `""` (empty) | `"Password@123"` |
| :-: | :--- | ---: | ---: |
| 1 | `length` | `0.0` | `12.0` |
| 2 | `naive_entropy_bits` | `0.0` | `78.838264` (`12 * log2(95)`) |
| 3 | `n_lower` | `0.0` | `7.0` |
| 4 | `n_upper` | `0.0` | `1.0` |
| 5 | `n_digit` | `0.0` | `3.0` |
| 6 | `n_symbol` | `0.0` | `1.0` |
| 7 | `n_classes` | `0.0` | `4.0` |
| 8 | `shannon_entropy` | `0.0` | `3.4182959` |
| 9 | `max_repeat_run` | `0.0` | `2.0` |
| 10 | `unique_char_ratio` | `0.0` | `0.9166667` |
| 11 | `longest_sequence_run` | `0.0` | `3.0` |
| 12 | `longest_keyboard_walk` | `0.0` | `3.0` |
| 13 | `ends_with_year` | `0.0` | `0.0` |
| 14 | `has_year_anywhere` | `0.0` | `0.0` |
| 15 | `trailing_digit_len` | `0.0` | `3.0` |
| 16 | `leet_count` | `0.0` | `0.0` |
| 17 | `word_plus_suffix` | `0.0` | `1.0` |
| 18 | `capitalised_first_only` | `0.0` | `1.0` |

### 2.7 Deliberate v0 Limits (Frozen)
- **Unicode out of scope:** Code points outside `0x20`–`0x7E` map to `"?"`; non-ASCII rows are dropped from datasets.
- **Same-row keyboard walks only (final):** Cross-row diagonal/vertical walks (`1qaz`, `zaq1`) were tested in Step F and dropped val macro-F1 (`-0.0002`, within seed noise); 24-feature v0 spec is frozen with no feature tweak.
- **`1 -> i` is FINAL:** Confirmed on `train.csv` real rows (`31` vs `4` on flanked leetspeak `[a-z]1[a-z]`, `20` vs `6` on `shared/lexicon.json`); no change to `LEET_MAP`.
- **Substring lexicon semantics for features:** Lexicon features match non-overlapping substrings (`length >= 4`) on `norm`, whereas `shared/rules.json` enforces whole-token semantics (D10).

### 2.8 Feature Spec v1.2 (Phase 4 Accuracy Revision — Locked After `val.csv` Ablation)

> **Status: LOCKED v1.2 (Amendment A3 / D17)** — Validated via `val.csv` ablation (`17,117` D3-clean rows across raw oracle, A1-policy-capped, and `1,366` masked-Indic views). Candidate `alpha_stem_coverage` was **pruned** (removing it improved `a1_preview_val` F1 `+0.0015` and masked-Indic F1 `+0.0104`). Retained **`38` features across `13` contiguous groups** (`0..37`). All features enforce ASCII `0x20–0x7E`, empty string -> `0.0`, guarded division, and `np.float32` / `Math.fround()` parity.

#### Modifications to v1.1 Features
1. **`DictFrequency` (`27..30`) — Lexicon-Aware `compute_dict_and_estimator`:**
   - During Pass 1 & Pass 2 dictionary scanning, treat substrings (`length >= 4`) matching `shared/lexicon.json` (`INDIC` union or `COMMON`) as known dictionary entries with effective rank `min(dict_rank, 500)` (`log10(500) ≈ 2.69897`). Zero held-out tokens are ever used.

#### Added Features (`+8` Features, Contiguous `38`-Feature / `13`-Group Layout)

| 0-Idx | Feature | Definition / Formula | Group | Type | Edge Cases |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 18 | `norm_word_plus_suffix` | `1` if `raw[0]` is `[A-Za-z]` AND (`word_plus_suffix == 1` OR `_norm_leet_single_digits(raw)` is `>= 1` `[a-z]` followed by `>= 1` non-`[a-z]` chars to end), else `0` | `Structure` | `bool` | Empty or starts with non-letter -> `0`; catches `R0h1t@55558989` (`1.0`). |
| 19 | `is_alpha_only` | `1` if `n > 0` and `n_digit == 0` and `n_symbol == 0`, else `0` | `Structure` | `bool` | Empty -> `0`; flags `Mekhala`, `Vidhyadeesh`. |
| 20 | `n_class_transitions` | Count of adjacent pairs `i..i+1` in `raw` with different ASCII class (`lower`, `upper`, `digit`, `symbol`), divided by `n - 1` | `Structure` | `float32` | `n <= 1` -> `0.0`; range `[0.0, 1.0]`. |
| 31 | `has_dob_pattern` | `1` if `raw` contains a valid 8-digit (`DDMMYYYY` / `YYYYMMDD`), 6-digit (`DDMMYY`), or separator-delimited (`DD/MM/YYYY`, `DD-MM-YY`, `YYYY-MM-DD` with `/`, `-`, `.`) calendar date (`month 01..12`, valid day for month, 4-digit year `1940..2029`), else `0` | `NumericPatterns` | `bool` | `n < 6` -> `0`; rejects invalid calendar dates like `31021999`. |
| 32 | `digit_unique_ratio` | `(count of distinct [0-9] chars in raw) / n_digit` | `NumericPatterns` | `float32` | `n_digit == 0` -> `0.0`; e.g., `55558989` -> `3/8 = 0.375`. |
| 33 | `max_chunk_repeat` | Max total chars (`>= 4`) covered by a contiguous repeated 2- or 3-char unit in `lower_raw` (e.g., `8989` -> `4`, `123123` -> `6`), else `0` | `NumericPatterns` | `int` | `n < 4` -> `0`; `55558989` -> `4`. |
| 36 | `indic_trigram_max_window_llr` | Max mean trigram LLR over any contiguous 4-trigram slice of `^best_run$` (`indic_trigrams.json`); if `len(trigrams) <= 4`, equals `indic_trigram_llr` | `IndicNameLikeness` | `float32` | `len(best_run) < 2` -> `0.0`; boosts compound Indian names (e.g. `Vidhya+deesh`). |
| 37 | `pronounceability_cv_ratio` | On `best_run` (`[a-z]+`), fraction of adjacent pairs `(best_run[i], best_run[i+1])` with one vowel `{a,e,i,o,u}` and one consonant | `IndicNameLikeness` | `float32` | `len(best_run) < 2` -> `0.0`; range `[0.0, 1.0]`. |

**Final Contiguous `13`-Group Layout (`0..37`):**
- `Length`: `[0, 1]` | `CharClasses`: `[2, 3, 4, 5, 6]` | `Entropy`: `[7]` | `RepeatsSequences`: `[8, 9, 10]` | `KeyboardWalk`: `[11]` | `YearsSuffix`: `[12, 13, 14]` | `Leetspeak`: `[15]`
- `Structure`: `[16, 17, 18, 19, 20]` (`word_plus_suffix`, `capitalised_first_only`, `norm_word_plus_suffix`, `is_alpha_only`, `n_class_transitions`)
- `IndicLexicon`: `[21, 22, 23]` | `CommonTokens`: `[24, 25, 26]` | `DictFrequency`: `[27, 28, 29, 30]`
- `NumericPatterns`: `[31, 32, 33]` (`has_dob_pattern`, `digit_unique_ratio`, `max_chunk_repeat`)
- `IndicNameLikeness`: `[34, 35, 36, 37]` (`indic_trigram_llr`, `longest_alpha_run_len`, `indic_trigram_max_window_llr`, `pronounceability_cv_ratio`)

---

## 3. `shared/model.json` Schema

> **Status: FROZEN (Phase 3 = XGBoost `XGB_08` + 30 features + Token-Dropout Augmentation)** — Exported from `model.save_model(format="json")` with exact `float32` values (9 significant digits). Hard contract cap is `< 3,000,000` bytes (with a `< 2,000,000` bytes working margin; D11 caps `max_depth <= 12`, `n_estimators <= 60` unchanged). *6-decimal rounding is NOT used for XGBoost because it caused 16 validation prediction flips (`max |Δprob| = 0.5497`), whereas exact `float32` (9 sig figs) achieves 0 val flips.*

### Top-Level Fields
| Key | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `string` | `"1.0"` |
| `model_type` | `string` | `"xgboost"` |
| `split_operator` | `string` | `"<"` (`if float32(fv[feat]) < float32(thresh) then left else right`, D12) |
| `classes` | `string[]` | `["Weak", "Moderate", "Strong", "Very Strong"]` (`0..3`) |
| `n_classes` | `integer` | `4` |
| `feature_names` | `string[]` | Canonical 30-name list matching Section 2.4 |
| `feature_groups` | `object` | Map of all 12 group names -> `{ "indices": int[], "neutral": float[] }` (`float32` training medians on `train.csv`, `0.0` for boolean flags, used for on-device ablation in `extension/lib/analyze.js`) |
| `scaler` | `null` | `null` (no scaling required for XGBoost) |
| `base_score` | `float[4]` | Per-class prior log-odds vector from `learner.learner_model_param.base_score` (`boost_from_average="1"`), stored as exact `float32` (9 sig figs) |
| `tree_info` | `int[]` | Class index (`0..3`) that each tree in `trees` contributes to (read directly from `learner.gradient_booster.model.tree_info`, length `n_estimators * 4 = 240`) |
| `trees` | `Array<XgbTree>` | `240` flattened numerical trees (`split_type == 0`, `default_left == 0` -> missing values go `right`; features guarantee zero `NaN`/`Inf`) |
| `tie_break` | `string` | `"lowest_index"` (first `argmax` index wins on exact tie, matching `np.argmax`) |
| `training_meta` | `object` | `{ "seed": 42, "params": object, "augmentation": object, "val_macro_f1": float, "train_sha256": string, "val_sha256": string, "lexicon_sha256": string, "dict_ranks_sha256": string, "indic_trigrams_sha256": string, "features_py_sha256": string }` |
| `golden_tests_ref` | `object` | `{ "path": "shared/golden_tests.json", "tolerance": 1e-6, "n_cases": int }` |

### `XgbTree` Node Arrays & Inference Rule
Each entry in `trees` has parallel node arrays of length `n_nodes`:
- `left`: `int[]` (`-1` on leaves; child index when `fv[feat[nid]] < thresh[nid]`)
- `right`: `int[]` (`-1` on leaves; child index when `fv[feat[nid]] >= thresh[nid]` or missing)
- `feat`: `int[]` (`0..29` feature index on internal nodes, `-1` on leaves)
- `thresh`: `number[]` (split threshold stored as exact `float32` at 9 sig figs; `0` on leaves)
- `leaf`: `number[]` (leaf margin value stored as exact `float32` at 9 sig figs; `0.0` on internal nodes)

**Inference (Python & JS):**
1. Compute `fv[0..29]` as `float32` (`Math.fround()` per feature in JS).
2. Initialize `margins = [...base_score]`.
3. For `t = 0 .. trees.length - 1`: start at `nid = 0`; while `left[nid] !== -1`, compare `fv[feat[nid]] < Math.fround(thresh[nid])` (in JS) / `np.float32` (in Python) to branch `left[nid]` else `right[nid]`; add `leaf[nid]` to `margins[tree_info[t]]`.
4. Numerically stable softmax: `mMax = max(margins)`; `exps[c] = exp(margins[c] - mMax)`; `probs[c] = exps[c] / sum(exps)`.
5. Predicted tier = `classes[argmax(probs)]` (`lowest_index` on tie).

---

## 4. `shared/rules.json` Schema

> **Status: LOCKED v1.1 (Amendment A4 / D10)** — Owned by Member 3 (`ml/hybrid.py`, `shared/rules.json`) and mirrored identically by Member 4 (`extension/lib/rules.js`, `extension/lib/analyze.js`).

Constraints from D10 & Amendment A4:
- Rules can **only downgrade** (`final_tier_id = min(ml_tier_id, min_triggered_max_tier_id)`).
- When `final_tier_id < ml_tier_id`, `confidence` in `analyze(pw)` MUST be `null`.
- Token matching operates on **whole tokens** of **minimum length 4** after lowercase + leetspeak normalisation; zero held-out tokens may appear in `shared/rules.json`.
- **Anti-overreach guardrail (D4):** Every numeric/suffix/token rule MUST exclude genuine long random-suffix passwords (`uncovered_bruteforce_bits` / high-entropy suffix checks) and multi-word Diceware passphrases so OCR remains minimal.

Top-level schema:
- `schema_version`: `string` (`"1.1.0"`)
- `cap_semantics`: `string` (`"final_tier = min(ml_tier, min_triggered_max_tier); if downgraded, set confidence = null"`)
- `rules`: `Array<RuleObject>`

Fields per `RuleObject`:
| Key | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Unique rule identifier (e.g., `"R01_KNOWN_TOKEN_SIMPLE"`) |
| `description` | `string` | Plain-English reason emitted as `{ "source": "rule", "text": description }` |
| `pattern_type` | `string` | One of: `"lexicon_plus_year"`, `"lexicon_plus_suffix"`, `"pure_alpha_cap"`, `"dob_pattern"`, `"repeated_chunk"`, `"keyboard_walk"`, `"repeat_sequence"`, `"word_plus_suffix"`, `"common_token"`, `"feature_regex_cap"` |
| `max_tier` | `string` | Tier cap enforced if rule triggers (`"Weak"`, `"Moderate"`, or `"Strong"`) |
| `max_tier_id` | `int` | Integer tier index corresponding to `max_tier` (`0=Weak`, `1=Moderate`, `2=Strong`) |
| `min_token_length` | `int` | Minimum `4` for lexicon/token-based rules |
| `enabled` | `bool` | Toggle flag |
| `regex` | `string` *(optional)* | ASCII regex pattern (`fullmatch` in Python / anchored `^...$` in JS) used by `feature_regex_cap` |
| `conditions` | `object` *(optional)* | Map of feature name -> `{ "op": "==\|!=\|<\|<=\|>\|>=", "value": float }` or `{ "op": "between", "min": float, "max": float }`, plus optional `"any_of"` / `"all_of"` predicates; all numeric thresholds compared as `float32` / `Math.fround()` |

> **Revision Note (`schema_version: "1.2.1"`, Amendment A5):** `ml/hybrid.py` and `extension/lib/rules.js` additionally compute six derived rule-only keys (`is_multiword_passphrase`, `alpha_segment_count`, `exact_known_token`, `whole_indic_token`, `whole_common_token`, `trailing_random_len`) and support opt-in `allow_phonetic_fallback: true` on `lexicon_plus_year`, `lexicon_plus_suffix`, and `feature_regex_cap`. Known-token condition branches inside `R02` MUST gate on `whole_indic_token` / `whole_common_token` rather than substring features (`has_indic_token`) so `allow_phonetic_fallback` cannot leak into non-phonetic branches. `R04B_LEET_OR_NAME_SHORT_PATTERNED_TAIL` is retained with `"enabled": false` to preserve Amendment A1 Policy Cap 3.
>
> **Revision Note (`schema_version: "1.2.2"`, Amendment A6):** Added `R03B_PURE_ALPHA_KNOWN_LONG` (`pure_alpha_cap`, `max_tier: "Weak"`, `max_tier_id: 0`) for single pure-alphabetic strings of length `15..20` with `is_multiword_passphrase == 0`, `alpha_segment_count == 1`, `n_upper <= 1`, `est_log10_guesses < 5.5`, `uncovered_bruteforce_bits < 10.0`, and `indic_coverage >= 0.85`. No new condition keys or engine code changes required.
>
> **Revision Note (`schema_version: "1.2.3"`, Amendment A7):** Added a no-symbol phonetic branch inside `R02_KNOWN_TOKEN_SHORT_NUMERIC` (`n_symbol == 0`, `norm_word_plus_suffix == 1`, `indic_trigram_llr >= 1.5`, `indic_trigram_max_window_llr >= 2.0`, `pronounceability_cv_ratio >= 0.5`, `trailing_digit_len <= 4`, `uncovered_bruteforce_bits < 36.0`, `est_log10_guesses < 7.5`) to catch lowercase unseen Indic `name + 1..4 digits` passwords. No new condition keys or engine code changes required.
>
> **Revision Note (Amendment A8 — Feature/Rule Boundary Alignment):** `compute_norm_word_plus_suffix` (`ml/features.py` & `extension/lib/features.js`) preserves `@`/`$` as non-letter word boundaries when flanked by `[a-z]` and `[A-Z]` (`lower@Upper`); `compute_token_stats` (`ml/hybrid.py` & `extension/lib/rules.js`) splits on `([a-z])[@$]([A-Z])`; and `compute_trailing_random_len` strips a single trailing punctuation character directly following a `>= 2`-digit run (e.g., `2025!`, `123!`).

---

## 5. `shared/lexicon.json` Format

> **Status: AGREED v0 – freeze at Day 1 evening gate; final feature-change window Day 2 noon.** (Owned by Member 1; seeded 70% split of `data/lexicon_full.json` plus `common_tokens`.)

### 5.1 Top-Level Schema

```json
{
  "schema_version": "1.0",
  "split_ratio": 0.7,
  "split_seed": 42,
  "categories": {
    "indian_names": ["..."],
    "indian_cities": ["..."],
    "kannada_words": ["..."],
    "hindi_words": ["..."]
  },
  "common_tokens": ["..."],
  "common_tokens_meta": {
    "top_n": 5000,
    "min_doc_freq": 3,
    "min_token_len": 4,
    "token_definition": "maximal [a-z]+ runs of the lowercased raw password",
    "source": "train split, real-leak rows only (no synthetic rows), after the D3 leak filter",
    "held_out_subtracted": true
  }
}
```
*(42 is illustrative; the real value is chosen by Member 1 and must equal `lexicon_split_seed` in `data/test_manifest.json`.)*
*(`min_doc_freq` note: Lowered from 20 to 3 because the source data is deduplicated, so document frequency is low (max token DF about 76 over 85,893 rows).)*

### 5.2 Field Specifications
- **`schema_version`:** `string` (`"1.0"`).
- **`split_ratio`:** `number` (`0.70`).
- **`split_seed`:** `integer` (must equal `lexicon_split_seed` in `data/test_manifest.json`).
- **`categories`:** `{ "indian_names": [...], "indian_cities": [...], "kannada_words": [...], "hindi_words": [...] }`. All lowercase `[a-z]`, deduplicated, sorted, length `>= 4`, containing **only** the seeded 70% seen tokens. The Indic features (`IndicLexicon` group) use the **union** of these four lists.
- **`common_tokens`:** `string[]` — a **SEPARATE** top-level key, **NOT** part of `categories`, so it never leaks into `IndicLexicon` features. Format: lowercase `[a-z]`, length `>= 4`, deduplicated. Order: document frequency descending, ties alphabetical (deterministic output).
- **`common_tokens_meta`:**
  - `top_n`: `5000`
  - `min_doc_freq`: `3`
  - `min_token_len`: `4`
  - `token_definition`: `"maximal [a-z]+ runs of the lowercased raw password"`
  - `source`: `"train split, real-leak rows only (no synthetic rows), after the D3 leak filter"`
  - `held_out_subtracted`: `true`

### 5.3 Build, Leakage & Loader Rules
- **Build rules for `common_tokens` (owner: Member 1, in `ml/build_dataset.py`):**
  1. Use **TRAIN** rows only: never val, test, or the raw list. Use **real-leak rows only**: never synthetic or Diceware rows.
  2. Build **AFTER** the D3 leak filter, and additionally subtract every held-out Indic token (belt and braces).
  3. Rank by **document frequency** (number of distinct passwords containing the token), not raw counts. Keep the top `5,000` with document frequency `>= 3`.
  4. Labels are never used when ranking.
  5. `common_tokens` may overlap `categories`; that is allowed.
- **Leakage test requirement:** `tests/test_no_leakage.py` must also scan `common_tokens` for any held-out token.
- **Loader rule (both Python and JS):** Lowercase every token, drop any token shorter than `4`, and store as a `Set`.
- **Pre-Dataset v1 placeholder:** Until Member 1 delivers Dataset v1, a small placeholder `common_tokens` list is acceptable for unit tests; mark it clearly as a placeholder (e.g., via `"_status"` or metadata note).

### 5.4 `shared/dict_ranks.json` (`A'-substr` Cleaned Dictionary)
- **Builder:** `ml/build_feature_data.py` (`build_dict_ranks_payload`). Compact JSON (`1,289,794` bytes raw, `518,004` bytes gzipped).
- **Contents:** `{ schema_version, variant: "A_prime_substr", rank_definition, leet_handling, source_description, entry_count: 81118, entries_removed: 807, source_hashes, held_out_check, ranks: { token: int_rank } }`.
- **0-Held-Out Guarantee:** Derived from `zxcvbn` static word lists filtered to lowercase `[a-z]{3,}` (min 1-based rank across lists), minus **every** entry whose lowercase or `normalise_leet` form equals OR contains any 30% held-out Indic token of length `>= 4` (`0` exact hits, `0` substring hits, enforced by `tests/test_no_leakage.py`).

### 5.5 `shared/indic_trigrams.json` (Indic Name-Likeness Trigram LLR)
- **Builder:** `ml/build_feature_data.py` (`build_indic_trigrams_payload`). Compact JSON (`87,922` bytes raw, `19,846` bytes gzipped).
- **Contents:** `{ schema_version, source_description, entry_counts: { indic_tokens: 608, background_tokens: 5041, trigrams: 4958 }, source_hashes, held_out_check, default_llr: 0.0, llr: { trigram: float32 } }`.
- **0-Held-Out Guarantee:** Fitted on the 70% seen Indic lexicon (`shared/lexicon.json`) vs `train.csv` real-leak `[a-z]{4,}` words (`DF >= 2`) using count-proportional symmetric smoothing (`eps = 0.05`, `V = 28^3`, unseen default `0.0`). Training-time masked-fold out-of-fold trigram tables are kept strictly offline inside `ml/train_final.py` and never shipped.

---

## 6. `shared/golden_tests.json` Format

> **Status: STUB — TO BE FILLED in Day 1 alignment hour** (Owned by Member 2; ~300 test cases).

Planned schema per entry (to confirm in Day 1 alignment):
```json
{
  "schema_version": "1.0",
  "tolerance": 1e-6,
  "cases": [
    {
      "id": "GT_001",
      "password": "example_string",
      "features": [0.0],
      "expected_ml_tier": "Weak",
      "expected_probabilities": [0.0, 0.0, 0.0, 0.0]
    }
  ]
}
```

---

## 7. Test-Split Manifest Format (`data/test_manifest.json`)

> **Status: ACTIVE — Updated In Place on Revision (Amendment A2)** (Owned by Member 1).

Committed fields in `data/test_manifest.json`:
- `schema_version`: string (`"1.0"` or `"2.0"` on lexicon-expansion revision)
- `revision`: string (e.g., `"v2-lexicon-expansion"`)
- `git_baseline_commit`: string (prior frozen baseline commit SHA `3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3` for Git-history recovery)
- `dataset_split_seed`: integer
- `lexicon_split_seed`: integer
- `dataset_sources`: list of dataset identifiers, hashes, and row counts
- `counts`: `{ "train": N, "val": N, "test_general": N, "test_indic_seen": N, "test_indic_heldout": N, "test_freq_weak": N, ... }`
- `sha256_hashes`: map of frozen test filename (under `data/processed/`) -> SHA256 hex digest (verified by `ml/evaluate.py` and `tests/test_frozen_split.py` before every evaluation run)
