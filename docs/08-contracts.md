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

---

## 2. Feature Specification (`ml/features.py` & `extension/lib/features.js`)

> **Status: AGREED v0 – freeze at Day 1 evening gate; final feature-change window Day 2 noon.**

### 2.1 Global Parity & Input Rules (D12)
- **Input Domain:** Printable ASCII `0x20`–`0x7E`.
- **Canonical Pipeline (in this exact order):**
  1. **SANITIZE:** Split the string into code points (Python: iterate `str`; JS: `Array.from(pw)`). Replace every code point outside `0x20`–`0x7E` (non-ASCII, emoji, control chars, tab, newline, DEL) with `"?"`. One code point becomes exactly one `"?"`.
  2. **CAP:** Truncate to the first `128` code points. This is done **AFTER** sanitizing. The result is `raw`. Case is preserved; `n = len(raw)`.
  3. **NORMALISE:** `norm = lowercase(raw)`, then apply the leet map char by char. This is length-preserving (`len(norm) == len(raw)`). Lowercase **only after** sanitizing (Unicode lowercasing differs between Python and JS).
- **Empty String & Guarded Division:** Empty string `""` produces `0` (`0.0`) for all 24 features (never `NaN` or `Infinity`). Every division is guarded: if the denominator is `0`, the result is `0`.
- **ASCII Range Checks Only:** Use explicit ASCII code-point range checks (`0x61`–`0x7A` for `[a-z]`, `0x41`–`0x5A` for `[A-Z]`, `0x30`–`0x39` for `[0-9]`). **NEVER** use `isalpha`/`isdigit`/`\w`/`\d` (which are Unicode-aware). `letter = [A-Za-z]`, `digit = [0-9]`, `symbol = any other sanitized char`, including space (`0x20`) and `"?"`.
- **Logarithm:** Use base-2 `log2` (`math.log2` / `Math.log2`), never `Math.log(x) / Math.log(2)`.
- **Precision (`float32` Parity):** All features are computed in `float64`, then cast to `float32` (Python: `numpy.float32`; JS: `Math.fround()` on **EVERY** feature). Ints and bools are emitted as `0.0`/`1.0` `float32` values in the final vector.
- **Entropy Tolerance:** Shannon entropy calculations in Python and JS must agree within `1e-6` (and with ascending code-point summation order should match bit-for-bit in `float32`).
- **Output Order:** Matches the `FEATURE_NAMES` order below. Feature groups are contiguous.
- **Out-of-Domain Dataset Rows:** Member 1 drops rows containing code points outside `0x20`–`0x7E` and rows longer than `128` code points (before labelling) from train/val/test, and records both dropped counts (`non-ASCII`, `>128`) separately in `data/test_manifest.json`. Unicode passwords are out of scope and must be disclosed in report limitations.
- **Leetspeak Map (single normaliser; Member 3's `shared/rules.json` MUST use the identical map):**
  - `@ -> a`, `4 -> a`, `0 -> o`, `1 -> i`, `3 -> e`, `$ -> s`, `5 -> s`, `7 -> t`
  - **Note:** `1 -> i` is **PROVISIONAL**. Revisit in the Day 2 noon window using a count of which choice (`i` vs `l`) yields more extra lexicon matches on the 10k sample. Not applied: `!`, `2`, `8`, `9` (deliberate).
- **Lexicon Source:** Only `shared/lexicon.json` (70% split). Never read `data/lexicon_full.json`.
- **Anti-Leakage Rule (D13):** `zxcvbn` outputs are never used as ML features.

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

### 2.3 Feature Table (24 Features, 10 Groups)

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
  "longest_common_token_len"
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

### 2.7 Deliberate v0 Limits
- **Unicode out of scope:** Code points outside `0x20`–`0x7E` map to `"?"`; non-ASCII rows are dropped from datasets.
- **Same-row keyboard walks only:** Cross-row diagonal/vertical walks (`1qaz`, `zaq1`) are deferred to the Day 2 noon window.
- **`1 -> i` is provisional:** Revisit `1 -> i` vs `1 -> l` at Day 2 noon using extra-match counts on the 10k sample.
- **Substring lexicon semantics for features:** Lexicon features match non-overlapping substrings (`length >= 4`) on `norm`, whereas `shared/rules.json` enforces whole-token semantics (D10).
- **Note for Section 3 (`shared/model.json`) owner:** If Logistic Regression wins model selection, `shared/model.json` must also export its fitted `StandardScaler` parameters (`mean` and `scale` arrays) for identical JS preprocessing.

---

## 3. `shared/model.json` Schema

> **Status: STUB — TO BE FILLED in Day 1 alignment hour** (Exact export structure finalized when winner is chosen by Day 2 noon; size must be `< ~3 MB`, `max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf >= 20`).

Expected top-level metadata fields to lock:
| Key | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `string` | *TO BE FILLED (e.g., `"1.0"`)* |
| `model_type` | `string` | One of `"logistic_regression"`, `"decision_tree"`, `"random_forest"`, `"xgboost"` |
| `split_operator` | `string` | `"<="` for scikit-learn models, `"<"` for XGBoost (D12) |
| `classes` | `string[]` | Ordered class labels `["Weak", "Moderate", "Strong", "Very Strong"]` |
| `feature_names` | `string[]` | Ordered list matching Section 2 feature table |
| `feature_groups` | `object` | Mapping from feature group name -> feature indices + neutral baseline values (for ablation) |
| `weights` / `trees` | `object / array` | *TO BE FILLED based on winning model structure* |

---

## 4. `shared/rules.json` Schema

> **Status: STUB — TO BE FILLED in Day 1 alignment hour** (Owned by Member 3; frozen at Day 1 evening).

Constraints from D10:
- Rules can **only downgrade** (`final_tier = min(ML_tier, rule_cap)`).
- Token matching operates on **whole tokens** of **minimum length 4** after lowercase + leetspeak normalisation.

Planned fields per rule object (to confirm in Day 1 alignment):
| Key | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Unique rule identifier (e.g., `"R01_INDIC_YEAR"`) |
| `description` | `string` | Human-readable reason surfaced in `reasons[]` |
| `pattern_type` | `string` | *TO BE FILLED (e.g., `"lexicon_plus_year"`, `"keyboard_walk"`, `"repeat_sequence"`)* |
| `max_tier` | `string` | Tier cap enforced if rule triggers (`"Weak"` or `"Moderate"`) |
| `min_token_length` | `int` | Minimum `4` for token-based rules |
| `enabled` | `bool` | Toggle flag |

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

> **Status: STUB — TO BE FILLED in Day 1 alignment hour** (Owned by Member 1; frozen Day 1 evening).

Planned fields to commit to `data/test_manifest.json`:
- `dataset_split_seed`: integer
- `lexicon_split_seed`: integer
- `dataset_sources`: list of dataset identifiers & versions
- `counts`: `{ "train": N, "val": N, "test_general": N, "test_indic_seen": N, "test_indic_heldout": N, "test_freq_weak": N }`
- `sha256_hashes`: map of frozen test filename (under `data/processed/`) -> SHA256 hex digest (verified by `ml/evaluate.py` and `tests/test_frozen_split.py` before every evaluation run)
