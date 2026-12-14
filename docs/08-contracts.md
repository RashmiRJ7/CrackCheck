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

> **Status: STUB — TO BE FILLED in Day 1 alignment hour** (Freeze at Day 1 evening; final tune window at Day 2 noon).

### Global Parity & Input Rules (D12)
- **Input Domain:** Printable ASCII (`0x20`–`0x7E`); define explicit handling for empty strings and non-ASCII characters below during Day 1 alignment.
- **Precision:** JS (`extension/lib/features.js`) must wrap **every** computed feature in `Math.fround(val)` to match Python `float32`.
- **Entropy Tolerance:** Shannon entropy calculations in Python and JS must agree within `1e-6`.
- **Leetspeak Map (for normalisation prior to lexicon/rule checks):** *TO BE FILLED in Day 1 alignment hour* (e.g., `@->a, 0->o, 1->i/l, 3->e, $->s, 5->s, 7->t`).
- **Lexicon Source:** Only `shared/lexicon.json` (70% split). Never read `data/lexicon_full.json`.

### Feature Table (STUB — TO BE FILLED in Day 1 alignment hour)
*(Target ~8–10 feature groups so on-device ablation stays fast.)*

| # | Feature Name | Definition / Formula | Feature Group (for Ablation) | Type (`float32` / `int` / `bool`) | Edge Cases (empty, non-ASCII, div-by-zero) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | *TBD (e.g., `length`)* | *TO BE FILLED* | *Length* | *TBD* | *TBD* |
| 2 | *TBD (e.g., `shannon_entropy`)* | *TO BE FILLED* | *Entropy* | *TBD* | *TBD* |
| 3 | *TBD (e.g., `has_indic_token`)* | *TO BE FILLED* | *Indic Lexicon* | *TBD* | *TBD* |
| ... | *Add all locked features here* | *...* | *...* | *...* | *...* |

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

> **Status: STUB — TO BE FILLED in Day 1 alignment hour** (Owned by Member 1; seeded 70% split of `data/lexicon_full.json`).

Planned top-level fields (to confirm in Day 1 alignment):
- `schema_version`: string
- `split_seed`: integer (must match `data/test_manifest.json`)
- `split_ratio`: `0.70`
- `categories`: `{ "indian_names": [...], "indian_cities": [...], "kannada_words": [...], "hindi_words": [...] }` (all lowercase, normalised, min token length noted)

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
