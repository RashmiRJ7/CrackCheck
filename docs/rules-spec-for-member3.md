# Hybrid Rule Specification for Member 3 (and JS Parity for Member 4)

Owner: Prototype spec by Member 2 (`reproducibility/rules_prototype/rules_candidate.json`, `reproducibility/rules_prototype/hybrid_candidate.py`); Production `shared/rules.json` + `ml/hybrid.py` owned by Member 3; `extension/lib/rules.js` + `analyze.js` owned by Member 4.

## 1. Frozen Prototype Artifacts & Verification
- `reproducibility/rules_prototype/rules_candidate.json`: SHA256 `3f42c187d6aad85fd19bc51b4703c1f25bd663624034a7be4e0b410a89e2f429`
- `reproducibility/rules_prototype/hybrid_candidate.py`: SHA256 `90d49d3835511a26ac5fa84de6f0b8bfe0235f5f205947e3062226743a261fe2`
- **No-word-list rule check:** All 5 rules use **zero word lists, lexicons, or dictionaries**. Inputs are strictly the raw ASCII password string `pw` and the 30 extracted float32 feature values `fv[0..29]` from `ml/features.py` / `extension/lib/features.js`.

## 2. Cap & Result Semantics (`docs/08-contracts.md` Sections 1 & 4, D10)
- **Downgrade-only cap:** `final_tier_id = min(ml_tier_id, cap_tier_id)`, where `Weak=0, Moderate=1, Strong=2, Very Strong=3`, and `cap_tier_id = min(r.max_tier_id for r in triggered_rules)` (or `3` if none fire).
- **Confidence on downgrade:** When `final_tier_id < ml_tier_id`, set `confidence = null` in `analyze(pw)` output. When no rule lowers the ML tier (either zero rules fire or `ml_tier_id <= cap_tier_id`), preserve the ML softmax `confidence`.
- **Triggered reasons ordering:** Sort triggered rules by `(max_tier_id asc, rule_index asc)` and emit `{ "source": "rule", "text": rule.description }` for every fired rule. Note: even if multiple rules fire (or if `ml_tier_id <= cap_tier_id`), keep rule order deterministic.

## 3. Feature Indices Used
| Index | Feature Name | Type / JS Parity Note |
|---|---|---|
| `0` | `length` | Integer-valued float32 |
| `3` | `n_upper` | Integer-valued float32 |
| `4` | `n_digit` | Integer-valued float32 |
| `5` | `n_symbol` | Integer-valued float32 |
| `15` | `leet_count` | Integer-valued float32 |
| `18` | `has_indic_token` | `0.0` or `1.0` |
| `25` | `dict_char_coverage` | Float32 — apply `Math.fround()` in JS before comparing `< Math.fround(0.6)` / `< Math.fround(0.85)` |
| `28` | `indic_trigram_llr` | Float32 — apply `Math.fround()` in JS before comparing `>= Math.fround(0.2)` / `>= Math.fround(0.5)` |
| `29` | `longest_alpha_run_len` | Integer-valued float32 |

## 4. Exact Specification of the 5 Rules

### R1: `R1_unseen_name_year`
- **Cap tier:** `Moderate` (`max_tier_id = 1`)
- **Reason text:** `"Looks like an unfamiliar name or regional word with a 4-digit year suffix"`
- **Plain English:** Catches unfamiliar regional names or phonetically Indic-like single alphabetic stems (4–10 letters, not matched by the seen Indic lexicon and mostly uncovered by common English word lists) followed immediately by a 4-digit `19xx`/`20xx` year.
- **Exact condition:**
  - `fv[18] == 0.0` (`has_indic_token == 0`)
  - `fv[28] >= f32(0.2)` (`indic_trigram_llr >= 0.2`)
  - `fv[25] < f32(0.6)` (`dict_char_coverage < 0.6`)
  - `pw` matches `/^[A-Za-z]{4,10}(19|20)[0-9]{2}$/`
- **JS-port & edge cases:** ASCII-only regex; `Math.fround(0.2)` and `Math.fround(0.6)` for float comparisons; excludes symbols and digits prior to the year (`vika18041998` does not match).
- **Measured effect:** Design Held-Out `word_year` UOR alone `27.47% -> 24.67%`; `test_indic_heldout_v3` (CLEAN) downgraded `17` rows; `val.csv` damage `-0.0002` macro-F1 (`4` rows).

### R2: `R2_unseen_name_short_digits`
- **Cap tier:** `Moderate` (`max_tier_id = 1`)
- **Reason text:** `"Looks like an unfamiliar name or regional word with a 1-2 digit suffix"`
- **Plain English:** Catches unfamiliar Indic-like stems (4–12 letters) followed by an optional single separator character and 1–2 trailing digits (total length `<= 13`), which XGBoost often assigns `Strong`/`Very Strong` because of length + separator entropy.
- **Exact condition:**
  - `fv[18] == 0.0` (`has_indic_token == 0`)
  - `fv[5] <= 1.0` (`n_symbol <= 1`)
  - `1.0 <= fv[4] <= 2.0` (`n_digit` in `1..2`)
  - `fv[0] <= 13.0` (`length <= 13`)
  - `fv[29] >= 4.0` (`longest_alpha_run_len >= 4`)
  - `fv[28] >= f32(0.2)` (`indic_trigram_llr >= 0.2`)
  - `fv[25] < f32(0.6)` (`dict_char_coverage < 0.6`)
  - `pw` matches `/^[A-Za-z]{4,12}[^A-Za-z0-9]?[0-9]{1,2}$/`
- **JS-port & edge cases:** In JS regex `[^A-Za-z0-9]?`, note that space `' '` IS non-alphanumeric ASCII (`0x20`), matching Python `re.fullmatch`. Total length `<= 13` prevents flagging long passphrases.
- **Measured effect:** Design Held-Out UOR alone `27.47% -> 22.40%`; `test_indic_heldout_v3` (CLEAN) downgraded `46` rows; `val.csv` damage `-0.0008` macro-F1 (`8` rows).

### R3: `R3_pure_alpha_name_combo`
- **Cap tier:** `Moderate` (`max_tier_id = 1`)
- **Reason text:** `"Pure-letter word combination matching Indic name phonetics without digits or symbols"`
- **Plain English:** Catches unseparated two-word Indic name/city concatenations (`ambalasudha`, `MogguDhanya`) of 8–16 pure ASCII letters with strong Indic trigram score and either an internal CamelCase boundary or partial seen-Indic token coverage.
- **Exact condition:**
  - `pw` matches `/^[A-Za-z]{8,16}$/`
  - `fv[28] >= f32(0.5)` (`indic_trigram_llr >= 0.5`)
  - `fv[25] < f32(0.85)` (`dict_char_coverage < 0.85`)
  - `hasCamelSplit(pw) || fv[18] == 1.0`, where `hasCamelSplit(pw)` is true iff there exists `i in [1..pw.length-1]` with `'a' <= pw[i-1] <= 'z'` AND `'A' <= pw[i] <= 'Z'`.
- **JS-port & edge cases:** Notice `hasCamelSplit` checks the **whole string** (e.g., `MogguDhanya` has `u->D`), while simple title-case (`Namaskara`) has `hasCamelSplit == false` and only fires if `has_indic_token == 1`. Also pure English multi-word compounds without Indic phonetics fail `llr >= 0.5` or `dict_char_coverage < 0.85`.
- **Measured effect:** Design Seen `two_token_combo` UOR `64.0% -> 12.0%` (combined with R4), alone reduces Design Seen UOR `4.67% -> 2.53%`; `test_indic_heldout_v3` (CLEAN) downgraded `27` rows; `val.csv` damage `-0.0002` macro-F1 (`2` rows).

### R4: `R4_two_alpha_separator_combo`
- **Cap tier:** `Strong` (`max_tier_id = 2`)
- **Reason text:** `"Two alphabetic name-like tokens joined by a single separator without digits"`
- **Plain English:** Catches `two_token_combo` passwords consisting of two alphabetic tokens (3–12 chars each) joined by a single separator (`_-!@#$%^&*+=.? `), 0 digits, and Indic evidence (`has_indic_token == 1` or `llr >= 0.2`), preventing ML from over-assigning `Very Strong`.
- **Exact condition:**
  - `pw` matches `/^[A-Za-z]{3,12}[_\-!@#$%^&*+=.? ][A-Za-z]{3,12}$/`
  - `fv[4] == 0.0` (`n_digit == 0`)
  - `fv[18] == 1.0 || fv[28] >= f32(0.2)`
- **JS-port & edge cases:** Character class in JS must escape `-` or put it escaped as `\-` exactly as `[_\-!@#$%^&*+=.? ]`. Capped at **Strong** (tier 2), NOT Moderate, because `zxcvbn` rates most two-word + symbol combinations as Strong rather than Moderate (`Strong` recall on `test_indic_heldout_v3` `two_token_combo` jumped from `9.7% -> 67.6%`).
- **Measured effect:** Biggest F1 driver on both seen (`0.7189 -> 0.7460` alone) and held-out (`0.5218 -> 0.5516` alone); `test_indic_heldout_v3` (CLEAN) downgraded `124` rows; `val.csv` damage `-0.0003` macro-F1 (`4` rows).

### R5: `R5_unseen_short_leet`
- **Cap tier:** `Moderate` (`max_tier_id = 1`)
- **Reason text:** `"Short unfamiliar name-like stem with simple leetspeak substitutions"`
- **Plain English:** Catches short (`<= 11` chars) unfamiliar Indic-like stems using common leet substitutions (`0,1,3,4,5,7,@,!,$`) with at most 1 symbol, at most 2 uppercase letters (excluding random mixed-case strings), and 1–4 digits.
- **Exact condition:**
  - `fv[18] == 0.0` (`has_indic_token == 0`)
  - `fv[15] >= 1.0` (`leet_count >= 1`)
  - `fv[5] <= 1.0` (`n_symbol <= 1`)
  - `fv[3] <= 2.0` (`n_upper <= 2`)
  - `1.0 <= fv[4] <= 4.0` (`n_digit` in `1..4`)
  - `fv[0] <= 11.0` (`length <= 11`)
  - `fv[29] >= 3.0` (`longest_alpha_run_len >= 3`)
  - `fv[28] >= f32(0.5)` (`indic_trigram_llr >= 0.5`)
  - `fv[25] < f32(0.6)` (`dict_char_coverage < 0.6`)
  - `pw` matches `/^[A-Za-z013457@!$]{4,11}([^A-Za-z0-9][0-9]{1,2})?$/`
- **JS-port & edge cases:** Note `longest_alpha_run_len >= 3` and `n_upper <= 2` avoid hitting random generated passwords (e.g. `GAUm5Wu^YG`). In JS regex escape `$` only inside literals if constructing via template strings (inside `/.../` literal `[A-Za-z013457@!$]` is literal `$`).
- **Measured effect:** Cuts `v1`/Design held-out UOR by ~`0.8–1.3 pp` cleanly; `test_indic_heldout_v3` (CLEAN) downgraded `7` rows; `val.csv` damage `0.0000` (`0` rows downgraded on val!).

## 5. Mapping to `shared/rules.json` Schema (`docs/08-contracts.md` Section 4)
```json
{
  "schema_version": "1.0.0",
  "rules": [
    {
      "id": "R1_unseen_name_year",
      "description": "Looks like an unfamiliar name or regional word with a 4-digit year suffix",
      "pattern_type": "feature_regex_cap",
      "max_tier": "Moderate",
      "min_token_length": 4,
      "enabled": true,
      "regex": "^[A-Za-z]{4,10}(19|20)[0-9]{2}$",
      "conditions": {
        "has_indic_token": {"op": "==", "value": 0.0},
        "indic_trigram_llr": {"op": ">=", "value": 0.2},
        "dict_char_coverage": {"op": "<", "value": 0.6}
      }
    }
  ]
}
```
*(Note to Member 3: Section 4 of `docs/08-contracts.md` lists `max_tier` example values `"Weak"` or `"Moderate"`; if adopting R4, add `"Strong"` to the permitted `max_tier` enum in Section 4 or keep R4's `"Strong"` cap explicitly documented.)*

## 6. 12 Golden Hybrid Parity Cases (Leak-Free, Executed Against `shared/model.json`)
All passwords below were verified free of the 30% held-out Indic lexicon using `tests.test_no_leakage.load_held_out_tokens()`.

| ID | Password | ML Tier | Expected Final Tier | Downgraded? | Rule(s) Fired |
|---|---|---|---|---|---|
| `GH-01` | `BasavaDiya1988` | Very Strong | Moderate | Yes | `R1_unseen_name_year` |
| `GH-02` | `Navratri2008` | Strong | Moderate | Yes | `R1_unseen_name_year` |
| `GH-03` | `RAMCHIK01` | Strong | Moderate | Yes | `R2_unseen_name_short_digits` |
| `GH-04` | `nagakora92` | Strong | Moderate | Yes | `R2_unseen_name_short_digits` |
| `GH-05` | `MogguDhanya` | Very Strong | Moderate | Yes | `R3_pure_alpha_name_combo` |
| `GH-06` | `bhagalpurKhwab` | Strong | Moderate | Yes | `R3_pure_alpha_name_combo` |
| `GH-07` | `king-tamehana` | Very Strong | Strong | Yes | `R4_two_alpha_separator_combo` |
| `GH-08` | `zhanna_sizonova` | Very Strong | Strong | Yes | `R4_two_alpha_separator_combo` |
| `GH-09` | `n4vratr1_7` | Strong | Moderate | Yes | `R5_unseen_short_leet` |
| `GH-10` | `ehsaasrohan` | Moderate | Moderate | No (`ML <= cap`) | `R3_pure_alpha_name_combo` |
| `GH-11` | `Xk9#mP2$vL7@qZ4!` | Very Strong | Very Strong | No | `[]` |
| `GH-12` | `123456` | Weak | Weak | No | `[]` |
