# 04 — 3-Day Execution Roadmap, Risks & Cut-Line

> **Status Legend:**
> - `[ ]` Not started
> - `[x]` Completed & verified
> - `[-]` Cut / deferred via Cut-Line (D17)

---

## Daily Sync Cadence

Run **three strict 10-minute standups** every day (Day 1–Day 3):
1. **Start-of-day sync (10 min):** Confirm today's inputs, unblock dependencies, check gate readiness.
2. **Midday sync (10 min):** Check hand-off progress, decide if any freeze window or cut-line action is needed.
3. **Evening sync (10 min):** Verify day gates, commit clean state to `main`, prep mentor demo (Days 1 & 2).

---

## Day 0 (Tonight — Environment & Prep) — Date: ____

Goal: Eliminate Day 1 setup friction so the Day 1 Alignment Hour starts on time.

### Member 1 (Data & Indic Corpus)
- [ ] Download shortlisted raw datasets locally into `data/raw/` (SecLists top-1M frequency-ordered list, RockYou sample for local research only) — **never commit raw files**.
- [ ] Draft the candidate Indic lexicon JSON structure (categories: Indian names, cities, Kannada/Hindi transliterated words) for Day 1 Alignment approval.

### Member 2 (Features & Models)
- [ ] Create Python virtual environment (`.venv`) and install `requirements.txt`.
- [ ] Verify `scikit-learn`, `xgboost`, `zxcvbn`, `pytest`, `pandas`, `numpy` import cleanly.
- [ ] Pin working versions in `requirements.txt` or note any OS-specific issues (e.g., XGBoost wheel).

### Member 3 (Hybrid, Baselines & Evaluation)
- [ ] Create Python virtual environment (`.venv`) and install `requirements.txt`.
- [ ] Verify `zxcvbn`, `shap`, `matplotlib`, `plotly`, `streamlit` import cleanly.
- [ ] Draft metric formula stubs (UOR, macro-F1, over-conservative rate) to confirm in Day 1 Alignment.

### Member 4 (Extension & Integration)
- [ ] Create a minimal "Hello World" Chrome Manifest V3 extension in `extension/` and verify it loads unpacked in `chrome://extensions`.
- [ ] Verify Node/npm environment for bundling `zxcvbn` (`4.4.x`) into `extension/vendor/` and running JS parity tests (`tests/golden_parity.test.js`) later.

---

## Day 1 — Foundations & Skeleton — Date: ____

### Morning: Alignment Hour (ALL FOUR MEMBERS — FIRST THING)
- [ ] Lock dataset choice within **30 minutes** (criteria: ethics, size, tier diversity, overlap after dedupe; see D15).
- [ ] Confirm UOR operationalization (`Weak` under oracle rated `Strong` or `Very Strong` by meter; see [01-overview.md](01-overview.md)).
- [ ] Lock `analyze(pw)` output contract ([08-contracts.md](08-contracts.md)).
- [ ] Lock feature specification table in [08-contracts.md](08-contracts.md) (names, groups, types, leetspeak map, printable ASCII handling).
- [ ] Lock `shared/rules.json` schema and severity/cap semantics.
- [ ] Lock two-lexicon scheme (`data/lexicon_full.json` vs `shared/lexicon.json` 70/30 seeded split) and record split seed.
- [ ] Lock 5 named target websites for cross-site acceptance matrix ([03-architecture.md](03-architecture.md)).

### Member 1 (Data & Indic Corpus)
- [ ] Within **2 hours** post-alignment: deliver a 10k oracle-labelled sample (`data/processed/`) to Member 2 to unblock pipeline development.
- [ ] Implement `data/lexicon_full.json` (100%) and seeded 70% export to `shared/lexicon.json` (record seed in `data/test_manifest.json`).
- [ ] Implement deduplication (BEFORE splitting) and leak filter (drop train/val passwords containing held-out tokens len >= 4 after lowercase + leet normalisation) in `ml/build_dataset.py`.
- [ ] By evening: generate **Dataset v1** (~200–300k stratified sample) + synthetic strong passwords + **frozen test split** (general test set + initial Indic test set) with seeds and SHA256 hashes committed in `data/test_manifest.json`.

### Member 2 (Features & Models)
- [ ] Implement Python feature extractor (`ml/features.py`) matching locked Day 1 feature spec.
- [ ] Write unit tests for edge cases (empty string, non-ASCII, leetspeak normalisation, entropy tolerance `1e-6`, Indic lexicon hits).
- [ ] Run end-to-end Random Forest smoke test (`ml/train.py`) on Member 1's 10k sample to verify pipeline end-to-end.

### Member 3 (Hybrid, Baselines & Evaluation)
- [ ] Author `shared/rules.json` v1 (schema + initial rules: Indic token + year, keyboard walks, common patterns, whole-token min length 4).
- [ ] Implement rule-based baseline and plain `zxcvbn` baseline in `ml/baselines.py`.
- [ ] Implement metric functions (UOR, macro-F1, per-class precision/recall, confusion matrix, over-conservative rate) in `ml/evaluate.py` with unit tests.

### Member 4 (Extension & Integration)
- [ ] Build MV3 extension skeleton (`extension/manifest.json`, `popup.html`, `popup.js`, `content.js`).
- [ ] Implement Shadow DOM overlay attached to `autocomplete="new-password"` / confirm-password fields + `MutationObserver` + `all_frames: true`.
- [ ] Bundle `zxcvbn` (`4.4.x`) in `extension/vendor/` and wire a mock model returning the `analyze()` contract.
- [ ] Complete technical spike: lazy-load JSON files from `extension/data/` on first password field via `chrome.runtime.getURL` + `web_accessible_resources`.

### Day 1 Evening Gate & Mentor Demo
- [ ] **GATE (Day 1 Evening):** Feature spec, `shared/rules.json` schema, and `analyze(pw)` contract **FROZEN**.
- [ ] **GATE (Day 1 Evening):** Frozen test set seeds + SHA256 hashes committed to `data/test_manifest.json` (**never used for training/tuning**).
- [ ] **Mentor Demo (Evening):** Live skeleton demo comparing character rule-based meter vs plain `zxcvbn` in the Chrome extension.

---

## Day 2 — Model Selection, Parity & Full Integration — Date: ____

### Member 1 (Data & Indic Corpus)
- [ ] Expand and finalize **Dataset v2**: larger Indic lexicon, balanced class distribution (including "Indic word + long random suffix" samples via `ml/make_indic_testset.py`, labelled Moderate/Strong by oracle so model doesn't learn "Indic word = Weak").
- [ ] Finalize synthetic Indic test set covering **seen-token** and **held-out-token** subsets + optional weak-by-frequency check subset; update `data/test_manifest.json` before Day 2 freeze (coordinate with M2/M3).
- [ ] Run `tests/test_no_leakage.py` verifying zero held-out tokens appear in `shared/lexicon.json`, `shared/rules.json`, feature code, or any train/val row.

### Member 2 (Features & Models)
- [ ] Train and tune Logistic Regression, Decision Tree, Random Forest, and XGBoost on **train/validation only** in `ml/train.py` (respect caps: `max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf >= 20`, JSON < ~3 MB).
- [ ] **NOON FREEZE:** Declare winning model by **Day 2 noon** (if RF and XGBoost are close, pick RF per D11).
- [ ] **NOON FEATURE WINDOW:** Apply any final agreed feature adjustments at noon, then **freeze feature spec permanently**.
- [ ] Export winning model to `shared/model.json`.
- [ ] Implement `extension/lib/features.js` with `Math.fround()` on every feature.
- [ ] Generate ~300 golden tests in `shared/golden_tests.json` (covering edge cases, Indic seen tokens, symbols, leetspeak).

### Member 3 (Hybrid, Baselines & Evaluation)
- [ ] Implement hybrid decision logic (`ml/hybrid.py`): `final_tier = min(ML_tier, rule_cap)`.
- [ ] Compute validation-set comparison across rule-based, plain `zxcvbn`, all 4 ML candidates, and hybrid (`ml/evaluate.py`).
- [ ] Run offline global SHAP analysis (`ml/explain.py`) on a 2–5k row sample and save plots to `reports/`.
- [ ] **Wait for Afternoon Parity Gate** before touching the frozen test set!
- [ ] Once `tests/golden_parity.test.js` passes: run **final frozen-test evaluation ONCE** (verifying `data/test_manifest.json` hashes via `tests/test_frozen_split.py`) and record all results (never silently re-run/tune after).

### Member 4 (Extension & Integration)
- [ ] Implement `extension/lib/rules.js` (consuming `shared/rules.json` + `shared/lexicon.json`) and `extension/lib/model.js` (pure-JS inference respecting `<` vs `<=` split operator).
- [ ] Implement lightweight feature-group ablation in `extension/lib/analyze.js` (~8–10 groups, debounced ~100 ms, labelled "approximate influence").
- [ ] Implement `extension/sync_shared.js` to copy `shared/*.json` into `extension/data/` cleanly.
- [ ] Wire real `extension/lib/features.js` + `shared/model.json` once Member 2 delivers them at/after noon.
- [ ] Handle show-password toggles (`password` <-> `text`) and React-controlled inputs (`input` events).

### Day 2 Gates & Mentor Demo
- [ ] **GATE (Day 2 Noon):** Winning model declared; last feature-change window closed.
- [ ] **GATE (Day 2 Afternoon):** All ~300 golden tests pass identically in Python (`tests/test_golden_parity.py`) AND JavaScript (`tests/golden_parity.test.js`). **Only after this gate passes** may Member 3 run the final frozen-test evaluation.
- [ ] **Mentor Demo (Evening):** Integrated end-to-end extension demo with real ML + rules + `zxcvbn` comparison + live explanations.

---

## Day 3 — Polish, Cross-Site Matrix & Rehearsal — Date: ____

### Morning: Fixes & Final Artifacts
- [ ] **All Members:** Fix any mentor feedback from Day 2 evening and resolve any remaining UI or parity bugs (without altering frozen test results; if code changes, re-verify golden tests).
- [ ] **Member 1:** Execute and document the 5-site + local test page acceptance matrix ([03-architecture.md](03-architecture.md)); polish root `README.md` and dataset documentation.
- [ ] **Member 2:** Measure and record client-side inference latency (ms), serialized `shared/model.json` size (MB), and short feature-group ablation summary.
- [ ] **Member 3:** Finalize all report tables and figures in `reports/`, finish report draft including the mandatory synthetic-test limitations disclosure ([09-report-and-qa.md](09-report-and-qa.md)), and complete optional Streamlit dashboard (`ml/dashboard.py`) if time permits.
- [ ] **Member 4:** Polish Shadow DOM UI, explanation panel, and popup; verify zero `console.log` of passwords and zero network calls; verify `extension/test_signup.html` and create clean unpacked/zipped demo build.

### Afternoon: Rehearsal & Judge Prep
- [ ] **All Members:** Run **Rehearsal #1** (full live demo on target sites + fallback `extension/test_signup.html`, timed, using actual loaded extension).
- [ ] **All Members:** Run **Rehearsal #2** (address rough transitions, verify backup offline screenshots/tables).
- [ ] **All Members:** Review Judge Q&A in [09-report-and-qa.md](09-report-and-qa.md) and assign who answers each category.

---

## Risks and Cut-Line

### Project Risk Register

| Risk | Likelihood / Impact | Mitigation | Owner |
| :--- | :--- | :--- | :--- |
| **Evaluation Circularity** (claiming UOR wins over `zxcvbn` on general data where `zxcvbn` *is* the oracle) | High / Critical (judges will catch immediately) | Enforce D5 strictly: report macro-F1/agreement only on the General test set (no UOR-win claim vs `zxcvbn`); claim UOR gains only on the Indic test subsets (against an Indic-aware oracle) and optional frequency-weak check; include explicit disclosure in [09-report-and-qa.md](09-report-and-qa.md). | Member 3 & Member 1 |
| **Held-Out Token Leakage** (30% held-out Indic tokens appearing in train/val rows, `shared/lexicon.json`, or `shared/rules.json`) | Medium / High | Enforce D2 & D3: read `data/lexicon_full.json` ONLY in `ml/build_dataset.py` and `ml/make_indic_testset.py`; apply lowercase + leetspeak leak filter (len >= 4) on train/val; run `tests/test_no_leakage.py` before final evaluation. | Member 1 |
| **Python / JS Parity Bugs** (float64 vs float32 rounding, `<` vs `<=` splits, entropy or leetspeak differences) | High / High | Enforce D12: wrap every JS feature in `Math.fround()` in `extension/lib/features.js`, encode `split_operator` (`<` vs `<=`) in `shared/model.json`, enforce `1e-6` entropy tolerance, and block final evaluation/release on passing all ~300 `shared/golden_tests.json` cases in `tests/golden_parity.test.js`. | Member 2 & Member 4 |
| **Cross-Site Extension Breakage** (host CSS overrides, React controlled inputs, iframes, show-password toggles, SPA re-renders) | High / Medium | Enforce D14: isolate UI in Shadow DOM, use `all_frames: true` + `MutationObserver`, track elements via `WeakSet`/`WeakMap`, bind native `input` events, test 5 live sites early on Day 3 morning, and maintain `extension/test_signup.html` as a reliable demo fallback. | Member 4 & Member 1 |
| **Over-Downgrading / High Over-Conservative Rate** ("Indic word = Weak" shortcut or aggressive rules flagging strong passphrases) | Medium / High | Enforce D4 & D10: include "Indic word + long random suffix" training counter-examples, enforce whole-token matching with minimum token length `4` in `shared/rules.json`, and track Over-Conservative Rate alongside UOR on validation. | Member 1, Member 2 & Member 3 |
| **Overloaded Days / Scope Creep** (3-day timeline slipping due to tuning, dashboard, or extra features) | High / High | Enforce D17 scope freeze (no Markov/PCFG/neural/ONNX/HIBP/React), strict Day 1 alignment lock, Day 2 noon winner freeze, three 10-min syncs/day, and the explicit Cut-Line below. | All Members |

### Prioritized Cut-Line (D17)

If the team falls behind schedule on **Day 2** or **Day 3**, cut work **strictly in this order** during a team sync (and mark `[-]` above):

| Priority | Item to Cut | Impact of Cutting |
| :---: | :--- | :--- |
| **1 (First)** | **Optional offline Streamlit dashboard (`ml/dashboard.py`)** | Zero impact on extension product or report; tables and SHAP PNGs still live in `reports/`. |
| **2** | **On-device feature-group ablation (`extension/lib/analyze.js`)** | Extension still returns deterministic `rule` hit reasons; offline SHAP (`ml/explain.py`) still runs in Python for the report. |
| **3** | **Cross-site coverage reduced from 5 live sites to 3 live sites + `extension/test_signup.html`** | Still proves real-world cross-site MV3 compatibility while saving Day 3 QA time. |
| **4 (Last)** | **Exporting or polishing non-winning models** | Keep validation comparison metrics for LR, DT, RF, XGBoost in the report table, but invest zero extra effort beyond exporting the winning model. |

### Non-Negotiable Core (NEVER CUT)
1. **Golden-test Python/JS parity gate** (~300 cases in `shared/golden_tests.json`).
2. **Frozen Indic test set** (separate **seen-token** and **held-out-token** reporting + single-run frozen evaluation).
3. **Two-lexicon scheme** (70/30 split, train/val leak filter, automated leakage verification via `tests/test_no_leakage.py`).

---

## Final Definition of Done

- [ ] All ~300 golden tests pass in both Python (`tests/test_golden_parity.py`) and JavaScript (`tests/golden_parity.test.js`).
- [ ] Extension works cleanly on **5 named live websites + `extension/test_signup.html`** (or 3 + `test_signup.html` if Cut #3 invoked).
- [ ] One consolidated results table covers **rule-based**, **plain `zxcvbn`**, **ML-only**, and **hybrid** across all test sets (general, Indic seen-token, Indic held-out-token, optional frequency check).
- [ ] Final report includes the mandatory synthetic Indic test-set construction & limitations disclosure section.
- [ ] Full demo script has been rehearsed end-to-end **twice**.
