# 03 — System Architecture & On-Device Extension

## 1. Architectural Philosophy

The system splits cleanly into two flat, easy-to-explain environments connected by **four versioned JSON contracts** in `shared/`:

1. **Offline Pipeline (Python in `ml/`):** Handles data cleaning, two-lexicon splitting, oracle labelling, leak filtering, feature verification, model training/selection across 4 candidate families, hybrid evaluation, and offline SHAP explainability.
2. **On-Device Runtime (Chrome Extension MV3 in `extension/`, Vanilla JS):** Executes deterministic feature extraction, pure-JS tree/linear inference from JSON, deterministic rule caps, approximate feature-group ablation, and plain `zxcvbn` (`4.4.x`) comparison inside an isolated Shadow DOM overlay—with zero network traffic, zero service worker overhead, and zero storage.

Why this split? Training, SHAP, and `zxcvbn` oracle labelling require Python data tooling, whereas the browser extension must load quickly, stay under ~3 MB for the model, avoid external runtimes (no ONNX/WASM/React), and guarantee user privacy. JSON is the sole bridge between Python and JavaScript (D7).

---

## 2. Offline Pipeline (Python)

```
  [Raw Datasets: data/raw/]     [data/lexicon_full.json (100%)]
  (gitignored)                   (labelling & test-gen ONLY)
        |                                    |
        v                                    v
  ml/build_dataset.py: Dedupe, Stratify, Oracle Label (zxcvbn + lexicon_full),
  Leak Filter (drop held-out len>=4 from train/val), Seeded Splits -> data/processed/
        |                                    |
        +------------------------------------+
        |                                    |
        v                                    v
  ml/features.py                       Frozen Test Sets (hashes in
  (uses shared/lexicon.json 70%)       data/test_manifest.json)
        |                              + ml/make_indic_testset.py
        v                                    |
  ml/train.py (Tune on Val: LR, DT, RF, XGB) |
        |                                    |
        +---> shared/model.json (< 3 MB)     |
        +---> shared/golden_tests.json (~300)|
                                             |
        +------------------------------------+
        |
        v
  ml/hybrid.py + ml/baselines.py + ml/evaluate.py + ml/explain.py
  (Runs frozen test eval ONCE after JS parity gate -> reports/)
```

---

## 3. On-Device Pipeline (Chrome Extension MV3)

```
  Webpage DOM (Password Field: new-password / confirm)
        |
        |  MutationObserver + all_frames + input listener
        v
  [extension/content.js]
        |  (lazy-loads extension/data/{model,rules,lexicon}.json on 1st password field
        |   via chrome.runtime.getURL + web_accessible_resources; no background worker needed)
        v
  [extension/lib/analyze.js]
        |
        +---> extension/lib/features.js (with Math.fround() parity)
        |         |
        |         +---> extension/lib/model.js (reads model.json) ---> ML Tier + Probs
        |         |
        |         +---> feature-group ablation (debounced ~100ms, ~8-10 groups) ---> Ablation Reasons
        |
        +---> extension/lib/rules.js (reads rules.json + lexicon.json) ---> Rule Cap + Rule Reasons
        |
        +---> extension/vendor/ zxcvbn 4.4.x (bundled npm dist) ---> Baseline zxcvbnTier
        |
        v
  Hybrid Combination: final_tier = min(ML_tier, rule_cap)
  Output: { tier, band, confidence, reasons[], zxcvbnTier }
        |
        v
  [Shadow DOM Overlay]  (Isolated CSS; zero page leakage; zero console.log of pw)
```

---

## 4. Component Inventory

| Component | Location | Language | Responsibility |
| :--- | :--- | :--- | :--- |
| **Dataset & Lexicon Builder** | `ml/build_dataset.py` | Python | Sample/dedupe datasets, 70/30 lexicon split (`shared/lexicon.json`), oracle labelling (`data/lexicon_full.json`), leak filter, split manifests + hashes (`data/test_manifest.json`). |
| **Synthetic Indic & Strong Generator** | `ml/make_indic_testset.py` | Python | Generate synthetic Indic test set (seen vs held-out subsets) + "Indic word + long random suffix" training examples. |
| **Python Feature Extractor** | `ml/features.py` | Python | Computes exact numeric/boolean/entropy features using `shared/lexicon.json` only. |
| **Model Trainer & Exporter** | `ml/train.py` | Python | Trains LR, DT, RF, XGBoost on validation metrics; enforces size caps; exports winner to `shared/model.json` and generates `shared/golden_tests.json`. |
| **Baselines, Hybrid & Evaluator** | `ml/baselines.py`, `ml/hybrid.py`, `ml/evaluate.py` | Python | Rule-based & plain `zxcvbn` baselines, downgrade-only hybrid logic, UOR/macro-F1/over-conservative metrics, single-run frozen test evaluation. |
| **Offline Explainability** | `ml/explain.py` | Python | Global SHAP summary/bar plots on a 2–5k row sample saved to `reports/`. |
| **Offline Dashboard (Optional)** | `ml/dashboard.py` | Python (Streamlit) | Optional offline visualization of metrics, confusion matrices, and SHAP plots (cut-line #1). |
| **Shared Contracts** | `shared/` | JSON | Single source of truth: `lexicon.json`, `rules.json`, `model.json`, `golden_tests.json`. |
| **Extension Sync Script** | `extension/sync_shared.js` | JavaScript (Node) | Copies `shared/*.json` into `extension/data/` before loading/packaging the extension. |
| **JS Feature Extractor** | `extension/lib/features.js` | JavaScript | Exact mirror of `ml/features.py`, applying `Math.fround()` on every feature. |
| **Extension Inference & UI** | `extension/manifest.json`, `content.js`, `popup.*`, `lib/{rules,model,analyze}.js` | JavaScript / HTML | MV3 extension, Shadow DOM overlay, rule evaluator, tree/linear inference, debounced ablation, `zxcvbn` 4.4.x comparison, popup, local fallback page (`test_signup.html`). |
| **Verification Suite** | `tests/` | Python + JS (Node) | `test_no_leakage.py`, `test_frozen_split.py`, `test_golden_parity.py`, `golden_parity.test.js`. |

---

## 5. How `shared/` Keeps Python and JavaScript in Sync

Both runtimes read from **one canonical directory**, `shared/`:

1. **`shared/lexicon.json`:** Produced by Member 1 (70% split). Read directly by `ml/features.py` in Python and copied into `extension/data/` for `extension/lib/features.js` and `extension/lib/rules.js`.
2. **`shared/rules.json`:** Authored by Member 3. Consumed identically by `ml/hybrid.py` in Python and `extension/lib/rules.js` in JS.
3. **`shared/model.json`:** Exported by Member 2 from the winning Python model (`ml/train.py`). Contains explicit metadata (`model_type`, `feature_names`, `split_operator`, class labels, tree nodes or linear weights) so `extension/lib/model.js` knows whether splits use `<` (XGBoost) or `<=` (scikit-learn).
4. **`shared/golden_tests.json`:** Generated by Member 2 in `ml/train.py` (~300 diverse passwords covering ASCII, Indic seen tokens, leetspeak, symbols, edge cases). Stores `{ password, features[], expected_ml_tier, expected_probabilities[] }`. Both `tests/test_golden_parity.py` and `tests/golden_parity.test.js` assert exact parity before final evaluation or extension release is allowed.

Member 4's `extension/sync_shared.js` copies `shared/*.json` into `extension/data/` (gitignored) so there is never manual copy-paste drift between `shared/` and `extension/`.

---

## 6. On-Device Extension

### Overview & Primary Goal (D14)
The user-facing product is a **Manifest V3 Chrome Extension** implemented in **plain JavaScript (no React)**. **Cross-website compatibility is the primary engineering goal.** The local test signup page (`extension/test_signup.html`) exists solely as an offline demo fallback and debugging harness.

Because `model.json`, `rules.json`, and `lexicon.json` are lazy-fetched directly from `extension/data/` by `extension/content.js` via `chrome.runtime.getURL(...)` (`web_accessible_resources`), **no background service worker is required**.

### Content Script & Overlay Behaviour
1. **Smart Field Targeting:**
   - Attach the meter primarily to **password creation / update fields**:
     - `input[autocomplete="new-password"]`, OR
     - password fields paired with a confirm-password field / signup-form heuristics.
   - Do **not** clutter standard login forms (`autocomplete="current-password"` or single-password login forms without signup context).
2. **Dynamic DOM & Iframes:**
   - Set `"all_frames": true` in `extension/manifest.json` `content_scripts`.
   - Use a `MutationObserver` to detect dynamically mounted forms in Single Page Applications (SPAs) and modals.
3. **Input & Toggle Resilience:**
   - Track attached elements via a `WeakSet` / `WeakMap` (using element references, not fragile selectors alone) so **show-password toggles** (`type="password"` -> `"text"`) do not detach or duplicate the overlay.
   - Listen to native `input` events so **React / Vue / Angular controlled inputs** update immediately on keystroke.
4. **Shadow DOM Isolation:**
   - Render the badge/panel inside a Shadow DOM root (`attachShadow`) so host website CSS never breaks the meter layout, and extension styles never leak onto the host page.
5. **Lazy Asset Loading:**
   - Do **not** parse `model.json` (~up to 3 MB), `rules.json`, and `lexicon.json` on pages with no qualifying password fields.
   - Lazy-load via `fetch(chrome.runtime.getURL("data/..."))` (declared in `web_accessible_resources`) **only when the first qualifying password field is detected**.
6. **UI Output Elements:**
   - Final strength tier (`Weak`, `Moderate`, `Strong`, `Very Strong`) + color indicator
   - Guessability band (`< 10^6`, `10^6 - 10^8`, etc.)
   - Confidence (`91%`, or explicit `"Rule override"` note when `confidence === null`)
   - Human-readable reasons list (`rule` hits + debounced ~100 ms `ablation` reasons explicitly labelled **"Approximate influence"**)
   - Live side-by-side comparison badge: `zxcvbn: <zxcvbnTier>` vs `Ours: <tier>`

### Privacy & Security Rules (D8)
- **Zero network calls:** No `fetch`/`XHR`/`WebSocket` to any external URL. Only `chrome.runtime.getURL(...)` for packaged local JSON assets in `extension/data/`.
- **Zero persistence:** Never store typed passwords in `chrome.storage`, `localStorage`, `sessionStorage`, or IndexedDB.
- **Zero logging:** Never call `console.log`, `console.warn`, or `console.error` with a raw password or password-derived token.
- **Minimal permissions:** No `host_permissions` beyond content script injection; no `tabs` history scraping, no `cookies`, no `webRequest`.

### Performance Targets
| Metric | Target | Notes |
| :--- | :--- | :--- |
| **Serialized `shared/model.json` size** | `< ~3 MB` | Enforced via D11 (`max_depth <= 12`, `n_estimators <= 60`). |
| **Lazy asset load (first password field)** | `< 150 ms` | Cached in memory per tab after first load. |
| **Single `analyze(pw)` pass (without ablation)** | `< 10 ms` | Runs synchronously on keystroke. |
| **Feature-group ablation** | Debounced `~100 ms` | Runs ~8–10 forward passes after typing pauses briefly. |

### Cross-Site Acceptance Matrix (5 Live Sites + Local Test Page)
> **Status: TO BE LOCKED in Day 1 alignment hour; TESTED on Day 3 by Member 1.**  
> *(If Cut #3 is triggered under D17, minimum bar is 3 live sites + local test page.)*

| # | Target Site / Page | Form Type (Signup / Reset) | Overlay Renders Cleanly? | Show-Password Toggle Works? | React/SPA Input Updates? | `zxcvbn` Side-by-Side Works? | Status / Notes |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | *Site 1 (TBD Day 1)* | *TBD* | `[ ]` | `[ ]` | `[ ]` | `[ ]` | *Pending* |
| 2 | *Site 2 (TBD Day 1)* | *TBD* | `[ ]` | `[ ]` | `[ ]` | `[ ]` | *Pending* |
| 3 | *Site 3 (TBD Day 1)* | *TBD* | `[ ]` | `[ ]` | `[ ]` | `[ ]` | *Pending* |
| 4 | *Site 4 (TBD Day 1)* | *TBD* | `[ ]` | `[ ]` | `[ ]` | `[ ]` | *Pending* |
| 5 | *Site 5 (TBD Day 1)* | *TBD* | `[ ]` | `[ ]` | `[ ]` | `[ ]` | *Pending* |
| 6 | Local Test Signup Page (`extension/test_signup.html`) | Demo fallback | `[ ]` | `[ ]` | `[ ]` | `[ ]` | *Fallback demo page* |
