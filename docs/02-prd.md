# 02 — Product Requirements Document (PRD)

## 1. Product Vision & Goals

Deliver a fast, private, explainable Chrome browser extension that evaluates password strength accurately—especially for Indian users whose passwords incorporate transliterated Indian names, cities, or Kannada/Hindi words—while outperforming character-count meters and eliminating `zxcvbn`'s regional blind spot on Unsafe Overestimation Rate (UOR).

### Primary Goals
1. **Safety (Low UOR):** Dramatically reduce the fraction of genuinely weak Indic and pattern-based passwords misclassified as `Strong` or `Very Strong`.
2. **Explainability:** Give users clear, human-readable reasons why a password was downgraded or flagged, combining exact rule hits and approximate feature-group influence.
3. **On-Device Privacy:** Run 100% locally inside the Chrome extension with zero network calls, zero storage, and zero logging of passwords.
4. **Cross-Website Compatibility:** Work reliably across real signup/change-password pages on 5 live target websites plus a local test signup page fallback (`extension/test_signup.html`).
5. **Reproducible ML Evaluation:** Demonstrate clean train/val/test separation, zero held-out-token leakage, Python/JS parity, and honest metric reporting against baselines.

---

## 2. Non-Goals (Explicitly Out of Scope)

Per the Scope Freeze (D17 in [06-decisions.md](06-decisions.md)):
- **No Have I Been Pwned (HIBP) / k-anonymity API lookups** (violates strict offline/no-network privacy boundary and adds latency/network failure modes).
- **No Markov / PCFG / LSTM / Transformer / neural password models** (too heavy and opaque for pure-JS MV3 inference in a 3-day build).
- **No ONNX Runtime, WebAssembly ML runtimes, or `.pkl`/`.joblib` exports** (pure JSON model export + vanilla JS inference only).
- **No React or heavy frontend build frameworks** in the Chrome extension (plain JS + Shadow DOM).
- **No password generation, autofill, password vaulting, or account management.**
- **No server/cloud backend** (Streamlit in `ml/dashboard.py` is strictly an optional offline evaluation tool for the team/demo, not the user product).

---

## 3. Target Users & Use Cases

| Persona | Use Case | Needs |
| :--- | :--- | :--- |
| **End User (Signup / Password Reset)** | Creating a new account or updating a password on a real website. | Immediate non-intrusive feedback beside the password field, plain-English reasons, and no privacy risk. |
| **Project Mentor / Judges** | Evaluating technical depth, ML rigor, Indic generalization, and working extension demo. | Side-by-side `zxcvbn` comparison showing regional blind-spot fixes, clean evaluation table, and honest limitation disclosures. |
| **Team Developers & AI Agents** | Building and testing Python ML and JS extension components in parallel over 3 days. | Frozen contracts, shared JSON schemas, and deterministic Python/JS parity tests. |

---

## 4. Functional Requirements

| ID | Requirement | Priority |
| :--- | :--- | :--- |
| **FR-1** | **Strength Tier & Band Output:** Given any input password, return `{ tier, band, confidence, reasons[], zxcvbnTier }` per [08-contracts.md](08-contracts.md). | Must Have |
| **FR-2** | **Hybrid Rule + ML Decision:** Evaluate deterministic rules (`shared/rules.json`) and ML model (`shared/model.json`); enforce `final_tier = min(ML_tier, rule_cap)` so rules never upgrade a weak password. | Must Have |
| **FR-3** | **Human-Readable Explanations:** Populate `reasons[]` with triggered rule descriptions (`source: "rule"`) and lightweight feature-group ablation signals (`source: "ablation"`), labelled as approximate influence. | Must Have (ablation on cut-line #2) |
| **FR-4** | **Side-by-Side `zxcvbn` Comparison:** Compute and display plain `zxcvbn` (`4.4.x`) tier alongside our hybrid tier in the extension UI. | Must Have |
| **FR-5** | **Smart Field Detection:** Attach the Shadow DOM meter primarily to new-password / confirm-password fields (`autocomplete="new-password"` or confirm-password heuristic), avoiding clutter on plain login forms. | Must Have |
| **FR-6** | **Dynamic & Cross-Site Input Support:** Support SPAs (`MutationObserver`), iframes (`all_frames: true`), show-password toggles (`type="password"` -> `"text"`), and React-controlled inputs (`input` event listeners). | Must Have |
| **FR-7** | **Extension Popup:** Provide a clean MV3 popup (`extension/popup.html`, `extension/popup.js`) explaining the extension status, privacy guarantee, and quick-test or toggle controls (without storing typed passwords). | Should Have |
| **FR-8** | **Offline Evaluation & SHAP Pipeline:** Run repeatable Python evaluation (`ml/evaluate.py`) across baselines (rule-based, plain `zxcvbn`), standalone ML models, and hybrid model on all test splits, plus offline SHAP plots (`ml/explain.py`). | Must Have |
| **FR-9** | **Optional Offline Streamlit Dashboard:** Visualize dataset stats, confusion matrices, and offline SHAP plots via `ml/dashboard.py` for report/demo support. | Nice to Have (cut-line #1) |

---

## 5. Non-Functional Requirements

| Category | Requirement | Target / Constraint |
| :--- | :--- | :--- |
| **Privacy** | Zero network calls | 0 outbound requests from extension (`connect-src 'none'` / no fetch to external hosts). |
| **Privacy** | Zero persistence / logging | Never write passwords to `chrome.storage`, `localStorage`, `sessionStorage`, IndexedDB, or `console.log`. |
| **Privacy** | Minimal permissions | No `host_permissions` or extra permissions beyond what content script injection requires. |
| **Latency** | Client-side inference | Fast enough for keystroke-level updates (ablation debounced ~100 ms; target single-pass inference < 10 ms, full UI update < 50 ms — exact measured values reported on Day 3). |
| **Model Size** | Serialized `shared/model.json` | Under ~3 MB (`max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf >= 20`). |
| **Parity** | Python / JS agreement | 100% pass rate on ~300 golden tests in `shared/golden_tests.json`; entropy calculation tolerance <= `1e-6`; `Math.fround()` on every JS feature. |
| **Input Handling** | Character domain | Printable ASCII with defined fallback/handling for non-ASCII or empty inputs (locked on Day 1). |

---

## 6. Success Metrics & Acceptance Criteria

### Quantitative Success Targets
- **Headline Metric (UOR):** Hybrid estimator achieves substantially lower UOR than both character-rule baseline and plain `zxcvbn` on the synthetic Indic test set (reported separately for **seen-token** and **held-out-token** subsets).
- **Balance Guardrail (Over-Conservative Rate):** Keep over-conservative rate low so genuine `Strong` / `Very Strong` passwords (including "Indic word + long random suffix" samples) are not indiscriminately marked `Weak`.
- **General Performance:** Competitive macro-F1 and per-class precision/recall on the oracle-labelled general test set (no UOR-win claim on the general set due to oracle circularity; see D5).

### Final Definition of Done (Acceptance Criteria)
1. All ~300 golden tests pass identically in Python (`tests/test_golden_parity.py`) and JavaScript (`tests/golden_parity.test.js`).
2. Chrome extension loads cleanly in MV3 and works on **5 named live websites + 1 local test signup page** (`extension/test_signup.html`).
3. One unified evaluation table covers rule-based, plain `zxcvbn`, standalone ML, and hybrid across all test subsets.
4. Final report includes the mandatory synthetic-test construction & limitations disclosure section.
5. Full demo script is rehearsed end-to-end at least twice before presentation.
