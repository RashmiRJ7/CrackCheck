# 05 — Team Roles, Ownership Map & Git Workflow

> **Note:** Teammates are referred to strictly as `Member 1` through `Member 4`. The team may swap roles during Day 0 or Day 1 Alignment; if roles are swapped, update this file immediately and commit to `main`.

---

## 1. Dependency Chain (Critical Path)

```
  [M1: 10k sample (Day 1 +2h)] ──────────────────> [M2: ml/features.py + RF smoke test]
  [M1: Dataset v1/v2 + 70% lexicon] ─────────────> [M2: ml/train.py (4 models -> Winner)]
                                                           │
  [M3: rules.json schema (Day 1 eve)] ──> [M4: rules.js]   ├──> [M2: model.json + features.js + golden_tests.json]
                                                           │            │
                                                           ▼            ▼
  [M1: data/test_manifest.json (Day 1 eve)] ─────> [GATE: JS Golden Parity] ──> [M4: Integrated Extension]
                                                           │
                                                           ▼
                                                   [M3: ml/evaluate.py ONCE + reports/]
```

---

## 2. Ownership Map (File-Level Ownership)

| Team Member | Role | Exact Files & Folders Owned |
| :--- | :--- | :--- |
| **Member 1** | Data & Indic Corpus Lead | `data/` (`raw/`, `processed/`, `lexicon_full.json`, `test_manifest.json`), `ml/build_dataset.py`, `ml/make_indic_testset.py`, `shared/lexicon.json`, `tests/test_no_leakage.py`, `tests/test_frozen_split.py` (with M3), root `README.md` updates (Day 3) |
| **Member 2** | Features & ML Models Lead | `ml/features.py`, `ml/train.py`, `extension/lib/features.js`, `shared/model.json`, `shared/golden_tests.json`, `tests/test_golden_parity.py`, `tests/golden_parity.test.js` (with M4), `requirements.txt` version pinning |
| **Member 3** | Hybrid, Baselines & Evaluation Lead | `ml/baselines.py`, `ml/hybrid.py`, `ml/evaluate.py`, `ml/explain.py`, `ml/dashboard.py`, `shared/rules.json`, `reports/`, `tests/test_frozen_split.py` (with M1) |
| **Member 4** | Extension & Integration Lead | `extension/manifest.json`, `extension/content.js`, `extension/popup.html`, `extension/popup.js`, `extension/test_signup.html`, `extension/sync_shared.js`, `extension/lib/rules.js`, `extension/lib/model.js`, `extension/lib/analyze.js`, `extension/vendor/`, `extension/data/` |
| **Frozen / All** | Locked Contracts | `docs/08-contracts.md`, `data/test_manifest.json` (once frozen Day 1 evening) — requires explicit agreement of all 4 members to change after freeze. |

---

## 3. Member Responsibilities, Hand-Offs & Checklists

### Member 1 — Data & Indic Corpus Lead
- **Responsibilities:** Dataset choice, sampling, deduplication (before split), ethical check (D15); `data/lexicon_full.json` (100%) and seeded 70/30 split (`shared/lexicon.json`); oracle labelling (`zxcvbn` + `lexicon_full.json`); leak filter; synthetic strong & Indic test-set generation (`ml/make_indic_testset.py`); frozen test manifest + hashes (`data/test_manifest.json`); Day 3 cross-site test matrix, README, and demo script.
- **Deliverables by Day:**
  - **Day 0:** Raw datasets in `data/raw/`; draft lexicon format ready.
  - **Day 1:** 10k sample within 2h of Alignment; `data/lexicon_full.json` + `shared/lexicon.json` (70%); Dataset v1; leak filter; `data/test_manifest.json` frozen with SHA256 hashes.
  - **Day 2:** Dataset v2 (bigger lexicon, balanced classes, word+random-suffix counter-examples); finalized Indic test set (seen + held-out); `tests/test_no_leakage.py` passing.
  - **Day 3:** 5-site + `extension/test_signup.html` cross-site matrix; dataset docs & demo script.
- **Hand-Offs:**
  - **To Member 2:** 10k sample by Day 1 (+2h post-alignment); Dataset v1 by Day 1 evening; Dataset v2 by Day 2 morning.
  - **To Member 3:** `data/test_manifest.json` + frozen test files by Day 1 evening (and any finalized Day 2 Indic test subset before final eval).
  - **To Member 4:** `shared/lexicon.json` (70% split) by Day 1 evening.
- **Done When:**
  - [ ] `shared/lexicon.json` contains exactly 70% seeded tokens and zero held-out tokens.
  - [ ] `tests/test_no_leakage.py` passes (zero held-out tokens in `shared/`, `ml/features.py`, `extension/lib/features.js`, or train/val rows).
  - [ ] `data/test_manifest.json` committed with seeds and SHA256 hashes.
  - [ ] Cross-site test matrix completed for 5 named sites + `extension/test_signup.html`.

### Member 2 — Features & ML Models Lead
- **Responsibilities:** Feature spec implementation in `ml/features.py` and `extension/lib/features.js` (`Math.fround()` parity); unit tests (entropy `1e-6` tolerance, leetspeak, edge cases); training & validation-only tuning of LR, DT, RF, XGBoost (`max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf >= 20`, `< ~3 MB`); declaring winner by Day 2 noon (prefer RF if close); exporting `shared/model.json` and ~300 cases in `shared/golden_tests.json`; Day 3 latency, model size, and short ablation benchmarks.
- **Deliverables by Day:**
  - **Day 0:** Python environment verified & `requirements.txt` checked.
  - **Day 1:** `ml/features.py` + unit tests; end-to-end RF smoke test (`ml/train.py`) on 10k sample.
  - **Day 2:** Validation metrics for all 4 models; winner declared by noon; `shared/model.json`; `extension/lib/features.js`; `shared/golden_tests.json` (~300 cases).
  - **Day 3:** Parity fixes (if any); latency (ms), model size (MB), and short ablation results for report.
- **Hand-Offs:**
  - **To Member 3:** `shared/model.json` + validation predictions by Day 2 noon/early afternoon.
  - **To Member 4:** `shared/model.json`, `extension/lib/features.js`, and `shared/golden_tests.json` by Day 2 early afternoon.
- **Done When:**
  - [ ] All Python feature unit tests pass.
  - [ ] Winning model meets `max_depth <= 12`, `n_estimators <= 60`, `min_samples_leaf >= 20`, and `< ~3 MB` JSON size.
  - [ ] Both `tests/test_golden_parity.py` and `tests/golden_parity.test.js` pass all ~300 cases identically.
  - [ ] Latency and model size numbers recorded for the report.

### Member 3 — Hybrid, Baselines & Evaluation Lead
- **Responsibilities:** `shared/rules.json` (schema + whole-token len >= 4 rules); rule-based and plain `zxcvbn` baselines (`ml/baselines.py`); downgrade-only hybrid logic (`ml/hybrid.py`); evaluation metrics (`ml/evaluate.py`); validation comparison, offline global SHAP (`ml/explain.py`, 2–5k sample), single-run frozen test evaluation; final tables/figures in `reports/`, optional `ml/dashboard.py`, and final report.
- **Deliverables by Day:**
  - **Day 0:** Python environment verified; metric formula stubs ready.
  - **Day 1:** `shared/rules.json` schema + v1 content; baselines (`ml/baselines.py`); metric functions (`ml/evaluate.py`).
  - **Day 2:** Hybrid logic (`ml/hybrid.py`); validation comparison table; offline SHAP plots (`ml/explain.py`); **single** frozen-test evaluation run after JS parity gate.
  - **Day 3:** Final tables/figures in `reports/`; optional `ml/dashboard.py`; final report including mandatory synthetic-test disclosure.
- **Hand-Offs:**
  - **To Member 4:** Frozen `shared/rules.json` schema by Day 1 evening; finalized `shared/rules.json` rules by Day 2 morning.
  - **To All Members:** Consolidated evaluation table & SHAP visuals by Day 3 afternoon for demo/judge prep.
- **Done When:**
  - [ ] `shared/rules.json` matches the locked Day 1 schema.
  - [ ] `ml/hybrid.py` enforces `final_tier = min(ML_tier, rule_cap)`.
  - [ ] `tests/test_frozen_split.py` verified hashes and final frozen-test evaluation ran **once** after JS golden parity passed.
  - [ ] Unified results table covers rule-based, plain `zxcvbn`, ML, and hybrid across all test subsets, and report includes mandatory disclosure section.

### Member 4 — Chrome Extension & Integration Lead
- **Responsibilities:** Manifest V3 extension (`extension/manifest.json`, `content.js`, `popup.html`, `popup.js`, `test_signup.html`); Shadow DOM overlay, `MutationObserver`, `all_frames: true`, show-password toggles, React `input` events, lazy asset loading; bundling `zxcvbn` `4.4.x` in `extension/vendor/`; implementing `extension/lib/rules.js`, `model.js`, `analyze.js` (with debounced ~100 ms ablation); `extension/sync_shared.js` (`shared/*.json` -> `extension/data/`); strict privacy (zero network/storage/logging).
- **Deliverables by Day:**
  - **Day 0:** Hello-world MV3 extension loading cleanly in Chrome.
  - **Day 1:** Extension skeleton, Shadow DOM overlay, bundled `zxcvbn` 4.4.x, mock model matching `analyze()`, lazy-load spike completed.
  - **Day 2:** `rules.js`, `model.js`, `analyze.js` (with ablation), `sync_shared.js`, integrated real `features.js` + `model.json` passing `tests/golden_parity.test.js`.
  - **Day 3:** UI & explanation panel polish, popup polish, verified `extension/test_signup.html`, clean demo build.
- **Hand-Offs:**
  - **To Member 1:** Ready-to-load extension by Day 3 morning for 5-site acceptance testing.
  - **To Member 2:** Clean Node import interface on `extension/lib/` so `tests/golden_parity.test.js` runs directly.
- **Done When:**
  - [ ] Extension loads in Chrome MV3 with zero manifest/runtime errors.
  - [ ] Zero outbound network requests and zero password logging/storage verified.
  - [ ] Works on 5 named live websites + `extension/test_signup.html`.
  - [ ] `extension/sync_shared.js` cleanly reproduces `extension/data/*.json` from `shared/`.

---

## 4. How We Work on `main` (Git Workflow — D16)

All 4 team members commit **directly to `main`**. Do **NOT** create per-member or feature branches.

### Why `main`-Only?
In a 3-day mini-project with clear file-level ownership, branch/PR overhead creates merge bottlenecks and stale local copies. Frequent, small commits on `main` combined with strict file ownership keep everyone synchronized with minimal friction.

### Daily Git Rules
1. **Always pull before pushing:**
   ```bash
   git pull --rebase origin main
   ```
   Resolve any conflicts locally before `git push origin main`.
2. **Make small, frequent commits** (at least 2–4 commits per day per member—do not hoard unpushed work).
3. **NEVER force-push (`git push --force` or `--force-with-lease`) to `main`.**
4. **Never edit files you do not own** without asking the owner first (see Section 2).
5. **Never commit raw/processed datasets or generated sync copies:**
   - Do not bypass `.gitignore` (`git add -f`) for `data/raw/*`, `data/processed/*`, `extension/data/*`, large wordlists, `.csv` files under `data/`, or `.pkl`/`.onnx` binaries.
   - Commit ONLY `data/lexicon_full.json`, `data/test_manifest.json`, `shared/*`, `extension/vendor/*`, and code/docs.

### Commit Message Prefixes
| Prefix | Scope | Examples |
| :--- | :--- | :--- |
| `data:` | Dataset scripts, lexicons, test manifest, synthetic generators | `data: add seeded 70/30 lexicon split` |
| `ml:` | `ml/features.py`, `ml/train.py`, `shared/model.json`, `shared/golden_tests.json` | `ml: export winning RF model to shared/model.json` |
| `ext:` | Chrome extension, Shadow DOM, JS inference, `sync_shared.js` | `ext: add MutationObserver and Shadow DOM badge` |
| `eval:` | Baselines, hybrid engine, metrics, SHAP, frozen test eval | `eval: compute validation UOR and macro-F1 table` |
| `docs:` | Documentation, root `README.md`, report drafts | `docs: lock feature spec in Day 1 alignment` |
| `chore:` | Scaffolding, `.gitignore`, dependency pins, tests | `chore: pin Python package versions in requirements.txt` |

### How to Update Docs When a Decision Changes
1. **Append** a `Day N` amendment entry at the bottom of [06-decisions.md](06-decisions.md) explaining **what changed**, **why**, and **consequences**.
2. Update the affected contract in [08-contracts.md](08-contracts.md) or [04-roadmap.md](04-roadmap.md) in the **same commit** so docs never contradict each other.
3. Announce the commit in the team chat immediately so all members `git pull --rebase`.
