# AGENTS.md — Instructions for AI Coding Agents

Read [README.md](README.md) and [docs/06-decisions.md](docs/06-decisions.md) before doing ANY work in this repository.

## Non-Negotiable Rules

1. **Respect frozen decisions and scope freeze.**
   - All architectural, data, evaluation, and scope decisions in [docs/06-decisions.md](docs/06-decisions.md) (D1–D17) are frozen.
   - **No new scope.** Do not add Markov/PCFG models, neural networks, ONNX/pickle exports, Have I Been Pwned (HIBP) lookups, React, or features outside `docs/`.

2. **Never commit datasets or raw passwords.**
   - Never add or force-add files under `data/raw/`, `data/processed/`, `extension/data/`, large wordlists, or `.csv` files under `data/`.
   - Never read `data/lexicon_full.json` inside `ml/features.py`, `shared/rules.json`, `ml/train.py`, or `extension/` (see D2).

3. **Never send, store, or log passwords.**
   - No network requests (`fetch`, `XMLHttpRequest`, `WebSocket`, telemetry) in `extension/`.
   - No `chrome.storage` / `localStorage` persistence of passwords.
   - Never `console.log` or write raw passwords to logs or error messages.

4. **Maintain strict Python / JavaScript parity.**
   - `ml/features.py` and `extension/lib/features.js` must implement the exact specification in [docs/08-contracts.md](docs/08-contracts.md).
   - Every JS feature must use `Math.fround()` to match Python `float32` behavior, respect `<` (XGBoost) vs `<=` (sklearn) split semantics, and pass all golden tests in `shared/golden_tests.json` (see D12).

5. **Respect file ownership & flat layout.**
   - Only edit files owned by the team member you are assisting (see [docs/05-roles.md](docs/05-roles.md)), unless explicitly instructed otherwise by the user.
   - Keep `README.md` as the **only** README in the repository (no per-folder READMEs).
   - Do not modify frozen files (`docs/08-contracts.md`, `data/test_manifest.json` once frozen) without explicit team agreement.

6. **Git workflow (`main` only).**
   - Work directly on `main` (see [docs/05-roles.md](docs/05-roles.md)). Do not create feature branches unless instructed.
   - Use standard commit prefixes (`data:`, `ml:`, `ext:`, `eval:`, `docs:`, `chore:`).

7. **Changing a decision.**
   - If a frozen decision must change, **append** a new entry (or amendment note) to [docs/06-decisions.md](docs/06-decisions.md) with the rationale and consequences. Never silently contradict existing docs.

8. **People & schedule conventions.**
   - Refer to teammates strictly as `Member 1`, `Member 2`, `Member 3`, and `Member 4` (no real names anywhere).
   - Refer to schedule days as `Day 0`, `Day 1`, `Day 2`, and `Day 3` (never hardcode calendar dates).
