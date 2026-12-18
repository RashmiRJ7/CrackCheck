"""Generate ~300 Python/JS parity golden tests in shared/golden_tests.json.

Owner: Member 2
Inputs: shared/model.json, shared/lexicon.json, data/lexicon_full.json (leak check only), data/processed/val.csv
Outputs: shared/golden_tests.json
Docs: docs/08-contracts.md (Section 6), docs/06-decisions.md (D12)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import build_dataset, cache_features, export_model, features

DEFAULT_VAL_CSV = Path("data/processed/val.csv")
DEFAULT_MODEL_PATH = Path("shared/model.json")
DEFAULT_SHARED_LEX = Path("shared/lexicon.json")
DEFAULT_FULL_LEX = Path("data/lexicon_full.json")
DEFAULT_OUT_PATH = Path("shared/golden_tests.json")


def _argmax_lowest(probs: list[float]) -> int:
    best_i = 0
    best_p = probs[0]
    for i in range(1, len(probs)):
        if probs[i] > best_p:
            best_p = probs[i]
            best_i = i
    return best_i


def _load_held_out(full_lex_path: Path, shared_lex_path: Path) -> tuple[set[str], int, int]:
    full_data = json.loads(full_lex_path.read_text(encoding="utf-8"))
    seen_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))
    full_tokens = build_dataset._flatten_lexicon_categories(full_data)
    seen_tokens = build_dataset._flatten_lexicon_categories(seen_data)
    held = {t for t in full_tokens if t not in seen_tokens and len(t) >= 4}
    min_len = min((len(t) for t in held), default=4)
    max_len = max((len(t) for t in held), default=0)
    return held, min_len, max_len


def _has_held_out(pw: str, held_out: set[str], min_len: int, max_len: int) -> bool:
    norm = features.normalise_leet(pw)
    return build_dataset._contains_held_out(norm, held_out, min_len, max_len)


def generate_golden_tests(
    val_csv: Path = DEFAULT_VAL_CSV,
    model_path: Path = DEFAULT_MODEL_PATH,
    shared_lex_path: Path = DEFAULT_SHARED_LEX,
    full_lex_path: Path = DEFAULT_FULL_LEX,
    out_path: Path = DEFAULT_OUT_PATH,
    seed: int = 42,
) -> int:
    rng = random.Random(seed)
    model_dict = json.loads(model_path.read_text(encoding="utf-8"))
    shared_lex_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))
    lex = features.load_lexicon(shared_lex_path)
    dict_ranks = features.load_dict_ranks()
    indic_trigrams = features.load_indic_trigrams()
    held_out, min_held, max_held = _load_held_out(full_lex_path, shared_lex_path)
    classes: list[str] = list(model_dict["classes"])

    val_rows = list(csv.DictReader(val_csv.open("r", encoding="utf-8", newline="")))
    chosen_pws: set[str] = set()
    raw_cases: list[tuple[str, str]] = []  # (category, password)

    def _add_case(category: str, pw: str) -> bool:
        if pw in chosen_pws:
            return False
        if _has_held_out(pw, held_out, min_held, max_held):
            return False
        chosen_pws.add(pw)
        raw_cases.append((category, pw))
        return True

    # 1. Stratified VAL sample: 60 per tier (240 cases)
    for tier in cache_features.TIER_ORDER:
        bucket = sorted(r["password"] for r in val_rows if r["tier"] == tier)
        rng.shuffle(bucket)
        added = 0
        for pw in bucket:
            if _add_case(f"val_{tier.lower().replace(' ', '_')}", pw):
                added += 1
                if added >= 60:
                    break
        if added < 60:
            raise RuntimeError(f"Only found {added} < 60 cases for val tier {tier}")

    # 2. Edge cases (14)
    edge_passwords = [
        "",
        "a",
        "Ab1!" * 32,          # exact length 128
        "x" * 150,            # > 128 truncation
        "p@ss\u00e9123",      # non-ASCII replacement -> '?'
        "hi\U0001f600world",  # emoji replacement -> '?'
        "0123456789",         # all digits + sequence
        "!@#$%^&*()-_=+",     # all symbols
        "my pass phrase 1",   # spaces
        "aaaaaaaaaa",         # repeated chars
        "qwertyuiop",         # keyboard walk forward
        "lkjhgfdsa",          # keyboard walk backward
        "hello1999",          # ends_with_year
        "2005test",           # has_year_anywhere
        "Priya@15082001",     # has_dob_pattern DDMMYYYY (seen)
        "Kiran#120599",       # has_dob_pattern DDMMYY (seen)
        "Rohan_2001-12-05",   # has_dob_pattern YYYY-MM-DD (seen)
        "Mekhala",            # pure-alpha seen Indic name (is_alpha_only)
        "Belagavi@2005",      # seen Indic city + sep + year
        "Rohit@2010",         # seen Indic name + sep + year
        "R0h1t@55558989",     # leeted seen Indic + chunk repeat
        "R0h1t#456456456",    # leeted seen Indic + 3-digit chunk repeat
        "Mekhala_8xQ!4kZ9#mP2", # D4 seen Indic + >=9 random chars
    ]
    for pw in edge_passwords:
        if not _add_case("edge_cases", pw):
            raise RuntimeError(f"Failed to add edge case: {pw!r}")

    # 3. Leetspeak including 1->i inside words and dictionary-leet + suffixes (12)
    leet_passwords = [
        "k1ller",
        "letme1n",
        "angel1",
        "ch1ldren",
        "d1ablo",
        "1love",
        "p4ssw0rd",
        "P@$$w0rd",
        "3x@mpl3",
        "57r0ng!23",
        "4dventur3!",
        "sunsh1ne_2024",
    ]
    for pw in leet_passwords:
        if not _add_case("leetspeak", pw):
            raise RuntimeError(f"Failed to add leetspeak case: {pw!r}")

    # 4. Indic seen-lexicon words with suffixes/years/leet (12)
    cats = shared_lex_data["categories"]
    seen_names = list(cats["indian_names"])
    seen_cities = list(cats["indian_cities"])
    seen_kn = list(cats["kannada_words"])
    seen_hi = list(cats["hindi_words"])
    indic_pool: list[str] = []
    for k in range(10):
        indic_pool.extend([
            f"{seen_cities[k].capitalize()}@2005",
            f"{seen_kn[k].capitalize()}@123",
            f"{seen_names[k]}1998",
            f"{seen_hi[k]}_99",
            f"{seen_cities[k + 10]}_Xq9!mL2vR7",
            f"{seen_names[k + 10].replace('a', '@').replace('i', '1')}123",
        ])
    indic_added = 0
    for pw in indic_pool:
        if _add_case("indic_seen", pw):
            indic_added += 1
            if indic_added >= 12:
                break
    if indic_added < 12:
        raise RuntimeError(f"Only found {indic_added} < 12 indic_seen cases")

    # 5. Common-token words (6)
    for pw in ("password", "Password@123", "welcome2025", "iloveyou!", "qwerty123", "dragon_99"):
        if not _add_case("common_tokens", pw):
            raise RuntimeError(f"Failed to add common_tokens case: {pw!r}")

    # 6. Long random passwords (8)
    ascii_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*-_+="
    long_added = 0
    while long_added < 8:
        ln = rng.randint(16, 32)
        pw = "".join(rng.choice(ascii_chars) for _ in range(ln))
        if _add_case("long_random", pw):
            long_added += 1

    # 7. Boundary cases: 10 remaining val rows with smallest margin (top1 - top2)
    cache = cache_features.load_feature_cache()
    X_val = cache["X_val"]
    candidates_margin: list[tuple[float, str]] = []
    # Sample up to 3000 unseen val indices deterministically to score margins fast
    unseen_indices = [i for i, r in enumerate(val_rows) if r["password"] not in chosen_pws]
    probe_indices = rng.sample(unseen_indices, min(2500, len(unseen_indices)))
    for idx in probe_indices:
        pw = val_rows[idx]["password"]
        if _has_held_out(pw, held_out, min_held, max_held):
            continue
        probs = export_model.predict_proba_from_exported(model_dict, X_val[idx].tolist())
        sp = sorted(probs, reverse=True)
        margin = sp[0] - sp[1]
        candidates_margin.append((margin, pw))

    candidates_margin.sort(key=lambda item: (item[0], item[1]))
    boundary_added = 0
    for margin, pw in candidates_margin:
        if _add_case("boundary_cases", pw):
            boundary_added += 1
            if boundary_added >= 10:
                break

    # Final leak check & build case records
    cases: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    for idx, (category, pw) in enumerate(raw_cases, start=1):
        if _has_held_out(pw, held_out, min_held, max_held):
            raise AssertionError(f"LEAK DETECTED in golden case {idx} ({category}): {pw!r}")
        fv = features.extract(pw, lexicon=lex, dict_ranks=dict_ranks, indic_trigrams=indic_trigrams)
        assert len(fv) == len(features.FEATURE_NAMES) == 38
        fv_fmt = [export_model.fmt_f32(v) for v in fv]
        probs = export_model.predict_proba_from_exported(model_dict, fv)
        probs_fmt = [export_model.fmt_f32(p) for p in probs]
        tier = classes[_argmax_lowest(probs)]
        cases.append(
            {
                "id": f"GT_{idx:03d}",
                "category": category,
                "password": pw,
                "features": fv_fmt,
                "expected_ml_tier": tier,
                "expected_probabilities": probs_fmt,
            }
        )
        cat_counts[category] += 1

    payload = {
        "schema_version": "1.0",
        "tolerance": 1e-6,
        "seed": seed,
        "n_cases": len(cases),
        "counts_by_category": dict(sorted(cat_counts.items())),
        "cases": cases,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Keep golden_tests_ref.n_cases in shared/model.json synced if needed
    if model_dict.get("golden_tests_ref", {}).get("n_cases") != len(cases):
        model_dict["golden_tests_ref"]["n_cases"] = len(cases)
        model_path.write_bytes(json.dumps(model_dict, separators=(",", ":")).encode("utf-8") + b"\n")

    print(f"Wrote {len(cases)} golden test cases -> {out_path}")
    print(f"Counts by category: {dict(sorted(cat_counts.items()))}")
    print(f"Smallest boundary margins (first 5): {[round(m, 6) for m, _ in candidates_margin[:5]]}")
    print("[PASS] Leak check: 0 held-out Indic tokens in all golden cases.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ~300 golden parity test cases.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    raise SystemExit(generate_golden_tests(out_path=args.out, seed=args.seed))


if __name__ == "__main__":
    main()
