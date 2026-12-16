"""Create deterministic seeded 70/30 split from data/lexicon_full.json into shared/lexicon.json (D2).

Owner: Member 1
Inputs: data/lexicon_full.json | Outputs: shared/lexicon.json (70% seen tokens only; held-out never written to shared/)
Docs: docs/06-decisions.md (D2, D3), docs/07-data-and-evaluation.md (Section 2), docs/08-contracts.md (Section 5)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

CATEGORY_ORDER: tuple[str, ...] = (
    "indian_names",
    "indian_cities",
    "kannada_words",
    "hindi_words",
)

COMMON_TOKENS_META: dict[str, object] = {
    "top_n": 5000,
    "min_doc_freq": 20,
    "min_token_len": 4,
    "token_definition": "maximal [a-z]+ runs of the lowercased raw password",
    "source": "train split, real-leak rows only (no synthetic rows), after the D3 leak filter",
    "held_out_subtracted": True,
}


def _is_valid_token(tok: str) -> bool:
    return len(tok) >= 4 and all("a" <= ch <= "z" for ch in tok)


def split_lexicon(full_path: Path, out_path: Path, seed: int, ratio: float) -> int:
    if not (0.0 < ratio < 1.0):
        print(f"ERROR: --ratio must be between 0 and 1, got {ratio}", file=sys.stderr)
        return 1

    with full_path.open("r", encoding="utf-8") as fh:
        full_data = json.load(fh)

    raw_cats = full_data.get("categories")
    if not isinstance(raw_cats, dict):
        print("ERROR: missing 'categories' object in full lexicon.", file=sys.stderr)
        return 1

    full_by_cat: dict[str, list[str]] = {}
    seen_by_cat: dict[str, list[str]] = {}
    held_by_cat: dict[str, list[str]] = {}

    for cat in CATEGORY_ORDER:
        tokens = raw_cats.get(cat)
        if not isinstance(tokens, list):
            print(f"ERROR: category '{cat}' missing or not a list.", file=sys.stderr)
            return 1

        cleaned = sorted({str(t).lower() for t in tokens if _is_valid_token(str(t).lower())})
        if len(cleaned) != len(tokens):
            print(
                f"ERROR: category '{cat}' contains invalid, short (<4), or duplicate tokens.",
                file=sys.stderr,
            )
            return 1

        full_by_cat[cat] = cleaned
        shuffled = list(cleaned)
        rng = random.Random(seed)
        rng.shuffle(shuffled)

        n_seen = round(ratio * len(shuffled))
        seen_by_cat[cat] = sorted(shuffled[:n_seen])
        held_by_cat[cat] = sorted(shuffled[n_seen:])

    all_full_list = [tok for cat in CATEGORY_ORDER for tok in full_by_cat[cat]]
    if len(set(all_full_list)) != len(all_full_list):
        print("ERROR: duplicate tokens found across categories in full lexicon.", file=sys.stderr)
        return 1

    payload = {
        "schema_version": "1.0",
        "split_ratio": ratio,
        "split_seed": int(seed),
        "categories": seen_by_cat,
        "common_tokens": [],
        "common_tokens_meta": COMMON_TOKENS_META,
        "_status": "common_tokens is EMPTY until Dataset v1 is built",
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2) + "\n"
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)

    # Self-check written file
    with out_path.open("r", encoding="utf-8") as fh:
        written = json.load(fh)

    if written.get("split_seed") != int(seed):
        print("ERROR: split_seed mismatch in written file.", file=sys.stderr)
        return 1
    if written.get("split_ratio") != ratio:
        print("ERROR: split_ratio mismatch in written file.", file=sys.stderr)
        return 1

    all_seen: set[str] = set()
    all_held: set[str] = set()
    print(f"Split seed={seed}, ratio={ratio} -> {out_path}")
    for cat in CATEGORY_ORDER:
        full_set = set(full_by_cat[cat])
        seen_list = written["categories"].get(cat, [])
        seen_set = set(seen_list)
        held_set = set(held_by_cat[cat])

        if seen_list != sorted(seen_list):
            print(f"ERROR: seen tokens in '{cat}' are not sorted.", file=sys.stderr)
            return 1
        if not seen_set.isdisjoint(held_set):
            print(f"ERROR: seen and held-out overlap in '{cat}'.", file=sys.stderr)
            return 1
        if not seen_set.issubset(full_set):
            print(f"ERROR: seen is not a subset of full in '{cat}'.", file=sys.stderr)
            return 1
        if seen_set | held_set != full_set:
            print(f"ERROR: seen U held-out != full in '{cat}'.", file=sys.stderr)
            return 1

        all_seen.update(seen_set)
        all_held.update(held_set)
        print(
            f"  {cat:<15s}: full={len(full_set):3d} | seen={len(seen_set):3d} | held-out={len(held_set):3d}"
        )

    if not all_seen.isdisjoint(all_held):
        print("ERROR: global overlap between seen and held-out tokens.", file=sys.stderr)
        return 1

    print(
        f"  {'TOTAL':<15s}: full={len(all_seen) + len(all_held):3d} | "
        f"seen={len(all_seen):3d} | held-out={len(all_held):3d}"
    )
    print(
        f"Checks passed: seen & held-out disjoint=True, seen <= full=True, split_seed={written['split_seed']}."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Split lexicon_full.json into 70% shared/lexicon.json.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42).")
    parser.add_argument("--ratio", type=float, default=0.70, help="Seen token ratio (default: 0.70).")
    parser.add_argument(
        "--full",
        type=Path,
        default=Path("data/lexicon_full.json"),
        help="Path to 100% full lexicon (default: data/lexicon_full.json).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("shared/lexicon.json"),
        help="Path to output seen lexicon (default: shared/lexicon.json).",
    )
    args = parser.parse_args()
    raise SystemExit(split_lexicon(args.full, args.out, args.seed, args.ratio))


if __name__ == "__main__":
    main()
