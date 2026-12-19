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
    "min_doc_freq": 3,
    "min_token_len": 4,
    "token_definition": "maximal [a-z]+ runs of the lowercased raw password",
    "source": "train split, real-leak rows only (no synthetic rows), after the D3 leak filter",
    "held_out_subtracted": True,
}


def _is_valid_token(tok: str) -> bool:
    return len(tok) >= 4 and all("a" <= ch <= "z" for ch in tok)


def _load_preserved_seen(preserve_path: Path | None) -> tuple[dict[str, set[str]], set[str]]:
    if preserve_path is None or not preserve_path.exists():
        return {cat: set() for cat in CATEGORY_ORDER}, set()
    with preserve_path.open("r", encoding="utf-8") as fh:
        existing = json.load(fh)
    existing_cats = existing.get("categories") or {}
    preserved_seen: dict[str, set[str]] = {}
    all_seen: set[str] = set()
    for cat in CATEGORY_ORDER:
        toks = {str(t).lower() for t in existing_cats.get(cat, []) if _is_valid_token(str(t).lower())}
        preserved_seen[cat] = toks
        all_seen.update(toks)
    return preserved_seen, all_seen


def split_lexicon(
    full_path: Path,
    out_path: Path,
    seed: int,
    ratio: float,
    preserve_from: Path | None = None,
    prev_full_path: Path | None = None,
    force: bool = False,
) -> int:
    if not (0.0 < ratio < 1.0):
        print(f"ERROR: --ratio must be between 0 and 1, got {ratio}", file=sys.stderr)
        return 1
    if out_path.exists() and not force and preserve_from is None:
        print(f"ABORT: {out_path} already exists. Pass --force to overwrite.", file=sys.stderr)
        return 1

    with full_path.open("r", encoding="utf-8") as fh:
        full_data = json.load(fh)

    raw_cats = full_data.get("categories")
    if not isinstance(raw_cats, dict):
        print("ERROR: missing 'categories' object in full lexicon.", file=sys.stderr)
        return 1

    preserved_seen, all_prev_seen = _load_preserved_seen(preserve_from)
    prev_full_by_cat: dict[str, set[str]] = {cat: set() for cat in CATEGORY_ORDER}
    if prev_full_path is not None and prev_full_path.exists():
        with prev_full_path.open("r", encoding="utf-8") as fh:
            prev_full_data = json.load(fh)
        prev_cats = prev_full_data.get("categories") or {}
        for cat in CATEGORY_ORDER:
            prev_full_by_cat[cat] = {
                str(t).lower() for t in prev_cats.get(cat, []) if _is_valid_token(str(t).lower())
            }

    # Optional frozen metadata preserved when updating an existing shared/lexicon.json in place
    existing_common_tokens: list[str] = []
    existing_common_meta: dict[str, object] = dict(COMMON_TOKENS_META)
    existing_status = "common_tokens is EMPTY until Dataset v1 is built"
    if preserve_from is not None and preserve_from.exists():
        with preserve_from.open("r", encoding="utf-8") as fh:
            existing_shared = json.load(fh)
        if isinstance(existing_shared.get("common_tokens"), list):
            existing_common_tokens = [str(t) for t in existing_shared["common_tokens"]]
        if isinstance(existing_shared.get("common_tokens_meta"), dict):
            existing_common_meta = dict(existing_shared["common_tokens_meta"])
        if isinstance(existing_shared.get("_status"), str):
            existing_status = existing_shared["_status"]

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
        if preserve_from is not None and preserve_from.exists():
            kept_seen = [t for t in cleaned if t in preserved_seen[cat]]
            if prev_full_path is not None and prev_full_path.exists():
                kept_held = [
                    t for t in cleaned if (t in prev_full_by_cat[cat] and t not in preserved_seen[cat])
                ]
                new_tokens = [t for t in cleaned if t not in prev_full_by_cat[cat]]
            else:
                # Conservative fallback: only split tokens if none were previously assigned
                kept_held = [t for t in cleaned if t not in preserved_seen[cat]]
                new_tokens = []
            rng = random.Random(f"{seed}:{cat}")
            rng.shuffle(new_tokens)
            n_new_seen = round(ratio * len(new_tokens))
            seen_by_cat[cat] = sorted(kept_seen + new_tokens[:n_new_seen])
            held_by_cat[cat] = sorted(kept_held + new_tokens[n_new_seen:])
        else:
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

    all_new_held = {tok for cat in CATEGORY_ORDER for tok in held_by_cat[cat]}
    filtered_common = [t for t in existing_common_tokens if t not in all_new_held]

    payload = {
        "schema_version": "1.0",
        "split_ratio": ratio,
        "split_seed": int(seed),
        "categories": seen_by_cat,
        "common_tokens": filtered_common,
        "common_tokens_meta": existing_common_meta,
        "_status": existing_status,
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
    parser.add_argument(
        "--preserve-from",
        type=Path,
        default=None,
        help="Optional existing shared/lexicon.json whose seen assignments are preserved.",
    )
    parser.add_argument(
        "--prev-full",
        type=Path,
        default=None,
        help="Optional prior data/lexicon_full.json snapshot so prior held-out tokens stay held-out.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing output lexicon file.",
    )
    args = parser.parse_args()
    raise SystemExit(
        split_lexicon(
            args.full,
            args.out,
            args.seed,
            args.ratio,
            preserve_from=args.preserve_from,
            prev_full_path=args.prev_full,
            force=args.force,
        )
    )


if __name__ == "__main__":
    main()
