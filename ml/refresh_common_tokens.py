"""Refresh shared/lexicon.json common_tokens from data/processed/train.csv without re-running build_dataset.py.

Owner: Member 2 (helper for Member 1's shared/lexicon.json)
Inputs: data/processed/train.csv, data/lexicon_full.json, shared/lexicon.json
Outputs: updated common_tokens and common_tokens_meta in shared/lexicon.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import build_dataset

MIN_DOC_FREQ = 3


def refresh_common_tokens(
    train_csv_path: Path = Path("data/processed/train.csv"),
    full_lex_path: Path = Path("data/lexicon_full.json"),
    shared_lex_path: Path = Path("shared/lexicon.json"),
) -> int:
    """Recompute common_tokens from train.csv and update shared/lexicon.json in place."""
    if not train_csv_path.exists():
        print(f"ERROR: missing {train_csv_path}", file=sys.stderr)
        return 1
    if not full_lex_path.exists():
        print(f"ERROR: missing {full_lex_path}", file=sys.stderr)
        return 1
    if not shared_lex_path.exists():
        print(f"ERROR: missing {shared_lex_path}", file=sys.stderr)
        return 1

    full_lex_data = json.loads(full_lex_path.read_text(encoding="utf-8"))
    shared_lex_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))

    full_tokens = build_dataset._flatten_lexicon_categories(full_lex_data)
    seen_tokens = build_dataset._flatten_lexicon_categories(shared_lex_data)
    held_out_set = {tok for tok in full_tokens if tok not in seen_tokens and len(tok) >= 4}

    with train_csv_path.open("r", encoding="utf-8", newline="") as fh:
        train_rows = [
            row
            for row in csv.DictReader(fh)
            if row.get("source") in build_dataset.REAL_SOURCES
        ]

    common_tokens, n_train_real_rows, n_candidates = build_dataset._build_common_tokens(
        train_rows, held_out_set
    )

    invalid_tokens = [
        t for t in common_tokens if not build_dataset.VALID_COMMON_TOKEN_RE.match(t)
    ]
    leaked_tokens = [t for t in common_tokens if t in held_out_set]

    if invalid_tokens or leaked_tokens:
        if invalid_tokens:
            print(
                f"[FAIL] common_tokens: {len(invalid_tokens)} tokens do not match [a-z]{{4,}}.",
                file=sys.stderr,
            )
        if leaked_tokens:
            print(
                f"[FAIL] common_tokens: {len(leaked_tokens)} held-out tokens leaked.",
                file=sys.stderr,
            )
        return 1

    updated_lex = dict(shared_lex_data)
    updated_meta = dict(updated_lex.get("common_tokens_meta") or {})
    updated_meta["min_doc_freq"] = MIN_DOC_FREQ
    updated_meta["n_train_real_rows"] = n_train_real_rows
    updated_meta["n_candidates"] = n_candidates
    updated_lex["common_tokens"] = common_tokens
    updated_lex["common_tokens_meta"] = updated_meta

    with shared_lex_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(updated_lex, indent=2) + "\n")

    print(
        f"[PASS] common_tokens: all {len(common_tokens)} tokens match [a-z]{{4,}} "
        "and contain 0 held-out tokens."
    )
    print(
        f"Updated {shared_lex_path}: n_train_real_rows={n_train_real_rows}, "
        f"n_candidates={n_candidates}, min_doc_freq={MIN_DOC_FREQ}"
    )
    return 0


def main() -> None:
    raise SystemExit(refresh_common_tokens())


if __name__ == "__main__":
    main()
