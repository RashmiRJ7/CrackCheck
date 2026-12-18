"""Build cleaned dictionary rank table and Indic trigram LLR data files.

Owner: Member 2
Inputs: zxcvbn.frequency_lists, shared/lexicon.json, data/lexicon_full.json (filter & assert only),
        data/processed/train.csv (real-leak background for F4), ml/features.py
Outputs: shared/dict_ranks.json (A'-substr), shared/indic_trigrams.json (full 70% seen F4 fit)
Docs: docs/08-contracts.md (Section 5), docs/06-decisions.md (D2, D3, D13)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import numpy as np
import zxcvbn.frequency_lists as fl

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import build_dataset, features

DEFAULT_TRAIN_CSV = Path("data/processed/train.csv")
DEFAULT_SHARED_LEX = Path("shared/lexicon.json")
DEFAULT_FULL_LEX = Path("data/lexicon_full.json")
DEFAULT_FEATURES_PY = Path("ml/features.py")
DEFAULT_OUT_DICT = Path("shared/dict_ranks.json")
DEFAULT_OUT_TRIG = Path("shared/indic_trigrams.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fmt_f32(val: float) -> float:
    return float(f"{float(np.float32(val)):.9g}")


def _find_held_out_substr(word: str, held_out: set[str], max_h: int) -> str | None:
    norm = features.normalise_leet(word)
    for s in (word, norm):
        n = len(s)
        for i in range(n - 3):
            lim = min(max_h, n - i)
            for L in range(lim, 3, -1):
                sub = s[i : i + L]
                if sub in held_out:
                    return sub
    return None


def load_held_out_set(full_lex_path: Path, shared_lex_path: Path) -> set[str]:
    full_data = json.loads(full_lex_path.read_text(encoding="utf-8"))
    seen_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))
    full_toks = build_dataset._flatten_lexicon_categories(full_data)
    seen_toks = build_dataset._flatten_lexicon_categories(seen_data)
    return {t for t in full_toks if t not in seen_toks and len(t) >= 4}


def build_dict_ranks_payload(
    shared_lex_path: Path = DEFAULT_SHARED_LEX,
    full_lex_path: Path = DEFAULT_FULL_LEX,
    features_py_path: Path = DEFAULT_FEATURES_PY,
) -> dict[str, Any]:
    """Build A'-substr cleaned dictionary rank map with zero held-out Indic substrings."""
    held_out = load_held_out_set(full_lex_path, shared_lex_path)
    max_h = max((len(t) for t in held_out), default=0)

    alpha_ranks: dict[str, int] = {}
    for _list_name, words in fl.FREQUENCY_LISTS.items():
        for rank, w in enumerate(words, start=1):
            lw = w.lower()
            if len(lw) >= 3 and re.fullmatch(r"[a-z]+", lw):
                if lw not in alpha_ranks or rank < alpha_ranks[lw]:
                    alpha_ranks[lw] = rank

    cleaned: dict[str, int] = {}
    removed_count = 0
    for tok, rank in sorted(alpha_ranks.items(), key=lambda kv: (kv[1], kv[0])):
        if _find_held_out_substr(tok, held_out, max_h) is not None:
            removed_count += 1
        else:
            cleaned[tok] = rank

    # Strict programmatic verification: zero exact, leet, or substring held-out matches
    exact_hits = sum(
        1 for w in cleaned if w in held_out or features.normalise_leet(w) in held_out
    )
    substr_hits = sum(1 for w in cleaned if _find_held_out_substr(w, held_out, max_h) is not None)
    assert exact_hits == 0, f"Held-out exact leak in cleaned dict: {exact_hits}"
    assert substr_hits == 0, f"Held-out substr leak in cleaned dict: {substr_hits}"

    return {
        "schema_version": "1.0",
        "variant": "A_prime_substr",
        "rank_definition": (
            "Minimum 1-based position across zxcvbn static frequency lists for lowercase "
            "[a-z]{3,} tokens; lower rank means higher frequency."
        ),
        "leet_handling": (
            "Inference matches len >= 3 substrings on norm = normalise_leet(sanitize_and_cap(pw)). "
            "Cleaning drops every [a-z]{3,} entry whose lowercase or normalise_leet form equals "
            "or contains any 30% held-out Indic token (len >= 4), matching the D3 train filter."
        ),
        "source_description": (
            "zxcvbn static frequency lists ([a-z]{3,}) with all held-out Indic tokens removed "
            "by exact and substring matching."
        ),
        "entry_count": len(cleaned),
        "entries_removed": removed_count,
        "source_entry_count": len(alpha_ranks),
        "source_hashes": {
            "data/lexicon_full.json": _sha256(full_lex_path),
            "shared/lexicon.json": _sha256(shared_lex_path),
            "ml/features.py": _sha256(features_py_path),
        },
        "held_out_check": {
            "exact_hits": exact_hits,
            "substring_hits": substr_hits,
            "passed": True,
        },
        "ranks": cleaned,
    }


def extract_train_real_bg_df(train_csv_path: Path) -> Counter[str]:
    """Document frequency of maximal [a-z]{4,} runs on lowercased train real-leak passwords."""
    df4: Counter[str] = Counter()
    with train_csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["source"] not in build_dataset.REAL_SOURCES:
                continue
            raw = features.sanitize_and_cap(row["password"])
            lower = features._to_ascii_lower(raw)
            for tok in set(re.findall(r"[a-z]{4,}", lower)):
                df4[tok] += 1
    return df4


def compute_trigram_llr_table(seen_indic_subset: set[str], bg_df: Counter[str]) -> dict[str, float]:
    """Fit character trigram LLR using symmetric count-proportional smoothing (zero default)."""
    ind_tris: Counter[str] = Counter()
    for tok in sorted(seen_indic_subset):
        padded = f"^{tok}$"
        for i in range(len(padded) - 2):
            ind_tris[padded[i : i + 3]] += 1

    bg_tris: Counter[str] = Counter()
    for tok in sorted(bg_df.keys()):
        if bg_df[tok] >= 2 and tok not in seen_indic_subset:
            padded = f"^{tok}$"
            for i in range(len(padded) - 2):
                bg_tris[padded[i : i + 3]] += 1

    n_ind = sum(ind_tris.values())
    n_bg = sum(bg_tris.values())
    eps = 0.05
    vocab = 28 ** 3  # '^', '$', and 26 ASCII lowercase letters

    llr: dict[str, float] = {}
    for tri in sorted(set(ind_tris.keys()) | set(bg_tris.keys())):
        p_ind = (ind_tris[tri] + eps * n_ind / vocab) / (n_ind * (1.0 + eps))
        p_bg = (bg_tris[tri] + eps * n_bg / vocab) / (n_bg * (1.0 + eps))
        val = math.log(p_ind / p_bg)
        if abs(val) > 1e-6:
            llr[tri] = _fmt_f32(round(val, 5))
    return llr


def build_indic_trigrams_payload(
    train_csv_path: Path = DEFAULT_TRAIN_CSV,
    shared_lex_path: Path = DEFAULT_SHARED_LEX,
    full_lex_path: Path = DEFAULT_FULL_LEX,
    features_py_path: Path = DEFAULT_FEATURES_PY,
) -> dict[str, Any]:
    """Build full 70% seen Indic vs train real-leak background trigram LLR table."""
    seen_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))
    seen_indic = build_dataset._flatten_lexicon_categories(seen_data)
    held_out = load_held_out_set(full_lex_path, shared_lex_path)

    indic_hits = len(seen_indic & held_out)
    assert indic_hits == 0, f"Held-out leak in seen Indic lexicon: {indic_hits}"

    bg_df = extract_train_real_bg_df(train_csv_path)
    # Exclude held-out tokens in case train.csv predates a lexicon expansion; Phase 4 D3 filter ensures 0 in train.csv.
    filtered_bg_df = Counter({t: c for t, c in bg_df.items() if t not in held_out})
    bg_words_used = {t for t, c in filtered_bg_df.items() if c >= 2 and t not in seen_indic}
    bg_hits = len(bg_words_used & held_out)
    assert bg_hits == 0, f"Held-out leak in train real-leak background: {bg_hits}"

    llr = compute_trigram_llr_table(seen_indic, filtered_bg_df)
    return {
        "schema_version": "1.0",
        "source_description": (
            "Character trigram log-likelihood ratio model: 70% seen Indic lexicon "
            "(shared/lexicon.json categories) vs train.csv real-leak [a-z]{4,} background (DF >= 2), "
            "with symmetric count-proportional smoothing (eps=0.05, V=28^3, unseen LLR=0.0)."
        ),
        "entry_counts": {
            "indic_tokens": len(seen_indic),
            "background_tokens": len(bg_words_used),
            "trigrams": len(llr),
        },
        "source_hashes": {
            "data/processed/train.csv": _sha256(train_csv_path),
            "shared/lexicon.json": _sha256(shared_lex_path),
            "ml/features.py": _sha256(features_py_path),
        },
        "held_out_check": {
            "indic_held_out_hits": indic_hits,
            "bg_held_out_hits": bg_hits,
            "passed": True,
        },
        "default_llr": 0.0,
        "llr": llr,
    }


def _write_compact_json(path: Path, payload: dict[str, Any]) -> tuple[int, int]:
    raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    gz_bytes = gzip.compress(raw_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return len(raw_bytes), len(gz_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build shared/dict_ranks.json and shared/indic_trigrams.json.")
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--shared-lex", type=Path, default=DEFAULT_SHARED_LEX)
    parser.add_argument("--full-lex", type=Path, default=DEFAULT_FULL_LEX)
    parser.add_argument("--features-py", type=Path, default=DEFAULT_FEATURES_PY)
    parser.add_argument("--out-dict", type=Path, default=DEFAULT_OUT_DICT)
    parser.add_argument("--out-trig", type=Path, default=DEFAULT_OUT_TRIG)
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    args = parser.parse_args()

    if (args.out_dict.exists() or args.out_trig.exists()) and not args.force:
        print(
            f"ABORT: {args.out_dict} or {args.out_trig} already exists. Pass --force to overwrite.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    dict_payload = build_dict_ranks_payload(args.shared_lex, args.full_lex, args.features_py)
    trig_payload = build_indic_trigrams_payload(args.train_csv, args.shared_lex, args.full_lex, args.features_py)

    d_raw, d_gz = _write_compact_json(args.out_dict, dict_payload)
    t_raw, t_gz = _write_compact_json(args.out_trig, trig_payload)

    print(
        f"Wrote {args.out_dict}: entries={dict_payload['entry_count']} (removed={dict_payload['entries_removed']}) "
        f"| raw={d_raw} B ({d_raw/1024:.1f} KB) | gz={d_gz} B ({d_gz/1024:.1f} KB) "
        f"| held_out={dict_payload['held_out_check']}"
    )
    print(
        f"Wrote {args.out_trig}: counts={trig_payload['entry_counts']} "
        f"| raw={t_raw} B ({t_raw/1024:.1f} KB) | gz={t_gz} B ({t_gz/1024:.1f} KB) "
        f"| held_out={trig_payload['held_out_check']}"
    )


if __name__ == "__main__":
    main()
