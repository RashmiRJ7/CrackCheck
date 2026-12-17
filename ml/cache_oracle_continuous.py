"""Cache continuous zxcvbn oracle guesses_log10 for train.csv and val.csv (Phase 1a).

Owner: Member 2
Inputs: data/processed/train.csv, data/processed/val.csv, data/lexicon_full.json
Outputs: data/processed/cache/oracle_continuous.npz & oracle_continuous_meta.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np
from zxcvbn import zxcvbn

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import build_dataset, cache_features

DEFAULT_CACHE_DIR = cache_features.DEFAULT_CACHE_DIR
FULL_LEX_PATH = Path("data/lexicon_full.json")

# Exact zxcvbn boundaries (zxcvbn.time_estimates.guesses_to_score uses delta = 5)
BOUNDARY_WEAK_LOG10 = math.log10(1e6 + 5.0)
BOUNDARY_MOD_LOG10 = math.log10(1e8 + 5.0)
BOUNDARY_STRONG_LOG10 = math.log10(1e10 + 5.0)

_WORKER_USER_INPUTS: list[str] = []


def _init_worker(user_inputs: list[str]) -> None:
    global _WORKER_USER_INPUTS
    _WORKER_USER_INPUTS = user_inputs


def _oracle_log10_worker(pw: str) -> tuple[float, int]:
    res = zxcvbn(pw, user_inputs=_WORKER_USER_INPUTS)
    return float(res["guesses_log10"]), int(res["score"])


def log10_to_tier_id(gl10: float, cuts: tuple[float, float, float] | None = None) -> int:
    c0, c1, c2 = cuts if cuts is not None else (BOUNDARY_WEAK_LOG10, BOUNDARY_MOD_LOG10, BOUNDARY_STRONG_LOG10)
    if gl10 < c0:
        return 0
    if gl10 < c1:
        return 1
    if gl10 < c2:
        return 2
    return 3


def _label_split_log10(
    csv_path: Path, user_inputs: list[str], workers: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    passwords: list[str] = []
    stored_tiers: list[int] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            passwords.append(row["password"])
            stored_tiers.append(cache_features.TIER_TO_ID[row["tier"]])

    total = len(passwords)
    out_log10 = np.empty(total, dtype=np.float64)
    out_score = np.empty(total, dtype=np.int8)

    if workers <= 1:
        _init_worker(user_inputs)
        for i, pw in enumerate(passwords):
            gl10, sc = _oracle_log10_worker(pw)
            out_log10[i] = gl10
            out_score[i] = sc
    else:
        chunksize = max(100, min(800, total // (workers * 8) or 1))
        with multiprocessing.Pool(
            processes=workers, initializer=_init_worker, initargs=(user_inputs,)
        ) as pool:
            for i, (gl10, sc) in enumerate(
                pool.imap(_oracle_log10_worker, passwords, chunksize=chunksize)
            ):
                out_log10[i] = gl10
                out_score[i] = sc

    return out_log10, out_score, np.asarray(stored_tiers, dtype=np.int8)


def _current_hashes(train_csv: Path, val_csv: Path, full_lex: Path) -> dict[str, str]:
    return {
        "train.csv": cache_features.sha256_file(train_csv),
        "val.csv": cache_features.sha256_file(val_csv),
        "data/lexicon_full.json": cache_features.sha256_file(full_lex),
    }


def build_continuous_cache(
    train_csv: Path = cache_features.DEFAULT_TRAIN_CSV,
    val_csv: Path = cache_features.DEFAULT_VAL_CSV,
    full_lex: Path = FULL_LEX_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    workers: int = 1,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    full_tokens = sorted(
        build_dataset._flatten_lexicon_categories(
            json.loads(full_lex.read_text(encoding="utf-8"))
        )
    )

    tr_log10, tr_score, tr_stored = _label_split_log10(train_csv, full_tokens, workers)
    va_log10, va_score, va_stored = _label_split_log10(val_csv, full_tokens, workers)

    # Verify 100% agreement between cut(guesses_log10) and stored tier
    tr_cut = np.asarray([log10_to_tier_id(float(v)) for v in tr_log10], dtype=np.int8)
    va_cut = np.asarray([log10_to_tier_id(float(v)) for v in va_log10], dtype=np.int8)
    tr_match = int(np.sum(tr_cut == tr_stored))
    va_match = int(np.sum(va_cut == va_stored))
    assert tr_match == len(tr_stored), f"train boundary mismatch: {tr_match}/{len(tr_stored)}"
    assert va_match == len(va_stored), f"val boundary mismatch: {va_match}/{len(va_stored)}"

    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / "oracle_continuous.npz"
    meta_path = cache_dir / "oracle_continuous_meta.json"
    np.savez(
        npz_path,
        y_train_log10=tr_log10,
        y_train_score=tr_score,
        y_val_log10=va_log10,
        y_val_score=va_score,
    )
    meta = {
        "schema_version": "1.0",
        "hashes": _current_hashes(train_csv, val_csv, full_lex),
        "boundaries_log10": [BOUNDARY_WEAK_LOG10, BOUNDARY_MOD_LOG10, BOUNDARY_STRONG_LOG10],
        "n_train": int(len(tr_log10)),
        "n_val": int(len(va_log10)),
        "train_tier_match": f"{tr_match}/{len(tr_stored)}",
        "val_tier_match": f"{va_match}/{len(va_stored)}",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "y_train_log10": tr_log10,
        "y_val_log10": va_log10,
        "meta": meta,
        "cache_hit": False,
    }


def load_continuous_cache(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    train_csv: Path = cache_features.DEFAULT_TRAIN_CSV,
    val_csv: Path = cache_features.DEFAULT_VAL_CSV,
    full_lex: Path = FULL_LEX_PATH,
) -> dict[str, Any]:
    npz_path = cache_dir / "oracle_continuous.npz"
    meta_path = cache_dir / "oracle_continuous_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing continuous oracle cache in {cache_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = _current_hashes(train_csv, val_csv, full_lex)
    cached = meta.get("hashes") or {}
    mismatches = [k for k, v in expected.items() if cached.get(k) != v]
    if mismatches:
        raise ValueError(f"Stale continuous oracle cache: hash mismatch for {mismatches}")
    with np.load(npz_path, allow_pickle=False) as d:
        return {
            "y_train_log10": d["y_train_log10"],
            "y_val_log10": d["y_val_log10"],
            "meta": meta,
            "cache_hit": True,
        }


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Cache continuous zxcvbn guesses_log10 for train/val.")
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.force:
        try:
            res = load_continuous_cache()
            print(f"[CACHE HIT] oracle_continuous: meta={res['meta']}")
            return
        except FileNotFoundError:
            pass
    res = build_continuous_cache(workers=args.workers)
    print(f"[CACHE BUILT] oracle_continuous: meta={res['meta']}")


if __name__ == "__main__":
    main()
