"""Extract and cache 30 float32 features for train.csv and val.csv with SHA256 staleness checks.

Owner: Member 2
Inputs: data/processed/train.csv, data/processed/val.csv, ml/features.py, shared/lexicon.json,
        shared/dict_ranks.json, shared/indic_trigrams.json
Outputs: data/processed/cache/features_cache.npz, data/processed/cache/features_meta.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import features

TIER_ORDER: tuple[str, ...] = ("Weak", "Moderate", "Strong", "Very Strong")
TIER_TO_ID: dict[str, int] = {t: i for i, t in enumerate(TIER_ORDER)}

DEFAULT_TRAIN_CSV = Path("data/processed/train.csv")
DEFAULT_VAL_CSV = Path("data/processed/val.csv")
DEFAULT_CACHE_DIR = Path("data/processed/cache")
FEATURES_PY_PATH = Path("ml/features.py")
SHARED_LEXICON_PATH = Path("shared/lexicon.json")
SHARED_DICT_RANKS_PATH = Path("shared/dict_ranks.json")
SHARED_INDIC_TRIGRAMS_PATH = Path("shared/indic_trigrams.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _current_input_hashes(
    train_csv: Path,
    val_csv: Path,
    features_py: Path = FEATURES_PY_PATH,
    lexicon_json: Path = SHARED_LEXICON_PATH,
    dict_ranks_json: Path = SHARED_DICT_RANKS_PATH,
    indic_trigrams_json: Path = SHARED_INDIC_TRIGRAMS_PATH,
) -> dict[str, str]:
    return {
        "train.csv": sha256_file(train_csv),
        "val.csv": sha256_file(val_csv),
        "ml/features.py": sha256_file(features_py),
        "shared/lexicon.json": sha256_file(lexicon_json),
        "shared/dict_ranks.json": sha256_file(dict_ranks_json),
        "shared/indic_trigrams.json": sha256_file(indic_trigrams_json),
    }


def _extract_split(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lex = features.load_lexicon()
    dict_ranks = features.load_dict_ranks()
    indic_trigrams = features.load_indic_trigrams()
    feats_list: list[list[float]] = []
    tiers_list: list[int] = []
    sources_list: list[str] = []

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pw = row["password"]
            tier = row["tier"]
            source = row.get("source") or ""
            feats_list.append(
                features.extract(
                    pw,
                    lexicon=lex,
                    dict_ranks=dict_ranks,
                    indic_trigrams=indic_trigrams,
                )
            )
            tiers_list.append(TIER_TO_ID[tier])
            sources_list.append(source)

    X = np.asarray(feats_list, dtype=np.float32)
    y = np.asarray(tiers_list, dtype=np.int8)
    sources = np.asarray(sources_list)
    return X, y, sources


def build_feature_cache(
    train_csv: Path = DEFAULT_TRAIN_CSV,
    val_csv: Path = DEFAULT_VAL_CSV,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    features_py: Path = FEATURES_PY_PATH,
    lexicon_json: Path = SHARED_LEXICON_PATH,
) -> dict[str, Any]:
    """Extract features for train and val and persist cache + SHA256 metadata."""
    t0 = time.perf_counter()
    X_train, y_train, sources_train = _extract_split(train_csv)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_val, y_val, sources_val = _extract_split(val_csv)
    t_val = time.perf_counter() - t1

    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / "features_cache.npz"
    meta_path = cache_dir / "features_meta.json"

    np.savez(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        sources_train=sources_train,
        X_val=X_val,
        y_val=y_val,
        sources_val=sources_val,
    )

    meta = {
        "schema_version": "1.0",
        "hashes": _current_input_hashes(train_csv, val_csv, features_py, lexicon_json),
        "feature_names": list(features.FEATURE_NAMES),
        "tier_order": list(TIER_ORDER),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "extract_train_seconds": round(t_train, 3),
        "extract_val_seconds": round(t_val, 3),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "sources_train": sources_train,
        "X_val": X_val,
        "y_val": y_val,
        "sources_val": sources_val,
        "meta": meta,
        "npz_path": npz_path,
        "meta_path": meta_path,
        "cache_hit": False,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def load_feature_cache(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    train_csv: Path = DEFAULT_TRAIN_CSV,
    val_csv: Path = DEFAULT_VAL_CSV,
    features_py: Path = FEATURES_PY_PATH,
    lexicon_json: Path = SHARED_LEXICON_PATH,
) -> dict[str, Any]:
    """Load cached train/val feature arrays, refusing any stale or mismatched cache."""
    npz_path = cache_dir / "features_cache.npz"
    meta_path = cache_dir / "features_meta.json"

    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Feature cache not found in {cache_dir} (missing features_cache.npz or features_meta.json)."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_names") != list(features.FEATURE_NAMES):
        raise ValueError(
            "Stale feature cache: feature_names mismatch between cache metadata and ml/features.py."
        )

    expected_hashes = _current_input_hashes(train_csv, val_csv, features_py, lexicon_json)
    cached_hashes = meta.get("hashes") or {}
    mismatches = [
        f"{k} (cached={cached_hashes.get(k, '<missing>')[:12]} vs current={v[:12]})"
        for k, v in expected_hashes.items()
        if cached_hashes.get(k) != v
    ]
    if mismatches:
        raise ValueError(
            "Stale feature cache refused — input hash mismatch for: " + "; ".join(mismatches)
        )

    t0 = time.perf_counter()
    with np.load(npz_path, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        sources_train = data["sources_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]
        sources_val = data["sources_val"]

    return {
        "X_train": X_train,
        "y_train": y_train,
        "sources_train": sources_train,
        "X_val": X_val,
        "y_val": y_val,
        "sources_val": sources_val,
        "meta": meta,
        "npz_path": npz_path,
        "meta_path": meta_path,
        "cache_hit": True,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def get_or_build_cache(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    train_csv: Path = DEFAULT_TRAIN_CSV,
    val_csv: Path = DEFAULT_VAL_CSV,
    force: bool = False,
) -> dict[str, Any]:
    if not force:
        try:
            return load_feature_cache(cache_dir=cache_dir, train_csv=train_csv, val_csv=val_csv)
        except FileNotFoundError:
            pass
    return build_feature_cache(train_csv=train_csv, val_csv=val_csv, cache_dir=cache_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or load cached train/val feature matrices.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--force", action="store_true", help="Rebuild cache even if valid.")
    args = parser.parse_args()

    res = get_or_build_cache(
        cache_dir=args.cache_dir,
        train_csv=args.train,
        val_csv=args.val,
        force=args.force,
    )
    npz_bytes = res["npz_path"].stat().st_size
    meta_bytes = res["meta_path"].stat().st_size
    status = "CACHE HIT" if res["cache_hit"] else "CACHE BUILT"
    print(
        f"[{status}] elapsed={res['elapsed_seconds']:.3f}s | "
        f"X_train={res['X_train'].shape} {res['X_train'].dtype} | "
        f"X_val={res['X_val'].shape} {res['X_val'].dtype}"
    )
    print(
        f"  files: {res['npz_path']} ({npz_bytes / (1024*1024):.2f} MB), "
        f"{res['meta_path']} ({meta_bytes} bytes)"
    )


if __name__ == "__main__":
    main()
