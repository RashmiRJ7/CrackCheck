"""Source B (train real-leak DF >= 2) rank table + exact LOO train/val feature cache.

Builds the 4 dictionary-derived features [24..27] using ONLY Source B (no zxcvbn lists)
and reuses the exact segmenter logic in ml.features.compute_dict_and_estimator().

For train.csv rows (and their 3x token-dropout masked copies), token document frequencies
and (-df, token) ranks are computed strictly Leave-One-Row-Out (LOO): a row's own tokens
are removed from its own DF before filtering DF >= 2 and ranking.
For val and test rows, the full train Source B rank list is used.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml import build_dataset, build_feature_data, cache_features, features, train_final

_TOKEN_RE = re.compile(r"[a-z]{3,}")
CACHE_NPZ = Path("scratch/indep_b_cache.npz")
CACHE_META = Path("scratch/indep_b_meta.json")


def _extract_row_source_b_tokens(pw: str) -> set[str]:
    """Tokens [a-z]{3,} from lowercased and leet-normalised forms (matches Phase 2)."""
    raw = features.sanitize_and_cap(pw)
    lower = features._to_ascii_lower(raw)
    norm = features.normalise_leet(raw)
    toks = set(_TOKEN_RE.findall(lower))
    toks.update(_TOKEN_RE.findall(norm))
    return toks


class SourceBLookup:
    """Global Source B rank table with exact O(L^2) Leave-One-Row-Out rank query."""

    def __init__(self, df3: Counter[str]) -> None:
        self.df3 = df3
        eligible = [(t, c) for t, c in df3.items() if c >= 2]
        eligible.sort(key=lambda kv: (-kv[1], kv[0]))
        self.full_ranks: dict[str, int] = {t: i + 1 for i, (t, _c) in enumerate(eligible)}
        self.max_tok: int = max((len(t) for t in self.full_ranks), default=0)

        # Buckets keyed by count c >= 2 for O(1) exact LOO ranking
        buckets: dict[int, list[str]] = defaultdict(list)
        for t, c in eligible:
            buckets[c].append(t)  # already sorted ascending within each c
        self.buckets = dict(buckets)

        # ge_count[c] = number of tokens globally with df3 >= c (for c >= 2)
        self.max_c = max(self.buckets.keys(), default=1)
        self.ge_count: dict[int, int] = {}
        running = 0
        for c in range(self.max_c, 1, -1):
            running += len(self.buckets.get(c, ()))
            self.ge_count[c] = running

    def loo_rank(self, w: str, row_toks: set[str]) -> int | None:
        """Exact 1-based rank of w under (-df_loo, token) with row_toks excluded."""
        g_w = self.df3.get(w, 0)
        in_row = w in row_toks
        c_loo = g_w - (1 if in_row else 0)
        if c_loo < 2:
            return None

        before = self.ge_count.get(c_loo + 1, 0)
        bkt = self.buckets.get(c_loo)
        if bkt:
            before += bisect_left(bkt, w)
        if in_row:
            before -= 1  # w itself was counted inside ge_count[c_loo + 1]

        # Adjust for other tokens u != w in row_toks whose count dropped by 1
        for u in row_toks:
            if u == w:
                continue
            g_u = self.df3.get(u, 0)
            if g_u < 2:
                continue
            was_before = (g_u > c_loo) or (g_u == c_loo and u < w)
            if was_before:
                u_loo = g_u - 1
                is_before = (u_loo > c_loo) or (u_loo == c_loo and u < w)
                if not is_before:
                    before -= 1

        return before + 1

    def extract_4feats_full(self, pw: str) -> tuple[float, float, float, float]:
        """Extract Source B [24..27] using the full train-built rank table (for val/test)."""
        raw = features.sanitize_and_cap(pw)
        lower = features._to_ascii_lower(raw)
        norm = features.normalise_leet(raw)
        b_lr, d_cov, est, u_bits = features.compute_dict_and_estimator(
            raw, norm, lower, {"ranks": self.full_ranks, "max_tok": self.max_tok}
        )
        return (
            float(np.float32(b_lr)),
            float(np.float32(d_cov)),
            float(np.float32(est)),
            float(np.float32(u_bits)),
        )

    def extract_4feats_loo(
        self,
        pw: str,
        row_toks: set[str],
        masked_indic_fold: set[str] | None = None,
    ) -> tuple[float, float, float, float]:
        """Extract Source B [24..27] with exact LOO on row_toks (and optional Indic fold mask)."""
        raw = features.sanitize_and_cap(pw)
        lower = features._to_ascii_lower(raw)
        norm = features.normalise_leet(raw)
        n = len(norm)
        row_ranks: dict[str, int] = {}
        if n >= 3 and self.max_tok >= 3:
            seen_subs: set[str] = set()
            for i in range(n - 2):
                lim = min(self.max_tok, n - i)
                for L in range(3, lim + 1):
                    sub = norm[i : i + L]
                    if sub in seen_subs or self.df3.get(sub, 0) < 2:
                        continue
                    seen_subs.add(sub)
                    if masked_indic_fold is not None and (
                        sub in masked_indic_fold or features.normalise_leet(sub) in masked_indic_fold
                    ):
                        continue
                    r = self.loo_rank(sub, row_toks)
                    if r is not None:
                        row_ranks[sub] = r
        b_lr, d_cov, est, u_bits = features.compute_dict_and_estimator(
            raw, norm, lower, {"ranks": row_ranks, "max_tok": self.max_tok}
        )
        return (
            float(np.float32(b_lr)),
            float(np.float32(d_cov)),
            float(np.float32(est)),
            float(np.float32(u_bits)),
        )


def build_source_b_lookup(train_csv: Path = cache_features.DEFAULT_TRAIN_CSV) -> tuple[SourceBLookup, list[str], list[str]]:
    """Build SourceBLookup from train.csv real-leak rows and return (lookup, train_pws, train_srcs)."""
    df3: Counter[str] = Counter()
    train_pws: list[str] = []
    train_srcs: list[str] = []
    with train_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pw = row["password"]
            src = row["source"]
            train_pws.append(pw)
            train_srcs.append(src)
            if src in build_dataset.REAL_SOURCES:
                for tok in _extract_row_source_b_tokens(pw):
                    df3[tok] += 1
    lookup = SourceBLookup(df3)

    # Assert 0 held-out leakage in Source B rank table if lexicon_full exists
    full_lex = Path("data/lexicon_full.json")
    shared_lex = Path("shared/lexicon.json")
    if full_lex.exists() and shared_lex.exists():
        held_out = build_feature_data.load_held_out_set(full_lex, shared_lex)
        leaked = set(lookup.full_ranks.keys()) & held_out
        assert not leaked, f"Held-out token leaked into Source B: {sorted(leaked)[:5]}"

    return lookup, train_pws, train_srcs


def verify_loo_exactness(lookup: SourceBLookup, train_pws: list[str], train_srcs: list[str], n_check: int = 100) -> None:
    """Assert fast LOO ranks match brute-force recomputed ranks on 100 random real-leak rows."""
    real_idxs = [i for i, s in enumerate(train_srcs) if s in build_dataset.REAL_SOURCES]
    rng = random.Random(42)
    sample_idxs = rng.sample(real_idxs, min(n_check, len(real_idxs)))
    for idx in sample_idxs:
        pw = train_pws[idx]
        row_toks = _extract_row_source_b_tokens(pw)
        # Brute-force minus-1 df counter
        bf_df = lookup.df3.copy()
        for t in row_toks:
            bf_df[t] -= 1
        bf_elig = [(t, c) for t, c in bf_df.items() if c >= 2]
        bf_elig.sort(key=lambda kv: (-kv[1], kv[0]))
        bf_ranks = {t: i + 1 for i, (t, _c) in enumerate(bf_elig)}

        norm = features.normalise_leet(features.sanitize_and_cap(pw))
        for i in range(len(norm)):
            for j in range(i + 3, min(len(norm) + 1, i + lookup.max_tok + 1)):
                sub = norm[i:j]
                if lookup.df3.get(sub, 0) >= 2:
                    got = lookup.loo_rank(sub, row_toks)
                    exp = bf_ranks.get(sub)
                    assert got == exp, f"LOO mismatch on {pw!r} sub={sub!r}: got={got}, exp={exp}"


def build_or_load_source_b_cache(force: bool = False) -> dict[str, Any]:
    """Build or load Source B feature cache in scratch/ without touching data/processed/cache/."""
    fc = cache_features.load_feature_cache()
    aug = train_final.build_augmented_copies(seed=42)
    train_sha = fc["meta"]["hashes"]["train.csv"]
    val_sha = fc["meta"]["hashes"]["val.csv"]

    if not force and CACHE_NPZ.exists() and CACHE_META.exists():
        meta = json.loads(CACHE_META.read_text(encoding="utf-8"))
        if meta.get("train_sha256") == train_sha and meta.get("val_sha256") == val_sha:
            with np.load(CACHE_NPZ, allow_pickle=False) as d:
                return {
                    "X_train_b": d["X_train_b"],
                    "X_m1_b": d["X_m1_b"],
                    "X_m2_b": d["X_m2_b"],
                    "X_m3_b": d["X_m3_b"],
                    "y_m": d["y_m"],
                    "X_val_b": d["X_val_b"],
                    "meta": meta,
                }

    t0 = time.perf_counter()
    lookup, train_pws, train_srcs = build_source_b_lookup()
    verify_loo_exactness(lookup, train_pws, train_srcs, n_check=100)

    # 1. Original train rows: start from X_train [0..23] and [28..29], replace [24..27] with Source B LOO
    X_tr_orig = fc["X_train"].copy()
    real_set = build_dataset.REAL_SOURCES
    for idx, (pw, src) in enumerate(zip(train_pws, train_srcs)):
        rtoks = _extract_row_source_b_tokens(pw) if src in real_set else set()
        X_tr_orig[idx, 24:28] = lookup.extract_4feats_loo(pw, rtoks, masked_indic_fold=None)

    # 2. Reconstruct exact same fold selections as train_final.py (seed=42) for masked copies
    lex_full = features.load_lexicon()
    seen_indic = lex_full["indic"]
    max_indic_tok = int(lex_full["indic_max"])
    fold_of, folds = train_final._build_indic_folds(seen_indic, n_folds=5, seed=42)

    X_m1 = aug["X_m1"].copy()
    X_m2 = aug["X_m2"].copy()
    X_m3 = aug["X_m3"].copy()
    rng = random.Random(42)
    m_pos = 0
    for idx, pw in enumerate(train_pws):
        pfolds = train_final._find_present_indic_folds(pw, seen_indic, max_indic_tok, fold_of)
        if not pfolds:
            continue
        rtoks = _extract_row_source_b_tokens(pw) if train_srcs[idx] in real_set else set()
        k1 = rng.choice(pfolds)
        r1_b = lookup.extract_4feats_loo(pw, rtoks, masked_indic_fold=folds[k1])
        X_m1[m_pos, 24:28] = r1_b

        if len(pfolds) >= 2:
            rem = [f for f in pfolds if f != k1]
            k2 = rng.choice(rem)
            r2_b = lookup.extract_4feats_loo(pw, rtoks, masked_indic_fold=folds[k2])
        else:
            k2 = k1
            r2_b = r1_b
        X_m2[m_pos, 24:28] = r2_b

        if len(pfolds) >= 3:
            rem3 = [f for f in pfolds if f not in (k1, k2)]
            k3 = rng.choice(rem3)
            r3_b = lookup.extract_4feats_loo(pw, rtoks, masked_indic_fold=folds[k3])
        else:
            r3_b = r1_b
        X_m3[m_pos, 24:28] = r3_b
        m_pos += 1
    assert m_pos == len(aug["y_m1"]), f"Mask row count mismatch: {m_pos} != {len(aug['y_m1'])}"

    # 3. Val rows: use full train-built Source B list
    val_rows = list(csv.DictReader(Path("data/processed/val.csv").open("r", encoding="utf-8", newline="")))
    X_val_b = fc["X_val"].copy()
    for idx, row in enumerate(val_rows):
        X_val_b[idx, 24:28] = lookup.extract_4feats_full(row["password"])

    raw_bytes = json.dumps(list(lookup.full_ranks.keys()), separators=(",", ":")).encode("utf-8")
    meta = {
        "schema_version": "1.0",
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "source_b_vocab_size": len(lookup.full_ranks),
        "source_b_max_tok": lookup.max_tok,
        "source_b_raw_kb": round(len(raw_bytes) / 1024.0, 2),
        "source_b_gz_kb": round(len(gzip.compress(raw_bytes)) / 1024.0, 2),
        "loo_verified_100": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_NPZ,
        X_train_b=X_tr_orig,
        X_m1_b=X_m1,
        X_m2_b=X_m2,
        X_m3_b=X_m3,
        y_m=aug["y_m1"],
        X_val_b=X_val_b,
    )
    CACHE_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "X_train_b": X_tr_orig,
        "X_m1_b": X_m1,
        "X_m2_b": X_m2,
        "X_m3_b": X_m3,
        "y_m": aug["y_m1"],
        "X_val_b": X_val_b,
        "meta": meta,
    }


def extract_source_b_matrix(pws: list[str], lookup: SourceBLookup) -> np.ndarray:
    """Extract 30 features [0..23 orig, 24..27 Source B full, 28..29 F4] for test rows."""
    lex = features.load_lexicon()
    trig = features.load_indic_trigrams()
    empty_dict = {"ranks": {}, "max_tok": 0}
    out = np.empty((len(pws), 30), dtype=np.float32)
    for i, pw in enumerate(pws):
        fv = features.extract(pw, lexicon=lex, dict_ranks=empty_dict, indic_trigrams=trig)
        arr = np.asarray(fv, dtype=np.float32)
        arr[24:28] = lookup.extract_4feats_full(pw)
        out[i] = arr
    return out


if __name__ == "__main__":
    res = build_or_load_source_b_cache()
    print("Source B cache ready:", json.dumps(res["meta"], indent=2))
