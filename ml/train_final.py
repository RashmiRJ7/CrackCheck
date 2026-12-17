"""Train and compare 2x vs 3x token-dropout models on 30 features, applying the pre-registered rule.

Owner: Member 2
Inputs: data/processed/train.csv, val.csv, data/processed/cache/features_cache.npz,
        shared/lexicon.json, shared/dict_ranks.json, shared/indic_trigrams.json
Outputs: data/processed/cache/aug_train_cache.npz (+ meta), data/processed/models/train_final_summary.json
Never opens any test CSV (v1 or v2).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import build_dataset, build_feature_data, cache_features, features

XGB_08_PARAMS: dict[str, Any] = {
    "n_estimators": 60,
    "max_depth": 10,
    "learning_rate": 0.1,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "objective": "multi:softprob",
    "num_class": 4,
    "eval_metric": "mlogloss",
    "n_jobs": -1,
}

DEFAULT_SUMMARY_PATH = Path("data/processed/models/train_final_summary.json")


def _build_indic_folds(
    seen_indic: set[str], n_folds: int = 5, seed: int = 42
) -> tuple[dict[str, int], list[set[str]]]:
    rng = random.Random(seed)
    toks = sorted(seen_indic)
    rng.shuffle(toks)
    folds: list[set[str]] = [set() for _ in range(n_folds)]
    fold_of: dict[str, int] = {}
    for idx, tok in enumerate(toks):
        k = idx % n_folds
        folds[k].add(tok)
        fold_of[tok] = k
    return fold_of, folds


def _find_present_indic_folds(
    pw: str, seen_indic: set[str], max_tok: int, fold_of: dict[str, int]
) -> list[int]:
    norm = features.normalise_leet(features.sanitize_and_cap(pw))
    n = len(norm)
    if n < 4:
        return []
    present: set[int] = set()
    i = 0
    while i < n:
        found = 0
        lim = max_tok if max_tok < n - i else n - i
        for length in range(lim, 3, -1):
            sub = norm[i : i + length]
            if sub in seen_indic:
                present.add(fold_of[sub])
                found = length
                break
        if found > 0:
            i += found
        else:
            i += 1
    return sorted(present)


def _extract_masked_row(
    pw: str,
    base_row_30: np.ndarray,
    lex_k: dict[str, Any],
    dict_k: dict[str, Any],
    trig_k: dict[str, Any],
) -> np.ndarray:
    """Recompute lexicon, dict, and F4 columns with one fold masked; preserve [0..17] structure."""
    full_vec = features.extract(
        pw,
        lexicon=lex_k,
        dict_ranks=dict_k,
        indic_trigrams=trig_k,
    )
    out = np.asarray(full_vec, dtype=np.float32)
    # Structural features [0..17] are lookup-independent and identical to base_row_30[:18]
    out[:18] = base_row_30[:18]
    return out


def build_augmented_copies(
    train_csv: Path = cache_features.DEFAULT_TRAIN_CSV,
    shared_lex_path: Path = cache_features.SHARED_LEXICON_PATH,
    dict_ranks_path: Path = cache_features.SHARED_DICT_RANKS_PATH,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Build or load cached 1x and 2nd/3rd masked training copies with OOF F4 trigrams."""
    npz_path = cache_dir / "aug_train_cache.npz"
    meta_path = cache_dir / "aug_train_meta.json"
    fc = cache_features.load_feature_cache(cache_dir=cache_dir, train_csv=train_csv)
    hashes = dict(fc["meta"]["hashes"])

    if not force and npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("hashes") == hashes
            and meta.get("feature_names") == list(features.FEATURE_NAMES)
            and meta.get("seed") == seed
        ):
            with np.load(npz_path, allow_pickle=False) as d:
                return {
                    "X_m1": d["X_m1"],
                    "y_m1": d["y_m1"],
                    "X_m2": d["X_m2"],
                    "y_m2": d["y_m2"],
                    "X_m3": d["X_m3"],
                    "y_m3": d["y_m3"],
                    "meta": meta,
                    "cache_hit": True,
                }

    t0 = time.perf_counter()
    X_tr_orig: np.ndarray = fc["X_train"]
    y_tr_orig: np.ndarray = fc["y_train"]

    lex_full = features.load_lexicon(shared_lex_path)
    dict_full = features.load_dict_ranks(dict_ranks_path)
    seen_indic: set[str] = lex_full["indic"]
    common_full: set[str] = lex_full["common"]
    ranks_full: dict[str, int] = dict_full["ranks"]
    max_indic_tok = int(lex_full["indic_max"])

    # Training-only OOF F4 background DF (from train.csv real-leak rows)
    bg_df: Counter[str] = build_feature_data.extract_train_real_bg_df(train_csv)
    fold_of, folds = _build_indic_folds(seen_indic, n_folds=5, seed=seed)

    # Assert 0 held-out leakage inside offline folds / background if lexicon_full exists
    full_lex_path = Path("data/lexicon_full.json")
    if full_lex_path.exists():
        held_out = build_feature_data.load_held_out_set(full_lex_path, shared_lex_path)
        assert not (seen_indic & held_out), "Held-out token inside seen_indic!"
        assert not (set(bg_df.keys()) & held_out), "Held-out token inside train real background!"

    # Build 5 fold-masked lookup tables & training-only OOF F4 trigram tables (never shipped)
    fold_resources: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for k in range(5):
        fk = folds[k]
        ind_k = seen_indic - fk
        com_k = common_full - fk
        ranks_k = {
            w: r
            for w, r in ranks_full.items()
            if w not in fk and features.normalise_leet(w) not in fk
        }
        lex_k = {
            "indic": ind_k,
            "common": com_k,
            "indic_max": max((len(t) for t in ind_k), default=0),
            "common_max": max((len(t) for t in com_k), default=0),
        }
        dict_k = {
            "ranks": ranks_k,
            "max_tok": max((len(w) for w in ranks_k), default=0),
        }
        # Out-of-fold F4 excluding fold k from both positive Indic tokens and background
        filtered_bg = Counter(
            {
                t: c
                for t, c in bg_df.items()
                if c >= 2 and t not in ind_k and t not in fk
            }
        )
        llr_k = build_feature_data.compute_trigram_llr_table(ind_k, filtered_bg)
        trig_k = {"llr": llr_k, "default_llr": 0.0}
        fold_resources.append((lex_k, dict_k, trig_k))

    train_pws: list[str] = []
    with train_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            train_pws.append(row["password"])
    assert len(train_pws) == len(y_tr_orig)

    rng = random.Random(seed)
    m1_rows, m2_rows, m3_rows = [], [], []
    m_y = []

    for idx, pw in enumerate(train_pws):
        pfolds = _find_present_indic_folds(pw, seen_indic, max_indic_tok, fold_of)
        if not pfolds:
            continue
        k1 = rng.choice(pfolds)
        lex_k1, dict_k1, trig_k1 = fold_resources[k1]
        r1 = _extract_masked_row(pw, X_tr_orig[idx], lex_k1, dict_k1, trig_k1)
        m1_rows.append(r1)

        if len(pfolds) >= 2:
            rem = [f for f in pfolds if f != k1]
            k2 = rng.choice(rem)
            lex_k2, dict_k2, trig_k2 = fold_resources[k2]
            r2 = _extract_masked_row(pw, X_tr_orig[idx], lex_k2, dict_k2, trig_k2)
        else:
            k2 = k1
            r2 = r1
        m2_rows.append(r2)

        if len(pfolds) >= 3:
            rem3 = [f for f in pfolds if f not in (k1, k2)]
            k3 = rng.choice(rem3)
            lex_k3, dict_k3, trig_k3 = fold_resources[k3]
            r3 = _extract_masked_row(pw, X_tr_orig[idx], lex_k3, dict_k3, trig_k3)
        else:
            r3 = r1
        m3_rows.append(r3)
        m_y.append(int(y_tr_orig[idx]))

    X_m1 = np.asarray(m1_rows, dtype=np.float32)
    X_m2 = np.asarray(m2_rows, dtype=np.float32)
    X_m3 = np.asarray(m3_rows, dtype=np.float32)
    y_m = np.asarray(m_y, dtype=np.int8)

    meta = {
        "schema_version": "1.0",
        "seed": seed,
        "n_folds": 5,
        "n_train_orig": int(len(y_tr_orig)),
        "n_indic_masked_per_copy": int(len(y_m)),
        "hashes": hashes,
        "feature_names": list(features.FEATURE_NAMES),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, X_m1=X_m1, y_m1=y_m, X_m2=X_m2, y_m2=y_m, X_m3=X_m3, y_m3=y_m)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "X_m1": X_m1,
        "y_m1": y_m,
        "X_m2": X_m2,
        "y_m2": y_m,
        "X_m3": X_m3,
        "y_m3": y_m,
        "meta": meta,
        "cache_hit": False,
    }


def get_augmented_train_arrays(
    strength: str,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
    seed: int = 42,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (X_train_aug, y_train_aug, aug_meta) for strength in {'0x', '1x', '2x', '3x'}."""
    fc = cache_features.load_feature_cache(cache_dir=cache_dir)
    X0, y0 = fc["X_train"], fc["y_train"]
    if strength == "0x":
        return X0, y0, {"strength": "0x", "seed": seed, "n_folds": 5, "n_orig": int(len(y0)), "n_masked": 0, "n_total": int(len(y0))}

    aug = build_augmented_copies(cache_dir=cache_dir, seed=seed, force=force)
    if strength == "1x":
        Xa = np.vstack([X0, aug["X_m1"]])
        ya = np.concatenate([y0, aug["y_m1"]])
    elif strength == "2x":
        Xa = np.vstack([X0, aug["X_m1"], aug["X_m2"]])
        ya = np.concatenate([y0, aug["y_m1"], aug["y_m2"]])
    elif strength == "3x":
        Xa = np.vstack([X0, aug["X_m1"], aug["X_m2"], aug["X_m3"]])
        ya = np.concatenate([y0, aug["y_m1"], aug["y_m2"], aug["y_m3"]])
    else:
        raise ValueError(f"Unsupported augmentation strength: {strength}")

    meta = {
        "strength": strength,
        "seed": seed,
        "n_folds": 5,
        "oof_f4_for_masked": True,
        "n_orig": int(len(y0)),
        "n_masked": int(len(ya) - len(y0)),
        "n_total": int(len(ya)),
    }
    return Xa, ya, meta


def _compute_metrics_block(yt: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
    weak_m = yt == 0
    strong_vs_m = (yt == 2) | (yt == 3)
    return {
        "n": int(len(yt)),
        "macro_f1": float(f1_score(yt, yp, average="macro")),
        "accuracy": float(accuracy_score(yt, yp)),
        "uor": float(np.sum(weak_m & ((yp == 2) | (yp == 3))) / np.sum(weak_m)) if np.sum(weak_m) else 0.0,
        "ocr": float(np.sum(strong_vs_m & (yp == 0)) / np.sum(strong_vs_m)) if np.sum(strong_vs_m) else 0.0,
        "overestimate": float(np.mean(yp > yt)),
        "underestimate": float(np.mean(yp < yt)),
    }


def _estimate_compact_export_bytes(clf: XGBClassifier) -> tuple[int, int, int]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "xgb.json"
        clf.save_model(p)
        raw = json.loads(p.read_text(encoding="utf-8"))
    gb = raw["learner"]["gradient_booster"]["model"]
    trees = gb["trees"]
    total_nodes = 0
    compact_trees = []
    for t in trees:
        left = [int(x) for x in t["left_children"]]
        right = [int(x) for x in t["right_children"]]
        si = t["split_indices"]
        sc = t["split_conditions"]
        total_nodes += len(left)
        compact_trees.append({
            "left": left,
            "right": right,
            "feat": [int(si[i]) if left[i] != -1 else -1 for i in range(len(left))],
            "thresh": [float(f"{float(np.float32(sc[i])):.9g}") if left[i] != -1 else 0 for i in range(len(left))],
            "leaf": [float(f"{float(np.float32(sc[i])):.9g}") if left[i] == -1 else 0.0 for i in range(len(left))],
        })
    obj = {
        "schema_version": "1.0",
        "model_type": "xgboost",
        "split_operator": "<",
        "classes": list(cache_features.TIER_ORDER),
        "n_classes": 4,
        "feature_names": list(features.FEATURE_NAMES),
        "tree_info": [int(c) for c in gb["tree_info"]],
        "trees": compact_trees,
    }
    return len(json.dumps(obj, separators=(",", ":")).encode("utf-8")), len(trees), total_nodes


def evaluate_strength(
    strength: str,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sources_val: np.ndarray,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    X_tr, y_tr, aug_meta = get_augmented_train_arrays(strength, cache_dir=cache_dir, seed=42)

    t0 = time.perf_counter()
    clf = XGBClassifier(random_state=42, **XGB_08_PARAMS)
    clf.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0

    yp_tr = np.asarray(np.argmax(clf.predict_proba(X_tr), axis=1), dtype=np.int8)
    tr_f1 = float(f1_score(y_tr, yp_tr, average="macro"))

    t_p0 = time.perf_counter()
    yp_va = np.asarray(np.argmax(clf.predict_proba(X_val), axis=1), dtype=np.int8)
    pred_ms_1k = (time.perf_counter() - t_p0) * 1000.0 / (len(X_val) / 1000.0)

    overall = _compute_metrics_block(y_val, yp_va)
    ind_m = sources_val == "synthetic_indic"
    real_m = np.isin(sources_val, list(build_dataset.REAL_SOURCES))
    ind_block = _compute_metrics_block(y_val[ind_m], yp_va[ind_m])
    real_block = _compute_metrics_block(y_val[real_m], yp_va[real_m])
    rep = classification_report(
        y_val, yp_va, target_names=list(cache_features.TIER_ORDER), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_val, yp_va, labels=[0, 1, 2, 3]).tolist()
    size_b, n_trees, n_nodes = _estimate_compact_export_bytes(clf)

    # 5-seed stability (seeds 1..5)
    seed_f1s = []
    for s in range(1, 6):
        cs = XGBClassifier(random_state=s, **XGB_08_PARAMS)
        cs.fit(X_tr, y_tr)
        yps = np.asarray(np.argmax(cs.predict_proba(X_val), axis=1), dtype=np.int8)
        seed_f1s.append(float(f1_score(y_val, yps, average="macro")))

    return {
        "strength": strength,
        "aug_meta": aug_meta,
        "fit_s": round(fit_s, 2),
        "pred_ms_1k": round(pred_ms_1k, 4),
        "train_macro_f1": tr_f1,
        "overfit_gap": tr_f1 - overall["macro_f1"],
        "val_all": overall,
        "val_synthetic_indic": ind_block,
        "val_real_leak": real_block,
        "per_tier": {t: rep[t] for t in cache_features.TIER_ORDER},
        "confusion_matrix": cm,
        "five_seed_val_macro_f1": {
            "mean": float(np.mean(seed_f1s)),
            "std": float(np.std(seed_f1s)),
            "runs": [round(v, 4) for v in seed_f1s],
        },
        "trees": n_trees,
        "nodes": n_nodes,
        "approx_export_bytes": size_b,
    }


def apply_preregistered_rule(res_2x: dict[str, Any], res_3x: dict[str, Any]) -> dict[str, Any]:
    """Use 3x UNLESS (val macro-F1 < 0.91) OR (real-leak F1 > 0.005 below 2x) OR (val OCR > 0.8%)."""
    f1_3x = res_3x["val_all"]["macro_f1"]
    rl_3x = res_3x["val_real_leak"]["macro_f1"]
    rl_2x = res_2x["val_real_leak"]["macro_f1"]
    ocr_3x = res_3x["val_all"]["ocr"]

    cond1_f1_low = f1_3x < 0.91
    cond2_real_drop = (rl_2x - rl_3x) > 0.005
    cond3_ocr_high = ocr_3x > 0.008

    chosen = "2x" if (cond1_f1_low or cond2_real_drop or cond3_ocr_high) else "3x"
    return {
        "chosen_strength": chosen,
        "checks": {
            "val_macro_f1_lt_0.91": {"triggered": cond1_f1_low, "value": round(f1_3x, 6)},
            "real_leak_f1_drop_gt_0.005": {
                "triggered": cond2_real_drop,
                "rl_2x": round(rl_2x, 6),
                "rl_3x": round(rl_3x, 6),
                "diff_2x_minus_3x": round(rl_2x - rl_3x, 6),
            },
            "val_ocr_gt_0.008": {"triggered": cond3_ocr_high, "value": round(ocr_3x, 6)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2x vs 3x augmented models and apply selection rule.")
    parser.add_argument("--cache-dir", type=Path, default=cache_features.DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--force-aug", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    fc = cache_features.load_feature_cache(cache_dir=args.cache_dir)
    build_augmented_copies(cache_dir=args.cache_dir, seed=42, force=args.force_aug)
    X_val, y_val, sources_val = fc["X_val"], fc["y_val"], fc["sources_val"]

    res_2x = evaluate_strength("2x", X_val, y_val, sources_val, cache_dir=args.cache_dir)
    res_3x = evaluate_strength("3x", X_val, y_val, sources_val, cache_dir=args.cache_dir)
    rule_out = apply_preregistered_rule(res_2x, res_3x)

    for r in (res_2x, res_3x):
        va = r["val_all"]
        vi = r["val_synthetic_indic"]
        vr = r["val_real_leak"]
        fs = r["five_seed_val_macro_f1"]
        print(
            f"[{r['strength']}] Ntr={r['aug_meta']['n_total']} | valF1={va['macro_f1']:.4f} (5s={fs['mean']:.4f}+/-{fs['std']:.4f}) "
            f"| Acc={va['accuracy']:.4f} | UOR={va['uor']*100:.2f}% | OCR={va['ocr']*100:.2f}% "
            f"| Over={va['overestimate']*100:.2f}% | Under={va['underestimate']*100:.2f}% "
            f"| IndF1={vi['macro_f1']:.4f} IndUOR={vi['uor']*100:.2f}% | RealF1={vr['macro_f1']:.4f} "
            f"| Gap={r['overfit_gap']:+.4f} | bytes~{r['approx_export_bytes']} | ms/1k={r['pred_ms_1k']:.3f}"
        )
        print("  Per-tier P/R/F1:", {t: (round(r["per_tier"][t]["precision"], 4), round(r["per_tier"][t]["recall"], 4), round(r["per_tier"][t]["f1-score"], 4)) for t in cache_features.TIER_ORDER})
        print("  Confusion matrix:", r["confusion_matrix"])

    print(f"\nPre-registered rule outcome: CHOSEN={rule_out['chosen_strength']} | checks={json.dumps(rule_out['checks'])}")

    payload = {
        "schema_version": "1.0",
        "results": {"2x": res_2x, "3x": res_3x},
        "selection_rule": rule_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
