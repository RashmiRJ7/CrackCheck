"""One-shot frozen-test evaluation comparing Baseline v1 (24f) vs Final Phase 3 (30f).

Owner: Member 2 (Phase 4)
Strict rules:
- Never retrain, retune, or modify any data/ or shared/ file.
- Never open test_indic_heldout_v3.csv (reserved for later hybrid evaluation).
- Evaluates BOTH exported JSON models using export_model.predict_proba_from_exported,
  plus verifies agreement with live XGBoost on a 2,000-row sample per model.
Outputs: reproducibility/final_eval_results.json
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import cache_features, export_model, features, train_final

TIER_ORDER: tuple[str, ...] = cache_features.TIER_ORDER
TIER_TO_ID: dict[str, int] = cache_features.TIER_TO_ID

BASELINE_MODEL_PATH = Path("reproducibility/baseline_v1/model.json")
FINAL_MODEL_PATH = Path("shared/model.json")
MANIFEST_PATH = Path("data/test_manifest.json")
PROCESSED_DIR = Path("data/processed")
OUT_JSON_PATH = Path("reproducibility/final_eval_results.json")

EVAL_SUITES: list[tuple[str, str, str]] = [
    ("PRIMARY", "test_general_v2", "test_general_v2.csv"),
    ("PRIMARY", "test_indic_heldout_v2", "test_indic_heldout_v2.csv"),
    ("SECONDARY", "test_general", "test_general.csv"),
    ("SECONDARY", "test_freq_weak", "test_freq_weak.csv"),
    ("SECONDARY", "test_indic_seen", "test_indic_seen.csv"),
    ("DEVELOPMENT", "test_indic_heldout", "test_indic_heldout.csv"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_prechecks() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_hashes = manifest.get("sha256_hashes") or {}

    verified_csvs: dict[str, str] = {}
    for _group, _key, filename in EVAL_SUITES:
        p = PROCESSED_DIR / filename
        assert p.exists(), f"Missing frozen test CSV: {p}"
        got = _sha256(p)
        exp = manifest_hashes.get(filename)
        assert got == exp, f"Manifest hash mismatch for {filename}: {got} != {exp}"
        verified_csvs[filename] = got

    base_sha = _sha256(BASELINE_MODEL_PATH)
    final_sha = _sha256(FINAL_MODEL_PATH)
    final_dict = json.loads(FINAL_MODEL_PATH.read_text(encoding="utf-8"))
    meta = final_dict["training_meta"]
    meta_files = {
        "train_sha256": Path("data/processed/train.csv"),
        "val_sha256": Path("data/processed/val.csv"),
        "lexicon_sha256": Path("shared/lexicon.json"),
        "dict_ranks_sha256": Path("shared/dict_ranks.json"),
        "indic_trigrams_sha256": Path("shared/indic_trigrams.json"),
        "features_py_sha256": Path("ml/features.py"),
    }
    verified_meta: dict[str, str] = {}
    for mkey, fpath in meta_files.items():
        got = _sha256(fpath)
        assert meta.get(mkey) == got, f"training_meta.{mkey} mismatch: {meta.get(mkey)} != {got}"
        verified_meta[mkey] = got

    return {
        "csvs": verified_csvs,
        "baseline_model_sha256": base_sha,
        "final_model_sha256": final_sha,
        "training_meta_hashes": verified_meta,
    }


def _argmax_lowest(probs: list[float]) -> int:
    best_i = 0
    best_p = probs[0]
    for i in range(1, len(probs)):
        if probs[i] > best_p:
            best_p = probs[i]
            best_i = i
    return best_i


def predict_exported_batch(model_dict: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    probs = np.empty((n, 4), dtype=np.float64)
    preds = np.empty(n, dtype=np.int8)
    for i in range(n):
        p = export_model.predict_proba_from_exported(model_dict, X[i].tolist())
        probs[i] = p
        preds[i] = _argmax_lowest(p)
    return probs, preds


def verify_library_agreement(
    base_dict: dict[str, Any],
    final_dict: dict[str, Any],
    X_sample_30: np.ndarray,
) -> dict[str, Any]:
    cache = cache_features.load_feature_cache()
    X_tr_24 = cache["X_train"][:, :24]
    y_tr_0 = cache["y_train"]

    base_xgb = export_model.train_xgb_08(X_tr_24, y_tr_0)
    lib_base_probs = base_xgb.predict_proba(X_sample_30[:, :24])
    exp_base_probs, exp_base_pred = predict_exported_batch(base_dict, X_sample_30[:, :24])
    base_flips = int(np.sum(np.argmax(lib_base_probs, axis=1) != exp_base_pred))
    base_max_diff = float(np.max(np.abs(lib_base_probs - exp_base_probs)))

    strength = str(
        (final_dict.get("training_meta") or {}).get("augmentation", {}).get("strength", "3x")
    )
    X_tr_aug, y_tr_aug, _ = train_final.get_augmented_train_arrays(strength)
    final_xgb = export_model.train_xgb_08(X_tr_aug, y_tr_aug)
    lib_fin_probs = final_xgb.predict_proba(X_sample_30)
    exp_fin_probs, exp_fin_pred = predict_exported_batch(final_dict, X_sample_30)
    fin_flips = int(np.sum(np.argmax(lib_fin_probs, axis=1) != exp_fin_pred))
    fin_max_diff = float(np.max(np.abs(lib_fin_probs - exp_fin_probs)))

    assert base_flips == 0 and base_max_diff < 1e-6, (
        f"Baseline library disagreement: flips={base_flips}, max_diff={base_max_diff}"
    )
    assert fin_flips == 0 and fin_max_diff < 1e-6, (
        f"Final library disagreement: flips={fin_flips}, max_diff={fin_max_diff}"
    )
    return {
        "n_sample": int(len(X_sample_30)),
        "baseline": {"flips": base_flips, "max_prob_diff": base_max_diff},
        "final": {"flips": fin_flips, "max_prob_diff": fin_max_diff},
    }


def _metrics_multiclass(yt: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
    weak_m = yt == 0
    svs_m = (yt == 2) | (yt == 3)
    rep = classification_report(
        yt, yp, labels=[0, 1, 2, 3], target_names=list(TIER_ORDER), output_dict=True, zero_division=0
    )
    return {
        "n": int(len(yt)),
        "macro_f1": float(f1_score(yt, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(yt, yp)),
        "uor": float(np.sum(weak_m & ((yp == 2) | (yp == 3))) / np.sum(weak_m)) if np.sum(weak_m) else 0.0,
        "ocr": float(np.sum(svs_m & (yp == 0)) / np.sum(svs_m)) if np.sum(svs_m) else 0.0,
        "overestimate": float(np.mean(yp > yt)),
        "underestimate": float(np.mean(yp < yt)),
        "per_tier": {t: rep[t] for t in TIER_ORDER},
        "confusion_matrix": confusion_matrix(yt, yp, labels=[0, 1, 2, 3]).tolist(),
    }


def _metrics_freq_weak(yt: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
    n = int(len(yt))
    assert np.all(yt == 0), "test_freq_weak expected 100% Weak true labels."
    counts = [int(np.sum(yp == c)) for c in range(4)]
    return {
        "n": n,
        "share_weak": counts[0] / n,
        "share_moderate": counts[1] / n,
        "share_strong": counts[2] / n,
        "share_very_strong": counts[3] / n,
        "share_strong_plus_vs": (counts[2] + counts[3]) / n,
        "uor": (counts[2] + counts[3]) / n,
        "predicted_counts": dict(zip(TIER_ORDER, counts)),
    }


def _metrics_indic_families(yt: np.ndarray, yp: np.ndarray, families: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam in sorted(set(families)):
        m = families == fam
        yt_f = yt[m]
        yp_f = yp[m]
        wm = yt_f == 0
        present_tiers = [TIER_ORDER[i] for i in sorted(set(int(x) for x in yt_f))]
        out[fam] = {
            "n": int(len(yt_f)),
            "n_weak": int(np.sum(wm)),
            "tiers_present": present_tiers,
            "recall": float(np.mean(yt_f == yp_f)),
            "uor": float(np.sum(wm & ((yp_f == 2) | (yp_f == 3))) / np.sum(wm)) if np.sum(wm) > 0 else None,
        }
    return out


def _metrics_general_v2_breakdowns(
    yt: np.ndarray, yp: np.ndarray, sources: np.ndarray, lengths: np.ndarray
) -> dict[str, Any]:
    by_source = {}
    for src in sorted(set(sources)):
        m = sources == src
        yt_s = yt[m]
        yp_s = yp[m]
        labels_present = sorted(set(int(x) for x in yt_s))
        by_source[src] = {
            "n": int(len(yt_s)),
            "macro_f1": float(f1_score(yt_s, yp_s, labels=labels_present, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(yt_s, yp_s)),
        }

    bins = [("1-7", 1, 7), ("8-12", 8, 12), ("13-20", 13, 20), ("21+", 21, 999)]
    by_length = {}
    for bname, lo, hi in bins:
        m = (lengths >= lo) & (lengths <= hi)
        if np.sum(m) > 0:
            by_length[bname] = {
                "n": int(np.sum(m)),
                "error_rate": float(np.mean(yp[m] != yt[m])),
                "accuracy": float(np.mean(yp[m] == yt[m])),
            }
    return {"by_source": by_source, "by_length_bin": by_length}


def _bootstrap_primary_cis(
    yt: np.ndarray,
    yp_base: np.ndarray,
    yp_final: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(yt)

    fin_f1, fin_acc, fin_uor = [], [], []
    diff_f1, diff_uor = [], []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_f_b = yp_final[idx]
        yp_b_b = yp_base[idx]

        f1_f = float(f1_score(yt_b, yp_f_b, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        f1_b = float(f1_score(yt_b, yp_b_b, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        acc_f = float(np.mean(yt_b == yp_f_b))

        wm = yt_b == 0
        w_cnt = int(np.sum(wm))
        uor_f = float(np.sum(wm & ((yp_f_b == 2) | (yp_f_b == 3))) / w_cnt) if w_cnt else 0.0
        uor_b = float(np.sum(wm & ((yp_b_b == 2) | (yp_b_b == 3))) / w_cnt) if w_cnt else 0.0

        fin_f1.append(f1_f)
        fin_acc.append(acc_f)
        fin_uor.append(uor_f)
        diff_f1.append(f1_f - f1_b)
        diff_uor.append(uor_f - uor_b)

    def _ci(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(np.mean(a)),
            "ci95_low": float(np.percentile(a, 2.5)),
            "ci95_high": float(np.percentile(a, 97.5)),
        }

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "final": {"macro_f1": _ci(fin_f1), "accuracy": _ci(fin_acc), "uor": _ci(fin_uor)},
        "paired_diff_final_minus_baseline": {"macro_f1": _ci(diff_f1), "uor": _ci(diff_uor)},
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Phase 4 Step 1: Integrity Pre-Checks ===")
    prechecks = run_prechecks()
    print("All frozen CSV, manifest, model, dict, trigram, and features.py hashes verified OK.")

    base_dict = json.loads(BASELINE_MODEL_PATH.read_text(encoding="utf-8"))
    final_dict = json.loads(FINAL_MODEL_PATH.read_text(encoding="utf-8"))

    lex = features.load_lexicon()
    dict_ranks = features.load_dict_ranks()
    indic_trigrams = features.load_indic_trigrams()

    results: dict[str, Any] = {
        "schema_version": "1.0",
        "prechecks": prechecks,
        "disclosures": (
            "Oracle labels come from zxcvbn with data/lexicon_full.json (100% Indic tokens). "
            "Synthetic Indic test sets share the same template generator; v2 and v3 share the same "
            "token pool and generator as v1. test_general_v2 has a different source mix than "
            "test_general (seclists_common_10k was exhausted in v1), so v1 vs v2 scores are not "
            "directly comparable; compare baseline vs final on the same file only."
        ),
        "suites": {},
    }

    lib_sample_checked = False
    for group_name, key, filename in EVAL_SUITES:
        csv_path = PROCESSED_DIR / filename
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
        pws = [r["password"] for r in rows]
        yt = np.asarray([TIER_TO_ID[r["tier"]] for r in rows], dtype=np.int8)
        sources = np.asarray([r.get("source", "") for r in rows])
        families = np.asarray([r.get("pattern_family", "") for r in rows]) if "pattern_family" in rows[0] else None
        lengths = np.asarray([len(pw) for pw in pws], dtype=np.int32)

        X30 = np.asarray(
            [
                features.extract(pw, lexicon=lex, dict_ranks=dict_ranks, indic_trigrams=indic_trigrams)
                for pw in pws
            ],
            dtype=np.float32,
        )

        if not lib_sample_checked and key == "test_general_v2":
            rng = random.Random(42)
            idx_2k = sorted(rng.sample(range(len(X30)), 2000))
            lib_check = verify_library_agreement(base_dict, final_dict, X30[idx_2k])
            results["library_agreement_2k_sample"] = lib_check
            print(f"2,000-row exported vs live XGBoost agreement: {lib_check}")
            lib_sample_checked = True

        _, yp_base = predict_exported_batch(base_dict, X30[:, :24])
        _, yp_final = predict_exported_batch(final_dict, X30)

        entry: dict[str, Any] = {"group": group_name, "filename": filename, "n": len(rows)}
        if key == "test_freq_weak":
            entry["baseline"] = _metrics_freq_weak(yt, yp_base)
            entry["final"] = _metrics_freq_weak(yt, yp_final)
            print(
                f"[{group_name:11s}] {key:22s} (n={len(rows):5d}) | "
                f"BASE Weak={entry['baseline']['share_weak']*100:5.2f}% UOR={entry['baseline']['uor']*100:5.2f}% | "
                f"FINAL Weak={entry['final']['share_weak']*100:5.2f}% UOR={entry['final']['uor']*100:5.2f}%"
            )
        else:
            entry["baseline"] = _metrics_multiclass(yt, yp_base)
            entry["final"] = _metrics_multiclass(yt, yp_final)

            if families is not None:
                entry["baseline"]["per_family"] = _metrics_indic_families(yt, yp_base, families)
                entry["final"]["per_family"] = _metrics_indic_families(yt, yp_final, families)

            if key == "test_general_v2":
                entry["baseline"]["breakdowns"] = _metrics_general_v2_breakdowns(yt, yp_base, sources, lengths)
                entry["final"]["breakdowns"] = _metrics_general_v2_breakdowns(yt, yp_final, sources, lengths)

            if group_name == "PRIMARY":
                entry["bootstrap_95ci"] = _bootstrap_primary_cis(yt, yp_base, yp_final, n_resamples=1000, seed=42)

            b_m, f_m = entry["baseline"], entry["final"]
            print(
                f"[{group_name:11s}] {key:22s} (n={len(rows):5d}) | "
                f"BASE F1={b_m['macro_f1']:.4f} Acc={b_m['accuracy']:.4f} UOR={b_m['uor']*100:5.2f}% OCR={b_m['ocr']*100:4.2f}% | "
                f"FINAL F1={f_m['macro_f1']:.4f} Acc={f_m['accuracy']:.4f} UOR={f_m['uor']*100:5.2f}% OCR={f_m['ocr']*100:4.2f}%"
            )

        results["suites"][key] = entry

    g2 = results["suites"]["test_general_v2"]["final"]
    g2_b = results["suites"]["test_general_v2"]["baseline"]
    h2 = results["suites"]["test_indic_heldout_v2"]["final"]
    h2_b = results["suites"]["test_indic_heldout_v2"]["baseline"]
    results["goal_check"] = {
        "primary_general_macro_f1_gt_0.85": bool(g2["macro_f1"] > 0.85),
        "primary_general_acc_near_0.90": bool(g2["accuracy"] >= 0.90),
        "primary_general_uor_lower_than_baseline": bool(g2["uor"] < g2_b["uor"]),
        "primary_indic_heldout_uor_lower_than_baseline": bool(h2["uor"] < h2_b["uor"]),
        "values": {
            "general_v2_f1": round(g2["macro_f1"], 4),
            "general_v2_acc": round(g2["accuracy"], 4),
            "general_v2_uor_pct": round(g2["uor"] * 100, 2),
            "general_v2_base_uor_pct": round(g2_b["uor"] * 100, 2),
            "indic_heldout_v2_uor_pct": round(h2["uor"] * 100, 2),
            "indic_heldout_v2_base_uor_pct": round(h2_b["uor"] * 100, 2),
        },
    }
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete evaluation results -> {OUT_JSON_PATH} ({results['elapsed_s']}s)")


if __name__ == "__main__":
    main()
