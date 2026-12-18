"""One-time frozen test evaluation comparing Rule-Based, Plain zxcvbn, ML-Only, and Hybrid systems.

Owner: Member 3
Strict rules (D5, D6, Phase 7):
- Verifies SHA256 hashes in data/test_manifest.json before reading any frozen test CSV.
- Evaluates ALL frozen splits (v1, v2, v3) once without tuning, retraining, or modifying rules/data.
- Makes NO UOR-win claim against plain zxcvbn on general splits (D5).
Outputs: reports/frozen_eval_results.json, reports/frozen_eval_summary.md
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

from ml import baselines, cache_features, export_model, features, hybrid, train_final

TIER_ORDER: tuple[str, ...] = cache_features.TIER_ORDER
TIER_TO_ID: dict[str, int] = cache_features.TIER_TO_ID

MANIFEST_PATH = Path("data/test_manifest.json")
PROCESSED_DIR = Path("data/processed")
MODEL_PATH = Path("shared/model.json")
RULES_PATH = Path("shared/rules.json")
SANITY_PATH = Path("data/processed/sanity_benchmark.csv")
OUT_JSON_PATH = Path("reports/frozen_eval_results.json")
OUT_MD_PATH = Path("reports/frozen_eval_summary.md")

EVAL_SUITES: list[tuple[str, str, str]] = [
    ("V1_GENERAL", "test_general", "test_general.csv"),
    ("V1_FREQ_WEAK", "test_freq_weak", "test_freq_weak.csv"),
    ("V1_INDIC_SEEN", "test_indic_seen", "test_indic_seen.csv"),
    ("V1_INDIC_HELDOUT", "test_indic_heldout", "test_indic_heldout.csv"),
    ("V2_GENERAL", "test_general_v2", "test_general_v2.csv"),
    ("V2_INDIC_HELDOUT", "test_indic_heldout_v2", "test_indic_heldout_v2.csv"),
    ("V3_INDIC_HELDOUT", "test_indic_heldout_v3", "test_indic_heldout_v3.csv"),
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
        assert got == exp, f"Manifest SHA256 mismatch for {filename}: {got} != {exp}"
        verified_csvs[filename] = got

    model_dict = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    meta = model_dict["training_meta"]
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
        "model_sha256": _sha256(MODEL_PATH),
        "rules_sha256": _sha256(RULES_PATH),
        "training_meta_hashes": verified_meta,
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
        "accuracy": counts[0] / n,
        "share_weak": counts[0] / n,
        "share_moderate": counts[1] / n,
        "share_strong": counts[2] / n,
        "share_very_strong": counts[3] / n,
        "uor": (counts[2] + counts[3]) / n,
        "predicted_counts": dict(zip(TIER_ORDER, counts)),
    }


def _metrics_indic_families(
    yt: np.ndarray, yp_ml: np.ndarray, yp_hyb: np.ndarray, families: np.ndarray
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam in sorted(set(families)):
        m = families == fam
        yt_f = yt[m]
        ml_f = yp_ml[m]
        hy_f = yp_hyb[m]
        wm = yt_f == 0
        svs = (yt_f == 2) | (yt_f == 3)
        out[fam] = {
            "n": int(len(yt_f)),
            "n_weak": int(np.sum(wm)),
            "n_strong_vs": int(np.sum(svs)),
            "ml_acc": float(np.mean(yt_f == ml_f)),
            "hyb_acc": float(np.mean(yt_f == hy_f)),
            "ml_uor": float(np.sum(wm & ((ml_f == 2) | (ml_f == 3))) / np.sum(wm)) if np.sum(wm) > 0 else None,
            "hyb_uor": float(np.sum(wm & ((hy_f == 2) | (hy_f == 3))) / np.sum(wm)) if np.sum(wm) > 0 else None,
            "ml_ocr": float(np.sum(svs & (ml_f == 0)) / np.sum(svs)) if np.sum(svs) > 0 else None,
            "hyb_ocr": float(np.sum(svs & (hy_f == 0)) / np.sum(svs)) if np.sum(svs) > 0 else None,
        }
    return out


def _metrics_general_breakdowns(
    yt: np.ndarray, yp_ml: np.ndarray, yp_hyb: np.ndarray, sources: np.ndarray, lengths: np.ndarray
) -> dict[str, Any]:
    by_source = {}
    for src in sorted(set(sources)):
        m = sources == src
        yt_s = yt[m]
        labels_present = sorted(set(int(x) for x in yt_s))
        by_source[src] = {
            "n": int(len(yt_s)),
            "ml_macro_f1": float(f1_score(yt_s, yp_ml[m], labels=labels_present, average="macro", zero_division=0)),
            "ml_acc": float(accuracy_score(yt_s, yp_ml[m])),
            "hyb_macro_f1": float(f1_score(yt_s, yp_hyb[m], labels=labels_present, average="macro", zero_division=0)),
            "hyb_acc": float(accuracy_score(yt_s, yp_hyb[m])),
        }

    bins = [("1-7", 1, 7), ("8-12", 8, 12), ("13-20", 13, 20), ("21+", 21, 999)]
    by_length = {}
    for bname, lo, hi in bins:
        m = (lengths >= lo) & (lengths <= hi)
        if np.sum(m) > 0:
            by_length[bname] = {
                "n": int(np.sum(m)),
                "ml_acc": float(np.mean(yp_ml[m] == yt[m])),
                "hyb_acc": float(np.mean(yp_hyb[m] == yt[m])),
            }
    return {"by_source": by_source, "by_length_bin": by_length}


def _bootstrap_ci(
    yt: np.ndarray,
    yp_ml: np.ndarray,
    yp_hyb: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(yt)
    hyb_f1, hyb_uor, diff_f1, diff_uor = [], [], [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        ml_b = yp_ml[idx]
        hy_b = yp_hyb[idx]
        f1_m = float(f1_score(yt_b, ml_b, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        f1_h = float(f1_score(yt_b, hy_b, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        wm = yt_b == 0
        w_cnt = int(np.sum(wm))
        u_m = float(np.sum(wm & ((ml_b == 2) | (ml_b == 3))) / w_cnt) if w_cnt else 0.0
        u_h = float(np.sum(wm & ((hy_b == 2) | (hy_b == 3))) / w_cnt) if w_cnt else 0.0
        hyb_f1.append(f1_h)
        hyb_uor.append(u_h)
        diff_f1.append(f1_h - f1_m)
        diff_uor.append(u_h - u_m)

    def _ci(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(np.mean(a)),
            "ci95_low": float(np.percentile(a, 2.5)),
            "ci95_high": float(np.percentile(a, 97.5)),
        }

    return {
        "n_resamples": n_resamples,
        "hybrid": {"macro_f1": _ci(hyb_f1), "uor": _ci(hyb_uor)},
        "diff_hybrid_minus_ml": {"macro_f1": _ci(diff_f1), "uor": _ci(diff_uor)},
    }


def _verify_live_xgb_sample(model_dict: dict[str, Any], X_sample: np.ndarray) -> dict[str, Any]:
    meta = model_dict.get("training_meta") or {}
    strength = str((meta.get("augmentation") or {}).get("strength", "2x"))
    params = meta.get("params") or None
    X_tr_aug, y_tr_aug, _ = train_final.get_augmented_train_arrays(strength)
    xgb = export_model.train_xgb_08(X_tr_aug, y_tr_aug, params=params)
    lib_probs = xgb.predict_proba(X_sample)
    exp_probs = np.asarray(
        [export_model.predict_proba_from_exported(model_dict, X_sample[i].tolist()) for i in range(len(X_sample))],
        dtype=np.float64,
    )
    flips = int(np.sum(np.argmax(lib_probs, axis=1) != np.argmax(exp_probs, axis=1)))
    max_diff = float(np.max(np.abs(lib_probs - exp_probs)))
    assert flips == 0 and max_diff < 1e-6, f"Live XGBoost disagreement: flips={flips}, diff={max_diff}"
    return {"n_sample": int(len(X_sample)), "flips": flips, "max_prob_diff": max_diff}


def _render_markdown_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# CrackCheck Phase 7 — Frozen Test Evaluation Summary",
        "",
        f"**Model:** `shared/model.json` (`sha256: {payload['prechecks']['model_sha256'][:12]}...`)  ",
        f"**Rules:** `shared/rules.json` (`sha256: {payload['prechecks']['rules_sha256'][:12]}...`)  ",
        "",
        "> **Disclosure (D5 & D1/A1):** Ground-truth labels combine `zxcvbn(..., user_inputs=lexicon_full)` with Amendment A1 weak-pattern caps. On General splits, make NO UOR-win claim vs plain `zxcvbn`; compare agreement/macro-F1 only.",
        "",
        "## Cross-Split Comparison (Rule-Based vs Plain zxcvbn vs ML-Only vs Hybrid)",
        "",
        "| Split | n | System | Macro-F1 | Accuracy | UOR (Weak→S/VS) | OCR (S/VS→Weak) | OverEst | UnderEst |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _g, key, _f in EVAL_SUITES:
        s = payload["suites"][key]
        n = s["n"]
        for sys_key, label in (
            ("rule_based", "Rule-Based"),
            ("plain_zxcvbn", "Plain zxcvbn"),
            ("ml_only", "ML-Only"),
            ("hybrid", "**Hybrid**"),
        ):
            m = s[sys_key]
            if key == "test_freq_weak":
                lines.append(
                    f"| `{key}` | {n:,} | {label} | — | {m['accuracy']*100:.2f}% | {m['uor']*100:.2f}% | — | {(1.0-m['share_weak'])*100:.2f}% | 0.00% |"
                )
            else:
                lines.append(
                    f"| `{key}` | {n:,} | {label} | {m['macro_f1']:.4f} | {m['accuracy']*100:.2f}% | "
                    f"{m['uor']*100:.2f}% | {m['ocr']*100:.2f}% | {m['overestimate']*100:.2f}% | {m['underestimate']*100:.2f}% |"
                )
    d4 = payload["d4_and_passphrase_protection"]
    lines.extend([
        "",
        "## D4 & Multi-Word Passphrase Rule-Downgrade Audit",
        "",
        f"- **Sanity Benchmark Protected Strong/Very Strong (`n={d4['sanity_strong_vs_n']}`):** rule downgrades = `{d4['sanity_rule_downgrades']}`, Hybrid OCR (`Strong/VS -> Weak`) = `{d4['sanity_ocr']*100:.2f}%`.",
        f"- **Frozen Indic `word_long_random_suffix` + `multiword_passphrase` (`n={d4['frozen_protected_n']}`):** rule downgrades = `{d4['frozen_rule_downgrades']}`, Hybrid OCR = `{d4['frozen_ocr']*100:.2f}%` (ML-Only OCR = `{d4['frozen_ml_ocr']*100:.2f}%`).",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Phase 7 One-Time Frozen Test Evaluation ===")
    prechecks = run_prechecks()
    print("[PASS] All 7 frozen test CSVs and training_meta SHA256 hashes verified.")

    assets = hybrid.load_hybrid_assets()
    model_dict = assets["model_dict"]
    rules_json = assets["rules_json"]
    lexicon_json = assets["lexicon_json"]
    prep_lex = assets["prepared_lex"]
    prep_dr = assets["prepared_dict_ranks"]
    prep_tg = assets["prepared_indic_trigrams"]
    prep_sets = assets["prepared_lex_sets"]

    results: dict[str, Any] = {
        "schema_version": "2.0",
        "prechecks": prechecks,
        "suites": {},
    }

    lib_checked = False
    frozen_protected_yt: list[int] = []
    frozen_protected_ml: list[int] = []
    frozen_protected_hyb: list[int] = []
    frozen_protected_downgrades: list[dict[str, Any]] = []

    for group_name, key, filename in EVAL_SUITES:
        rows = list(csv.DictReader((PROCESSED_DIR / filename).open("r", encoding="utf-8", newline="")))
        pws = [r["password"] for r in rows]
        yt = np.asarray([TIER_TO_ID[r["tier"]] for r in rows], dtype=np.int8)
        sources = np.asarray([r.get("source", "") for r in rows])
        families = np.asarray([r.get("pattern_family", "") for r in rows]) if "pattern_family" in rows[0] else None
        lengths = np.asarray([len(pw) for pw in pws], dtype=np.int32)

        X = np.asarray(
            [features.extract(pw, lexicon=prep_lex, dict_ranks=prep_dr, indic_trigrams=prep_tg) for pw in pws],
            dtype=np.float32,
        )
        if not lib_checked and key == "test_general_v2":
            rng = random.Random(42)
            idx2k = sorted(rng.sample(range(len(X)), 2000))
            results["library_agreement_2k_sample"] = _verify_live_xgb_sample(model_dict, X[idx2k])
            print(f"[PASS] Live XGBoost 2,000-row sample agreement: {results['library_agreement_2k_sample']}")
            lib_checked = True

        yp_rule = np.asarray(baselines.rule_based_predict_batch(pws), dtype=np.int8)
        yp_zxcvbn = np.asarray(baselines.plain_zxcvbn_predict_batch(pws), dtype=np.int8)

        ml_preds = []
        hyb_preds = []
        downgrade_count = 0
        rule_hit_counts: dict[str, int] = {}

        for i, pw in enumerate(pws):
            fv = X[i].tolist()
            probs = export_model.predict_proba_from_exported(model_dict, fv)
            ml_i = hybrid._argmax_lowest(probs)
            rr = hybrid.evaluate_rules(
                pw, rules_json, lexicon_json, fv, prepared_lex_sets=prep_sets
            )
            hi = min(ml_i, int(rr["ruleCapIndex"]))
            if hi < ml_i:
                downgrade_count += 1
            for reason in rr["ruleReasons"]:
                txt = reason["text"]
                rule_hit_counts[txt] = rule_hit_counts.get(txt, 0) + 1
            ml_preds.append(ml_i)
            hyb_preds.append(hi)

            if families is not None and families[i] in ("word_long_random_suffix", "multiword_passphrase"):
                frozen_protected_yt.append(int(yt[i]))
                frozen_protected_ml.append(ml_i)
                frozen_protected_hyb.append(hi)
                if hi < ml_i:
                    frozen_protected_downgrades.append(
                        {
                            "split": key,
                            "password": pw,
                            "true_tier": TIER_ORDER[int(yt[i])],
                            "ml_tier": TIER_ORDER[ml_i],
                            "hybrid_tier": TIER_ORDER[hi],
                            "reasons": [x["text"] for x in rr["ruleReasons"]],
                        }
                    )

        yp_ml = np.asarray(ml_preds, dtype=np.int8)
        yp_hyb = np.asarray(hyb_preds, dtype=np.int8)

        entry: dict[str, Any] = {
            "group": group_name,
            "filename": filename,
            "n": len(rows),
            "rule_downgrades_count": downgrade_count,
            "rule_hit_counts_by_text": rule_hit_counts,
        }
        if key == "test_freq_weak":
            entry["rule_based"] = _metrics_freq_weak(yt, yp_rule)
            entry["plain_zxcvbn"] = _metrics_freq_weak(yt, yp_zxcvbn)
            entry["ml_only"] = _metrics_freq_weak(yt, yp_ml)
            entry["hybrid"] = _metrics_freq_weak(yt, yp_hyb)
            print(
                f"[{key:<21}] (n={len(rows):5d}) | "
                f"ML Weak={entry['ml_only']['share_weak']*100:5.2f}% UOR={entry['ml_only']['uor']*100:5.2f}% | "
                f"HYB Weak={entry['hybrid']['share_weak']*100:5.2f}% UOR={entry['hybrid']['uor']*100:5.2f}%"
            )
        else:
            entry["rule_based"] = _metrics_multiclass(yt, yp_rule)
            entry["plain_zxcvbn"] = _metrics_multiclass(yt, yp_zxcvbn)
            entry["ml_only"] = _metrics_multiclass(yt, yp_ml)
            entry["hybrid"] = _metrics_multiclass(yt, yp_hyb)
            if "indic" in key:
                entry["pattern_family_breakdown"] = _metrics_indic_families(yt, yp_ml, yp_hyb, families)
                entry["bootstrap_ci95"] = _bootstrap_ci(yt, yp_ml, yp_hyb)
            if "general" in key:
                entry["general_breakdowns"] = _metrics_general_breakdowns(yt, yp_ml, yp_hyb, sources, lengths)
                entry["bootstrap_ci95"] = _bootstrap_ci(yt, yp_ml, yp_hyb)
            print(
                f"[{key:<21}] (n={len(rows):5d}) | "
                f"Zxcvbn F1={entry['plain_zxcvbn']['macro_f1']:.4f} UOR={entry['plain_zxcvbn']['uor']*100:5.2f}% | "
                f"ML F1={entry['ml_only']['macro_f1']:.4f} UOR={entry['ml_only']['uor']*100:5.2f}% OCR={entry['ml_only']['ocr']*100:4.2f}% | "
                f"HYB F1={entry['hybrid']['macro_f1']:.4f} UOR={entry['hybrid']['uor']*100:5.2f}% OCR={entry['hybrid']['ocr']*100:4.2f}%"
            )

        results["suites"][key] = entry

    # Sanity benchmark + D4 protection audit
    sb_rows = list(csv.DictReader(SANITY_PATH.open("r", encoding="utf-8", newline="")))
    sb_yt = np.asarray([TIER_TO_ID[r["expected_tier"]] for r in sb_rows], dtype=np.int8)
    sb_ml, sb_hyb = [], []
    sb_svs_downgrades = []
    for r in sb_rows:
        res = hybrid.analyze_password(
            r["password"], model_dict, rules_json, lexicon_json,
            prepared_lex=prep_lex, prepared_dict_ranks=prep_dr,
            prepared_indic_trigrams=prep_tg, prepared_lex_sets=prep_sets,
        )
        sb_ml.append(res["mlTierIndex"])
        sb_hyb.append(res["tierIndex"])
        if TIER_TO_ID[r["expected_tier"]] >= 2 and res["tierIndex"] < res["mlTierIndex"]:
            sb_svs_downgrades.append((r["password"], r["expected_tier"], res["mlTier"], res["tier"], res["ruleReasons"]))
    sb_ml_arr = np.asarray(sb_ml, dtype=np.int8)
    sb_hyb_arr = np.asarray(sb_hyb, dtype=np.int8)

    fp_yt = np.asarray(frozen_protected_yt, dtype=np.int8)
    fp_ml = np.asarray(frozen_protected_ml, dtype=np.int8)
    fp_hyb = np.asarray(frozen_protected_hyb, dtype=np.int8)
    fp_svs = (fp_yt == 2) | (fp_yt == 3)
    results["sanity_benchmark"] = {
        "n": len(sb_rows),
        "ml_only": _metrics_multiclass(sb_yt, sb_ml_arr),
        "hybrid": _metrics_multiclass(sb_yt, sb_hyb_arr),
    }
    results["d4_and_passphrase_protection"] = {
        "sanity_strong_vs_n": int(np.sum((sb_yt == 2) | (sb_yt == 3))),
        "sanity_rule_downgrades": sb_svs_downgrades,
        "sanity_ocr": float(np.sum(((sb_yt == 2) | (sb_yt == 3)) & (sb_hyb_arr == 0)) / np.sum((sb_yt == 2) | (sb_yt == 3))),
        "frozen_protected_n": int(len(fp_yt)),
        "frozen_rule_downgrades": len(frozen_protected_downgrades),
        "frozen_rule_downgrade_examples": frozen_protected_downgrades[:20],
        "frozen_ml_ocr": float(np.sum(fp_svs & (fp_ml == 0)) / np.sum(fp_svs)) if np.sum(fp_svs) else 0.0,
        "frozen_ocr": float(np.sum(fp_svs & (fp_hyb == 0)) / np.sum(fp_svs)) if np.sum(fp_svs) else 0.0,
    }

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    OUT_MD_PATH.write_text(_render_markdown_summary(results) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON_PATH} and {OUT_MD_PATH} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
