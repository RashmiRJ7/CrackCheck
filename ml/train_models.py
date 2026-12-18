"""Train and tune LR, Decision Tree, Random Forest, and XGBoost on cached train/val features only.

Owner: Member 2
Inputs: data/processed/cache/features_cache.npz & features_meta.json
Outputs: data/processed/models/tuning_log.csv, data/processed/models/best_models_summary.json
Docs: docs/06-decisions.md (D11), docs/08-contracts.md (Section 3), docs/07-data-and-evaluation.md (Section 5)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import cache_features, features

REAL_SOURCES: frozenset[str] = frozenset({"seclists_top1m", "rockyou", "seclists_common_10k"})
TIER_ORDER = cache_features.TIER_ORDER
SIZE_BUDGET_BYTES = 3_000_000
MAX_DEPTH_CAP = 12
MAX_ESTIMATORS_CAP = 60
MIN_SAMPLES_LEAF_FLOOR = 20


def _round_list(vals: Any, decimals: int = 6) -> list[float]:
    return [round(float(v), decimals) for v in vals]


def _serialize_sklearn_tree(tree: Any) -> dict[str, Any]:
    children_left = [int(x) for x in tree.children_left]
    children_right = [int(x) for x in tree.children_right]
    feat = [int(x) for x in tree.feature]
    thresh = [round(float(x), 6) if children_left[i] != -1 else 0 for i, x in enumerate(tree.threshold)]
    values: list[list[float] | None] = []
    raw_vals = tree.value
    for i in range(tree.node_count):
        if children_left[i] == -1:
            row = raw_vals[i][0]
            total = float(np.sum(row))
            probs = [round(float(v / total), 6) if total > 0 else 0.25 for v in row]
            values.append(probs)
        else:
            values.append(None)
    return {
        "children_left": children_left,
        "children_right": children_right,
        "feature": feat,
        "threshold": thresh,
        "leaf_probs": values,
    }


def _count_xgb_nodes(node: dict[str, Any]) -> int:
    children = node.get("children")
    if not children:
        return 1
    return 1 + sum(_count_xgb_nodes(ch) for ch in children)


def _flatten_xgb_tree(root: dict[str, Any]) -> dict[str, Any]:
    nodes: dict[int, dict[str, Any]] = {}

    def _collect(node: dict[str, Any]) -> None:
        nodes[int(node["nodeid"])] = node
        for ch in node.get("children") or []:
            _collect(ch)

    _collect(root)
    max_id = max(nodes.keys())
    children_left = [-1] * (max_id + 1)
    children_right = [-1] * (max_id + 1)
    feat = [-2] * (max_id + 1)
    thresh: list[float | int] = [0] * (max_id + 1)
    leaf_val: list[float] = [0.0] * (max_id + 1)

    for nid, node in nodes.items():
        if "leaf" in node:
            leaf_val[nid] = round(float(node["leaf"]), 6)
        else:
            children_left[nid] = int(node["yes"])
            children_right[nid] = int(node["no"])
            split_name = str(node["split"])
            feat[nid] = int(split_name[1:]) if split_name.startswith("f") else features.FEATURE_NAMES.index(split_name)
            thresh[nid] = round(float(node["split_condition"]), 6)

    return {
        "children_left": children_left,
        "children_right": children_right,
        "feature": feat,
        "threshold": thresh,
        "leaf_val": leaf_val,
    }


def _estimate_json_size_and_complexity(model_family: str, model: Any) -> tuple[int, int]:
    """Return (estimated_compact_json_bytes, node_or_param_count)."""
    base_meta = {
        "schema_version": "1.0",
        "model_type": model_family,
        "classes": list(TIER_ORDER),
        "feature_names": list(features.FEATURE_NAMES),
    }

    if model_family == "logistic_regression":
        scaler = model.named_steps["scaler"]
        clf = model.named_steps["clf"]
        payload = {
            **base_meta,
            "split_operator": None,
            "scaler": {
                "mean": _round_list(scaler.mean_),
                "scale": _round_list(scaler.scale_),
            },
            "weights": {
                "coef": [_round_list(row) for row in clf.coef_],
                "intercept": _round_list(clf.intercept_),
            },
        }
        param_count = int(
            clf.coef_.size + clf.intercept_.size + scaler.mean_.size + scaler.scale_.size
        )
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return len(raw), param_count

    if model_family == "decision_tree":
        payload = {
            **base_meta,
            "split_operator": "<=",
            "trees": [_serialize_sklearn_tree(model.tree_)],
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return len(raw), int(model.tree_.node_count)

    if model_family == "random_forest":
        trees = [_serialize_sklearn_tree(est.tree_) for est in model.estimators_]
        node_count = int(sum(est.tree_.node_count for est in model.estimators_))
        payload = {
            **base_meta,
            "split_operator": "<=",
            "trees": trees,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return len(raw), node_count

    if model_family == "xgboost":
        booster = model.get_booster()
        raw_trees = [json.loads(t) for t in booster.get_dump(dump_format="json")]
        node_count = int(sum(_count_xgb_nodes(t) for t in raw_trees))
        flat_trees = [_flatten_xgb_tree(t) for t in raw_trees]
        payload = {
            **base_meta,
            "split_operator": "<",
            "n_classes": 4,
            "trees": flat_trees,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return len(raw), node_count

    raise ValueError(f"Unknown model family: {model_family}")


def _check_budget(
    model_family: str,
    params: dict[str, Any],
    est_bytes: int,
    actual_rounds: int | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if est_bytes > SIZE_BUDGET_BYTES:
        reasons.append(f"json_bytes={est_bytes}>{SIZE_BUDGET_BYTES}")

    if model_family in ("decision_tree", "random_forest"):
        md = params.get("max_depth")
        if md is None or md > MAX_DEPTH_CAP:
            reasons.append(f"max_depth={md}>{MAX_DEPTH_CAP}")
        msl = params.get("min_samples_leaf", 0)
        if msl < MIN_SAMPLES_LEAF_FLOOR:
            reasons.append(f"min_samples_leaf={msl}<{MIN_SAMPLES_LEAF_FLOOR}")
        if model_family == "random_forest":
            ne = params.get("n_estimators", 0)
            if ne > MAX_ESTIMATORS_CAP:
                reasons.append(f"n_estimators={ne}>{MAX_ESTIMATORS_CAP}")

    if model_family == "xgboost":
        md = params.get("max_depth", 0)
        if md > MAX_DEPTH_CAP:
            reasons.append(f"max_depth={md}>{MAX_DEPTH_CAP}")
        ne = actual_rounds if actual_rounds is not None else params.get("n_estimators", 0)
        if ne > MAX_ESTIMATORS_CAP:
            reasons.append(f"n_estimators={ne}>{MAX_ESTIMATORS_CAP}")

    return len(reasons) > 0, reasons


def _measure_predict_ms_per_1k(model: Any, X_val: np.ndarray, repeats: int = 5) -> float:
    n = len(X_val)
    # Warm-up
    _ = model.predict_proba(X_val)
    t0 = time.perf_counter()
    for _ in range(repeats):
        probs = model.predict_proba(X_val)
        _ = np.argmax(probs, axis=1)
    elapsed = time.perf_counter() - t0
    avg_sec = elapsed / repeats
    return (avg_sec * 1000.0) * (1000.0 / n)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sources: np.ndarray,
) -> dict[str, Any]:
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    weak_mask = y_true == 0
    weak_total = int(np.sum(weak_mask))
    weak_as_strong_vs = int(np.sum((y_true == 0) & (y_pred >= 2)))
    weak_uor = (weak_as_strong_vs / weak_total) if weak_total > 0 else 0.0

    strong_vs_mask = (y_true == 2) | (y_true == 3)
    strong_vs_total = int(np.sum(strong_vs_mask))
    strong_vs_as_weak = int(np.sum(strong_vs_mask & (y_pred == 0)))
    ocr = (strong_vs_as_weak / strong_vs_total) if strong_vs_total > 0 else 0.0

    overestimate_rate = float(np.mean(y_pred > y_true))
    underestimate_rate = float(np.mean(y_pred < y_true))

    # Subset: synthetic_indic
    indic_mask = sources == "synthetic_indic"
    indic_f1 = float(
        f1_score(y_true[indic_mask], y_pred[indic_mask], labels=[0, 1, 2, 3], average="macro", zero_division=0)
    )
    indic_over = float(np.mean(y_pred[indic_mask] > y_true[indic_mask]))
    indic_weak_mask = indic_mask & (y_true == 0)
    indic_weak_uor = (
        float(np.mean(y_pred[indic_weak_mask] >= 2)) if int(np.sum(indic_weak_mask)) > 0 else 0.0
    )

    # Subset: real-leak sources
    real_mask = np.isin(sources, list(REAL_SOURCES))
    real_f1 = float(
        f1_score(y_true[real_mask], y_pred[real_mask], labels=[0, 1, 2, 3], average="macro", zero_division=0)
    )
    real_over = float(np.mean(y_pred[real_mask] > y_true[real_mask]))

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=list(TIER_ORDER),
        output_dict=True,
        zero_division=0,
    )

    return {
        "val_macro_f1": macro_f1,
        "val_accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "per_tier": {t: report[t] for t in TIER_ORDER},
        "weak_total": weak_total,
        "weak_as_strong_vs_count": weak_as_strong_vs,
        "weak_as_strong_vs_rate": weak_uor,
        "ocr": ocr,
        "overestimate_rate": overestimate_rate,
        "underestimate_rate": underestimate_rate,
        "indic_n": int(np.sum(indic_mask)),
        "indic_macro_f1": indic_f1,
        "indic_overestimate_rate": indic_over,
        "indic_weak_uor": indic_weak_uor,
        "real_n": int(np.sum(real_mask)),
        "real_macro_f1": real_f1,
        "real_overestimate_rate": real_over,
    }


def _group_importances(feature_importances: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for gname, indices in features.FEATURE_GROUPS.items():
        out[gname] = float(sum(feature_importances[idx] for idx in indices))
    return out


def _sample_configs(grid: list[dict[str, Any]], max_n: int, rng: random.Random) -> list[dict[str, Any]]:
    if len(grid) <= max_n:
        return grid
    return rng.sample(grid, max_n)


def _print_model_detail(name: str, res: dict[str, Any]) -> None:
    m = res["metrics"]
    print(f"\n=== {name} (best in-budget) ===")
    print(f"Params: {res['params']}")
    print(
        f"val macro-F1={m['val_macro_f1']:.4f} | val accuracy={m['val_accuracy']:.4f} | "
        f"train macro-F1={res['train_macro_f1']:.4f} | overfit_gap={res['overfit_gap']:+.4f}"
    )
    print(
        f"Weak->Strong/VS: {m['weak_as_strong_vs_count']}/{m['weak_total']} "
        f"({100.0 * m['weak_as_strong_vs_rate']:.2f}%) | "
        f"OCR={100.0 * m['ocr']:.2f}% | "
        f"overestimate={100.0 * m['overestimate_rate']:.2f}% | "
        f"underestimate={100.0 * m['underestimate_rate']:.2f}%"
    )
    print(
        f"val synthetic_indic (n={m['indic_n']}): macro-F1={m['indic_macro_f1']:.4f}, "
        f"overestimate={100.0 * m['indic_overestimate_rate']:.2f}%, "
        f"Weak->Strong/VS={100.0 * m['indic_weak_uor']:.2f}%"
    )
    print(
        f"val real_leak (n={m['real_n']}): macro-F1={m['real_macro_f1']:.4f}, "
        f"overestimate={100.0 * m['real_overestimate_rate']:.2f}%"
    )
    print(
        f"fit={res['fit_seconds']:.2f}s | predict={res['predict_ms_per_1k']:.3f} ms/1k | "
        f"complexity={res['complexity_count']} | est_model_json={res['est_json_bytes'] / (1024*1024):.3f} MB "
        f"({res['est_json_bytes']} bytes)"
    )
    print("Per-tier P / R / F1:")
    for t in TIER_ORDER:
        pt = m["per_tier"][t]
        print(
            f"  {t:<12s}: P={pt['precision']:.4f} R={pt['recall']:.4f} F1={pt['f1-score']:.4f} (n={int(pt['support'])})"
        )
    print("Confusion matrix (rows=true, cols=pred):")
    cm = m["confusion_matrix"]
    print(" " * 14 + "".join(f"{t:>13s}" for t in TIER_ORDER))
    for i, t in enumerate(TIER_ORDER):
        print(f"  {t:<12s}" + "".join(f"{cm[i][j]:>13d}" for j in range(4)))


def run_training(args: argparse.Namespace) -> int:
    t_total0 = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path = out_dir / "tuning_log.csv"
    summary_json_path = out_dir / "best_models_summary.json"

    cache = cache_features.load_feature_cache(cache_dir=args.cache_dir)
    X_train: np.ndarray = cache["X_train"]
    y_train: np.ndarray = cache["y_train"]
    X_val: np.ndarray = cache["X_val"]
    y_val: np.ndarray = cache["y_val"]
    sources_val: np.ndarray = cache["sources_val"]
    print(
        f"[CACHE] Loaded X_train={X_train.shape}, X_val={X_val.shape} in {cache['elapsed_seconds']:.3f}s"
    )

    rng = random.Random(args.seed)
    tuning_rows: list[dict[str, Any]] = []
    best_by_family: dict[str, dict[str, Any]] = {}

    def _evaluate_and_record(
        family: str,
        config_id: str,
        params: dict[str, Any],
        model: Any,
        fit_seconds: float,
        actual_rounds: int | None = None,
        extra_note: str = "",
    ) -> None:
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        train_f1 = float(
            f1_score(y_train, train_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
        )
        metrics = _compute_metrics(y_val, val_pred, sources_val)
        pred_ms_1k = _measure_predict_ms_per_1k(model, X_val)
        est_bytes, complexity = _estimate_json_size_and_complexity(family, model)
        over_budget, budget_reasons = _check_budget(family, params, est_bytes, actual_rounds)

        tuning_rows.append(
            {
                "model_family": family,
                "config_id": config_id,
                "params": json.dumps(params, sort_keys=True),
                "val_macro_f1": round(metrics["val_macro_f1"], 6),
                "val_accuracy": round(metrics["val_accuracy"], 6),
                "train_macro_f1": round(train_f1, 6),
                "overestimate_rate": round(metrics["overestimate_rate"], 6),
                "weak_uor": round(metrics["weak_as_strong_vs_rate"], 6),
                "indic_macro_f1": round(metrics["indic_macro_f1"], 6),
                "fit_seconds": round(fit_seconds, 3),
                "predict_ms_per_1k": round(pred_ms_1k, 3),
                "complexity_count": complexity,
                "est_json_bytes": est_bytes,
                "over_budget": over_budget,
                "budget_note": ";".join(budget_reasons) if over_budget else extra_note,
            }
        )
        tag = "OVER_BUDGET" if over_budget else "OK"
        print(
            f"  [{family:<19s} {config_id}] val_f1={metrics['val_macro_f1']:.4f} "
            f"over={100*metrics['overestimate_rate']:.2f}% "
            f"size={est_bytes/1024:.1f}KB fit={fit_seconds:.2f}s [{tag}]"
        )

        if not over_budget:
            prev = best_by_family.get(family)
            if prev is None or metrics["val_macro_f1"] > prev["metrics"]["val_macro_f1"]:
                record: dict[str, Any] = {
                    "config_id": config_id,
                    "params": params,
                    "metrics": metrics,
                    "train_macro_f1": train_f1,
                    "overfit_gap": train_f1 - metrics["val_macro_f1"],
                    "fit_seconds": fit_seconds,
                    "predict_ms_per_1k": pred_ms_1k,
                    "complexity_count": complexity,
                    "est_json_bytes": est_bytes,
                }
                if family in ("random_forest", "xgboost"):
                    record["group_importances"] = _group_importances(model.feature_importances_)
                best_by_family[family] = record

    # 1. Logistic Regression (StandardScaler + multinomial lbfgs + balanced)
    print("\n--- Tuning Logistic Regression ---")
    for idx, c_val in enumerate([0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0], start=1):
        params = {"C": c_val, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 1000}
        lr = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=args.seed,
                    ),
                ),
            ]
        )
        t0 = time.perf_counter()
        lr.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        _evaluate_and_record("logistic_regression", f"LR_{idx:02d}", params, lr, fit_s)

    # 2. Decision Tree
    print("\n--- Tuning Decision Tree ---")
    dt_grid = [
        {"max_depth": md, "min_samples_leaf": msl, "class_weight": cw}
        for md in (6, 8, 10, 12, 14)
        for msl in (10, 20, 40, 80, 150)
        for cw in ("balanced", None)
    ]
    dt_candidates = _sample_configs(dt_grid, 14, rng)
    for idx, params in enumerate(dt_candidates, start=1):
        dt = DecisionTreeClassifier(random_state=args.seed, **params)
        t0 = time.perf_counter()
        dt.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        _evaluate_and_record("decision_tree", f"DT_{idx:02d}", params, dt, fit_s)

    # 3. Random Forest
    print("\n--- Tuning Random Forest ---")
    rf_grid = [
        {
            "n_estimators": ne,
            "max_depth": md,
            "min_samples_leaf": msl,
            "class_weight": cw,
            "max_features": mf,
        }
        for ne in (20, 40, 60, 80)
        for md in (8, 10, 12)
        for msl in (20, 35, 50)
        for cw in ("balanced", "balanced_subsample", None)
        for mf in ("sqrt", 0.5)
    ]
    rf_candidates = _sample_configs(rf_grid, 12, rng)
    # Guarantee the baseline-like config is also evaluated
    baseline_rf = {
        "n_estimators": 60,
        "max_depth": 12,
        "min_samples_leaf": 20,
        "class_weight": "balanced",
        "max_features": "sqrt",
    }
    if baseline_rf not in rf_candidates:
        rf_candidates[0] = baseline_rf

    for idx, params in enumerate(rf_candidates, start=1):
        rf = RandomForestClassifier(random_state=args.seed, n_jobs=-1, **params)
        t0 = time.perf_counter()
        rf.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        _evaluate_and_record("random_forest", f"RF_{idx:02d}", params, rf, fit_s)

    # 4. XGBoost (hist + multi:softprob + early stopping on val)
    print("\n--- Tuning XGBoost (hist, early stopping on val) ---")
    xgb_grid = [
        {
            "n_estimators": ne,
            "max_depth": md,
            "learning_rate": lr_val,
            "min_child_weight": mcw,
            "subsample": sub,
            "colsample_bytree": col,
            "balanced_weights": bw,
        }
        for ne in (40, 60, 80)
        for md in (4, 6, 8, 10)
        for lr_val in (0.05, 0.1, 0.2, 0.3)
        for mcw in (10, 20, 50)
        for sub in (0.8, 1.0)
        for col in (0.8, 1.0)
        for bw in (False, True)
    ]
    xgb_candidates = _sample_configs(xgb_grid, 14, rng)
    bal_sample_weights = compute_sample_weight("balanced", y_train)

    for idx, params in enumerate(xgb_candidates, start=1):
        fit_params = dict(params)
        use_bal = bool(fit_params.pop("balanced_weights"))
        xgb = XGBClassifier(
            tree_method="hist",
            objective="multi:softprob",
            num_class=4,
            eval_metric="mlogloss",
            early_stopping_rounds=10,
            random_state=args.seed,
            n_jobs=-1,
            **fit_params,
        )
        t0 = time.perf_counter()
        xgb.fit(
            X_train,
            y_train,
            sample_weight=bal_sample_weights if use_bal else None,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        fit_s = time.perf_counter() - t0
        best_iter = getattr(xgb, "best_iteration", None)
        actual_rounds = int(best_iter) + 1 if best_iter is not None else int(params["n_estimators"])
        recorded_params = {**params, "actual_rounds": actual_rounds}
        _evaluate_and_record(
            "xgboost",
            f"XGB_{idx:02d}",
            recorded_params,
            xgb,
            fit_s,
            actual_rounds=actual_rounds,
            extra_note="early_stopping_on_val",
        )

    # Write tuning log CSV
    fieldnames = [
        "model_family",
        "config_id",
        "params",
        "val_macro_f1",
        "val_accuracy",
        "train_macro_f1",
        "overestimate_rate",
        "weak_uor",
        "indic_macro_f1",
        "fit_seconds",
        "predict_ms_per_1k",
        "complexity_count",
        "est_json_bytes",
        "over_budget",
        "budget_note",
    ]
    with log_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tuning_rows)

    summary_json_path.write_text(json.dumps(best_by_family, indent=2) + "\n", encoding="utf-8")

    for fam in ("logistic_regression", "decision_tree", "random_forest", "xgboost"):
        if fam in best_by_family:
            _print_model_detail(fam, best_by_family[fam])

    for fam in ("random_forest", "xgboost"):
        if fam in best_by_family:
            print(f"\n=== Group Built-in Importance: {fam} ===")
            gi = best_by_family[fam]["group_importances"]
            for gname, val in sorted(gi.items(), key=lambda x: (-x[1], x[0])):
                print(f"  {gname:<18s}: {val:.6f}")

    print("\n=== 4-MODEL COMPARISON (VALIDATION ONLY, IN-BUDGET BEST) ===")
    header = (
        f"{'Model':<20s} | {'Val F1':>7s} | {'Acc':>7s} | {'Weak->S/VS':>10s} | "
        f"{'OverEst':>8s} | {'UnderEst':>8s} | {'IndicF1':>7s} | {'RealF1':>7s} | "
        f"{'Gap':>7s} | {'ms/1k':>7s} | {'Nodes/P':>8s} | {'JSON MB':>7s}"
    )
    print(header)
    print("-" * len(header))
    for fam in ("logistic_regression", "decision_tree", "random_forest", "xgboost"):
        if fam not in best_by_family:
            continue
        r = best_by_family[fam]
        m = r["metrics"]
        print(
            f"{fam:<20s} | {m['val_macro_f1']:>7.4f} | {m['val_accuracy']:>7.4f} | "
            f"{100*m['weak_as_strong_vs_rate']:>9.2f}% | "
            f"{100*m['overestimate_rate']:>7.2f}% | {100*m['underestimate_rate']:>7.2f}% | "
            f"{m['indic_macro_f1']:>7.4f} | {m['real_macro_f1']:>7.4f} | "
            f"{r['overfit_gap']:>+7.4f} | {r['predict_ms_per_1k']:>7.3f} | "
            f"{r['complexity_count']:>8d} | {r['est_json_bytes']/(1024*1024):>7.3f}"
        )

    print(f"\nSaved tuning log ({len(tuning_rows)} configs) -> {log_csv_path}")
    print(f"Saved best-model summary -> {summary_json_path}")
    print(f"Total tuning runtime: {time.perf_counter() - t_total0:.2f}s")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and tune LR, DT, RF, XGBoost on validation cache.")
    parser.add_argument("--cache-dir", type=Path, default=cache_features.DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/models"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raise SystemExit(run_training(args))


if __name__ == "__main__":
    main()
