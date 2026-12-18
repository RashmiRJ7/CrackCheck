"""Run offline global SHAP explainability on a 3,000-row validation sample and save plots to reports/.

Owner: Member 3
Inputs: shared/model.json, data/processed/cache/features_cache.npz
Outputs: reports/shap_top_features_bar.png, reports/shap_summary_beeswarm.png,
         reports/shap_group_importance.png, reports/shap_summary.json
Docs: docs/06-decisions.md (D9), docs/03-architecture.md
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import numpy as np

if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "crackcheck_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import cache_features, export_model, features, train_final

TIER_ORDER: tuple[str, ...] = cache_features.TIER_ORDER
DEFAULT_MODEL_PATH = Path("shared/model.json")
DEFAULT_REPORTS_DIR = Path("reports")


def _normalize_shap_array(raw_shap: Any, n_rows: int, n_feats: int, n_classes: int = 4) -> np.ndarray:
    """Return SHAP values with canonical shape (n_classes, n_rows, n_feats)."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.shape == (n_classes, n_rows, n_feats):
            return arr
    arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.shape == (n_rows, n_feats, n_classes):
        return np.transpose(arr, (2, 0, 1))
    if arr.shape == (n_classes, n_rows, n_feats):
        return arr
    raise ValueError(f"Unexpected SHAP array shape {arr.shape} for ({n_rows}, {n_feats}, {n_classes})")


def run_shap_analysis(
    n_sample: int = 3000,
    seed: int = 42,
    model_path: Path = DEFAULT_MODEL_PATH,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    reports_dir.mkdir(parents=True, exist_ok=True)

    fc = cache_features.load_feature_cache(cache_dir=cache_dir)
    X_val: np.ndarray = fc["X_val"]
    y_val: np.ndarray = fc["y_val"]

    rng = np.random.default_rng(seed)
    take = min(n_sample, len(X_val))
    idx = np.sort(rng.choice(len(X_val), size=take, replace=False))
    X_sample = X_val[idx]
    y_sample = y_val[idx]

    model_dict = json.loads(model_path.read_text(encoding="utf-8"))
    meta = model_dict.get("training_meta") or {}
    strength = str((meta.get("augmentation") or {}).get("strength", "2x"))
    params = meta.get("params") or None

    X_tr_aug, y_tr_aug, _ = train_final.get_augmented_train_arrays(strength, cache_dir=cache_dir, seed=seed)
    xgb_model = export_model.train_xgb_08(X_tr_aug, y_tr_aug, params=params)

    # Verify 0 prediction flips vs exported shared/model.json on the SHAP sample
    lib_probs = xgb_model.predict_proba(X_sample)
    exp_probs = np.asarray(
        [export_model.predict_proba_from_exported(model_dict, X_sample[i].tolist()) for i in range(take)],
        dtype=np.float64,
    )
    flips = int(np.sum(np.argmax(lib_probs, axis=1) != np.argmax(exp_probs, axis=1)))
    max_diff = float(np.max(np.abs(lib_probs - exp_probs)))
    assert flips == 0 and max_diff < 1e-6, f"SHAP sample parity mismatch: flips={flips}, diff={max_diff}"

    explainer = shap.TreeExplainer(xgb_model)
    raw_shap = explainer.shap_values(X_sample)
    shap_c_n_f = _normalize_shap_array(raw_shap, take, X_sample.shape[1], 4)

    # Global mean |SHAP| per feature per class and overall mean
    mean_abs_per_class = np.mean(np.abs(shap_c_n_f), axis=1)  # (4, 38)
    global_mean_abs = np.mean(mean_abs_per_class, axis=0)      # (38,)

    feat_names = list(features.FEATURE_NAMES)
    order = np.argsort(-global_mean_abs)

    feature_rankings = []
    for f_idx in order:
        feature_rankings.append(
            {
                "feature": feat_names[int(f_idx)],
                "index": int(f_idx),
                "mean_abs_shap": float(global_mean_abs[f_idx]),
                "per_class_mean_abs": {
                    TIER_ORDER[c]: float(mean_abs_per_class[c, f_idx]) for c in range(4)
                },
            }
        )

    group_rankings = []
    for gname, indices in features.FEATURE_GROUPS.items():
        g_vals = [float(np.sum(mean_abs_per_class[c, indices])) for c in range(4)]
        group_rankings.append(
            {
                "group": gname,
                "indices": list(indices),
                "mean_abs_shap_sum": float(np.mean(g_vals)),
                "per_class_sum": {TIER_ORDER[c]: g_vals[c] for c in range(4)},
            }
        )
    group_rankings.sort(key=lambda r: -r["mean_abs_shap_sum"])

    # 1. Stacked Bar Plot of Top 15 Features
    top_k = 15
    top_idx = order[:top_k][::-1]
    top_labels = [feat_names[int(i)] for i in top_idx]
    colors = ["#dc2626", "#d97706", "#2563eb", "#15803d"]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    left_cum = np.zeros(top_k, dtype=np.float64)
    for c in range(4):
        vals = mean_abs_per_class[c, top_idx]
        ax.barh(top_labels, vals, left=left_cum, color=colors[c], label=TIER_ORDER[c])
        left_cum += vals
    ax.set_xlabel("Sum of Class-Wise Mean |SHAP Value| (Log-Odds Impact)")
    ax.set_title(f"CrackCheck XGBoost Global SHAP Feature Importance (Top {top_k}, n={take} val rows)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    bar_path = reports_dir / "shap_top_features_bar.png"
    fig.savefig(bar_path, dpi=180)
    plt.close(fig)

    # 2. Beeswarm Comparison (Weak class 0 vs Very Strong class 3)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    plt.sca(axes[0])
    shap.summary_plot(
        shap_c_n_f[0], X_sample, feature_names=feat_names, max_display=15, show=False, plot_size=None
    )
    axes[0].set_title("SHAP Attribution: Weak Class (Class 0)")
    plt.sca(axes[1])
    shap.summary_plot(
        shap_c_n_f[3], X_sample, feature_names=feat_names, max_display=15, show=False, plot_size=None
    )
    axes[1].set_title("SHAP Attribution: Very Strong Class (Class 3)")
    plt.suptitle(f"CrackCheck Directional SHAP Distributions (n={take} val sample)", fontsize=13, y=0.99)
    plt.tight_layout()
    swarm_path = reports_dir / "shap_summary_beeswarm.png"
    fig.savefig(swarm_path, dpi=180)
    plt.close(fig)

    # 3. 13 Feature-Group Mean |SHAP| Importance Bar Plot
    g_rev = list(reversed(group_rankings))
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh([g["group"] for g in g_rev], [g["mean_abs_shap_sum"] for g in g_rev], color="#1d4ed8")
    ax.set_xlabel("Mean Class-Averaged Sum of |SHAP Value| Across Group Features")
    ax.set_title(f"CrackCheck Feature-Group SHAP Importance (13 Groups, n={take})")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    group_path = reports_dir / "shap_group_importance.png"
    fig.savefig(group_path, dpi=180)
    plt.close(fig)

    summary = {
        "schema_version": "1.0",
        "n_sample": int(take),
        "seed": int(seed),
        "model_sha256": cache_features.sha256_file(model_path),
        "sample_parity_flips": flips,
        "sample_parity_max_prob_diff": max_diff,
        "note": (
            "SHAP explains feature attribution in the trained XGBoost surrogate relative to oracle-aligned labels; "
            "it is NOT empirical proof of offline password-cracking difficulty."
        ),
        "feature_rankings": feature_rankings,
        "group_rankings": group_rankings,
        "figures": {
            "top_features_bar": str(bar_path).replace("\\", "/"),
            "beeswarm": str(swarm_path).replace("\\", "/"),
            "group_importance": str(group_path).replace("\\", "/"),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json = reports_dir / "shap_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote SHAP figures and {out_json} in {summary['elapsed_s']}s")
    print("Top 10 features by mean |SHAP|:")
    for item in feature_rankings[:10]:
        print(f"  {item['feature']:<30s} mean|SHAP|={item['mean_abs_shap']:.4f}")
    print("Top 6 feature groups:")
    for item in group_rankings[:6]:
        print(f"  {item['group']:<20s} sum_mean|SHAP|={item['mean_abs_shap_sum']:.4f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate global SHAP explanations and plots in reports/.")
    parser.add_argument("--n-sample", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_shap_analysis(n_sample=args.n_sample, seed=args.seed)


if __name__ == "__main__":
    main()
