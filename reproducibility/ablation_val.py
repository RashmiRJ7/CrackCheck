"""Step H Step 3: Short feature-group ablation on 5,000 val rows + 10 hand-picked explanation examples."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import cache_features, features


def _prep_fast_model(model_dict: dict) -> dict:
    trees = [
        {
            "left": t["left"],
            "right": t["right"],
            "feat": t["feat"],
            "thresh": [float(np.float32(th)) for th in t["thresh"]],
            "leaf": [float(lf) for lf in t["leaf"]],
        }
        for t in model_dict["trees"]
    ]
    return {
        "n_classes": int(model_dict["n_classes"]),
        "classes": list(model_dict["classes"]),
        "base_score": [float(b) for b in model_dict["base_score"]],
        "tree_info": [int(c) for c in model_dict["tree_info"]],
        "trees": trees,
        "feature_groups": model_dict["feature_groups"],
    }


def _predict_batch(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    nc = model["n_classes"]
    base = model["base_score"]
    trees = model["trees"]
    tinfo = model["tree_info"]
    probs = np.empty((n, nc), dtype=np.float64)

    for i in range(n):
        fv = [float(np.float32(v)) for v in X[i]]
        margins = list(base)
        for ti, tree in enumerate(trees):
            left = tree["left"]
            right = tree["right"]
            feat = tree["feat"]
            thresh = tree["thresh"]
            nid = 0
            while left[nid] != -1:
                if fv[feat[nid]] < thresh[nid]:
                    nid = left[nid]
                else:
                    nid = right[nid]
            margins[tinfo[ti]] += tree["leaf"][nid]
        mm = max(margins)
        exps = [math.exp(m - mm) for m in margins]
        s = sum(exps)
        probs[i] = [e / s for e in exps]

    preds = np.argmax(probs, axis=1)
    return probs, preds


def main() -> None:
    model_raw = json.loads(Path("shared/model.json").read_text(encoding="utf-8"))
    model = _prep_fast_model(model_raw)
    cache = cache_features.load_feature_cache()
    X_val, y_val = cache["X_val"], cache["y_val"]

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_val), size=5000, replace=False)
    Xs = X_val[idx]
    ys = y_val[idx]

    _, base_pred = _predict_batch(model, Xs)
    base_f1 = float(f1_score(ys, base_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    print(f"Baseline 5,000-row val sample macro-F1 = {base_f1:.4f}")

    rows = []
    for gname, gspec in model["feature_groups"].items():
        X_abl = Xs.copy()
        for col, neu in zip(gspec["indices"], gspec["neutral"]):
            X_abl[:, col] = np.float32(neu)
        _, abl_pred = _predict_batch(model, X_abl)
        abl_f1 = float(f1_score(ys, abl_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        f1_drop = base_f1 - abl_f1
        changed = float(np.mean(abl_pred != base_pred))
        lowered = float(np.mean(abl_pred < base_pred))
        rows.append((gname, f1_drop, changed, lowered))

    rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
    print("\n=== SHORT ABLATION TABLE (val n=5000, seed=42) ===")
    print(f"{'Group':<18s} | {'Macro-F1 Drop':>13s} | {'Tier Changed':>12s} | {'Moved Lower':>11s}")
    print("-" * 62)
    for gname, drop, chg, low in rows:
        print(f"{gname:<18s} | {drop:>+13.4f} | {100*chg:>11.2f}% | {100*low:>10.2f}%")

    # 10 hand-picked explanation examples
    examples = [
        ("password123", "CommonTokens"),
        ("Th3Qu1ck!Brown", "Length / CharClasses / Leetspeak"),
        ("rahul1990", "IndicLexicon / YearsSuffix"),
        ("qwertyuiop", "KeyboardWalk / CommonTokens"),
        ("k1ller2020", "CommonTokens / YearsSuffix / Leetspeak"),
        ("Xk9#mP2$vL7@", "Length / CharClasses / Entropy"),
        ("Belagavi@2005", "IndicLexicon / YearsSuffix"),
        ("Namaskara@123", "IndicLexicon / Structure"),
        ("aaaaaaaaaa", "RepeatsSequences / Entropy"),
        ("iloveyou!", "CommonTokens"),
    ]
    lex = features.load_lexicon()
    classes = model["classes"]
    print("\n=== 10 HAND-PICKED ABLATION EXPLANATION EXAMPLES ===")
    matches_expected = 0
    for pw, expected in examples:
        fv = np.asarray([features.extract(pw, lexicon=lex)], dtype=np.float32)
        b_probs, b_pred = _predict_batch(model, fv)
        b_tier = classes[int(b_pred[0])]
        b_exp_score = float(sum(c * b_probs[0, c] for c in range(4)))

        best_g = None
        best_abs_delta = -1.0
        best_dir = ""
        best_abl_tier = b_tier
        for gname, gspec in model["feature_groups"].items():
            fv_a = fv.copy()
            for col, neu in zip(gspec["indices"], gspec["neutral"]):
                fv_a[0, col] = np.float32(neu)
            a_probs, a_pred = _predict_batch(model, fv_a)
            a_exp_score = float(sum(c * a_probs[0, c] for c in range(4)))
            delta = a_exp_score - b_exp_score
            if abs(delta) > best_abs_delta:
                best_abs_delta = abs(delta)
                best_g = gname
                best_abl_tier = classes[int(a_pred[0])]
                best_dir = "weakened_by_group" if delta > 0 else "strengthened_by_group"

        human_ok = best_g in expected
        if human_ok:
            matches_expected += 1
        print(
            f"  {pw:<16s} | pred={b_tier:<11s} | top_group={best_g:<16s} "
            f"({best_dir}, ->{best_abl_tier:<11s}, |dE|={best_abs_delta:.3f}) | "
            f"expected={expected} | match={human_ok}"
        )
    print(f"Human-expected match count: {matches_expected}/{len(examples)}")


if __name__ == "__main__":
    main()
