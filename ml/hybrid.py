"""Deterministic rule evaluator (shared/rules.json) and downgrade-only hybrid logic.

Owner: Member 3
Inputs: password, ML prediction/model, shared/rules.json, shared/lexicon.json
Outputs: rule cap index/tier, rule reasons, and hybrid tier (final_tier = min(ML_tier, rule_cap))
Docs: docs/08-contracts.md (Sections 1, 4), docs/06-decisions.md (D10, A4)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import numpy as np

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import export_model, features

TIERS: tuple[str, ...] = ("Weak", "Moderate", "Strong", "Very Strong")
BANDS: dict[str, str] = {
    "Weak": "< 10^6 guesses",
    "Moderate": "10^6 - 10^8 guesses",
    "Strong": "10^8 - 10^10 guesses",
    "Very Strong": ">= 10^10 guesses",
}

DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "shared" / "rules.json"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "shared" / "model.json"
_YEAR_RE = re.compile(r"(?:19\d{2}|20\d{2})")
_ALPHA_RUN_RE = re.compile(r"[a-z]+")
_ROUGH_SPLIT_RE = re.compile(r"[^A-Za-z0-9@$]+")
_MULTI_DIGIT_RE = re.compile(r"[0-9]{2,}")
_MULTIWORD_SEP_RE = re.compile(r"[-_./]")


def _f32(val: float | int) -> float:
    return float(np.float32(val))


def _norm_leet_single_digits(raw: str) -> str:
    lowered = features._to_ascii_lower(raw)
    n = len(lowered)
    out: list[str] = []
    i = 0
    while i < n:
        if features._is_ascii_digit(lowered[i]):
            j = i + 1
            while j < n and features._is_ascii_digit(lowered[j]):
                j += 1
            if j - i >= 2:
                out.append(lowered[i:j])
            else:
                out.append(features.LEET_MAP.get(lowered[i], lowered[i]))
            i = j
        else:
            out.append(features.LEET_MAP.get(lowered[i], lowered[i]))
            i += 1
    return "".join(out)


def _strip_edge_symbols(seg: str) -> str:
    return seg.strip("@$")


_WORD_SEP_AT_DOLLAR_RE = re.compile(r"([a-z])[@$]([A-Z])")


def compute_token_stats(
    raw: str, min_len: int = 4, lex_sets: dict[str, set[str]] | None = None
) -> tuple[set[str], int, bool]:
    """Extract normalized whole tokens, count alpha segments, and check exact non-leet token hits."""
    tokens: set[str] = set()
    alpha_segments = 0
    exact_known = False
    # Treat lower@Upper / lower$Upper as word boundaries (e.g. 'Godavari@AmberSky38').
    split_raw = _WORD_SEP_AT_DOLLAR_RE.sub(r"\1 \2", raw)
    for chunk in _ROUGH_SPLIT_RE.split(split_raw):
        if not chunk:
            continue
        for seg in _MULTI_DIGIT_RE.split(chunk):
            if not seg:
                continue
            seg_has_word = False
            for run in _ALPHA_RUN_RE.findall(features._to_ascii_lower(seg)):
                if len(run) >= 3:
                    seg_has_word = True
                if len(run) >= min_len and lex_sets is not None and run in lex_sets["union"]:
                    exact_known = True
            candidates = [seg]
            trimmed = _strip_edge_symbols(seg)
            if trimmed and trimmed != seg:
                candidates.append(trimmed)
            for cand in candidates:
                normed = _norm_leet_single_digits(cand)
                for run in _ALPHA_RUN_RE.findall(normed):
                    if len(run) >= 3:
                        seg_has_word = True
                    if len(run) >= min_len:
                        tokens.add(run)
            if seg_has_word:
                alpha_segments += 1
    return tokens, alpha_segments, exact_known


def extract_whole_tokens(raw: str, min_len: int = 4) -> set[str]:
    """Extract normalized whole word tokens split cleanly around separators and multi-digit runs."""
    tokens, _, _ = compute_token_stats(raw, min_len, None)
    return tokens


def is_multiword_passphrase(raw: str) -> bool:
    """Detect >= 3 separator-delimited pure-alphabetic words of length >= 3."""
    if not any(sep in raw for sep in (" ", "-", "_", ".", "/")):
        return False
    parts = [p for p in _MULTIWORD_SEP_RE.sub(" ", raw).split(" ") if p]
    if len(parts) < 3:
        return False
    alpha_words = sum(
        1 for p in parts if len(p) >= 3 and all(features._is_ascii_letter(ch) for ch in p)
    )
    return alpha_words >= 3


def prepare_lexicon_sets(lexicon_json: dict[str, Any] | None) -> dict[str, set[str]]:
    indic: set[str] = set()
    common: set[str] = set()
    cats = (lexicon_json or {}).get("categories") or {}
    for arr in cats.values():
        if not isinstance(arr, list):
            continue
        for tok in arr:
            norm = features.normalise_leet(features.sanitize_and_cap(str(tok)))
            if len(norm) >= 4:
                indic.add(norm)
    for tok in (lexicon_json or {}).get("common_tokens") or []:
        norm = features.normalise_leet(features.sanitize_and_cap(str(tok)))
        if len(norm) >= 4:
            common.add(norm)
    return {"indic": indic, "common": common, "union": indic | common}


def _eval_single_condition(feat_val: float | None, cond: dict[str, Any]) -> bool:
    if feat_val is None or not math.isfinite(feat_val):
        return False
    fv = _f32(feat_val)
    op = str(cond.get("op") or "==")
    if op == "between":
        lo = _f32(cond["min"])
        hi = _f32(cond["max"])
        return lo <= fv <= hi
    tv = _f32(cond["value"])
    if op == "==":
        return fv == tv
    if op == "!=":
        return fv != tv
    if op == "<":
        return fv < tv
    if op == "<=":
        return fv <= tv
    if op == ">":
        return fv > tv
    if op == ">=":
        return fv >= tv
    return False


def _check_conditions(cond_obj: dict[str, Any] | None, feat_map: dict[str, float]) -> bool:
    if not cond_obj or not isinstance(cond_obj, dict):
        return True
    for key, spec in cond_obj.items():
        if key == "any_of":
            if not isinstance(spec, list) or not spec:
                return False
            if not any(_check_conditions(sub, feat_map) for sub in spec):
                return False
        elif key == "all_of":
            if not isinstance(spec, list):
                return False
            if not all(_check_conditions(sub, feat_map) for sub in spec):
                return False
        else:
            if not _eval_single_condition(feat_map.get(key), spec):
                return False
    return True


def _resolve_cap_index(rule: dict[str, Any]) -> int:
    mid = rule.get("max_tier_id")
    if isinstance(mid, int) and not isinstance(mid, bool) and 0 <= mid <= 3:
        return mid
    mt = rule.get("max_tier")
    if mt in TIERS:
        return TIERS.index(mt)
    return 0


def compute_trailing_random_len(raw: str, has_dob_pattern: float, trailing_digit_len: int) -> int:
    """Count non-stem, non-separator, non-digit/DOB trailing characters (D4 guardrail)."""
    n = len(raw)
    if n == 0:
        return 0
    # Strip trailing digits (or separated date tail when has_dob_pattern == 1),
    # or a single trailing punctuation char directly following >= 2 digits (e.g. '2025!', '123!').
    end = n
    if has_dob_pattern == 1.0:
        while end > 0 and (features._is_ascii_digit(raw[end - 1]) or raw[end - 1] in ("-", "/", ".")):
            end -= 1
    elif trailing_digit_len > 0:
        end = max(0, n - trailing_digit_len)
    elif (
        n >= 3
        and not features._is_ascii_letter(raw[n - 1])
        and not features._is_ascii_digit(raw[n - 1])
        and features._is_ascii_digit(raw[n - 2])
    ):
        d_start = n - 1
        while d_start > 0 and features._is_ascii_digit(raw[d_start - 1]):
            d_start -= 1
        if (n - 1) - d_start >= 2:
            end = d_start
    if end == 0:
        return 0
    # Walk the leading alphabetic / clean-leet stem (allow single-char leet inside word).
    norm_clean = _norm_leet_single_digits(raw[:end])
    stem_end = 0
    while stem_end < len(norm_clean) and features._is_ascii_lower(norm_clean[stem_end]):
        stem_end += 1
    # Allow at most 1 trailing separator symbol between stem and numeric/DOB tail.
    sep_end = stem_end
    if end < n and sep_end < end and not features._is_ascii_letter(raw[sep_end]) and not features._is_ascii_digit(raw[sep_end]):
        sep_end += 1
    # Also handle single trailing '@'/'$' directly preceding a digit (consumed by norm_clean above).
    if stem_end > 0 and end < n and raw[stem_end - 1] in ("@", "$"):
        sep_end = max(sep_end, stem_end)
    rem = end - sep_end
    return rem if rem > 0 else 0


def evaluate_rules(
    password: str,
    rules_json: dict[str, Any] | None,
    lexicon_json: dict[str, Any] | None,
    features_vector: list[float] | np.ndarray | None = None,
    *,
    prepared_lex_sets: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate shared/rules.json matching extension/lib/rules.js semantics identically."""
    rules = (rules_json or {}).get("rules") or []
    raw = features.sanitize_and_cap(password)

    if features_vector is None:
        vec = features.extract(password)
    else:
        vec = [_f32(v) for v in features_vector]
    feat_map = {name: _f32(val) for name, val in zip(features.FEATURE_NAMES, vec)}
    feat_map["is_multiword_passphrase"] = _f32(1.0 if is_multiword_passphrase(raw) else 0.0)

    lex_sets = prepared_lex_sets if prepared_lex_sets is not None else prepare_lexicon_sets(lexicon_json)

    tokens4, alpha_segs, exact_known = compute_token_stats(raw, 4, lex_sets)
    whole_indic = any(len(t) >= 4 and t in lex_sets["indic"] for t in tokens4)
    whole_common = any(len(t) >= 4 and t in lex_sets["common"] for t in tokens4)
    feat_map["alpha_segment_count"] = _f32(float(alpha_segs))
    feat_map["exact_known_token"] = _f32(1.0 if exact_known else 0.0)
    feat_map["whole_indic_token"] = _f32(1.0 if whole_indic else 0.0)
    feat_map["whole_common_token"] = _f32(1.0 if whole_common else 0.0)
    feat_map["trailing_random_len"] = _f32(
        float(
            compute_trailing_random_len(
                raw,
                feat_map.get("has_dob_pattern", 0.0),
                int(feat_map.get("trailing_digit_len", 0.0)),
            )
        )
    )

    rule_cap_index = 3
    rule_reasons: list[dict[str, str]] = []
    token_cache: dict[int, set[str]] = {4: tokens4}

    for rule in rules:
        if not rule or rule.get("enabled") is False:
            continue
        min_len = max(4, int(rule.get("min_token_length") or 4))
        if min_len not in token_cache:
            token_cache[min_len] = extract_whole_tokens(raw, min_len)
        whole_tokens = token_cache[min_len]
        rtype = str(rule.get("pattern_type") or "")
        allow_phonetic = bool(rule.get("allow_phonetic_fallback"))
        phonetic_ok = (
            allow_phonetic
            and feat_map["alpha_segment_count"] == _f32(1.0)
            and feat_map["is_multiword_passphrase"] == _f32(0.0)
            and feat_map["indic_trigram_max_window_llr"] >= _f32(0.6)
            and feat_map["pronounceability_cv_ratio"] >= _f32(0.5)
        )

        matched = False
        if rtype == "lexicon_plus_year":
            has_tok = any(len(t) >= min_len and t in lex_sets["union"] for t in whole_tokens)
            matched = (has_tok or phonetic_ok) and (
                feat_map["has_year_anywhere"] == _f32(1.0) or bool(_YEAR_RE.search(raw))
            )
        elif rtype == "lexicon_plus_suffix":
            has_tok = any(len(t) >= min_len and t in lex_sets["union"] for t in whole_tokens)
            matched = (has_tok or phonetic_ok) and feat_map["norm_word_plus_suffix"] == _f32(1.0)
        elif rtype == "pure_alpha_cap":
            matched = feat_map["is_alpha_only"] == _f32(1.0)
        elif rtype == "dob_pattern":
            matched = feat_map["has_dob_pattern"] == _f32(1.0)
        elif rtype == "repeated_chunk":
            matched = (
                feat_map["max_chunk_repeat"] >= _f32(4.0)
                or feat_map["max_repeat_run"] >= _f32(3.0)
                or (feat_map["trailing_digit_len"] >= _f32(3.0) and feat_map["digit_unique_ratio"] <= _f32(0.5))
                or feat_map["longest_sequence_run"] >= _f32(4.0)
            )
        elif rtype == "keyboard_walk":
            matched = feat_map["longest_keyboard_walk"] >= _f32(4.0)
        elif rtype == "repeat_sequence":
            matched = (
                feat_map["max_repeat_run"] >= _f32(4.0)
                or feat_map["longest_sequence_run"] >= _f32(4.0)
            )
        elif rtype == "word_plus_suffix":
            matched = (
                feat_map["norm_word_plus_suffix"] == _f32(1.0)
                or feat_map["word_plus_suffix"] == _f32(1.0)
            )
        elif rtype == "common_token":
            matched = any(len(t) >= min_len and t in lex_sets["common"] for t in whole_tokens)
        elif rtype == "feature_regex_cap":
            regex_str = rule.get("regex")
            if isinstance(regex_str, str) and regex_str:
                matched = bool(re.fullmatch(regex_str, raw))
            else:
                matched = True

        if matched and _check_conditions(rule.get("conditions"), feat_map):
            cap_idx = _resolve_cap_index(rule)
            if cap_idx < rule_cap_index:
                rule_cap_index = cap_idx
            rule_reasons.append(
                {
                    "source": "rule",
                    "text": str(
                        rule.get("description")
                        or f"Matched deterministic rule {rule.get('id') or rtype or 'unknown'}."
                    ),
                }
            )

    return {
        "ruleCapIndex": rule_cap_index,
        "ruleCap": TIERS[rule_cap_index],
        "ruleReasons": rule_reasons,
    }


def _argmax_lowest(probs: list[float]) -> int:
    best_i = 0
    best_p = probs[0]
    for i in range(1, len(probs)):
        if probs[i] > best_p:
            best_p = probs[i]
            best_i = i
    return best_i


def _prepare_lexicon_for_features(lexicon_json: dict[str, Any]) -> dict[str, Any]:
    indic_set: set[str] = set()
    categories = lexicon_json.get("categories")
    if isinstance(categories, dict):
        for token_list in categories.values():
            indic_set.update(features._clean_token_list(token_list))
    common_set = features._clean_token_list(lexicon_json.get("common_tokens"))
    return {
        "indic": indic_set,
        "common": common_set,
        "indic_max": features._max_token_len(indic_set),
        "common_max": features._max_token_len(common_set),
    }


def analyze_password(
    password: str,
    model_dict: dict[str, Any],
    rules_json: dict[str, Any],
    lexicon_json: dict[str, Any],
    prepared_lex: dict[str, Any] | None = None,
    prepared_dict_ranks: dict[str, Any] | None = None,
    prepared_indic_trigrams: dict[str, Any] | None = None,
    prepared_lex_sets: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Run full Python hybrid inference mirroring extension/lib/analyze.js."""
    lex = (
        prepared_lex
        if prepared_lex is not None
        else _prepare_lexicon_for_features(lexicon_json)
    )
    dr = prepared_dict_ranks if prepared_dict_ranks is not None else features.load_dict_ranks()
    tg = prepared_indic_trigrams if prepared_indic_trigrams is not None else features.load_indic_trigrams()

    fv = features.extract(password, lexicon=lex, dict_ranks=dr, indic_trigrams=tg)
    probs = export_model.predict_proba_from_exported(model_dict, fv)
    ml_idx = _argmax_lowest(probs)
    ml_tier = TIERS[ml_idx]

    rule_res = evaluate_rules(
        password,
        rules_json,
        lexicon_json,
        fv,
        prepared_lex_sets=prepared_lex_sets,
    )
    final_idx = min(ml_idx, int(rule_res["ruleCapIndex"]))
    final_tier = TIERS[final_idx]
    downgraded = final_idx < ml_idx

    return {
        "tier": final_tier,
        "tierIndex": final_idx,
        "mlTier": ml_tier,
        "mlTierIndex": ml_idx,
        "band": BANDS[final_tier],
        "confidence": None if downgraded else probs[ml_idx],
        "probabilities": probs,
        "ruleCapIndex": rule_res["ruleCapIndex"],
        "ruleCap": rule_res["ruleCap"],
        "ruleReasons": rule_res["ruleReasons"],
        "features": fv,
    }


def load_hybrid_assets(
    model_path: Path = DEFAULT_MODEL_PATH,
    rules_path: Path = DEFAULT_RULES_PATH,
    lexicon_path: Path = features._DEFAULT_LEXICON_PATH,
) -> dict[str, Any]:
    model_dict = json.loads(model_path.read_text(encoding="utf-8"))
    rules_json = json.loads(rules_path.read_text(encoding="utf-8"))
    lexicon_json = json.loads(lexicon_path.read_text(encoding="utf-8"))
    return {
        "model_dict": model_dict,
        "rules_json": rules_json,
        "lexicon_json": lexicon_json,
        "prepared_lex": _prepare_lexicon_for_features(lexicon_json),
        "prepared_dict_ranks": features.load_dict_ranks(),
        "prepared_indic_trigrams": features.load_indic_trigrams(),
        "prepared_lex_sets": prepare_lexicon_sets(lexicon_json),
    }


if __name__ == "__main__":
    pw_arg = sys.argv[1] if len(sys.argv) > 1 else "Rohit@2010"
    assets = load_hybrid_assets()
    res = analyze_password(
        pw_arg,
        assets["model_dict"],
        assets["rules_json"],
        assets["lexicon_json"],
        prepared_lex=assets["prepared_lex"],
        prepared_dict_ranks=assets["prepared_dict_ranks"],
        prepared_indic_trigrams=assets["prepared_indic_trigrams"],
        prepared_lex_sets=assets["prepared_lex_sets"],
    )
    print(
        json.dumps(
            {
                "tier": res["tier"],
                "mlTier": res["mlTier"],
                "band": res["band"],
                "confidence": res["confidence"],
                "ruleCapIndex": res["ruleCapIndex"],
                "ruleReasons": res["ruleReasons"],
            },
            indent=2,
        )
    )
