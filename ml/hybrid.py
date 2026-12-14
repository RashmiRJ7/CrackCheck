"""Deterministic rule evaluator (shared/rules.json) and downgrade-only hybrid logic: final_tier = min(ML_tier, rule_cap).

Owner: Member 3
Inputs: password, ML prediction, shared/rules.json, shared/lexicon.json | Outputs: hybrid tier, cap, rule reasons
Docs: docs/08-contracts.md (Sections 1, 4), docs/06-decisions.md (D10)
"""
