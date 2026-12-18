# CrackCheck Phase 7 — Frozen Test Evaluation Summary

**Model:** `shared/model.json` (`sha256: 9cf37ab8fddb...`)  
**Rules:** `shared/rules.json` (`sha256: 8e111f1c5a8b...`)  

> **Disclosure (D5 & D1/A1):** Ground-truth labels combine `zxcvbn(..., user_inputs=lexicon_full)` with Amendment A1 weak-pattern caps. On General splits, make NO UOR-win claim vs plain `zxcvbn`; compare agreement/macro-F1 only.

## Cross-Split Comparison (Rule-Based vs Plain zxcvbn vs ML-Only vs Hybrid)

| Split | n | System | Macro-F1 | Accuracy | UOR (Weak→S/VS) | OCR (S/VS→Weak) | OverEst | UnderEst |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_general` | 12,088 | Rule-Based | 0.5308 | 60.30% | 18.99% | 6.24% | 14.57% | 25.13% |
| `test_general` | 12,088 | Plain zxcvbn | 0.8175 | 83.19% | 27.39% | 0.00% | 16.81% | 0.00% |
| `test_general` | 12,088 | ML-Only | 0.9433 | 95.91% | 0.73% | 0.93% | 2.52% | 1.56% |
| `test_general` | 12,088 | **Hybrid** | 0.9396 | 95.66% | 0.62% | 1.03% | 2.44% | 1.90% |
| `test_freq_weak` | 2,000 | Rule-Based | — | 96.95% | 0.15% | — | 3.05% | 0.00% |
| `test_freq_weak` | 2,000 | Plain zxcvbn | — | 100.00% | 0.00% | — | 0.00% | 0.00% |
| `test_freq_weak` | 2,000 | ML-Only | — | 99.10% | 0.30% | — | 0.90% | 0.00% |
| `test_freq_weak` | 2,000 | **Hybrid** | — | 99.10% | 0.30% | — | 0.90% | 0.00% |
| `test_indic_seen` | 3,000 | Rule-Based | 0.3396 | 38.63% | 62.27% | 0.73% | 46.37% | 15.00% |
| `test_indic_seen` | 3,000 | Plain zxcvbn | 0.2712 | 35.73% | 75.60% | 0.00% | 64.27% | 0.00% |
| `test_indic_seen` | 3,000 | ML-Only | 0.8772 | 88.00% | 1.33% | 5.00% | 6.57% | 5.43% |
| `test_indic_seen` | 3,000 | **Hybrid** | 0.8724 | 87.63% | 1.07% | 5.20% | 6.10% | 6.27% |
| `test_indic_heldout` | 3,000 | Rule-Based | 0.3221 | 35.87% | 63.87% | 0.80% | 46.97% | 17.17% |
| `test_indic_heldout` | 3,000 | Plain zxcvbn | 0.2358 | 32.87% | 77.73% | 0.00% | 67.13% | 0.00% |
| `test_indic_heldout` | 3,000 | ML-Only | 0.7547 | 77.23% | 11.73% | 1.53% | 20.90% | 1.87% |
| `test_indic_heldout` | 3,000 | **Hybrid** | 0.7534 | 77.30% | 10.67% | 1.53% | 20.50% | 2.20% |
| `test_general_v2` | 18,725 | Rule-Based | 0.5088 | 58.63% | 34.09% | 8.18% | 17.29% | 24.07% |
| `test_general_v2` | 18,725 | Plain zxcvbn | 0.7964 | 81.40% | 39.38% | 0.00% | 18.60% | 0.00% |
| `test_general_v2` | 18,725 | ML-Only | 0.9324 | 94.75% | 1.26% | 2.38% | 2.86% | 2.39% |
| `test_general_v2` | 18,725 | **Hybrid** | 0.9274 | 94.40% | 1.11% | 2.55% | 2.74% | 2.86% |
| `test_indic_heldout_v2` | 3,000 | Rule-Based | 0.3235 | 36.30% | 67.20% | 1.13% | 46.80% | 16.90% |
| `test_indic_heldout_v2` | 3,000 | Plain zxcvbn | 0.2491 | 33.77% | 78.40% | 0.00% | 66.23% | 0.00% |
| `test_indic_heldout_v2` | 3,000 | ML-Only | 0.7564 | 77.27% | 11.33% | 1.53% | 21.00% | 1.73% |
| `test_indic_heldout_v2` | 3,000 | **Hybrid** | 0.7523 | 77.07% | 10.93% | 1.53% | 20.60% | 2.33% |
| `test_indic_heldout_v3` | 3,000 | Rule-Based | 0.3073 | 34.57% | 66.93% | 0.80% | 47.20% | 18.23% |
| `test_indic_heldout_v3` | 3,000 | Plain zxcvbn | 0.2350 | 32.87% | 79.60% | 0.00% | 67.13% | 0.00% |
| `test_indic_heldout_v3` | 3,000 | ML-Only | 0.7589 | 77.40% | 10.40% | 1.60% | 20.97% | 1.63% |
| `test_indic_heldout_v3` | 3,000 | **Hybrid** | 0.7569 | 77.43% | 9.60% | 1.60% | 20.57% | 2.00% |

## D4 & Multi-Word Passphrase Rule-Downgrade Audit

- **Sanity Benchmark Protected Strong/Very Strong (`n=42`):** rule downgrades = `[]`, Hybrid OCR (`Strong/VS -> Weak`) = `0.00%`.
- **Frozen Indic `word_long_random_suffix` + `multiword_passphrase` (`n=1353`):** rule downgrades = `0`, Hybrid OCR = `0.00%` (ML-Only OCR = `0.00%`).

