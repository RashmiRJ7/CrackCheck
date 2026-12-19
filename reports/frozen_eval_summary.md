# CrackCheck Phase 7 — Frozen Test Evaluation Summary

**Model:** `shared/model.json` (`sha256: 619460f58d9d...`)  
**Rules:** `shared/rules.json` (`sha256: 092fe5af9677...`)  

> **Disclosure (D5 & D1/A1):** Ground-truth labels combine `zxcvbn(..., user_inputs=lexicon_full)` with Amendment A1 weak-pattern caps. On General splits, make NO UOR-win claim vs plain `zxcvbn`; compare agreement/macro-F1 only.

## Cross-Split Comparison (Rule-Based vs Plain zxcvbn vs ML-Only vs Hybrid)

| Split | n | System | Macro-F1 | Accuracy | UOR (Weak→S/VS) | OCR (S/VS→Weak) | OverEst | UnderEst |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_general` | 12,088 | Rule-Based | 0.5308 | 60.30% | 18.99% | 6.24% | 14.57% | 25.13% |
| `test_general` | 12,088 | Plain zxcvbn | 0.8175 | 83.19% | 27.39% | 0.00% | 16.81% | 0.00% |
| `test_general` | 12,088 | ML-Only | 0.9355 | 95.31% | 0.67% | 1.74% | 2.60% | 2.09% |
| `test_general` | 12,088 | **Hybrid** | 0.9300 | 94.93% | 0.51% | 1.92% | 2.54% | 2.53% |
| `test_freq_weak` | 2,000 | Rule-Based | — | 96.95% | 0.15% | — | 3.05% | 0.00% |
| `test_freq_weak` | 2,000 | Plain zxcvbn | — | 100.00% | 0.00% | — | 0.00% | 0.00% |
| `test_freq_weak` | 2,000 | ML-Only | — | 99.15% | 0.35% | — | 0.85% | 0.00% |
| `test_freq_weak` | 2,000 | **Hybrid** | — | 99.15% | 0.35% | — | 0.85% | 0.00% |
| `test_indic_seen` | 3,000 | Rule-Based | 0.3396 | 38.63% | 62.27% | 0.73% | 46.37% | 15.00% |
| `test_indic_seen` | 3,000 | Plain zxcvbn | 0.2712 | 35.73% | 75.60% | 0.00% | 64.27% | 0.00% |
| `test_indic_seen` | 3,000 | ML-Only | 0.8869 | 89.00% | 1.07% | 1.40% | 5.60% | 5.40% |
| `test_indic_seen` | 3,000 | **Hybrid** | 0.8801 | 88.40% | 0.80% | 1.93% | 5.40% | 6.20% |
| `test_indic_heldout` | 3,000 | Rule-Based | 0.3221 | 35.87% | 63.87% | 0.80% | 46.97% | 17.17% |
| `test_indic_heldout` | 3,000 | Plain zxcvbn | 0.2358 | 32.87% | 77.73% | 0.00% | 67.13% | 0.00% |
| `test_indic_heldout` | 3,000 | ML-Only | 0.8240 | 83.23% | 5.47% | 1.13% | 13.67% | 3.10% |
| `test_indic_heldout` | 3,000 | **Hybrid** | 0.8249 | 83.40% | 4.80% | 1.20% | 13.27% | 3.33% |
| `test_general_v2` | 18,725 | Rule-Based | 0.5088 | 58.63% | 34.09% | 8.18% | 17.29% | 24.07% |
| `test_general_v2` | 18,725 | Plain zxcvbn | 0.7964 | 81.40% | 39.38% | 0.00% | 18.60% | 0.00% |
| `test_general_v2` | 18,725 | ML-Only | 0.9284 | 94.46% | 0.72% | 3.18% | 2.77% | 2.78% |
| `test_general_v2` | 18,725 | **Hybrid** | 0.9221 | 94.01% | 0.64% | 3.47% | 2.67% | 3.32% |
| `test_indic_heldout_v2` | 3,000 | Rule-Based | 0.3235 | 36.30% | 67.20% | 1.13% | 46.80% | 16.90% |
| `test_indic_heldout_v2` | 3,000 | Plain zxcvbn | 0.2491 | 33.77% | 78.40% | 0.00% | 66.23% | 0.00% |
| `test_indic_heldout_v2` | 3,000 | ML-Only | 0.8197 | 82.80% | 5.07% | 1.47% | 13.87% | 3.33% |
| `test_indic_heldout_v2` | 3,000 | **Hybrid** | 0.8201 | 82.90% | 4.53% | 1.53% | 13.50% | 3.60% |
| `test_indic_heldout_v3` | 3,000 | Rule-Based | 0.3073 | 34.57% | 66.93% | 0.80% | 47.20% | 18.23% |
| `test_indic_heldout_v3` | 3,000 | Plain zxcvbn | 0.2350 | 32.87% | 79.60% | 0.00% | 67.13% | 0.00% |
| `test_indic_heldout_v3` | 3,000 | ML-Only | 0.8245 | 83.23% | 5.33% | 1.40% | 13.73% | 3.03% |
| `test_indic_heldout_v3` | 3,000 | **Hybrid** | 0.8238 | 83.27% | 4.53% | 1.67% | 13.40% | 3.33% |

## D4 & Multi-Word Passphrase Rule-Downgrade Audit

- **Sanity Benchmark Protected Strong/Very Strong (`n=42`):** rule downgrades = `[]`, Hybrid OCR (`Strong/VS -> Weak`) = `0.00%`.
- **Frozen Indic `word_long_random_suffix` + `multiword_passphrase` (`n=1353`):** rule downgrades = `0`, Hybrid OCR = `0.00%` (ML-Only OCR = `0.00%`).

