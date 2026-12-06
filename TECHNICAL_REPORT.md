# Technical report: AI-Based HR Recruitment System

## Research question
Can a transparent skill-coverage heuristic complement a TF-IDF baseline for matching fictional technical profiles to fictional job descriptions?

## Experimental setup
27 fictional profiles × 3 roles = 81 pairs. Labels from 0–3 were authored for this experiment and excluded from the ranker. Fixed weights and threshold; no tuning, split, independent evaluation or supervised training.

## Per-role results

| Role | Method | nDCG@5 | Precision@5 | Average precision | Accuracy at 0.5 |
|---|---|---:|---:|---:|---:|
| ML | tfidf | 0.987 | 100.0% | 92.1% | 74.1% |
| ML | hybrid | 0.903 | 80.0% | 92.4% | 92.6% |
| DA | tfidf | 0.986 | 100.0% | 88.5% | 63.0% |
| DA | hybrid | 0.991 | 100.0% | 93.3% | 81.5% |
| FE | tfidf | 0.936 | 100.0% | 100.0% | 77.8% |
| FE | hybrid | 0.995 | 100.0% | 97.6% | 96.3% |

## Error analysis
C25 is a keyword-stuffing stress case with relevance label 1 for every role. Its hybrid rank and scores:

| Role | Rank | Hybrid score | TF-IDF score |
|---|---:|---:|---:|
| ML | 5 | 0.638 | 0.152 |
| DA | 7 | 0.358 | 0.033 |
| FE | 6 | 0.622 | 0.089 |

This exposes a weakness of keyword-based skill coverage: listing skills is not the same as demonstrating them. A potential research extension is to annotate evidence-bearing phrases, distinguish negation and aspirations, and assess the change on a separately constructed synthetic benchmark.

## Interpretation
The baseline has higher macro nDCG@5 and precision@5; the hybrid has higher macro average precision and illustrative threshold accuracy. The fixed threshold is poorly suited to the baseline (no scores reach 0.5), so the accuracy contrast is not a fair proof of superiority.

## Responsible AI and scope
Metadata-invariance check passed for all three roles. This only checks that unused fictional fields are ignored. No fairness, compliance, or production performance claims are made. All data are synthetic and the demo is not for real hiring decisions. The charter’s timing and accuracy goals have not been validated in practice.

## Reproduction
Run `python run_demo.py`, then `python -m pytest -q`. Inspect `outputs/metrics.csv`, `outputs/rankings.csv`, and `outputs/dashboard.html`. Tested using Python and scikit-learn 1.8.0; five tests passed.
