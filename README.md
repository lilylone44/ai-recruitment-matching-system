# AI-Based HR Recruitment System — synthetic research prototype

An educational NLP retrieval experiment derived from the March–May 2026 CSCI 262 Software Project Management team charter. The original charter proposed résumé matching, explainability, fairness monitoring, and performance evaluation. This repository implements a small **synthetic-only** text matching experiment; it does not implement a production HR platform or make employment decisions.

## Quick start

Python 3.10+ recommended. From the project root:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_demo.py
python -m pytest -q
```

Open `outputs/dashboard.html` in a browser (no server or internet required). Select a fictional job and compare the two ranking methods. Expand a profile to inspect the score components. A pre-generated dashboard is included, so Python is not needed just to view it.

## Methods

- **Dataset:** 27 manually authored fictional profiles, 3 job templates, 81 job–profile pairs. Each pair has an author-assigned relevance label: 0 = unrelated; 1 = adjacent or insufficient evidence; 2 = plausible; 3 = strong evidence. Labels are excluded from ranking inputs.
- **Baseline:** unigram/bigram TF-IDF, sublinear term frequency, English stop-word removal, and cosine similarity. TF-IDF is fitted on the synthetic corpus and each query; this is a retrieval experiment, not supervised training or an independent generalization test.
- **Hybrid:** 0.60 × required skill mention coverage + 0.15 × preferred skill mention coverage + 0.25 × cosine similarity. A small manually authored alias dictionary handles variants such as PostgreSQL/SQL and ReactJS/React. Scores are not probabilities.
- **Explanations:** matched and unmatched required skill mentions, matched preferred mentions, and the individual score components. Mention detection is not evidence of verified proficiency.
- **Evaluation:** nDCG@5 (graded relevance), precision@5, mean average precision (MAP, average precision averaged over the three jobs), and illustrative binary metrics at score 0.5, using relevance ≥2 as positive. The same fixed threshold is applied to both methods, although their score scales are not calibrated or directly comparable.

## Results

Macro averages across three job templates, rounded from `outputs/evaluation.json`:

| Metric | TF-IDF | Hybrid |
| --- | ---: | ---: |
| nDCG@5 | 0.969 | 0.963 |
| Precision@5 | 100.0% | 93.3% |
| Mean average precision (MAP) | 93.6% | 94.4% |
| Accuracy at 0.5 | 71.6% | 90.1% |
| Precision at 0.5 | 0.0% | 90.5% |
| Recall at 0.5 | 0.0% | 78.6% |

The baseline never crosses 0.5, so its threshold-based accuracy simply reflects the proportion of negative labels. This does **not** establish that the hybrid is a superior model: TF-IDF slightly outperforms it at the top of the ranking, while the hybrid slightly improves average precision and gives more transparent explanations. The illustrative threshold accuracy is not a validated recruitment accuracy measurement.

Five automated tests pass (alias handling, score ordering and bounds, metadata invariance, invalid weights, evaluation shape). The metadata-invariance check verifies that adding unused fictional fields does not change scores; it does not demonstrate demographic fairness.

## Failure cases and limitations

- Profile C25 lists many keywords but no completed technical projects. The hybrid method may overrate it; skill mentions do not distinguish demonstrated experience from aspiration or negation.
- The same authors created synthetic profiles, relevance labels and skill dictionary, so the benchmark is small, subjective and potentially optimistic. No independent holdout set, external annotators or real-world validation.
- TF-IDF is sensitive to phrasing and corpus composition. The hybrid uses fixed, heuristic weights, not learned model parameters.
- Names and sensitive attributes are not collected. This does not eliminate proxies in free text or prove fairness. Real-world recruitment would require independent validation, meaningful human oversight, privacy/security review, legal compliance and comprehensive fairness evaluation. Do not use this prototype with real applicants.
- The original charter's proposed 80% matching accuracy and 50% screening-time reduction are goals, not verified results. No human screening-time study, production deployment, security audit or real budget expenditure was performed.

## Repository structure

```text
ai-recruitment-matching-system/
├── data/                 # Fictional profiles, labels and job templates
├── src/matcher.py        # TF-IDF, cosine similarity and skill coverage
├── src/dashboard_template.html
├── tests/test_matcher.py
├── outputs/              # Generated HTML, metrics, rankings, report JSON
├── run_demo.py           # Evaluation and dashboard generator
├── requirements.txt
├── TECHNICAL_REPORT.md
└── README.md
```

## Background and my role

This project grew out of a six-member team project for CSCI 262 Software Project Management at Nazarbayev University (March–May 2026). The team wrote a project charter for an AI-based recruitment system covering résumé matching, explainability, fairness monitoring and evaluation.

The team work covered the project management side: scope, planning, roles and the charter. After the course I developed the technical prototype in this repository on my own: the synthetic dataset, the TF-IDF baseline, the hybrid skill-matching method, the evaluation, the tests and the dashboard.

Parts of the code were written with AI assistance. I ran the experiment, checked the metrics against `outputs/evaluation.json` and the tests, and wrote up the results and limitations above.
