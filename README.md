# Loan Default Risk Prediction

> 🚧 **Work in progress.** A learning project, not for real lending decisions.

Estimates the chance that a loan will not be repaid, using information known when the borrower applies.

## Features
- Risk estimate with the main factors behind it
- What-if sliders, example profiles and scenario comparison
- Repayment and expected loss calculator
- CSV scoring for up to 200 applicants
- Loan offer warning-sign checker
- Estimate history, accuracy chart and model summary

## Results (newest loans)
| Measure | Score |
|---|---|
| AUC | 0.675 |
| Brier score | 0.1195 (guessing the average: 0.1256) |
| Predicted / actual default rate | 14.6% / 14.7% |

Performance is modest.

## Run it
Download the accepted loans file from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) into the project folder, then:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/test_train.py tests/test_app.py
python train.py accepted_2007_to_2018Q4.csv
uvicorn app:app
```

Open http://127.0.0.1:8000

## Planned
- Better model accuracy
- Fairness review and drift monitoring
- Logins and online hosting

## Limitations
US loans and approved borrowers only. The app runs locally and has no logins. Only load model files you created yourself.
