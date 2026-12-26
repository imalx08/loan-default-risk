# loan-default-risk
🚧 Work in progress: predicting loan default risk from LendingClub data using Python and scikit-learn. Data pipeline and baseline model done; API and dashboard planned.
# Loan Default Risk Prediction

> 🚧 **Work in progress.** This is an early-stage learning project, not ready for real lending decisions.

Estimates the chance that a loan will not be repaid, using information known when the borrower applies.

## Done so far
- Cleaning of LendingClub accepted loan data (2007–2018)
- Time-based split: older loans for training, newer loans for testing
- Logistic regression and boosted tree models
- Automated tests

## Current results (newest loans, boosted model)
| Measure | Score |
|---|---|
| AUC | 0.654 |
| Brier score | 0.1211 (guessing the average: 0.1256) |
| Predicted / actual default rate | 13.6% / 14.7% |

Performance is modest and still being improved.

## Planned
- Better features and probability calibration
- Explanations for each prediction and fairness checks
- Backend API and web dashboard
- Rule-based loan app scam checker

## Run it
Download the accepted loans file from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) into the project folder, then:

```
pip install -r requirements.txt
python -m pytest
python train.py accepted_2007_to_2018Q4.csv
```

## Limitations
The data covers US borrowers and approved loans only, so results may not apply elsewhere. Model files are not included; only load ones you created yourself.
