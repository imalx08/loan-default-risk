
"""Train the default-risk model: python train.py accepted.csv[.gz]"""

import sys
import json
import joblib
import hashlib
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss


RAW = [
    "loan_amnt", "annual_inc", "dti", "fico_range_low",
    "revol_util", "revol_bal", "inq_last_6mths",
    "delinq_2yrs", "open_acc", "total_acc", "pub_rec", "mort_acc"
]

NUM = RAW + ["credit_years", "loan_to_income"]

CAT = ["term", "emp_length", "home_ownership", "purpose"]

BAD = ["Charged Off", "Default"]
GOOD = ["Fully Paid"]

SPLIT_PERCENTAGES = {
    "training": 60,
    "model_selection": 10,
    "calibration": 10,
    "testing": 20
}


def sha256_file(path):
    """Return the SHA-256 fingerprint of a dataset file."""
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load(path):
    cols = set(
        RAW + CAT + [
            "loan_status",
            "issue_d",
            "earliest_cr_line"
        ]
    )

    parts = []
    end = pd.NaT

    for c in pd.read_csv(
        path,
        usecols=lambda x: x in cols,
        chunksize=200_000,
        low_memory=False
    ):
        missing = cols - set(c.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        c["date"] = pd.to_datetime(
            c.issue_d,
            format="%b-%Y",
            errors="coerce"
        )

        end = (
            c.date.max()
            if pd.isna(end)
            else max(end, c.date.max())
        )

        parts.append(
            c[c.loan_status.isin(BAD + GOOD)]
        )

    d = pd.concat(parts, ignore_index=True)
    d = d.dropna(subset=["date"])

    months = pd.to_numeric(
        d.term.astype(str).str.extract(r"(\d+)")[0],
        errors="coerce"
    )

    age = (
        (end.year - d.date.dt.year) * 12
        + end.month - d.date.dt.month
    )

    d = d[age >= months].copy()

    for c in RAW:
        d[c] = pd.to_numeric(
            d[c].astype(str).str.rstrip("%"),
            errors="coerce"
        )

    d.loc[d.annual_inc < 0, "annual_inc"] = np.nan

    d.loc[
        (d.dti < 0) | (d.dti > 100),
        "dti"
    ] = np.nan

    first = pd.to_datetime(
        d.earliest_cr_line,
        format="%b-%Y",
        errors="coerce"
    )

    d["credit_years"] = (
        d.date - first
    ).dt.days / 365.25

    d["loan_to_income"] = (
        d.loan_amnt /
        d.annual_inc.where(d.annual_inc > 0)
    )

    for c in CAT:
        d[c] = (
            d[c]
            .astype("string")
            .str.strip()
            .fillna("missing")
            .astype(object)
        )

    d["y"] = d.loan_status.isin(BAD).astype(int)

    return d


def split(d):
    """
    Chronological split:
    60% training, 10% model selection,
    10% calibration, 20% final testing.

    Entire issue months stay together.
    """

    n = d.date.value_counts().sort_index()

    mid = d.date.map(
        (n.cumsum() - n / 2) / len(d)
    )

    train = d[mid <= 0.60]

    selection = d[
        (mid > 0.60) & (mid <= 0.70)
    ]

    calibration = d[
        (mid > 0.70) & (mid <= 0.80)
    ]

    test = d[mid > 0.80]

    splits = [
        train,
        selection,
        calibration,
        test
    ]

    for name, s in zip(
        ["training", "selection", "calibration", "test"],
        splits
    ):
        if len(s) == 0 or s.y.nunique() < 2:
            raise ValueError(
                f"The {name} period needs loans of both outcomes. "
                "Use a larger dataset."
            )

    return tuple(splits)


def models():
    def prep():
        return ColumnTransformer([
            (
                "n",
                make_pipeline(
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True
                    ),
                    StandardScaler()
                ),
                NUM
            ),
            (
                "c",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CAT
            )
        ])

    return {
        "logistic": make_pipeline(
            prep(),
            LogisticRegression(max_iter=2000)
        ),

        "boosted": make_pipeline(
            prep(),
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                min_samples_leaf=100,
                early_stopping=False,
                random_state=0
            )
        )
    }


def score(m, s):
    p = m.predict_proba(
        s[NUM + CAT]
    )[:, 1]

    return {
        "auc": round(
            float(roc_auc_score(s.y, p)), 4
        ),

        "brier": round(
            float(brier_score_loss(s.y, p)), 4
        ),

        "predicted_rate": round(
            float(p.mean()), 4
        ),

        "actual_rate": round(
            float(s.y.mean()), 4
        )
    }


def train(path, out="model.joblib"):
    dataset_hash = sha256_file(path)

    train_data, selection_data, calibration_data, test_data = split(
        load(path)
    )

    fitted = {
        name: model.fit(
            train_data[NUM + CAT],
            train_data.y
        )
        for name, model in models().items()
    }

    selection_scores = {
        name: score(model, selection_data)
        for name, model in fitted.items()
    }

    best = min(
        selection_scores,
        key=lambda name: selection_scores[name]["brier"]
    )

    final = CalibratedClassifierCV(
        FrozenEstimator(fitted[best]),
        method="sigmoid"
    ).fit(
        calibration_data[NUM + CAT],
        calibration_data.y
    )

    base = float(
        brier_score_loss(
            test_data.y,
            np.full(
                len(test_data),
                train_data.y.mean()
            )
        )
    )

    report = {
        "chosen": best,
        "validation": selection_scores,
        "test_before_correction": score(
            fitted[best],
            test_data
        ),
        "test": score(final, test_data),
        "test_brier_if_guessing_average": round(base, 4),
        "rows": [
            len(train_data),
            len(selection_data),
            len(calibration_data),
            len(test_data)
        ],
        "split_percentages": SPLIT_PERCENTAGES
    }

    p = final.predict_proba(
        test_data[NUM + CAT]
    )[:, 1]

    t10 = pd.DataFrame({
        "p": p,
        "y": test_data.y.to_numpy()
    })

    t10["g"] = pd.qcut(
        t10.p.rank(method="first"),
        10,
        labels=False
    )

    report["risk_tenths"] = [
        {
            "predicted": round(float(x.p.mean()), 4),
            "actual": round(float(x.y.mean()), 4)
        }
        for _, x in t10.groupby("g")
    ]

    g = test_data.assign(p=p).groupby("home_ownership")

    report["by_home_ownership"] = {
        str(k): {
            "loans": len(x),
            "predicted": round(float(x.p.mean()), 4),
            "actual": round(float(x.y.mean()), 4)
        }
        for k, x in g
        if len(x) >= 100
    }

    typical = {
        c: float(train_data[c].median())
        for c in NUM
    }

    typical.update({
        c: train_data[c].mode().iloc[0]
        for c in CAT
    })

    ranges = {
        c: (
            float(train_data[c].quantile(0.005)),
            float(train_data[c].quantile(0.995))
        )
        for c in NUM
    }

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_hash,
        "dataset_filename": str(path),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "features": NUM + CAT,
        "split_percentages": SPLIT_PERCENTAGES,
        "random_state": 0
    }

    joblib.dump({
        "ranges": ranges,
        "model": final,
        "features": NUM + CAT,
        "typical": typical,
        "report": report,
        "metadata": metadata
    }, out)

    report["metadata"] = metadata

    return report


if __name__ == "__main__":
    print(
        json.dumps(
            train(sys.argv[1]),
            indent=2
        )
    )

