
import numpy as np
import pandas as pd
import pytest
import joblib
import train as t


def fake(n=4000):
    """Synthetic rows for testing only. Never report these as real results."""
    r = np.random.default_rng(1)

    fico = r.integers(660, 820, n)

    bad = r.random(n) < np.clip(
        0.5 - (fico - 660) / 400,
        0.05,
        0.6
    )

    months = pd.date_range(
        "2014-01-01",
        periods=20,
        freq="MS"
    ).strftime("%b-%Y").to_numpy()

    return pd.DataFrame({
        "loan_amnt": r.integers(1000, 40000, n),
        "annual_inc": r.integers(20000, 200000, n),
        "dti": r.uniform(0, 40, n),
        "fico_range_low": fico,
        "revol_util": r.uniform(0, 100, n),
        "term": r.choice([" 36 months", " 60 months"], n),
        "emp_length": r.choice(
            ["1 year", "10+ years", None],
            n
        ),
        "home_ownership": r.choice(["RENT", "OWN"], n),
        "purpose": r.choice(["car", "other"], n),
        "loan_status": np.where(
            bad,
            "Charged Off",
            "Fully Paid"
        ),
        "issue_d": r.choice(months, n),
        "total_pymnt": bad * 1.0,
        "earliest_cr_line": r.choice(
            ["Jan-2000", "Jun-2008", None],
            n
        ),
        **{
            c: r.integers(0, 20, n)
            for c in [
                "revol_bal",
                "inq_last_6mths",
                "delinq_2yrs",
                "open_acc",
                "total_acc",
                "pub_rec",
                "mort_acc"
            ]
        }
    })


@pytest.fixture
def csv(tmp_path):
    d = fake()

    d.loc[:50, "loan_status"] = "Current"
    d.loc[60, "dti"] = -1

    # Sets the file's end date; this loan is unfinished.
    d.loc[0, "issue_d"] = "Dec-2023"

    p = tmp_path / "x.csv.gz"
    d.to_csv(p, index=False)

    return p


def test_cleaning(csv):
    d = t.load(csv)

    assert len(d) == 3949
    assert "total_pymnt" not in d
    assert not (d.dti < 0).any()


def test_no_time_overlap(csv):
    train, selection, calibration, test = t.split(
        t.load(csv)
    )

    assert train.date.max() < selection.date.min()
    assert selection.date.max() < calibration.date.min()
    assert calibration.date.max() < test.date.min()

    for part in [train, selection, calibration, test]:
        assert len(part) > 0
        assert part.y.nunique() == 2


def test_train_and_reload(csv, tmp_path):
    output = tmp_path / "m.joblib"

    report = t.train(csv, output)

    assert report["test"]["auc"] > 0.55

    assert report["split_percentages"] == {
        "training": 60,
        "model_selection": 10,
        "calibration": 10,
        "testing": 20
    }

    assert len(report["rows"]) == 4
    assert report["chosen"] in ["logistic", "boosted"]

    model_data = joblib.load(output)

    # Verify training metadata exists in the saved model.
    metadata = model_data["metadata"]

    assert metadata["dataset_sha256"] == t.sha256_file(csv)
    assert metadata["dataset_filename"] == str(csv)

    assert metadata["python_version"]
    assert metadata["pandas_version"] == pd.__version__
    assert metadata["numpy_version"] == np.__version__

    assert metadata["scikit_learn_version"]
    assert metadata["random_state"] == 0

    assert metadata["features"] == model_data["features"]

    assert metadata["split_percentages"] == {
        "training": 60,
        "model_selection": 10,
        "calibration": 10,
        "testing": 20
    }

    # UTC timestamps should include an explicit timezone.
    assert metadata["created_at_utc"].endswith("+00:00")

    # Verify metadata is also returned in the training report.
    assert report["metadata"] == metadata

    row = (
        t.load(csv)
        .head(1)[model_data["features"]]
        .assign(purpose="never seen")
    )

    probability = model_data["model"].predict_proba(row)[0, 1]

    assert 0 <= probability <= 1


def test_missing_column(tmp_path):
    p = tmp_path / "y.csv"

    fake(50).drop(columns="dti").to_csv(
        p,
        index=False
    )

    with pytest.raises(ValueError, match="dti"):
        t.load(p)


def test_unmatured_and_percent(tmp_path):
    d = fake(3)

    d["issue_d"] = [
        "Jan-2014",
        "Jan-2018",
        "Dec-2018"
    ]

    d["term"] = " 36 months"
    d["revol_util"] = "45%"

    d["loan_status"] = [
        "Fully Paid",
        "Charged Off",
        "Current"
    ]

    p = tmp_path / "z.csv"
    d.to_csv(p, index=False)

    out = t.load(p)

    assert len(out) == 1
    assert out.revol_util.iloc[0] == 45
