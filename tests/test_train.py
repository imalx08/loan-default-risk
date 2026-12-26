import numpy as np, pandas as pd, pytest, joblib, train as t

def fake(n=4000):
    """SYNTHETIC rows, only to test the code. Never report results from these."""
    r = np.random.default_rng(1)
    fico = r.integers(660, 820, n)
    bad = r.random(n) < np.clip(0.5 - (fico - 660) / 400, 0.05, 0.6)
    return pd.DataFrame({"loan_amnt": r.integers(1000, 40000, n), "annual_inc": r.integers(20000, 200000, n),
        "dti": r.uniform(0, 40, n), "fico_range_low": fico, "revol_util": r.uniform(0, 100, n),
        "term": r.choice([" 36 months", " 60 months"], n), "emp_length": r.choice(["1 year", "10+ years", None], n),
        "home_ownership": r.choice(["RENT", "OWN"], n), "purpose": r.choice(["car", "other"], n),
        "loan_status": np.where(bad, "Charged Off", "Fully Paid"),
        "issue_d": r.choice(["Jan-2014", "Jan-2015", "Jan-2016", "Jan-2017", "Jan-2018"], n),
        "total_pymnt": bad * 1.0,
        "earliest_cr_line": r.choice(["Jan-2000", "Jun-2008", None], n),
        **{c: r.integers(0, 20, n) for c in ["revol_bal", "inq_last_6mths", "delinq_2yrs", "open_acc",
                                             "total_acc", "pub_rec", "mort_acc"]}})

@pytest.fixture
def csv(tmp_path):
    d = fake(); d.loc[:50, "loan_status"] = "Current"; d.loc[60, "dti"] = -1
    d.loc[0, "issue_d"] = "Dec-2023"  # sets the file's end date; row 0 is unfinished
    p = tmp_path / "x.csv.gz"; d.to_csv(p, index=False); return p

def test_cleaning(csv):
    d = t.load(csv)
    assert len(d) == 3949 and "total_pymnt" not in d and not (d.dti < 0).any()

def test_no_time_overlap(csv):
    a, b, c = t.split(t.load(csv))
    assert a.date.max() < b.date.min() and b.date.max() < c.date.min()

def test_train_and_reload(csv, tmp_path):
    r = t.train(csv, tmp_path / "m.joblib")
    assert r["test"]["auc"] > 0.55  # smoke check on noisy synthetic data
    m = joblib.load(tmp_path / "m.joblib")
    row = t.load(csv).head(1)[m["features"]].assign(purpose="never seen")
    assert 0 <= m["model"].predict_proba(row)[0, 1] <= 1

def test_missing_column(tmp_path):
    p = tmp_path / "y.csv"; fake(50).drop(columns="dti").to_csv(p, index=False)
    with pytest.raises(ValueError, match="dti"): t.load(p)

def test_unmatured_and_percent(tmp_path):
    d = fake(3); d["issue_d"] = ["Jan-2014", "Jan-2018", "Dec-2018"]; d["term"] = " 36 months"
    d["revol_util"] = "45%"; d["loan_status"] = ["Fully Paid", "Charged Off", "Current"]
    p = tmp_path / "z.csv"; d.to_csv(p, index=False)
    out = t.load(p)
    assert len(out) == 1 and out.revol_util.iloc[0] == 45
