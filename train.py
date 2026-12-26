"""Train the default-risk model: python train.py accepted.csv[.gz]"""
import sys, json, joblib, numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

# Only facts known at application time. grade and int_rate are left out:
# they are the lender's own risk verdict.
RAW = ["loan_amnt", "annual_inc", "dti", "fico_range_low", "revol_util", "revol_bal",
       "inq_last_6mths", "delinq_2yrs", "open_acc", "total_acc", "pub_rec", "mort_acc"]
NUM = RAW + ["credit_years", "loan_to_income"]
CAT = ["term", "emp_length", "home_ownership", "purpose"]
BAD, GOOD = ["Charged Off", "Default"], ["Fully Paid"]

def load(path):
    cols = set(RAW + CAT + ["loan_status", "issue_d", "earliest_cr_line"])
    parts, end = [], pd.NaT
    for c in pd.read_csv(path, usecols=lambda x: x in cols, chunksize=200_000, low_memory=False):
        missing = cols - set(c.columns)
        if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
        c["date"] = pd.to_datetime(c.issue_d, format="%b-%Y", errors="coerce")
        end = c.date.max() if pd.isna(end) else max(end, c.date.max())
        parts.append(c[c.loan_status.isin(BAD + GOOD)])
    d = pd.concat(parts, ignore_index=True)
    d = d.dropna(subset=["date"])
    # Keep only loans whose full term had passed by the newest month in the file.
    months = pd.to_numeric(d.term.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    age = (end.year - d.date.dt.year) * 12 + end.month - d.date.dt.month
    d = d[age >= months].copy()
    for c in RAW: d[c] = pd.to_numeric(d[c].astype(str).str.rstrip("%"), errors="coerce")
    d.loc[d.annual_inc < 0, "annual_inc"] = np.nan
    d.loc[(d.dti < 0) | (d.dti > 100), "dti"] = np.nan
    first = pd.to_datetime(d.earliest_cr_line, format="%b-%Y", errors="coerce")
    d["credit_years"] = (d.date - first).dt.days / 365.25
    d["loan_to_income"] = d.loan_amnt / d.annual_inc.where(d.annual_inc > 0)
    for c in CAT: d[c] = d[c].astype("string").str.strip().fillna("missing").astype(object)
    d["y"] = d.loan_status.isin(BAD).astype(int)
    return d

def split(d):
    """Oldest 60% train, next 20% choose the model, newest 20% test once."""
    n = d.date.value_counts().sort_index()
    mid = d.date.map((n.cumsum() - n / 2) / len(d))   # whole months stay together
    out = d[mid <= 0.6], d[(mid > 0.6) & (mid <= 0.8)], d[mid > 0.8]
    for s in out:
        if len(s) == 0 or s.y.nunique() < 2:
            raise ValueError("Each time period needs loans of both outcomes; use a larger random sample.")
    return out

def models():
    prep = lambda: ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM),
        ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return {"logistic": make_pipeline(prep(), LogisticRegression(max_iter=2000)),
            "boosted": make_pipeline(prep(), HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, min_samples_leaf=100, early_stopping=False, random_state=0))}

def score(m, s):
    p = m.predict_proba(s[NUM + CAT])[:, 1]
    return {"auc": round(float(roc_auc_score(s.y, p)), 4),
            "brier": round(float(brier_score_loss(s.y, p)), 4),
            "predicted_rate": round(float(p.mean()), 4), "actual_rate": round(float(s.y.mean()), 4)}

def train(path, out="model.joblib"):
    tr, va, te = split(load(path))
    fit = {k: m.fit(tr[NUM + CAT], tr.y) for k, m in models().items()}
    val = {k: score(m, va) for k, m in fit.items()}
    best = min(val, key=lambda k: val[k]["brier"])
    # Correct the probabilities using the newer validation loans (never the test loans).
    final = CalibratedClassifierCV(FrozenEstimator(fit[best]), method="sigmoid").fit(va[NUM + CAT], va.y)
    base = float(brier_score_loss(te.y, np.full(len(te), tr.y.mean())))
    report = {"chosen": best, "validation": val, "test_before_correction": score(fit[best], te), "test": score(final, te),
              "test_brier_if_guessing_average": round(base, 4),
              "rows": [len(tr), len(va), len(te)]}
    p = final.predict_proba(te[NUM + CAT])[:, 1]
    t10 = pd.DataFrame({"p": p, "y": te.y.to_numpy()})
    t10["g"] = pd.qcut(t10.p.rank(method="first"), 10, labels=False)
    report["risk_tenths"] = [{"predicted": round(float(x.p.mean()), 4), "actual": round(float(x.y.mean()), 4)}
                             for _, x in t10.groupby("g")]
    g = te.assign(p=p).groupby("home_ownership")
    report["by_home_ownership"] = {str(k): {"loans": len(x), "predicted": round(float(x.p.mean()), 4),
                                   "actual": round(float(x.y.mean()), 4)} for k, x in g if len(x) >= 100}
    typical = {c: float(tr[c].median()) for c in NUM}
    typical.update({c: tr[c].mode().iloc[0] for c in CAT})
    ranges = {c: (float(tr[c].quantile(0.005)), float(tr[c].quantile(0.995))) for c in NUM}
    joblib.dump({"ranges": ranges, "model": final, "features": NUM + CAT, "typical": typical, "report": report}, out)
    return report

if __name__ == "__main__":
    print(json.dumps(train(sys.argv[1]), indent=2))
