
"""Local demo server: uvicorn app:app"""
import os, sqlite3, json, hashlib, datetime as dt
from functools import lru_cache
from typing import Literal, Optional
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

app = FastAPI(title="Loan risk demo")


@app.middleware("http")
async def headers(request, call_next):
    r = await call_next(request)
    r.headers.update({
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "no-store"
    })
    return r


NAMES = {
    "loan_amnt": "Loan amount",
    "annual_inc": "Annual income",
    "dti": "Debt-to-income",
    "fico_range_low": "FICO score",
    "revol_util": "Credit card use",
    "revol_bal": "Revolving balance",
    "inq_last_6mths": "Recent credit inquiries",
    "delinq_2yrs": "Late payments (2 years)",
    "open_acc": "Open accounts",
    "total_acc": "Total accounts",
    "pub_rec": "Public records",
    "mort_acc": "Mortgage accounts",
    "credit_years": "Credit history length",
    "loan_to_income": "Loan compared with income",
    "term": "Loan term",
    "emp_length": "Employment length",
    "home_ownership": "Home ownership",
    "purpose": "Purpose"
}


class Applicant(BaseModel):
    loan_amnt: float = Field(ge=500, le=40000)
    annual_inc: float = Field(gt=0, le=10_000_000)
    dti: float = Field(ge=0, le=100)
    fico_range_low: float = Field(ge=300, le=850)
    revol_util: float = Field(ge=0, le=200)
    revol_bal: float = Field(ge=0, le=5_000_000)
    inq_last_6mths: int = Field(ge=0, le=50)
    delinq_2yrs: int = Field(ge=0, le=50)
    open_acc: int = Field(ge=0, le=100)
    total_acc: int = Field(ge=0, le=200)
    pub_rec: int = Field(ge=0, le=50)
    mort_acc: Optional[int] = Field(default=None, ge=0, le=50)
    credit_years: float = Field(ge=0, le=80)
    term: Literal["36 months", "60 months"]
    emp_length: Literal[
        "< 1 year", "1 year", "2 years", "3 years",
        "4 years", "5 years", "6 years", "7 years",
        "8 years", "9 years", "10+ years", "missing"
    ]
    home_ownership: Literal["RENT", "MORTGAGE", "OWN"]
    purpose: Literal[
        "debt_consolidation", "credit_card",
        "home_improvement", "car", "medical",
        "major_purchase", "small_business", "other"
    ]

    @model_validator(mode="after")
    def consistent(self):
        if self.open_acc > self.total_acc:
            raise ValueError(
                "Open accounts cannot be more than total accounts"
            )
        return self


FLAGS = {
    "upfront_fee": "Asks for money before giving the loan",
    "guaranteed": "Promises approval without checks",
    "no_lender": "Does not name a bank or NBFC",
    "contacts": "Wants access to your contacts or photos",
    "pressure": "Pressures you to act immediately",
    "otp": "Asks for your OTP, PIN or password"
}


class Offer(BaseModel):
    flags: list[
        Literal[
            "upfront_fee", "guaranteed", "no_lender",
            "contacts", "pressure", "otp"
        ]
    ]


@lru_cache
def bundle():
    path = os.getenv("MODEL_PATH", "model.joblib")

    if not os.path.exists(path):
        raise HTTPException(
            503,
            "No model found. Run train.py first."
        )

    try:
        b = joblib.load(path)
    except Exception as exc:
        raise HTTPException(
            503,
            "Model file could not be loaded. Retrain the model."
        ) from exc

    required_keys = {
        "ranges",
        "model",
        "features",
        "typical",
        "report",
        "metadata"
    }

    if not isinstance(b, dict) or not required_keys.issubset(b):
        raise HTTPException(
            503,
            "Invalid or outdated model artifact. Run train.py again."
        )

    features = b["features"]
    metadata = b["metadata"]

    if (
        not isinstance(features, list)
        or not features
        or len(features) != len(set(features))
        or not all(
            isinstance(c, str) and c in NAMES
            for c in features
        )
    ):
        raise HTTPException(
            503,
            "Model feature configuration is invalid."
        )

    metadata_keys = {
        "created_at_utc",
        "dataset_sha256",
        "python_version",
        "pandas_version",
        "numpy_version",
        "scikit_learn_version",
        "random_state"
    }

    if (
        not isinstance(metadata, dict)
        or not metadata_keys.issubset(metadata)
    ):
        raise HTTPException(
            503,
            "Model provenance metadata is missing or incomplete."
        )

    if (
        not isinstance(b["ranges"], dict)
        or not set(b["ranges"]).issubset(features)
        or not isinstance(b["typical"], dict)
        or not set(features).issubset(b["typical"])
        or not isinstance(b["report"], dict)
        or not hasattr(b["model"], "predict_proba")
    ):
        raise HTTPException(
            503,
            "Model artifact contains incompatible components."
        )

    if getattr(b["model"], "n_features_in_", None) != len(features):
        raise HTTPException(
            503,
            "Model input dimensions do not match its feature configuration."
        )

    # Startup smoke test: verify that the model can actually predict.
    try:
        sample = pd.DataFrame([
            {c: b["typical"][c] for c in features}
        ])

        probabilities = np.asarray(
            b["model"].predict_proba(sample)
        )

        if (
            probabilities.shape != (1, 2)
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.isclose(probabilities.sum(), 1.0)
        ):
            raise ValueError(
                "Model returned invalid probability values."
            )

    except Exception as exc:
        raise HTTPException(
            503,
            "Model failed its startup prediction check."
        ) from exc

    with open(path, "rb") as f:
        b["version"] = hashlib.sha256(
            f.read()
        ).hexdigest()[:8]

    return b

def db():
    c = sqlite3.connect(
        os.getenv("AUDIT_DB", "audit.db")
    )

    c.execute(
        "create table if not exists log(at text, risk real, band text)"
    )

    if "model" not in [
        x[1] for x in c.execute("pragma table_info(log)")
    ]:
        c.execute(
            "alter table log add column model text"
        )

    return c


def band_of(r):
    return (
        "Lower" if r < 0.10
        else "Medium" if r < 0.20
        else "Higher"
    )


@app.get("/")
def home():
    return FileResponse(
        os.path.join(
            os.path.dirname(__file__),
            "static",
            "index.html"
        )
    )


@app.get("/api/model")
def model_info():
    return bundle()["report"]


@app.post("/api/score")
def score(a: Applicant, log: bool = True):
    b = bundle()

    row = a.model_dump()
    row["loan_to_income"] = a.loan_amnt / a.annual_inc

    if row["mort_acc"] is None:
        row["mort_acc"] = np.nan

    cols = b["features"]

    # Row 0 is the applicant; each later row swaps
    # one value for the typical training value.
    rows = [
        row
    ] + [
        {**row, c: b["typical"][c]}
        for c in cols
    ]

    p = b["model"].predict_proba(
        pd.DataFrame(rows)[cols]
    )[:, 1]

    risk = float(p[0])
    band = band_of(risk)

    effects = sorted(
        (
            (NAMES[c], float(risk - q))
            for c, q in zip(cols, p[1:])
        ),
        key=lambda x: -abs(x[1])
    )

    if log:
        con = db()

        with con:
            con.execute(
                "insert into log values(?,?,?,?)",
                (
                    dt.datetime.now(
                        dt.timezone.utc
                    ).isoformat(),
                    risk,
                    band,
                    b["version"]
                )
            )

        con.close()

    unusual = [
        NAMES[c]
        for c, (lo, hi) in b["ranges"].items()
        if row[c] < lo or row[c] > hi
    ]

    return {
        "risk": risk,
        "band": band,
        "unusual": unusual,
        "reasons": [
            {"name": n, "effect": e}
            for n, e in effects[:5]
            if abs(e) >= 0.001
        ]
    }


@app.get("/api/history")
def history():
    con = db()

    r = con.execute(
        "select at, risk, band, model from log "
        "order by rowid desc limit 10"
    ).fetchall()

    con.close()

    return [
        {
            "at": x,
            "risk": y,
            "band": z,
            "model": m
        }
        for x, y, z, m in r
    ]


@app.post("/api/scam-check")
def scam(o: Offer):
    hit = [
        FLAGS[f]
        for f in dict.fromkeys(o.flags)
    ]

    verdict = (
        "Do not proceed until you have verified the lender"
        if hit
        else
        "No listed warning signs. This does not prove the offer is safe"
    )

    return {
        "warnings": hit,
        "verdict": verdict
    }


@app.get("/extra.js")
def extra():
    return FileResponse(
        os.path.join(
            os.path.dirname(__file__),
            "static",
            "extra.js"
        )
    )


@app.post("/api/batch")
def batch(people: list[Applicant]):
    if not 1 <= len(people) <= 200:
        raise HTTPException(
            422,
            "Send 1 to 200 applicants."
        )

    b = bundle()

    rows = [
        {
            **p.model_dump(),
            "loan_to_income": p.loan_amnt / p.annual_inc
        }
        for p in people
    ]

    frame = pd.DataFrame(rows)[
        b["features"]
    ].fillna({"mort_acc": np.nan})

    frame["mort_acc"] = pd.to_numeric(
        frame["mort_acc"]
    )

    risks = b["model"].predict_proba(frame)[:, 1]

    return [
        {
            "risk": float(x),
            "band": band_of(x),
            "unusual": sum(
                not lo <= row[c] <= hi
                for c, (lo, hi) in b["ranges"].items()
                if row[c] is not None
            )
        }
        for x, row in zip(risks, rows)
    ]


@app.delete("/api/history")
def clear_history():
    con = db()

    with con:
        con.execute("delete from log")

    con.close()

    return {"cleared": True}


@app.get("/api/card")
def card():
    r = bundle()["report"]

    return {
        "Purpose": (
            "Educational demo: chance a loan is not repaid. "
            "Not for real lending decisions."
        ),
        "Data": (
            "LendingClub accepted loans, US. "
            "Rejected applicants are not included."
        ),
        "Method": (
            f"{r['chosen']} model selected on a separate "
            "validation period and calibrated on a later period; "
            "split by time"
        ),
        "Test AUC": r["test"]["auc"],
        "Test Brier score": r["test"]["brier"],
        "Loans (train / selection / calibration / test)": (
            " / ".join(f"{n:,}" for n in r["rows"])
        ),
        "Human oversight": (
            "A person must make any decision."
        ),
        "Not done": (
            "Independent validation, full fairness review, "
            "drift monitoring, logins."
        )
    }


@app.get("/api/health")
def health():
    bundle()
    return {"status": "ok"}
