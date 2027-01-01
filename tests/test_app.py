
import os
import joblib
import pytest
from fastapi.testclient import TestClient
import app as server, train
from test_train import fake

A = dict(
    loan_amnt=10000,
    annual_inc=60000,
    dti=18,
    fico_range_low=690,
    revol_util=50,
    revol_bal=12000,
    inq_last_6mths=0,
    delinq_2yrs=0,
    open_acc=11,
    total_acc=24,
    pub_rec=0,
    credit_years=15,
    term="36 months",
    emp_length="< 1 year",
    home_ownership="RENT",
    purpose="car"
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    csv = tmp_path / "x.csv"
    d = fake()
    d.loc[0, "issue_d"] = "Dec-2023"
    d.to_csv(csv, index=False)

    train.train(csv, tmp_path / "m.joblib")

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.joblib"))
    monkeypatch.setenv("AUDIT_DB", str(tmp_path / "a.db"))

    server.bundle.cache_clear()

    yield TestClient(server.app)

    server.bundle.cache_clear()


def test_score_and_history(client):
    r = client.post("/api/score", json=A)

    assert r.status_code == 200
    assert 0 <= r.json()["risk"] <= 1
    assert len(client.get("/api/history").json()) == 1


def test_bad_input(client):
    assert client.post(
        "/api/score",
        json={**A, "fico_range_low": 5000}
    ).status_code == 422


def test_pages_and_scam(client):
    assert client.get("/").status_code == 200

    assert len(
        client.get("/api/model").json()["risk_tenths"]
    ) == 10

    assert client.post(
        "/api/scam-check",
        json={"flags": ["otp", "otp"]}
    ).json()["warnings"] == [server.FLAGS["otp"]]


def test_no_model(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "nothing.joblib")
    server.bundle.cache_clear()

    assert TestClient(server.app).post(
        "/api/score",
        json=A
    ).status_code == 503

    server.bundle.cache_clear()


def test_out_of_range_warning(client):
    r = client.post(
        "/api/score",
        json={**A, "revol_bal": 4_000_000}
    ).json()

    assert "Revolving balance" in r["unusual"]


def test_batch_whatif_clear_card(client):
    assert len(
        client.post("/api/batch", json=[A, A]).json()
    ) == 2

    assert client.post("/api/batch", json=[]).status_code == 422

    client.post("/api/score?log=false", json=A)
    assert client.get("/api/history").json() == []

    client.post("/api/score", json=A)
    client.delete("/api/history")

    assert client.get("/api/history").json() == []
    assert "Test AUC" in client.get("/api/card").json()


def test_impossible_accounts(client):
    assert client.post(
        "/api/score",
        json={**A, "open_acc": 30, "total_acc": 2}
    ).status_code == 422


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_security_headers(client):
    assert client.get("/").headers["x-frame-options"] == "DENY"


def test_batch_matches_single(client):
    one = client.post("/api/score", json=A).json()["risk"]

    batch = client.post("/api/batch", json=[A]).json()

    assert batch[0]["risk"] == pytest.approx(one)


def test_old_audit_db_is_upgraded(client, tmp_path):
    import sqlite3

    c = sqlite3.connect(tmp_path / "a.db")
    c.execute(
        "create table log(at text, risk real, band text)"
    )
    c.commit()
    c.close()

    client.post("/api/score", json=A)

    assert len(
        client.get("/api/history").json()[0]["model"]
    ) == 8


def test_batch_rejects_more_than_200_applicants(client):
    response = client.post(
        "/api/batch",
        json=[A] * 201
    )

    assert response.status_code == 422


def test_batch_rejects_invalid_applicant(client):
    invalid = {**A, "fico_range_low": 900}

    response = client.post(
        "/api/batch",
        json=[A, invalid]
    )

    assert response.status_code == 422


def test_batch_does_not_create_audit_records(client):
    response = client.post(
        "/api/batch",
        json=[A, A, A]
    )

    assert response.status_code == 200
    assert client.get("/api/history").json() == []


def test_model_rejects_missing_metadata(client, monkeypatch, tmp_path):
    invalid_path = tmp_path / "missing_metadata.joblib"

    joblib.dump({
        "ranges": {},
        "model": None,
        "features": [],
        "typical": {},
        "report": {}
    }, invalid_path)

    monkeypatch.setenv("MODEL_PATH", str(invalid_path))
    server.bundle.cache_clear()

    response = client.get("/api/health")

    assert response.status_code == 503
    assert "Invalid or outdated model artifact" in response.json()["detail"]

    server.bundle.cache_clear()


def test_model_rejects_feature_dimension_mismatch(client):
    model_path = os.getenv("MODEL_PATH")

    artifact = joblib.load(model_path)

    # Remove one feature without changing the trained model.
    artifact["features"] = artifact["features"][:-1]

    joblib.dump(artifact, model_path)

    server.bundle.cache_clear()

    response = client.get("/api/health")

    assert response.status_code == 503
    assert "input dimensions" in response.json()["detail"]

    server.bundle.cache_clear()


def test_model_rejects_failed_startup_prediction(client, monkeypatch):
    model_path = os.getenv("MODEL_PATH")
    artifact = joblib.load(model_path)

    class BrokenModel:
        n_features_in_ = len(artifact["features"])

        def predict_proba(self, frame):
            raise RuntimeError("Synthetic prediction failure")

    artifact["model"] = BrokenModel()

    monkeypatch.setattr(
        server.joblib,
        "load",
        lambda path: artifact
    )

    server.bundle.cache_clear()

    response = client.get("/api/health")

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Model failed its startup prediction check."
    )

    server.bundle.cache_clear()


def test_model_rejects_invalid_startup_probabilities(client, monkeypatch):
    model_path = os.getenv("MODEL_PATH")
    artifact = joblib.load(model_path)

    class InvalidProbabilityModel:
        n_features_in_ = len(artifact["features"])

        def predict_proba(self, frame):
            # These values do not sum to 1.
            return [[0.8, 0.8]]

    artifact["model"] = InvalidProbabilityModel()

    monkeypatch.setattr(
        server.joblib,
        "load",
        lambda path: artifact
    )

    server.bundle.cache_clear()

    response = client.get("/api/health")

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Model failed its startup prediction check."
    )

    server.bundle.cache_clear()
