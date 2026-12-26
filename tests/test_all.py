"""Fake rows here ONLY check that the code works. They say nothing about model quality."""
import numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient
import core, train, api

def fake(n=1200):
    r=np.random.default_rng(1)
    d={c:r.integers(1,30,n) for c in core.NUM}
    d.update(purpose=r.choice(["car","other"],n),home_ownership=r.choice(["RENT","OWN"],n),
        verification_status=r.choice(["Verified","Not Verified"],n),emp_length=r.choice(["1 year",None],n),
        term=" 36 months",issue_d=r.choice(["Jan-2013","Jan-2014","Jan-2015","Jan-2017"],n),
        loan_status=r.choice(["Fully Paid","Charged Off","Current"],n))
    return pd.DataFrame(d)

def test_filters():
    d=core.prepare(fake())
    assert d.year.max()<=2015 and set(d.loan_status)<={"Fully Paid","Charged Off"}

def test_missing_column():
    with pytest.raises(ValueError): core.prepare(fake().drop(columns="dti"))

def test_train_and_api(tmp_path,monkeypatch):
    f=tmp_path/"s.csv"; fake().to_csv(f,index=False); train.main(str(f),str(tmp_path))
    monkeypatch.setenv("MODEL_PATH",str(tmp_path/"model.joblib")); api._bundle=None
    c=TestClient(api.app)
    body=dict(loan_amnt=5000,annual_inc=50000,dti=10,fico_range_low=700,revol_util=30,open_acc=5,pub_rec=0,
        delinq_2yrs=0,inq_last_6mths=0,purpose="car",home_ownership="RENT",verification_status="Verified",emp_length="1 year")
    r=c.post("/score",json=body); assert r.status_code==200 and 0<=r.json()["default_probability"]<=1
    assert c.post("/score",json={**body,"fico_range_low":9999}).status_code==422
    assert c.post("/score",json={**body,"purpose":"crr"}).status_code==422
    assert c.post("/score",json={**body,"extra":1}).status_code==422
