import io
import json
import shutil
import uuid
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from backend.app.main import app
from backend.app import db
from backend.app.config import settings
from backend.app.research import dataset_report
from backend.app.auth import hasher
from backend.app.assistant import validate_answer
from backend.app.model_registry import get_model,model_status
from ml.dataset import audit_dataset
from ml.inference import decode_image,scores_from_output,ImageInputError

H={"X-DermaVision-Client":"web"}
@pytest.fixture
def client(tmp_path,monkeypatch):
    # Minimal isolated research data so CI does not depend on private or large user files.
    source_root=settings.root
    root=tmp_path/"project";(root/"models").mkdir(parents=True);(root/"runtime").mkdir()
    shutil.copy(source_root/"models"/"registry.json",root/"models"/"registry.json")
    shutil.copy(source_root/"skin1.csv",root/"skin1.csv")
    for model in json.loads((root/"models"/"registry.json").read_text()):
        if model.get("sha256"):
            (root/model["artifact"]).write_text("version https://git-lfs.github.com/spec/v1\noid sha256:"+model["sha256"]+"\nsize "+str(model["size_bytes"])+"\n")
    for split,cls,name,color in [("train","benign","one.png",(30,30,30)),("train","benign","duplicate.png",(30,30,30)),("test","benign","one.png",(40,40,40)),("test","malignant","one.png",(50,50,50))]:
        directory=root/"data"/split/cls;directory.mkdir(parents=True,exist_ok=True)
        Image.new("RGB",(40,40),color).save(directory/name)
    monkeypatch.setattr(settings,"root",root);monkeypatch.setattr(settings,"models_dir",root/"models")
    monkeypatch.setattr(settings,"data_dir",root/"data");monkeypatch.setattr(settings,"runtime",root/"runtime")
    dataset_report.cache_clear()
    # SQLite solely as isolated unit/integration test engine; runtime database remains MySQL.
    db.configure("sqlite:///"+str(tmp_path/"test.sqlite"))
    db.init_tables()
    with TestClient(app) as c:yield c
    db.configure("")
    dataset_report.cache_clear()

def register_login(c,email=None):
    email=email or f"{uuid.uuid4().hex}@example.test"
    pw="a-strong-test-password"
    r=c.post("/api/v1/auth/register",json={"email":email,"name":"Researcher","password":pw},headers=H)
    assert r.status_code==201,r.text
    r=c.post("/api/v1/auth/login",json={"email":email,"password":pw},headers=H)
    assert r.status_code==200,r.text
    assert "httponly" in r.headers["set-cookie"].lower()
    return r.json()

def test_public_routes(client):
    assert client.get("/health").json()["status"]=="ok"
    assert client.get("/api/v1/status").json()["database"] is True
    models=client.get("/api/v1/models").json()
    assert len(models)>=8
    assert any(x["status"]=="lfs_pointer" for x in models)
    assert not any(x["status"]=="ready" for x in models)
    d=client.get("/api/v1/datasets").json()
    assert d["total"]==4 and d["counts"]["train"]["malignant"]==0
    assert d["duplicate_groups"]==1 and not d["training_ready"]
    e=client.get("/api/v1/evaluation").json()
    assert len(e["historical"])==6
    assert client.get("/api/v1/charts/dataset").headers["content-type"]=="image/png"
    assert client.get("/api/v1/charts/unknown").status_code==404
    assert client.get("/api/v1/evaluation/invalid/chart/roc_curve").status_code==404
    assert client.get("/models").status_code in (200,503)

def test_registration_login_logout(client):
    u=register_login(client,"first@example.test")
    assert client.get("/api/v1/auth/me").json()["id"]==u["id"]
    with db.SessionLocal() as session:
        stored=session.get(db.User,u["id"])
        assert stored.password_hash.startswith("$argon2id$")
        assert hasher.verify(stored.password_hash,"a-strong-test-password")
    assert client.post("/api/v1/auth/logout",headers=H).status_code==200
    assert client.get("/api/v1/auth/me").status_code==401
    assert client.post("/api/v1/auth/login",json={"email":"first@example.test","password":"wrong"},headers=H).status_code==401
    assert client.post("/api/v1/auth/register",json={"email":"first@example.test","name":"Duplicate","password":"a-strong-test-password"},headers=H).status_code==409

def test_unauthorized_and_csrf(client):
    assert client.get("/api/v1/predictions").status_code==401
    assert client.post("/api/v1/auth/register",json={"name":"a","email":"x@y.z","password":"longpassword12"}).status_code==403
    assert client.post("/api/v1/auth/logout",headers={**H,"Sec-Fetch-Site":"cross-site"}).status_code==403
    assert client.get("/models/registry.json").status_code==404
    assert client.get("/api/v1/does-not-exist").status_code==404

def test_missing_weights(client):
    register_login(client)
    buf=io.BytesIO();Image.new("RGB",(40,40)).save(buf,"PNG")
    response=client.post("/api/v1/predict",headers=H,files={"file":("test.png",buf.getvalue(),"image/png")},data={"model_id":"dcnn"})
    assert response.status_code==503
    assert "lfs_pointer" in response.json()["detail"]
    assert client.get("/api/v1/predictions").json()==[]

def test_history_private(client):
    u=register_login(client)
    with db.SessionLocal() as s:
        row=db.Analysis(user_id=u["id"],model_id="dcnn",result_json='{"model_name":"test fixture","predicted_class":"fixture"}')
        s.add(row);s.commit();rid=row.id
    assert len(client.get("/api/v1/predictions").json())==1
    client.post("/api/v1/auth/logout",headers=H)
    register_login(client)
    assert client.get("/api/v1/predictions").json()==[]
    assert client.delete(f"/api/v1/predictions/{rid}",headers=H).status_code==404

def test_image_and_scores():
    buf=io.BytesIO();Image.new("RGB",(40,40)).save(buf,"PNG")
    assert decode_image(buf.getvalue()).size==(40,40)
    with pytest.raises(ImageInputError):decode_image(b"not an image")
    assert scores_from_output([0.3,0.7],"softmax")==[0.3,0.7]
    assert scores_from_output([.25],"sigmoid")==[.75,.25]
    with pytest.raises(Exception):scores_from_output([1.2,-.2],"softmax")
def test_assistant_validation(client):
    x=validate_answer('{"answer":"A sourced result [S1]","citations":["S1"]}',{"S1":{}})
    assert x["citations"]==["S1"]
    assert not validate_answer('{"answer":"Invented","citations":["S99"]}',{"S1":{}})["citations"]
    assert len(client.get("/api/v1/assistant/topics").json())==6
    register_login(client)
    assert client.post("/api/v1/assistant",headers=H,json={"topic":"not-a-topic","consent":True}).status_code==422
    assert client.post("/api/v1/assistant",headers=H,json={"topic":"metrics","consent":False}).status_code==422
    assert client.post("/api/v1/assistant/chat",headers=H,json={"message":"What is Grad-CAM?","consent":False}).status_code==422

def test_password_min_length(client, monkeypatch):
    monkeypatch.setattr(settings,"min_password_length",6)
    r=client.post("/api/v1/auth/register",headers=H,json={"name":"Dev","email":"short@example.test","password":"12345"})
    assert r.status_code==422
    r=client.post("/api/v1/auth/register",headers=H,json={"name":"Dev","email":"dev6@example.test","password":"123456"})
    assert r.status_code==201

def test_training_guard(tmp_path):
    d=audit_dataset(tmp_path)
    assert not d["training_ready"] and len(d["missing_classes"])==6
