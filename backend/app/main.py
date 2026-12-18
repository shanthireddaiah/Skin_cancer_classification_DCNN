from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from fastapi import FastAPI, APIRouter, Depends, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from .config import settings
from . import db
from .auth import router as auth_router, current_user
from .model_registry import models_summary,get_model
from .research import dataset_report,historical_results,experiments,chart
from .assistant import assistant_ready,TOPICS,ask_topic,ask_chat
from ml.inference import predict,ImageInputError,ModelUnavailable,PredictionError

log=logging.getLogger("dermavision")
@asynccontextmanager
async def lifespan(app):
    if settings.auto_create_tables and db.engine:
        try: db.init_tables()
        except Exception: log.warning("Database initialization unsuccessful; public dashboard remains available.")
    yield

app=FastAPI(title="DermaVision AI Research API",version="2.0.0",lifespan=lifespan)
api=APIRouter(prefix="/api/v1")
api.include_router(auth_router)

@app.middleware("http")
async def middleware(request:Request,call_next):
    # Same-origin SPA. Custom state-changing header defeats ordinary cross-site form submissions.
    if request.url.path.startswith("/api/") and request.method in ("POST","PUT","PATCH","DELETE"):
        if request.url.path == "/api/v1/predict":
            length=request.headers.get("content-length")
            if length and length.isdecimal() and int(length)>settings.max_upload_bytes+1024*1024:
                return JSONResponse({"detail":"Request exceeds upload limit."},status_code=413)
        origin=request.headers.get("origin","")
        expected=settings.app_origin
        if request.headers.get("x-dermavision-client")!="web" or (expected and origin and origin.rstrip("/")!=expected):
            return JSONResponse({"detail":"Request origin or client header is invalid."},status_code=403)
        if request.headers.get("sec-fetch-site")=="cross-site":
            return JSONResponse({"detail":"Cross-site requests are not allowed."},status_code=403)
    response=await call_next(request)
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="DENY"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["Permissions-Policy"]="camera=(), microphone=(), geolocation=()"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"]="no-store"
    if not request.url.path.startswith(("/docs","/redoc","/openapi.json")):
        response.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
    return response

@app.get("/health",tags=["Status"])
def health():
    return {"status":"ok","service":"DermaVision AI"}
@api.get("/status",tags=["Status"])
def status():
    return {"database":db.db_ready(),"assistant":assistant_ready(),"research_only":True,
            "max_upload_mb":settings.max_upload_bytes//(1024*1024),
            "min_password_length":settings.min_password_length}
@api.get("/models",tags=["Research"])
def models(): return models_summary()
@api.get("/datasets",tags=["Research"])
def dataset():
    data=dataset_report()
    return {k:v for k,v in data.items() if k not in ("duplicates","invalid")}
@api.get("/evaluation",tags=["Research"])
def evaluation():
    return {"historical":historical_results(),"experiments":experiments(),
            "historical_note":"Original CSV accuracy values; not independently verified or comparable to future experiments."}
@api.get("/evaluation/{run_id}/chart/{kind}",tags=["Research"])
def experiment_chart(run_id:str,kind:str):
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}",run_id) or kind not in {"confusion_matrix","roc_curve","training_curves"}:
        raise HTTPException(404,"Chart not found.")
    root=(settings.runtime/"experiments").resolve()
    p=(root/run_id/(kind+".png")).resolve()
    if not p.is_relative_to(root) or not p.is_file():raise HTTPException(404,"Chart not found.")
    return FileResponse(p,media_type="image/png")

@api.get("/charts/{kind}",tags=["Research"])
def charts(kind:str):
    if kind not in ("dataset","historical"):raise HTTPException(404,"Unknown chart.")
    return Response(content=chart(kind),media_type="image/png")

@api.post("/predict",tags=["Research"])
def run_prediction(file:UploadFile=File(...), model_id:str=Form(...), explain:bool=Form(True), save:bool=Form(False), user=Depends(current_user),session=Depends(db.get_db)):
    meta=get_model(model_id)
    if not meta:raise HTTPException(404,"Unknown model.")
    payload=file.file.read(settings.max_upload_bytes+1)
    file.file.close()
    if len(payload)>settings.max_upload_bytes:raise HTTPException(413,"Image exceeds upload limit.")
    if not payload:raise HTTPException(422,"Upload a non-empty image.")
    try:
        result=predict(payload,meta,explain)
    except ImageInputError as exc:raise HTTPException(422,str(exc))
    except ModelUnavailable as exc:raise HTTPException(503,str(exc))
    except PredictionError as exc:raise HTTPException(422,str(exc))
    except Exception:
        log.exception("Inference failed.")
        raise HTTPException(503,"Inference failed. Check model and runtime compatibility.")
    if save:
        record=db.Analysis(user_id=user.id,model_id=model_id,result_json=json.dumps({k:v for k,v in result.items() if k!="heatmap"}))
        session.add(record);session.commit();result["history_id"]=record.id
    return result

@api.get("/predictions",tags=["History"])
def history(user=Depends(current_user),session=Depends(db.get_db)):
    rows=session.scalars(select(db.Analysis).where(db.Analysis.user_id==user.id).order_by(db.Analysis.created_at.desc()).limit(100)).all()
    return [{"id":r.id,"created_at":r.created_at.isoformat()+"Z","result":json.loads(r.result_json)} for r in rows]
@api.delete("/predictions/{item_id}",tags=["History"])
def delete_history(item_id:int,user=Depends(current_user),session=Depends(db.get_db)):
    row=session.get(db.Analysis,item_id)
    if not row or row.user_id!=user.id:raise HTTPException(404,"Analysis not found.")
    session.delete(row);session.commit()
    return {"ok":True}
@api.get("/assistant/topics",tags=["Assistant"])
def topics(): return [{"id":k,"question":v} for k,v in TOPICS.items()]
class AssistantRequest(BaseModel):
    topic:str=Field(min_length=1,max_length=40)
    consent:bool=False
@api.post("/assistant",tags=["Assistant"])
def assistant(body:AssistantRequest,user=Depends(current_user)):
    if body.topic not in TOPICS:raise HTTPException(422,"Unknown research topic.")
    if not body.consent:raise HTTPException(422,"Confirm external API processing of the selected public research topic.")
    if not assistant_ready():raise HTTPException(503,"Configure Gemini and install the AI dependencies first.")
    try:return ask_topic(body.topic)
    except Exception as exc:
        log.warning("Optional research assistant request failed: %s",type(exc).__name__)
        raise HTTPException(503,"Research assistant is temporarily busy. Please try again in a moment.")

class ChatTurn(BaseModel):
    role:str=Field(pattern="^(user|assistant)$")
    content:str=Field(min_length=1,max_length=4000)

class AssistantChatRequest(BaseModel):
    message:str=Field(min_length=1,max_length=1000)
    history:list[ChatTurn]=Field(default_factory=list,max_length=16)
    consent:bool=False

@api.post("/assistant/chat",tags=["Assistant"])
def assistant_chat(body:AssistantChatRequest,user=Depends(current_user)):
    if not body.message.strip():raise HTTPException(422,"Please enter a question.")
    if not body.consent:raise HTTPException(422,"Please confirm before sending your question to Gemini.")
    if not assistant_ready():raise HTTPException(503,"Configure Gemini and install the AI dependencies first.")
    try:return ask_chat(body.message,[t.model_dump() for t in body.history])
    except Exception as exc:
        log.warning("Optional research assistant chat request failed: %s",type(exc).__name__)
        raise HTTPException(503,"Could not get an answer right now. Please click Retry.")
app.include_router(api)

@app.get("/{path:path}",include_in_schema=False)
def spa(path:str):
    # Do not return HTML for missing API routes or internal files.
    if path.startswith(("api/","backend/","runtime/","models/","data/","legacy/")):
        raise HTTPException(404,"Not found.")
    index=settings.dist/"index.html"
    if not index.is_file():
        return JSONResponse({"message":"Frontend not built. Use npm run dev in frontend, or npm run build for same-origin serving.","api":"/docs"},status_code=503)
    candidate=(settings.dist/path).resolve()
    if not candidate.is_relative_to(settings.dist.resolve()):raise HTTPException(404,"Not found.")
    if candidate.is_file():return FileResponse(candidate)
    if path.startswith("assets/") or Path(path).suffix:raise HTTPException(404,"Not found.")
    return FileResponse(index)
