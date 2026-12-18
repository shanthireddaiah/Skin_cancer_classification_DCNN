import hashlib
import re
import secrets
import threading
from collections import defaultdict, deque
from datetime import timedelta
from time import monotonic
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHashError, VerificationError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select, delete
from sqlalchemy.exc import IntegrityError
from .config import settings
from .db import User, AuthSession, get_db, utcnow

router = APIRouter(prefix="/auth", tags=["Accounts"])
COOKIE = "dermavision_session"
hasher = PasswordHasher()
dummy_hash = hasher.hash("placeholder-not-a-real-account")
attempts = defaultdict(deque)
lock = threading.Lock()

def limit(request, email):
    now = monotonic()
    # Per-process protection; reverse proxy/rate limiting may be needed for public deployment.
    key = (request.client.host if request.client else "unknown", email)
    with lock:
        for old in list(attempts):
            if not attempts[old] or now - attempts[old][-1] > 600:
                del attempts[old]
        if len(attempts) >= 10000 and key not in attempts:
            raise HTTPException(429, "Too many requests. Try later.")
        q = attempts[key]
        while q and now-q[0]>300: q.popleft()
        if len(q)>=8: raise HTTPException(429, "Too many attempts. Try again in five minutes.")
        q.append(now)

class Login(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)
class Register(Login):
    name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=128)

def email_of(value):
    email = value.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(422, "Please enter a valid email address.")
    return email

def digest(raw):
    return hashlib.sha256(raw.encode()).hexdigest()
def public(user):
    return {"id": user.id, "name": user.name, "email": user.email}
def current_user(request: Request, db=Depends(get_db)):
    token = request.cookies.get(COOKIE, "")
    if not token or len(token)>100:
        raise HTTPException(401, "Sign in to continue.")
    record = db.get(AuthSession, digest(token))
    if not record or record.expires_at <= utcnow():
        raise HTTPException(401, "Session expired. Sign in again.")
    user = db.get(User, record.user_id)
    if not user: raise HTTPException(401, "Account unavailable.")
    return user

@router.post("/register", status_code=201)
def register(body: Register, request: Request, db=Depends(get_db)):
    email=email_of(body.email)
    name=body.name.strip()
    if not name: raise HTTPException(422,"Please enter your name.")
    if len(body.password) < settings.min_password_length:
        raise HTTPException(422, f"Password must be at least {settings.min_password_length} characters.")
    limit(request, email)
    user=User(name=name,email=email,password_hash=hasher.hash(body.password))
    db.add(user)
    try: db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409,"An account with this email already exists.")
    return public(user)

@router.post("/login")
def login(body: Login, request: Request, response: Response, db=Depends(get_db)):
    email=email_of(body.email)
    limit(request, email)
    user=db.scalar(select(User).where(User.email==email))
    try: valid=hasher.verify(user.password_hash if user else dummy_hash, body.password)
    except (VerifyMismatchError, InvalidHashError, VerificationError): valid=False
    if not user or not valid: raise HTTPException(401,"Incorrect email or password.")
    old=request.cookies.get(COOKIE)
    if old: db.execute(delete(AuthSession).where(AuthSession.token_hash==digest(old)))
    db.execute(delete(AuthSession).where(AuthSession.expires_at<=utcnow()))
    token=secrets.token_urlsafe(32)
    db.add(AuthSession(token_hash=digest(token),user_id=user.id,expires_at=utcnow()+timedelta(hours=settings.session_hours)))
    if hasher.check_needs_rehash(user.password_hash): user.password_hash=hasher.hash(body.password)
    db.commit()
    response.set_cookie(COOKIE, token, max_age=settings.session_hours*3600, httponly=True, secure=settings.cookie_secure, samesite="lax", path="/")
    return public(user)

@router.get("/me")
def me(user=Depends(current_user)):
    return public(user)

@router.post("/logout")
def logout(request:Request,response:Response,db=Depends(get_db)):
    token=request.cookies.get(COOKIE)
    if token:
        db.execute(delete(AuthSession).where(AuthSession.token_hash==digest(token)))
        db.commit()
    response.delete_cookie(COOKIE,path="/",secure=settings.cookie_secure,httponly=True,samesite="lax")
    return {"ok":True}
