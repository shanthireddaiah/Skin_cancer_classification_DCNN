"""MySQL-backed accounts, hashed opaque sessions and metadata-only history."""
from datetime import datetime, timezone
from sqlalchemy import String, Integer, DateTime, Text, ForeignKey, create_engine, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.exc import SQLAlchemyError
from fastapi import HTTPException
from .config import settings

def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "dv_users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(512))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

class AuthSession(Base):
    __tablename__ = "dv_sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("dv_users.id", ondelete="CASCADE"), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime, index=True)

class Analysis(Base):
    __tablename__ = "dv_analyses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("dv_users.id", ondelete="CASCADE"), index=True)
    model_id: Mapped[str] = mapped_column(String(100))
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

engine = None
SessionLocal = None
def configure(url=None):
    global engine, SessionLocal
    if engine:
        engine.dispose()
    engine, SessionLocal = None, None
    url = settings.database_url if url is None else url
    if url:
        engine = create_engine(url, pool_pre_ping=True, pool_recycle=280, connect_args={"connect_timeout": 5} if url.startswith("mysql") else {})
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
configure()

def init_tables():
    if not engine:
        raise RuntimeError("Configure DATABASE_URL first.")
    Base.metadata.create_all(engine)

def db_ready():
    if not engine:
        return False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            conn.execute(select(User.id).limit(1))
        return True
    except SQLAlchemyError:
        return False

def get_db():
    if not SessionLocal:
        raise HTTPException(503, "MySQL is not configured. The read-only dashboard is available.")
    with SessionLocal() as session:
        try:
            yield session
        except SQLAlchemyError:
            session.rollback()
            raise HTTPException(503, "Database service is unavailable. Check MySQL and initialize the tables.")
