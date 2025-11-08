from sqlalchemy import create_engine, Column, Integer, String, Float, JSON, Text, Boolean, DateTime, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import os, datetime
from werkzeug.security import generate_password_hash, check_password_hash

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DB_PATH = os.path.join(ROOT, "data", "app.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    password_hash = Column(String)
    role = Column(String, default="user")  # user / admin
    biometric_options = Column(JSON, default={})  # {"fingerprint": False, "face": True, "wearable": True}
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)

class Reading(Base):
    __tablename__ = "readings"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    heart_rate = Column(Integer)
    bp_sys = Column(Integer)
    bp_dia = Column(Integer)
    spo2 = Column(Integer)
    age = Column(Integer)
    sex = Column(Integer)
    cholesterol = Column(Integer)
    ecg_snippet = Column(JSON)
    rf_risk_label = Column(Integer)
    temporal_risk_label = Column(Integer)
    final_risk_label = Column(Integer)
    alerts = Column(JSON)
    baseline = Column(JSON)
    ehr = Column(JSON)
    fhir = Column(JSON)
    user = relationship("User")

def init_db():
    Base.metadata.create_all(bind=engine)

if __name__ == "__main__":
    init_db()
    print("DB created at", DB_PATH)
