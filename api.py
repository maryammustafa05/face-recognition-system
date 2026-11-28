"""
api.py - FastAPI REST API
Run with: uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
  POST /api/auth/token          - Get access token
  GET  /api/companies           - List companies
  GET  /api/companies/{id}      - Company details
  GET  /api/companies/{id}/persons   - List persons
  GET  /api/companies/{id}/cameras   - List cameras
  GET  /api/companies/{id}/logs      - Recognition logs
  GET  /api/companies/{id}/summary   - Dashboard summary
  GET  /api/persons/{company_id}/{person_id}/movement - Movement timeline
  GET  /api/health              - Health check (no auth)

Company admins can only access their own company; super admins can access all.
"""

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime, timedelta
from jose import JWTError, jwt
import uvicorn

from config import API_SECRET_KEY, API_TOKEN_EXPIRE
from database import (
    verify_admin,
    get_all_companies, get_company,
    get_company_persons, get_company_cameras,
    get_company_logs, get_log_summary,
    get_person_movement,
)

# ─── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Face Recognition System API",
    description="REST API for Smart Face Recognition and Movement Tracking System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token")

ALGORITHM = "HS256"


# ─── Auth ─────────────────────────────────────────────────────────────────────

def create_token(data: dict):
    expire = datetime.utcnow() + timedelta(minutes=API_TOKEN_EXPIRE)
    data.update({"exp": expire})
    return jwt.encode(data, API_SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, API_SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise HTTPException(status_code=401, detail="Invalid token")
        return payload
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


def check_company_access(user: dict, company_id: str):
    """Company admins may only access their own company's data."""
    if user.get("is_super"):
        return
    if user.get("company_id") != company_id:
        raise HTTPException(status_code=403, detail="Access to this company is not allowed")


# ─── Models ───────────────────────────────────────────────────────────────────

class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    is_super: bool
    company_id: Optional[str]


class LogFilterRequest(BaseModel):
    date_filter:     Optional[str] = None
    status_filter:   Optional[str] = None
    person_filter:   Optional[str] = None
    camera_filter:   Optional[str] = None
    location_filter: Optional[str] = None
    limit:           Optional[int] = 500


# ═══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/api/auth/token", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends()):
    """Get API access token."""
    valid, is_super, company_id = verify_admin(form.username, form.password)
    if not valid:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_token({
        "sub": form.username,
        "is_super": is_super,
        "company_id": company_id
    })
    return {
        "access_token": token,
        "token_type": "bearer",
        "is_super": is_super,
        "company_id": company_id
    }


@app.get("/api/companies")
def list_companies(user=Depends(get_current_user)):
    """Get all companies. Super admin only."""
    if not user.get("is_super"):
        raise HTTPException(status_code=403, detail="Super admin access required")
    return get_all_companies()


@app.get("/api/companies/{company_id}")
def company_detail(company_id: str, user=Depends(get_current_user)):
    """Get company details."""
    check_company_access(user, company_id)
    company = get_company(company_id)
    if not company:
        raise HTTPException(status_code=404, detail="Company not found")
    return company


@app.get("/api/companies/{company_id}/summary")
def company_summary(company_id: str, user=Depends(get_current_user)):
    """Get dashboard summary for a company."""
    check_company_access(user, company_id)
    return get_log_summary(company_id)


@app.get("/api/companies/{company_id}/persons")
def list_persons(company_id: str, user=Depends(get_current_user)):
    """Get all registered persons for a company."""
    check_company_access(user, company_id)
    persons = get_company_persons(company_id)
    # Remove face_encoding from response (security)
    for p in persons:
        p.pop("face_encoding", None)
    return persons


@app.get("/api/companies/{company_id}/cameras")
def list_cameras(company_id: str, user=Depends(get_current_user)):
    """Get all cameras for a company."""
    check_company_access(user, company_id)
    return get_company_cameras(company_id)


@app.get("/api/companies/{company_id}/logs")
def get_logs(
    company_id: str,
    date: Optional[str] = None,
    status: Optional[str] = None,
    person: Optional[str] = None,
    camera: Optional[str] = None,
    location: Optional[str] = None,
    limit: int = 500,
    user=Depends(get_current_user)
):
    """
    Get recognition logs for a company.

    Query params:
      - date: YYYY-MM-DD
      - status: Known or Unknown
      - person: person name
      - camera: camera name
      - location: camera location
      - limit: max records (default 500)
    """
    check_company_access(user, company_id)
    logs = get_company_logs(
        company_id=company_id,
        date_filter=date,
        status_filter=status,
        person_filter=person,
        camera_filter=camera,
        location_filter=location,
        limit=limit
    )
    return logs


@app.post("/api/companies/{company_id}/logs/filter")
def filter_logs(company_id: str, filters: LogFilterRequest,
                user=Depends(get_current_user)):
    """Filter logs with POST body."""
    check_company_access(user, company_id)
    return get_company_logs(
        company_id=company_id,
        date_filter=filters.date_filter,
        status_filter=filters.status_filter,
        person_filter=filters.person_filter,
        camera_filter=filters.camera_filter,
        location_filter=filters.location_filter,
        limit=filters.limit or 500
    )


@app.get("/api/persons/{company_id}/{person_id}/movement")
def person_movement(
    company_id: str,
    person_id: str,
    date: Optional[str] = None,
    user=Depends(get_current_user)
):
    """
    Get complete movement timeline for a person.
    Shows which cameras detected them and when.
    """
    check_company_access(user, company_id)
    movements = get_person_movement(company_id, person_id, date_filter=date)
    return {
        "company_id": company_id,
        "person_id":  person_id,
        "date":       date,
        "total":      len(movements),
        "timeline":   movements
    }


@app.get("/api/health")
def health_check():
    """API health check endpoint."""
    return {
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "service": "Face Recognition System API"
    }


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
