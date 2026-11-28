"""
config.py - Central configuration for Face Recognition System
"""

import os
import secrets

# Secrets (DB password, admin login, API key) are read from a local .env file
# that is NOT committed to git. Copy .env.example to .env and fill it in.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass  # fall back to real environment variables

# ─── BASE PATHS ───────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
FACE_IMAGES_DIR = os.path.join(BASE_DIR, "data", "face_images")
EXPORTS_DIR     = os.path.join(BASE_DIR, "logs", "exports")

os.makedirs(FACE_IMAGES_DIR, exist_ok=True)
os.makedirs(EXPORTS_DIR, exist_ok=True)

# ─── POSTGRESQL DATABASE ──────────────────────────────────────────────────────
DB_HOST     = os.getenv("DB_HOST", "localhost")
DB_PORT     = os.getenv("DB_PORT", "5432")
DB_NAME     = os.getenv("DB_NAME", "face_recognition_db")
DB_USER     = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# ─── CAMERA SETTINGS ──────────────────────────────────────────────────────────
FRAME_SKIP                      = 5
DUPLICATE_LOG_INTERVAL_SECONDS  = 60

# ─── FACE RECOGNITION ─────────────────────────────────────────────────────────
RECOGNITION_TOLERANCE = 0.68
MIN_FACE_SIZE         = 60
EMBEDDING_MODEL       = "ArcFace"
DETECTOR_BACKEND      = "opencv"
COSINE_THRESHOLD      = 0.68

# ─── ADMIN ────────────────────────────────────────────────────────────────────
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

if not DB_PASSWORD or not ADMIN_PASSWORD:
    print("[config] WARNING: DB_PASSWORD / ADMIN_PASSWORD not set. "
          "Copy .env.example to .env and fill in your values.")

# ─── APP ──────────────────────────────────────────────────────────────────────
APP_TITLE = "Smart Face Recognition System"
APP_ICON  = "🎯"

# ─── COLORS (OpenCV BGR) ──────────────────────────────────────────────────────
COLOR_KNOWN   = (0, 255, 0)
COLOR_UNKNOWN = (0, 0, 255)
COLOR_TEXT    = (255, 255, 255)

# ─── API ──────────────────────────────────────────────────────────────────────
# If not set, a random key is generated (API tokens then reset on every restart)
API_SECRET_KEY   = os.getenv("API_SECRET_KEY") or secrets.token_hex(32)
API_TOKEN_EXPIRE = 60  # minutes