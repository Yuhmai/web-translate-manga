import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
FRONTEND_ORIGIN = os.getenv(
    "FRONTEND_ORIGIN",
    "https://web-translate-manga.onrender.com",
).strip()
FONT_DIR = BACKEND_DIR / "fonts"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_PAGE_BYTES = 8 * 1024 * 1024
MAX_CHAPTER_IMAGES = 100
