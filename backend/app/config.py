import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODELS = tuple(
    model.strip()
    for model in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.1-flash-lite,gemini-3.5-flash",
    ).split(",")
    if model.strip()
)
FRONTEND_ORIGIN = os.getenv(
    "FRONTEND_ORIGIN",
    "https://web-translate-manga.onrender.com",
).strip()
FONT_DIR = BACKEND_DIR / "fonts"
DEBUG_DRAW_BOXES = os.getenv("DEBUG_DRAW_BOXES", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_PAGE_BYTES = 8 * 1024 * 1024
MAX_CHAPTER_IMAGES = 100
