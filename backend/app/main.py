import asyncio
import base64
import logging
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import FRONTEND_ORIGIN, MAX_IMAGE_BYTES
from app.gemini import analyze_page
from app.imaging import render_translated_image
from app.scraper import extract_chapter_images, fetch_image
from app.security import validate_public_url

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TranslateRequest(BaseModel):
    image_url: str = Field(min_length=8, max_length=4096)
    referer: str | None = Field(default=None, max_length=4096)
    source_lang: str = Field(default="Tự nhận diện", min_length=1, max_length=64)
    translate_sfx: bool = False
    glossary: str = Field(default="", max_length=2000)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="Manga Translator API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/chapter")
async def chapter(url: str = Query(min_length=8, max_length=4096)):
    validate_public_url(url)
    try:
        images = await extract_chapter_images(url)
    except Exception as exc:
        logger.exception("Could not extract chapter images")
        raise HTTPException(status_code=502, detail=f"Không thể đọc chương truyện: {exc}") from exc
    if not images:
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh trang truyện trên URL này.")
    return {
        "title": urlparse(url).path.rstrip("/").split("/")[-1] or "Chương truyện",
        "referer": url,
        "pages": [{"index": index, "image_url": image} for index, image in enumerate(images)],
    }


@app.get("/api/proxy")
async def image_proxy(url: str = Query(min_length=8, max_length=4096), referer: str | None = None):
    validate_public_url(url)
    try:
        data, content_type = await fetch_image(url, referer)
    except Exception as exc:
        logger.warning("Image proxy failed for host %s: %s", urlparse(url).hostname, exc)
        raise HTTPException(status_code=502, detail=f"Không tải được ảnh: {exc}") from exc
    from fastapi.responses import Response

    return Response(
        content=data,
        media_type=content_type,
        headers={"Cache-Control": "private, max-age=300", "X-Content-Type-Options": "nosniff"},
    )


@app.post("/api/translate")
async def translate(request: TranslateRequest):
    validate_public_url(request.image_url)
    if request.referer:
        validate_public_url(request.referer)
    try:
        image_bytes, mime_type = await fetch_image(request.image_url, request.referer)
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("Ảnh vượt quá giới hạn 20 MB")
        logger.info(
            "Fetched source image: host=%s mime=%s bytes=%d",
            urlparse(request.image_url).hostname,
            mime_type,
            len(image_bytes),
        )
        analysis = await asyncio.to_thread(
            analyze_page,
            image_bytes,
            mime_type,
            request.source_lang,
            request.translate_sfx,
            request.glossary,
        )
        detected_bubbles = analysis.get("bubbles", [])
        if not isinstance(detected_bubbles, list):
            raise ValueError("Gemini response does not contain a bubbles list")
        logger.info("Gemini returned %d bubbles", len(detected_bubbles))
        bubbles = []
        for index, bubble in enumerate(detected_bubbles, start=1):
            if not isinstance(bubble, dict):
                logger.warning(
                    "Gemini bubble %d skipped before rendering: value=%r reason=not_an_object",
                    index,
                    bubble,
                )
                continue
            if bubble.get("is_sfx") and not request.translate_sfx:
                reason = "SFX translation disabled"
            elif not str(bubble.get("original_text", "")).strip():
                reason = "original_text is empty"
            elif not str(bubble.get("translated_text", "")).strip():
                reason = "translated_text is empty"
            else:
                bubbles.append(bubble)
                continue
            logger.info(
                "Gemini bubble %d skipped before rendering: reason=%s id=%r box_2d=%r "
                "bg_color_hex=%r text_color_hex=%r translated_text=%r",
                index,
                reason,
                bubble.get("id"),
                bubble.get("box_2d"),
                bubble.get("bg_color_hex"),
                bubble.get("text_color_hex"),
                bubble.get("translated_text"),
            )
        logger.info(
            "Bubbles retained for rendering: %d of %d",
            len(bubbles),
            len(detected_bubbles),
        )
        if not bubbles:
            raise ValueError(
                f"No translatable bubbles remained after filtering; "
                f"Gemini detected {len(detected_bubbles)}."
            )
        rendered, render_stats = await asyncio.to_thread(
            render_translated_image,
            image_bytes,
            bubbles,
        )
        if render_stats.drawn_bubbles == 0:
            raise ValueError(
                "No translated text was rendered. "
                f"Renderer stats: {render_stats!r}"
            )
        if not rendered.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Image renderer did not produce a valid PNG")
        logger.info(
            "Translation complete: detected=%d rendered=%d inpainted=%d "
            "closed_bubble_fills=%d png_bytes=%d",
            render_stats.detected_bubbles,
            render_stats.drawn_bubbles,
            render_stats.inpainted_bubbles,
            render_stats.closed_bubble_fills,
            len(rendered),
        )
    except Exception as exc:
        logger.exception("Page translation failed")
        raise HTTPException(status_code=502, detail=f"Không thể dịch trang truyện: {exc}") from exc

    return {
        "bubbles": bubbles,
        "detected_bubble_count": render_stats.detected_bubbles,
        "rendered_bubble_count": render_stats.drawn_bubbles,
        "inpainted_bubble_count": render_stats.inpainted_bubbles,
        "closed_bubble_fill_count": render_stats.closed_bubble_fills,
        "render_id": uuid.uuid4().hex,
        "image_base64": base64.b64encode(rendered).decode("ascii"),
        "mime_type": "image/png",
    }
