import io
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.config import FONT_DIR

COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
_FONT_PATH: str | None = None


def _font_path() -> str | None:
    global _FONT_PATH
    if _FONT_PATH:
        return _FONT_PATH
    if FONT_DIR.exists():
        candidates = sorted(
            path for path in FONT_DIR.rglob("*.ttf")
            if path.is_file() and not path.name.lower().startswith("readme")
        )
        if candidates:
            _FONT_PATH = str(candidates[0])
            return _FONT_PATH
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _rgb(value: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if not COLOR_PATTERN.fullmatch(value or ""):
        return fallback
    return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if draw.textlength(candidate, font=font) <= max_width:
                current = candidate
                continue
            if current:
                lines.append(current)
            if draw.textlength(word, font=font) <= max_width:
                current = word
                continue
            current = ""
            for character in word:
                candidate = current + character
                if current and draw.textlength(candidate, font=font) > max_width:
                    lines.append(current)
                    current = character
                else:
                    current = candidate
        if current:
            lines.append(current)
    return lines


def render_translated_image(image_bytes: bytes, bubbles: list[dict]) -> bytes:
    source = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = np.array(source)
    height, width = image.shape[:2]

    for bubble in bubbles:
        if not str(bubble.get("translated_text", "")).strip():
            continue
        box = bubble.get("box_2d", [])
        if len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = [max(0, min(1000, int(value))) for value in box]
        x1, y1 = int(xmin * width / 1000), int(ymin * height / 1000)
        x2, y2 = int(xmax * width / 1000), int(ymax * height / 1000)
        x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width, x2))))
        y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height, y2))))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue

        pad = max(2, min(x2 - x1, y2 - y1) // 12)
        xa, xb = max(0, x1 - pad), min(width, x2 + pad)
        ya, yb = max(0, y1 - pad), min(height, y2 + pad)
        perimeter = np.concatenate((
            image[ya:min(yb, ya + pad), xa:xb].reshape(-1, 3),
            image[max(ya, yb - pad):yb, xa:xb].reshape(-1, 3),
            image[ya:yb, xa:min(xb, xa + pad)].reshape(-1, 3),
            image[ya:yb, max(xa, xb - pad):xb].reshape(-1, 3),
        ))
        fallback_bg = tuple(int(value) for value in np.median(perimeter, axis=0)) if perimeter.size else (255, 255, 255)
        bg = _rgb(bubble.get("bg_color_hex", ""), fallback_bg)

        image[y1:y2, x1:x2] = bg

    output = Image.fromarray(image)
    draw = ImageDraw.Draw(output)
    font_path = _font_path()
    for bubble in bubbles:
        box = bubble.get("box_2d", [])
        text = str(bubble.get("translated_text", "")).strip()
        if len(box) != 4 or not text:
            continue
        ymin, xmin, ymax, xmax = [max(0, min(1000, int(value))) for value in box]
        x1, y1 = int(xmin * width / 1000), int(ymin * height / 1000)
        x2, y2 = int(xmax * width / 1000), int(ymax * height / 1000)
        x1, x2 = sorted((max(0, x1), min(width, x2)))
        y1, y2 = sorted((max(0, y1), min(height, y2)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        inset_x, inset_y = max(2, (x2 - x1) // 12), max(2, (y2 - y1) // 12)
        max_width, max_height = max(1, x2 - x1 - 2 * inset_x), max(1, y2 - y1 - 2 * inset_y)
        font = ImageFont.load_default()
        lines: list[str] = [text]
        for size in range(max(9, min(38, max_height)), 7, -1):
            try:
                font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
            except OSError:
                font = ImageFont.load_default()
            lines = _wrap_text(draw, text, font, max_width)
            line_height = max(1, draw.textbbox((0, 0), "Ag", font=font)[3] - draw.textbbox((0, 0), "Ag", font=font)[1])
            if line_height * len(lines) <= max_height and all(draw.textlength(line, font=font) <= max_width for line in lines):
                break

        color = _rgb(bubble.get("text_color_hex", ""), (0, 0, 0))
        line_height = max(1, draw.textbbox((0, 0), "Ag", font=font)[3] - draw.textbbox((0, 0), "Ag", font=font)[1])
        total_height = line_height * len(lines)
        y = y1 + (y2 - y1 - total_height) // 2
        for line in lines:
            line_width = draw.textlength(line, font=font)
            draw.text((x1 + (x2 - x1 - line_width) / 2, y), line, font=font, fill=color)
            y += line_height

    result = io.BytesIO()
    output.save(result, format="PNG")
    return result.getvalue()
