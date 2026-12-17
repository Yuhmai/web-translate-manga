import io
import re
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from app.config import FONT_DIR

COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
SUPPORTED_BUBBLE_SHAPES = {"ellipse", "rounded_rectangle", "rectangle"}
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


def _pixel_box(box: list, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = [max(0, min(1000, int(value))) for value in box]
    except (TypeError, ValueError, OverflowError):
        return None
    x1, y1 = int(xmin * width / 1000), int(ymin * height / 1000)
    x2, y2 = int(xmax * width / 1000), int(ymax * height / 1000)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, min(width, x2), min(height, y2)


def _bubble_mask(
    size: tuple[int, int],
    bounds: tuple[int, int, int, int],
    shape: str,
) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    x1, y1, x2, y2 = bounds
    inset = max(1, min(x2 - x1, y2 - y1) // 40)
    box = (x1 + inset, y1 + inset, x2 - inset, y2 - inset)
    if shape == "ellipse":
        draw.ellipse(box, fill=255)
    elif shape == "rounded_rectangle":
        draw.rounded_rectangle(
            box,
            radius=max(2, min(x2 - x1, y2 - y1) // 8),
            fill=255,
        )
    elif shape == "rectangle":
        draw.rectangle(box, fill=255)
    return mask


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
    output = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = output.size
    for bubble in bubbles:
        if bubble.get("is_sfx") or not str(bubble.get("translated_text", "")).strip():
            continue
        bounds = _pixel_box(bubble.get("box_2d", []), width, height)
        shape = bubble.get("bubble_shape")
        if bounds is None or not isinstance(shape, str) or shape not in SUPPORTED_BUBBLE_SHAPES:
            continue
        mask = _bubble_mask(output.size, bounds, shape)
        output.paste(_rgb(bubble.get("bg_color_hex", ""), (255, 255, 255)), mask=mask)

    font_path = _font_path()
    for bubble in bubbles:
        text = str(bubble.get("translated_text", "")).strip()
        if bubble.get("is_sfx") or not text:
            continue
        bounds = _pixel_box(bubble.get("box_2d", []), width, height)
        shape = bubble.get("bubble_shape")
        if bounds is None or not isinstance(shape, str) or shape not in SUPPORTED_BUBBLE_SHAPES:
            continue
        x1, y1, x2, y2 = bounds
        inset_x, inset_y = max(2, (x2 - x1) // 12), max(2, (y2 - y1) // 12)
        max_width, max_height = max(1, x2 - x1 - 2 * inset_x), max(1, y2 - y1 - 2 * inset_y)
        text_layer = Image.new("RGBA", output.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(text_layer)
        font: ImageFont.ImageFont = ImageFont.load_default()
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
        text_layer.putalpha(ImageChops.multiply(text_layer.getchannel("A"), _bubble_mask(output.size, bounds, shape)))
        output = Image.alpha_composite(output.convert("RGBA"), text_layer).convert("RGB")

    result = io.BytesIO()
    output.save(result, format="PNG")
    return result.getvalue()
