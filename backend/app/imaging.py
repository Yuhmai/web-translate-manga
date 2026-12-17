import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from app.config import FONT_DIR

logger = logging.getLogger(__name__)
COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
_FONT_PATH: str | None = None


@dataclass(frozen=True)
class RenderStats:
    detected_bubbles: int
    inpainted_bubbles: int
    drawn_bubbles: int
    skipped_geometry: int
    skipped_colors: int
    skipped_ink_masks: int
    skipped_font_fit: int
    font_path: str | None
    inpaint_skipped_geometry: int = 0
    inpaint_errors: int = 0
    draw_errors: int = 0
    layout_errors: int = 0


@dataclass(frozen=True)
class TextLayout:
    bounds: tuple[int, int, int, int]
    polygon: list[tuple[int, int]]
    font: ImageFont.ImageFont
    lines: list[str]
    line_height: int
    color: tuple[int, int, int]


def _font_path() -> str | None:
    global _FONT_PATH
    if _FONT_PATH and Path(_FONT_PATH).is_file():
        return _FONT_PATH
    _FONT_PATH = None
    bundled = sorted(
        path for path in FONT_DIR.rglob("*.ttf")
        if path.is_file() and not path.name.lower().startswith("readme")
    ) if FONT_DIR.exists() else []
    system_fonts = (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
    )
    for candidate in [*bundled, *system_fonts]:
        if not candidate.is_file():
            continue
        try:
            font = ImageFont.truetype(str(candidate), 20)
            missing_glyph = font.getmask("\U0010FFFF")
            if any(
                font.getmask(character).size == missing_glyph.size
                and bytes(font.getmask(character)) == bytes(missing_glyph)
                for character in "ăâêôơưđấềộứ"
            ):
                logger.warning("Font does not support Vietnamese diacritics: %s", candidate)
                continue
        except (OSError, ValueError) as exc:
            logger.warning("Could not load font %s: %s", candidate, exc)
            continue
        _FONT_PATH = str(candidate)
        return _FONT_PATH
    return None


def _parse_rgb(value: str) -> tuple[int, int, int] | None:
    if not isinstance(value, str) or not COLOR_PATTERN.fullmatch(value):
        return None
    return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))


def _pixel_box(box: list, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = [max(0, min(1000, int(value))) for value in box]
    except (TypeError, ValueError, OverflowError):
        return None
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    x1, y1 = int(xmin * width / 1000), int(ymin * height / 1000)
    x2, y2 = int(xmax * width / 1000), int(ymax * height / 1000)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, min(width, x2), min(height, y2)


def _pixel_polygon(polygon: list, width: int, height: int) -> list[tuple[int, int]] | None:
    if not isinstance(polygon, (list, tuple)) or not 4 <= len(polygon) <= 64:
        return None
    points = []
    try:
        for point in polygon:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                return None
            y, x = [max(0, min(1000, int(value))) for value in point]
            points.append(
                (min(width - 1, int(x * width / 1000)), min(height - 1, int(y * height / 1000)))
            )
    except (TypeError, ValueError, OverflowError):
        return None
    if len(set(points)) < 3 or abs(cv2.contourArea(np.asarray(points, dtype=np.float32))) < 16:
        return None
    return points


def _box_fits_polygon(
    bounds: tuple[int, int, int, int],
    polygon: list[tuple[int, int]],
) -> bool:
    x1, y1, x2, y2 = bounds
    contour = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
    return all(
        cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
        for x, y in ((x1 + 1, y1 + 1), (x2 - 2, y1 + 1), (x2 - 2, y2 - 2), (x1 + 1, y2 - 2))
    )


def _hex_color(color: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*color)


def _contrast_color(background: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = sum(channel * weight for channel, weight in zip(background, (0.299, 0.587, 0.114)))
    return (0, 0, 0) if luminance >= 128 else (255, 255, 255)


def _normalize_bubble_colors(bubble: dict) -> dict:
    normalized = dict(bubble)
    white = (255, 255, 255)
    black = (0, 0, 0)
    background = _parse_rgb(bubble.get("bg_color_hex")) or white
    text = _parse_rgb(bubble.get("text_color_hex")) or black
    if background == text or np.linalg.norm(np.subtract(background, text)) < 40:
        background, text = white, black

    source_text = _parse_rgb(bubble.get("source_text_color_hex"))
    if source_text is None or np.linalg.norm(np.subtract(source_text, background)) < 40:
        source_text = _contrast_color(background)
    outline = _parse_rgb(bubble.get("source_outline_color_hex")) or background
    normalized["bg_color_hex"] = _hex_color(background)
    normalized["text_color_hex"] = _hex_color(text)
    normalized["source_text_color_hex"] = _hex_color(source_text)
    normalized["source_outline_color_hex"] = _hex_color(outline)
    return normalized


def _log_bubble(
    index: int,
    bubble: object,
    status: str,
    font_path: str | None,
    level: int = logging.INFO,
) -> None:
    if isinstance(bubble, dict):
        logger.log(
            level,
            "Bubble %d %s: box_2d=%r bg_color_hex=%r text_color_hex=%r "
            "translated_text=%r font_path=%r",
            index,
            status,
            bubble.get("box_2d"),
            bubble.get("bg_color_hex"),
            bubble.get("text_color_hex"),
            bubble.get("translated_text"),
            font_path,
        )
    else:
        logger.log(level, "Bubble %d %s: value=%r font_path=%r", index, status, bubble, font_path)


def _erase_original_text(image: Image.Image, bubble: dict) -> tuple[Image.Image, str]:
    width, height = image.size
    text_bounds = _pixel_box(bubble.get("box_2d", []), width, height)
    safe_bounds = _pixel_box(bubble.get("placement_box_2d", []), width, height)
    polygon = _pixel_polygon(bubble.get("placement_polygon_2d", []), width, height)
    text_color = _parse_rgb(bubble.get("source_text_color_hex", ""))
    bg_color = _parse_rgb(bubble.get("bg_color_hex", ""))
    outline_color = _parse_rgb(bubble.get("source_outline_color_hex", ""))
    if (
        text_bounds is None
        or safe_bounds is None
        or polygon is None
        or not _box_fits_polygon(safe_bounds, polygon)
    ):
        return image, "invalid_geometry"
    if (
        text_color is None
        or bg_color is None
        or np.linalg.norm(np.subtract(text_color, bg_color)) < 40
    ):
        return image, "invalid_colors"

    x1, y1, x2, y2 = text_bounds
    padding_x, padding_y = max(1, (x2 - x1) // 10), max(1, (y2 - y1) // 10)
    x1, y1 = max(0, x1 - padding_x), max(0, y1 - padding_y)
    x2, y2 = min(width, x2 + padding_x), min(height, y2 + padding_y)
    source = np.asarray(image)
    text_region = source[y1:y2, x1:x2].astype(np.int16)
    target_colors = [text_color]
    if outline_color is not None and np.linalg.norm(np.subtract(outline_color, bg_color)) >= 40:
        target_colors.append(outline_color)
    color_distances = [
        np.linalg.norm(text_region - np.asarray(color, dtype=np.int16), axis=2)
        for color in target_colors
    ]
    background_distance = np.linalg.norm(text_region - np.asarray(bg_color, dtype=np.int16), axis=2)
    color_match = np.minimum.reduce(color_distances) <= 75
    text_mask = (color_match & (background_distance >= 35)).astype(np.uint8)
    if not np.any(text_mask):
        return image, "no_ink_detected"

    kernel_size = max(3, min(7, (min(y2 - y1, x2 - x1) // 12) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    text_mask = cv2.dilate(text_mask, kernel, iterations=1)
    inpaint_radius = max(2, min(5, min(y2 - y1, x2 - x1) // 12))
    padding = max(kernel_size, inpaint_radius * 3)
    left, top = max(0, x1 - padding), max(0, y1 - padding)
    right, bottom = min(width, x2 + padding), min(height, y2 + padding)
    roi_bounds = (left, top, right, bottom)
    roi_width, roi_height = right - left, bottom - top
    local_mask = np.zeros((roi_height, roi_width), dtype=np.uint8)
    local_mask[y1 - top:y2 - top, x1 - left:x2 - left] = text_mask * 255
    local_polygon = [(x - left, y - top) for x, y in polygon]
    bubble_mask = np.asarray(_bubble_mask((roi_width, roi_height), local_polygon))
    local_mask = cv2.bitwise_and(local_mask, bubble_mask)
    if not np.any(local_mask):
        return image, "empty_ink_mask"

    local_source = source[top:bottom, left:right]
    cleaned = cv2.inpaint(local_source, local_mask, inpaint_radius, cv2.INPAINT_TELEA)
    image.paste(Image.fromarray(cleaned), roi_bounds)
    return image, "inpainted"


def _bubble_mask(size: tuple[int, int], polygon: list[tuple[int, int]]) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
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


def _layout_text(
    bubble: dict,
    image_size: tuple[int, int],
    font_path: str,
    metrics: ImageDraw.ImageDraw,
) -> tuple[TextLayout | None, str]:
    width, height = image_size
    bounds = _pixel_box(bubble.get("placement_box_2d", []), width, height)
    polygon = _pixel_polygon(bubble.get("placement_polygon_2d", []), width, height)
    text = str(bubble.get("translated_text", "")).strip()
    color = _parse_rgb(bubble.get("text_color_hex", ""))
    if not text:
        return None, "empty_text"
    if bounds is None or polygon is None or not _box_fits_polygon(bounds, polygon):
        return None, "invalid_geometry"
    if color is None:
        return None, "invalid_colors"

    x1, y1, x2, y2 = bounds
    inset_x, inset_y = max(2, (x2 - x1) // 20), max(2, (y2 - y1) // 20)
    max_width = max(1, x2 - x1 - 2 * inset_x)
    max_height = max(1, y2 - y1 - 2 * inset_y)
    for size in range(max(9, min(38, max_height)), 0, -1):
        try:
            font = ImageFont.truetype(font_path, size)
        except OSError as exc:
            raise RuntimeError(f"Could not load Vietnamese TTF font: {font_path}") from exc
        lines = _wrap_text(metrics, text, font, max_width)
        bbox = metrics.textbbox((0, 0), "Ag", font=font)
        line_height = max(1, bbox[3] - bbox[1])
        if line_height * len(lines) <= max_height and all(
            metrics.textlength(line, font=font) <= max_width for line in lines
        ):
            return TextLayout(bounds, polygon, font, lines, line_height, color), "ready"
    return None, "font_does_not_fit"


def render_translated_image(
    image_bytes: bytes,
    bubbles: list[dict],
) -> tuple[bytes, RenderStats]:
    output = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = output.size
    font_path = _font_path()
    if bubbles and (font_path is None or not Path(font_path).is_file()):
        raise FileNotFoundError(
            "No usable Vietnamese .ttf font found. Add "
            "backend/fonts/BeVietnamPro-Regular.ttf or install DejaVu Sans/Noto Sans."
        )
    if font_path:
        logger.info("Using typesetting font: %s", font_path)

    metrics = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    skipped_geometry = 0
    skipped_colors = 0
    skipped_font_fit = 0
    inpainted_count = 0
    skipped_ink_masks = 0
    inpaint_skipped_geometry = 0
    inpaint_errors = 0
    draw_errors = 0
    layout_errors = 0
    drawn_count = 0
    for index, bubble in enumerate(bubbles, start=1):
        if not isinstance(bubble, dict):
            skipped_geometry += 1
            _log_bubble(index, bubble, "skipped: bubble must be an object", font_path, logging.WARNING)
            continue

        normalized = _normalize_bubble_colors(bubble)
        if (
            normalized["bg_color_hex"] != bubble.get("bg_color_hex")
            or normalized["text_color_hex"] != bubble.get("text_color_hex")
            or normalized["source_text_color_hex"] != bubble.get("source_text_color_hex")
            or normalized["source_outline_color_hex"] != bubble.get("source_outline_color_hex")
        ):
            logger.info(
                "Bubble %d color fallback: bg_color_hex=%r->%r text_color_hex=%r->%r "
                "source_text_color_hex=%r->%r source_outline_color_hex=%r->%r",
                index,
                bubble.get("bg_color_hex"),
                normalized["bg_color_hex"],
                bubble.get("text_color_hex"),
                normalized["text_color_hex"],
                bubble.get("source_text_color_hex"),
                normalized["source_text_color_hex"],
                bubble.get("source_outline_color_hex"),
                normalized["source_outline_color_hex"],
            )
        try:
            layout, layout_status = _layout_text(normalized, output.size, font_path or "", metrics)
        except Exception:
            layout_errors += 1
            logger.exception("Bubble %d layout failed", index)
            _log_bubble(index, bubble, "skipped: layout exception", font_path, logging.ERROR)
            continue
        if layout is None:
            if layout_status == "invalid_geometry":
                skipped_geometry += 1
            elif layout_status == "invalid_colors":
                skipped_colors += 1
            elif layout_status == "font_does_not_fit":
                skipped_font_fit += 1
            _log_bubble(
                index,
                bubble,
                f"skipped: {layout_status}",
                font_path,
                logging.WARNING,
            )
            continue

        inpaint_status = "not_attempted"
        try:
            output, inpaint_status = _erase_original_text(output, normalized)
            if inpaint_status == "inpainted":
                inpainted_count += 1
            elif inpaint_status == "invalid_geometry":
                inpaint_skipped_geometry += 1
            elif inpaint_status == "empty_ink_mask":
                skipped_ink_masks += 1
        except Exception as exc:
            inpaint_status = f"error:{type(exc).__name__}"
            inpaint_errors += 1
            logger.exception("Bubble %d original-text inpainting failed", index)

        try:
            x1, y1, x2, y2 = layout.bounds
            total_height = layout.line_height * len(layout.lines)
            y = y1 + (y2 - y1 - total_height) // 2
            text_layer = Image.new("RGBA", output.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(text_layer)
            for line in layout.lines:
                line_width = draw.textlength(line, font=layout.font)
                draw.text(
                    (x1 + (x2 - x1 - line_width) / 2, y),
                    line,
                    font=layout.font,
                    fill=layout.color,
                )
                y += layout.line_height
            text_layer.putalpha(
                ImageChops.multiply(
                    text_layer.getchannel("A"),
                    _bubble_mask(output.size, layout.polygon),
                )
            )
            if text_layer.getchannel("A").getbbox() is None:
                raise ValueError("Translated text was fully clipped by its placement polygon")
            output = Image.alpha_composite(output.convert("RGBA"), text_layer).convert("RGB")
            drawn_count += 1
            _log_bubble(index, bubble, f"drawn; inpaint={inpaint_status}", font_path)
        except Exception:
            draw_errors += 1
            logger.exception("Bubble %d text drawing failed", index)
            _log_bubble(index, bubble, "skipped: draw exception", font_path, logging.ERROR)

    result = io.BytesIO()
    output.save(result, format="PNG")
    stats = RenderStats(
        detected_bubbles=len(bubbles),
        inpainted_bubbles=inpainted_count,
        drawn_bubbles=drawn_count,
        skipped_geometry=skipped_geometry,
        skipped_colors=skipped_colors,
        skipped_ink_masks=skipped_ink_masks,
        skipped_font_fit=skipped_font_fit,
        font_path=font_path,
        inpaint_skipped_geometry=inpaint_skipped_geometry,
        inpaint_errors=inpaint_errors,
        draw_errors=draw_errors,
        layout_errors=layout_errors,
    )
    logger.info(
        "Rendered image %dx%d: detected=%d inpainted=%d drawn=%d skipped_geometry=%d "
        "skipped_colors=%d skipped_ink_masks=%d skipped_font_fit=%d "
        "inpaint_skipped_geometry=%d inpaint_errors=%d draw_errors=%d layout_errors=%d "
        "font_path=%r",
        width,
        height,
        stats.detected_bubbles,
        stats.inpainted_bubbles,
        stats.drawn_bubbles,
        stats.skipped_geometry,
        stats.skipped_colors,
        stats.skipped_ink_masks,
        stats.skipped_font_fit,
        stats.inpaint_skipped_geometry,
        stats.inpaint_errors,
        stats.draw_errors,
        stats.layout_errors,
        stats.font_path,
    )
    return result.getvalue(), stats
