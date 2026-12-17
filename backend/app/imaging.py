import io
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from app.config import DEBUG_DRAW_BOXES, FONT_DIR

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
    closed_bubble_fills: int = 0


@dataclass(frozen=True)
class TextLayout:
    text_box: tuple[int, int, int, int]
    polygon: list[tuple[int, int]]
    font: ImageFont.ImageFont
    lines: list[str]
    line_height: int
    color: tuple[int, int, int]
    line_centers: list[float] | None = None
    clip_mask: Image.Image | None = None
    line_top: int | None = None


@dataclass(frozen=True)
class ClosedBubbleInterior:
    bounds: tuple[int, int, int, int]
    fill_mask: np.ndarray
    text_mask: np.ndarray
    background_color: tuple[int, int, int]
    center_x: float
    center_y: float
    area: int
    area_ratio: float


def _coordinate_mode(values: list[float]) -> str:
    maximum = max(values)
    if maximum <= 1.0:
        return "unit"
    if maximum <= 1000.0:
        return "normalized"
    return "pixels"


def _to_pixel(value: float, size: int, mode: str) -> int:
    if mode == "unit":
        value *= size
    elif mode == "normalized":
        value = value / 1000.0 * size
    return max(0, min(size, int(value)))


def _font_path() -> str | None:
    global _FONT_PATH
    if _FONT_PATH and Path(_FONT_PATH).is_file():
        return _FONT_PATH
    _FONT_PATH = None
    bundled = list(
        path for path in FONT_DIR.rglob("*.ttf")
        if path.is_file() and not path.name.lower().startswith("readme")
    ) if FONT_DIR.exists() else []
    bundled.sort(key=lambda path: (
        0 if path.name.lower() == "bevietnampro-medium.ttf" else
        1 if "comic" in path.name.lower() else
        2 if "bevietnampro" in path.name.lower() else
        3,
        path.name.lower(),
    ))
    system_fonts = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
    )
    candidates = bundled or system_fonts
    for candidate in candidates:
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
        ymin, xmin, ymax, xmax = [float(value) for value in box]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(np.isfinite(value) for value in (ymin, xmin, ymax, xmax)):
        return None
    mode = _coordinate_mode([ymin, xmin, ymax, xmax])
    x1, y1 = _to_pixel(xmin, width, mode), _to_pixel(ymin, height, mode)
    x2, y2 = _to_pixel(xmax, width, mode), _to_pixel(ymax, height, mode)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _pixel_polygon(polygon: list, width: int, height: int) -> list[tuple[int, int]] | None:
    if not isinstance(polygon, (list, tuple)) or not 4 <= len(polygon) <= 64:
        return None
    coordinates = []
    try:
        for point in polygon:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                return None
            y, x = [float(value) for value in point]
            if not np.isfinite(y) or not np.isfinite(x):
                return None
            coordinates.extend((y, x))
    except (TypeError, ValueError, OverflowError):
        return None
    mode = _coordinate_mode(coordinates)
    points = []
    for index in range(0, len(coordinates), 2):
        y, x = coordinates[index:index + 2]
        points.append((_to_pixel(x, width, mode), _to_pixel(y, height, mode)))
    if len(set(points)) < 3 or abs(cv2.contourArea(np.asarray(points, dtype=np.float32))) < 1:
        return None
    return points


def _detect_closed_bubble_interior(
    image: Image.Image,
    bubble: dict,
) -> ClosedBubbleInterior | None:
    width, height = image.size
    source_box = _pixel_box(bubble.get("box_2d", []), width, height)
    if source_box is None:
        return None

    background = _parse_rgb(bubble.get("bg_color_hex", ""))
    if background is None:
        return None
    if min(background) > 235:
        is_white = True
        background_threshold = 235
        border_threshold = 120
    elif max(background) < 30:
        is_white = False
        background_threshold = 30
        border_threshold = 200
    else:
        return None

    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    bx1, by1, bx2, by2 = source_box
    box_width, box_height = bx2 - bx1, by2 - by1
    center_x, center_y = (bx1 + bx2) / 2, (by1 + by2) / 2
    edge_margin_x, edge_margin_y = max(12, round(width * 0.08)), max(12, round(height * 0.08))
    source_near_edge = (
        bx1 <= edge_margin_x
        or by1 <= edge_margin_y
        or bx2 >= width - edge_margin_x
        or by2 >= height - edge_margin_y
    )
    patch_radius = max(4, min(12, round(min(box_width, box_height) * 0.08)))
    patch_x1, patch_x2 = max(0, int(center_x) - patch_radius), min(width, int(center_x) + patch_radius + 1)
    patch_y1, patch_y2 = max(0, int(center_y) - patch_radius), min(height, int(center_y) + patch_radius + 1)
    patch = gray[patch_y1:patch_y2, patch_x1:patch_x2]
    patch_matches = patch > background_threshold if is_white else patch < background_threshold
    if np.count_nonzero(patch_matches) < 3:
        return None

    barrier = gray < border_threshold if is_white else gray > border_threshold
    barrier_mask = np.where(barrier, 255, 0).astype(np.uint8)
    seal_kernel = np.ones((3, 3), dtype=np.uint8)
    barrier_mask = cv2.morphologyEx(barrier_mask, cv2.MORPH_CLOSE, seal_kernel)
    barrier_mask = cv2.dilate(barrier_mask, seal_kernel, iterations=1)
    barrier_mask[0, :] = 255
    barrier_mask[-1, :] = 255
    barrier_mask[:, 0] = 255
    barrier_mask[:, -1] = 255
    background_pixels = gray > background_threshold if is_white else gray < background_threshold
    free_pixels = barrier_mask == 0
    if source_near_edge:
        free_pixels &= background_pixels
        free_pixels[by1:by2, bx1:bx2] = barrier_mask[by1:by2, bx1:bx2] == 0
    source_region_free = free_pixels[by1:by2, bx1:bx2]
    candidate_y, candidate_x = np.nonzero(source_region_free)
    if len(candidate_x) == 0:
        return None
    distances = (candidate_x + bx1 - center_x) ** 2 + (candidate_y + by1 - center_y) ** 2
    max_seed_distance = max(10, min(box_width, box_height) * 0.15)
    eligible = distances <= max_seed_distance**2
    if not np.any(eligible):
        return None
    free_mask = np.where(free_pixels, 1, 0).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(free_mask, connectivity=8)
    candidate_labels = labels[candidate_y + by1, candidate_x + bx1]
    best_label = 0
    best_area = 0
    best_distance = float("inf")
    for label in np.unique(candidate_labels[eligible]):
        label = int(label)
        if label == 0:
            continue
        label_distances = distances[eligible & (candidate_labels == label)]
        nearest_distance = float(np.min(label_distances))
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area > best_area or (area == best_area and nearest_distance < best_distance):
            best_label = label
            best_area = area
            best_distance = nearest_distance
    component_label = best_label
    if component_label == 0:
        return None

    component_stats = stats[component_label]
    component_x, component_y, component_width, component_height, _ = component_stats
    touches_image_edge = (
        component_x <= 1
        or component_y <= 1
        or component_x + component_width >= width - 1
        or component_y + component_height >= height - 1
    )
    if touches_image_edge and not source_near_edge:
        return None

    component = np.where(labels == component_label, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outer_contour = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(component)
    cv2.drawContours(filled, [outer_contour], -1, 255, thickness=cv2.FILLED)
    area = int(cv2.countNonZero(filled))
    box_area = box_width * box_height
    area_ratio = area / box_area if box_area else 0
    max_area_ratio = 10.0 if touches_image_edge else 4.0
    if area_ratio < 0.4 or area_ratio > max_area_ratio or area >= width * height * 0.35:
        return None

    border_shrink = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    interior_mask = cv2.erode(filled, border_shrink, iterations=1)
    interior_points = cv2.findNonZero(interior_mask)
    if interior_points is None:
        return None
    x, y, region_width, region_height = cv2.boundingRect(interior_points)
    fill_mask = interior_mask[y:y + region_height, x:x + region_width].copy()
    distance = cv2.distanceTransform(fill_mask, cv2.DIST_L2, 5)
    text_margin = max(3, round(min(region_width, region_height) * 0.09))
    text_mask = np.where(distance >= text_margin, 255, 0).astype(np.uint8)
    if cv2.countNonZero(text_mask) == 0:
        return None

    moments = cv2.moments(interior_mask, binaryImage=True)
    if not moments["m00"]:
        return None
    logger.info(
        "Closed bubble detected: box_2d_pixels=%r region_bounds=%r area=%d "
        "area_ratio=%.2f background=%s",
        source_box,
        (x, y, x + region_width, y + region_height),
        area,
        area_ratio,
        "#FFFFFF" if is_white else "#000000",
    )
    return ClosedBubbleInterior(
        bounds=(x, y, x + region_width, y + region_height),
        fill_mask=fill_mask,
        text_mask=text_mask,
        background_color=(255, 255, 255) if is_white else (0, 0, 0),
        center_x=moments["m10"] / moments["m00"],
        center_y=moments["m01"] / moments["m00"],
        area=area,
        area_ratio=area_ratio,
    )


def _polygon_bounds(polygon: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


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


def _erase_original_text(
    image: Image.Image,
    bubble: dict,
    closed_interior: ClosedBubbleInterior | None = None,
) -> tuple[Image.Image, str]:
    width, height = image.size
    if closed_interior is not None:
        x1, y1, x2, y2 = closed_interior.bounds
        pixels = np.asarray(image).copy()
        region = pixels[y1:y2, x1:x2]
        if region.shape[:2] != closed_interior.fill_mask.shape:
            return image, "invalid_closed_bubble_mask"
        region[closed_interior.fill_mask > 0] = closed_interior.background_color
        logger.info(
            "Filled closed speech-bubble interior: erase_bounds=%r area=%d "
            "background=%s",
            closed_interior.bounds,
            closed_interior.area,
            _hex_color(closed_interior.background_color),
        )
        return Image.fromarray(pixels), "filled_closed_bubble"

    text_bounds = _pixel_box(bubble.get("box_2d", []), width, height)
    text_color = _parse_rgb(bubble.get("source_text_color_hex", ""))
    bg_color = _parse_rgb(bubble.get("bg_color_hex", ""))
    outline_color = _parse_rgb(bubble.get("source_outline_color_hex", ""))
    if text_bounds is None:
        return image, "invalid_geometry"
    if (
        text_color is None
        or bg_color is None
        or np.linalg.norm(np.subtract(text_color, bg_color)) < 40
    ):
        return image, "invalid_colors"

    source_x1, source_y1, source_x2, source_y2 = text_bounds
    source_width, source_height = source_x2 - source_x1, source_y2 - source_y1
    padding_x = max(2, math.ceil(source_width * 0.07))
    padding_y = max(2, math.ceil((source_y2 - source_y1) * 0.07))
    is_vertical_narration = (
        bubble.get("is_narration") is True
        and source_height > source_width * 1.2
    )
    narration_scan_padding = max(20, math.ceil(source_width * 1.5)) if is_vertical_narration else 0
    x1 = max(0, source_x1 - padding_x - narration_scan_padding)
    y1 = max(0, source_y1 - padding_y)
    x2 = min(width, source_x2 + padding_x + narration_scan_padding)
    y2 = min(height, source_y2 + padding_y)
    erase_box = (x1, y1, x2, y2)
    logger.info(
        "Original-text erase region: box_2d=%r erase_box_pixels=%r "
        "vertical_narration_scan=%s image=%dx%d",
        bubble.get("box_2d"),
        erase_box,
        is_vertical_narration,
        width,
        height,
    )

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
    color_match = np.minimum.reduce(color_distances) <= 90
    text_mask = (color_match & (background_distance >= 35)).astype(np.uint8)
    background_pixels = text_region[background_distance < 35]
    background_variation = (
        float(np.mean(np.std(background_pixels.astype(np.float32), axis=0)))
        if len(background_pixels) > 0
        else float("inf")
    )
    if not np.any(text_mask):
        return image, "no_ink_detected"

    if is_vertical_narration:
        base_x1 = max(0, source_x1 - padding_x)
        base_x2 = min(width, source_x2 + padding_x)
        base_y1 = max(0, source_y1 - padding_y)
        base_y2 = min(height, source_y2 + padding_y)
        base_local = (
            base_x1 - x1,
            base_y1 - y1,
            base_x2 - x1,
            base_y2 - y1,
        )
        base_mask = np.zeros_like(text_mask)
        bx1, by1, bx2, by2 = base_local
        base_mask[by1:by2, bx1:bx2] = text_mask[by1:by2, bx1:bx2]

        component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
            text_mask,
            connectivity=8,
        )
        max_neighbor_span = max(36, math.ceil(source_width * 2.5))
        max_neighbor_gap = max(12, math.ceil(source_width * 1.5))
        for component_id in range(1, component_count):
            component_x, component_y, component_width, component_height, component_area = (
                component_stats[component_id]
            )
            component_mask = component_labels == component_id
            component_overlaps_base = np.any(base_mask[component_mask])
            component_outside_base = component_mask.copy()
            component_outside_base[by1:by2, bx1:bx2] = False
            if not np.any(component_outside_base):
                continue
            component_center_y = y1 + component_y + component_height / 2
            distance_to_base = max(
                base_x1 - (x1 + component_x + component_width),
                x1 + component_x - base_x2,
                0,
            )
            if component_overlaps_base:
                distance_to_base = 0
            if (
                distance_to_base <= max_neighbor_gap
                and abs(component_center_y - (source_y1 + source_y2) / 2) <= source_height * 0.6
                and component_width <= max_neighbor_span
                and component_height <= max_neighbor_span
                and component_area <= max(600, source_width * source_width * 4)
            ):
                base_mask[component_mask] = 1
        text_mask = base_mask
        if not np.any(text_mask):
            return image, "no_ink_detected"

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    text_mask = cv2.dilate(text_mask, kernel, iterations=1)
    flat_background = background_variation < 2 or min(bg_color) > 235 or max(bg_color) < 30
    if flat_background:
        cleaned_region = source[y1:y2, x1:x2].copy()
        cleaned_region[text_mask > 0] = bg_color
        image.paste(Image.fromarray(cleaned_region), (x1, y1))
        return image, "inpainted"

    inpaint_radius = 3
    padding = max(3, inpaint_radius * 2)
    left, top = max(0, x1 - padding), max(0, y1 - padding)
    right, bottom = min(width, x2 + padding), min(height, y2 + padding)
    roi_bounds = (left, top, right, bottom)
    roi_width, roi_height = right - left, bottom - top
    local_mask = np.zeros((roi_height, roi_width), dtype=np.uint8)
    local_mask[y1 - top:y2 - top, x1 - left:x2 - left] = text_mask * 255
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


def _normalize_translated_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"(?:\.{2,}|…+)(?:\s*[,，、.]*)", "...", text)
    text = re.sub(r"\s+([,，。.!?！？])", r"\1", text)
    text = re.sub(r"([,，。!?！？])(?=\S)", r"\1 ", text)
    return text.strip()


def _inset_polygon(
    polygon: list[tuple[int, int]],
    fraction: float | tuple[float, float],
) -> list[tuple[int, int]]:
    center_x = sum(point[0] for point in polygon) / len(polygon)
    center_y = sum(point[1] for point in polygon) / len(polygon)
    inset_x, inset_y = fraction if isinstance(fraction, tuple) else (fraction, fraction)
    scale_x, scale_y = 1 - inset_x, 1 - inset_y
    return [
        (
            round(center_x + (x - center_x) * scale_x),
            round(center_y + (y - center_y) * scale_y),
        )
        for x, y in polygon
    ]


def _polygon_has_tapered_ends(polygon: list[tuple[int, int]]) -> bool:
    x1, y1, x2, y2 = _polygon_bounds(polygon)
    width, height = x2 - x1, y2 - y1
    if len(polygon) < 8 or width < 2 or height < 2:
        return False
    local_polygon = [(x - x1, y - y1) for x, y in polygon]
    mask = np.asarray(_bubble_mask((width, height), local_polygon))
    top_row = mask[min(height - 1, round(height * 0.12))]
    bottom_row = mask[min(height - 1, round(height * 0.88))]
    top_width = np.count_nonzero(top_row)
    bottom_width = np.count_nonzero(bottom_row)
    return min(top_width, bottom_width) < width * 0.85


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
            lines.append(word)
            current = ""
        if current:
            lines.append(current)
    return lines


def _layout_closed_bubble_text(
    text: str,
    color: tuple[int, int, int],
    interior: ClosedBubbleInterior,
    image_size: tuple[int, int],
    font_path: str,
    metrics: ImageDraw.ImageDraw,
) -> tuple[TextLayout | None, str]:
    image_width, image_height = image_size
    x1, y1, x2, y2 = interior.bounds
    text_points = cv2.findNonZero(interior.text_mask)
    if text_points is None:
        return None, "invalid_geometry: empty closed-bubble text mask"
    local_x, local_y, safe_width, safe_height = cv2.boundingRect(text_points)
    text_box = (x1 + local_x, y1 + local_y, x1 + local_x + safe_width, y1 + local_y + safe_height)
    words = text.split()
    if not words:
        return None, "empty_text"

    contours, _ = cv2.findContours(interior.text_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, "invalid_geometry: closed-bubble mask has no contour"
    contour = max(contours, key=cv2.contourArea)
    polygon = [
        (int(point[0][0]) + x1, int(point[0][1]) + y1)
        for point in contour
    ]
    clip_mask = Image.new("L", image_size, 0)
    clip_mask.paste(Image.fromarray(interior.text_mask), (x1, y1))

    font_size_cap = min(38, max(9, round(image_width * 0.03)))
    for size in range(min(font_size_cap, safe_height), 0, -1):
        try:
            font = ImageFont.truetype(font_path, size)
        except OSError as exc:
            raise RuntimeError(f"Could not load Vietnamese TTF font: {font_path}") from exc
        bbox = metrics.textbbox((0, 0), "Ag", font=font)
        line_height = max(1, bbox[3] - bbox[1])
        max_lines = safe_height // line_height
        if max_lines < 1:
            continue

        for line_count in range(1, max_lines + 1):
            total_height = line_count * line_height
            top = max(
                text_box[1],
                min(text_box[3] - total_height, round(interior.center_y - total_height / 2)),
            )
            bands: list[tuple[int, float]] = []
            for line_index in range(line_count):
                line_top = top + line_index * line_height
                row_start = max(0, math.floor(line_top - y1))
                row_end = min(interior.text_mask.shape[0], math.ceil(line_top + line_height - y1))
                intervals = []
                for row in interior.text_mask[row_start:row_end]:
                    visible = np.flatnonzero(row)
                    if len(visible) == 0:
                        intervals = []
                        break
                    intervals.append((int(visible[0]), int(visible[-1])))
                if not intervals:
                    bands = []
                    break
                left = max(interval[0] for interval in intervals)
                right = min(interval[1] for interval in intervals)
                if right <= left:
                    bands = []
                    break
                bands.append((right - left + 1, x1 + (left + right) / 2))
            if len(bands) != line_count:
                continue

            lines: list[str] = []
            line_centers: list[float] = []
            word_index = 0
            fits = True
            for available_width, line_center in bands:
                line_words: list[str] = []
                while word_index < len(words):
                    candidate = " ".join((*line_words, words[word_index]))
                    if metrics.textlength(candidate, font=font) > available_width:
                        break
                    line_words.append(words[word_index])
                    word_index += 1
                if not line_words:
                    fits = False
                    break
                lines.append(" ".join(line_words))
                line_centers.append(line_center)
                if word_index == len(words):
                    break
            if fits and word_index == len(words):
                return TextLayout(
                    text_box,
                    polygon,
                    font,
                    lines,
                    line_height,
                    color,
                    line_centers=line_centers,
                    clip_mask=clip_mask,
                    line_top=top,
                ), "ready_closed_bubble"
    return None, "font_does_not_fit_closed_bubble"


def _layout_text(
    bubble: dict,
    image_size: tuple[int, int],
    font_path: str,
    metrics: ImageDraw.ImageDraw,
    closed_interior: ClosedBubbleInterior | None = None,
) -> tuple[TextLayout | None, str]:
    width, height = image_size
    safe_bounds = _pixel_box(bubble.get("placement_box_2d", []), width, height)
    source_bounds = _pixel_box(bubble.get("box_2d", []), width, height)
    if safe_bounds is None:
        safe_bounds = source_bounds
    polygon = _pixel_polygon(bubble.get("placement_polygon_2d", []), width, height)
    text = _normalize_translated_text(str(bubble.get("translated_text", "")))
    color = _parse_rgb(bubble.get("text_color_hex", ""))
    if not text:
        return None, "empty_text"
    if polygon is None and safe_bounds is not None:
        x1, y1, x2, y2 = safe_bounds
        polygon = [(x1, y1), (x2 - 1, y1), (x2 - 1, y2 - 1), (x1, y2 - 1)]
    if color is None:
        return None, "invalid_colors"
    if closed_interior is not None:
        return _layout_closed_bubble_text(
            text,
            color,
            closed_interior,
            image_size,
            font_path,
            metrics,
        )
    if polygon is None:
        return None, "invalid_geometry: missing usable placement polygon and box"

    polygon_box = _polygon_bounds(polygon)
    if safe_bounds is None:
        placement_bounds = polygon_box
    else:
        x1 = max(safe_bounds[0], polygon_box[0])
        y1 = max(safe_bounds[1], polygon_box[1])
        x2 = min(safe_bounds[2], polygon_box[2])
        y2 = min(safe_bounds[3], polygon_box[3])
        placement_bounds = (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else polygon_box

    contour = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
    if source_bounds is not None:
        anchor_x = (source_bounds[0] + source_bounds[2]) / 2
        anchor_y = (source_bounds[1] + source_bounds[3]) / 2
        if cv2.pointPolygonTest(contour, (anchor_x, anchor_y), False) < 0:
            logger.warning(
                "Bubble id=%r source center (%0.1f,%0.1f) lies outside placement polygon; "
                "retain raw X center, using placement Y center and polygon clipping",
                bubble.get("id"),
                anchor_x,
                anchor_y,
            )
            anchor_y = (placement_bounds[1] + placement_bounds[3]) / 2
    else:
        anchor_x = (placement_bounds[0] + placement_bounds[2]) / 2
        anchor_y = (placement_bounds[1] + placement_bounds[3]) / 2

    safe_width = placement_bounds[2] - placement_bounds[0]
    safe_height = placement_bounds[3] - placement_bounds[1]
    source_width = source_bounds[2] - source_bounds[0] if source_bounds else safe_width
    source_height = source_bounds[3] - source_bounds[1] if source_bounds else safe_height
    polygon_width = polygon_box[2] - polygon_box[0]
    narrow_source = source_height > source_width * 2 or safe_height > safe_width * 2
    long_translation = len(text) > 24 and polygon_width > safe_width * 1.3
    if narrow_source or long_translation:
        expanded_width = min(
            polygon_width,
            max(safe_width * 2, min(160, int(safe_height * 1.4))),
        )
    else:
        expanded_width = min(safe_width, polygon_width)
    expanded_width = max(1, expanded_width)
    x1 = max(polygon_box[0], min(polygon_box[2] - expanded_width, int(anchor_x - expanded_width / 2)))
    x2 = x1 + expanded_width
    y1 = max(polygon_box[1], min(polygon_box[3] - safe_height, int(anchor_y - safe_height / 2)))
    y2 = y1 + safe_height

    inset_x = max(2, round((x2 - x1) * 0.11))
    tapered_ends = _polygon_has_tapered_ends(polygon)
    vertical_inset_ratio = 0.14 if tapered_ends else 0.11
    text_box = (
        x1 + inset_x,
        y1 + max(2, round((y2 - y1) * vertical_inset_ratio)),
        x2 - inset_x,
        y2 - max(2, round((y2 - y1) * vertical_inset_ratio)),
    )
    inset_polygon = _inset_polygon(polygon, (0.11, vertical_inset_ratio))
    inset_polygon_box = _polygon_bounds(inset_polygon)
    text_box = (
        max(text_box[0], inset_polygon_box[0]),
        max(text_box[1], inset_polygon_box[1]),
        min(text_box[2], inset_polygon_box[2]),
        min(text_box[3], inset_polygon_box[3]),
    )
    if text_box[2] <= text_box[0] or text_box[3] <= text_box[1]:
        return None, "invalid_geometry: no inner text area"
    max_width = max(1, text_box[2] - text_box[0])
    max_height = max(1, text_box[3] - text_box[1])
    font_size_cap = min(38, max(9, round(width * 0.03)))
    if tapered_ends:
        font_size_cap = max(9, font_size_cap - 1)
    for size in range(max(9, min(font_size_cap, max_height)), 0, -1):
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
            return TextLayout(text_box, inset_polygon, font, lines, line_height, color), "ready"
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
    closed_bubble_fills = 0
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

        box_pixels = _pixel_box(bubble.get("box_2d", []), width, height)
        placement_pixels = _pixel_box(bubble.get("placement_box_2d", []), width, height)
        polygon_pixels = _pixel_polygon(bubble.get("placement_polygon_2d", []), width, height)
        logger.info(
            "Bubble %d coordinates: image=%dx%d box_2d_raw=%r box_2d_pixels=%r "
            "placement_box_raw=%r placement_box_pixels=%r placement_polygon_raw=%r "
            "placement_polygon_bounds_pixels=%r",
            index,
            width,
            height,
            bubble.get("box_2d"),
            box_pixels,
            bubble.get("placement_box_2d"),
            placement_pixels,
            bubble.get("placement_polygon_2d"),
            _polygon_bounds(polygon_pixels) if polygon_pixels else None,
        )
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
        closed_interior = _detect_closed_bubble_interior(output, normalized)
        if closed_interior is None:
            logger.info(
                "Bubble %d has no verified closed monochrome interior; using box-based renderer",
                index,
            )
        try:
            layout, layout_status = _layout_text(
                normalized,
                output.size,
                font_path or "",
                metrics,
                closed_interior,
            )
        except Exception:
            layout_errors += 1
            logger.exception("Bubble %d layout failed", index)
            _log_bubble(index, bubble, "skipped: layout exception", font_path, logging.ERROR)
            continue
        if layout is None and closed_interior is not None:
            logger.warning(
                "Bubble %d closed-interior layout failed (%s); retrying box-based layout",
                index,
                layout_status,
            )
            try:
                layout, layout_status = _layout_text(
                    normalized,
                    output.size,
                    font_path or "",
                    metrics,
                )
            except Exception:
                layout_errors += 1
                logger.exception("Bubble %d box-based fallback layout failed", index)
                _log_bubble(index, bubble, "skipped: layout exception", font_path, logging.ERROR)
                continue
        if layout is None:
            if layout_status.startswith("invalid_geometry"):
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
        logger.info(
            "Bubble %d layout pixels: source_box=%r placement_box=%r "
            "polygon_bounds=%r text_box=%r",
            index,
            box_pixels,
            placement_pixels,
            _polygon_bounds(layout.polygon),
            layout.text_box,
        )

        inpaint_status = "not_attempted"
        try:
            output, inpaint_status = _erase_original_text(output, normalized, closed_interior)
            if inpaint_status == "inpainted":
                inpainted_count += 1
            elif inpaint_status == "filled_closed_bubble":
                closed_bubble_fills += 1
            elif inpaint_status == "invalid_geometry":
                inpaint_skipped_geometry += 1
            elif inpaint_status == "empty_ink_mask":
                skipped_ink_masks += 1
        except Exception as exc:
            inpaint_status = f"error:{type(exc).__name__}"
            inpaint_errors += 1
            logger.exception("Bubble %d original-text inpainting failed", index)

        try:
            x1, y1, x2, y2 = layout.text_box
            total_height = layout.line_height * len(layout.lines)
            y = (
                layout.line_top
                if layout.line_top is not None
                else y1 + (y2 - y1 - total_height) // 2
            )
            text_layer = Image.new("RGBA", output.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(text_layer)
            for line_index, line in enumerate(layout.lines):
                line_width = draw.textlength(line, font=layout.font)
                line_center = (
                    layout.line_centers[line_index]
                    if layout.line_centers is not None
                    else (x1 + x2) / 2
                )
                draw.text(
                    (line_center - line_width / 2, y),
                    line,
                    font=layout.font,
                    fill=layout.color,
                )
                y += layout.line_height
            clip_mask = (
                layout.clip_mask
                if layout.clip_mask is not None
                else _bubble_mask(output.size, layout.polygon)
            )
            text_layer.putalpha(
                ImageChops.multiply(
                    text_layer.getchannel("A"),
                    clip_mask,
                )
            )
            if text_layer.getchannel("A").getbbox() is None:
                raise ValueError("Translated text was fully clipped by its placement polygon")
            output = Image.alpha_composite(output.convert("RGBA"), text_layer).convert("RGB")
            drawn_count += 1
            _log_bubble(index, bubble, f"drawn; erase={inpaint_status}", font_path)
        except Exception:
            draw_errors += 1
            logger.exception("Bubble %d text drawing failed", index)
            _log_bubble(index, bubble, "skipped: draw exception", font_path, logging.ERROR)

    if DEBUG_DRAW_BOXES:
        debug_draw = ImageDraw.Draw(output)
        line_width = max(1, min(4, round(min(width, height) / 400)))
        for index, bubble in enumerate(bubbles, start=1):
            if not isinstance(bubble, dict):
                continue
            bounds = _pixel_box(bubble.get("box_2d", []), width, height)
            if bounds is None:
                _log_bubble(index, bubble, "debug box skipped: invalid box_2d", font_path, logging.WARNING)
                continue
            x1, y1, x2, y2 = bounds
            debug_draw.rectangle(
                (x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)),
                outline=(255, 0, 0),
                width=line_width,
            )
            logger.info(
                "DEBUG_DRAW_BOXES bubble=%d box_2d_raw=%r box_2d_pixels=%r",
                index,
                bubble.get("box_2d"),
                bounds,
            )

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
        closed_bubble_fills=closed_bubble_fills,
    )
    logger.info(
        "Rendered image %dx%d: detected=%d inpainted=%d drawn=%d skipped_geometry=%d "
        "skipped_colors=%d skipped_ink_masks=%d skipped_font_fit=%d "
        "inpaint_skipped_geometry=%d inpaint_errors=%d draw_errors=%d layout_errors=%d "
        "closed_bubble_fills=%d font_path=%r",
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
        closed_bubble_fills,
        stats.font_path,
    )
    return result.getvalue(), stats
