import io
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.imaging import (
    _detect_closed_bubble_interior,
    _erase_original_text,
    _font_path,
    _layout_text,
    _normalize_translated_text,
    _normalize_bubble_colors,
    _pixel_box,
    _pixel_polygon,
    _wrap_text,
    render_translated_image,
)


def rectangle_polygon(ymin: int, xmin: int, ymax: int, xmax: int) -> list[list[int]]:
    return [[ymin, xmin], [ymin, xmax], [ymax, xmax], [ymax, xmin]]


def ellipse_polygon(ymin: int, xmin: int, ymax: int, xmax: int, points: int = 32) -> list[list[int]]:
    center_y, center_x = (ymin + ymax) / 2, (xmin + xmax) / 2
    radius_y, radius_x = (ymax - ymin) / 2, (xmax - xmin) / 2
    return [
        [
            round(center_y + radius_y * math.sin(2 * math.pi * index / points)),
            round(center_x + radius_x * math.cos(2 * math.pi * index / points)),
        ]
        for index in range(points)
    ]


def closed_bubble_fixture(background: str = "#FFFFFF", open_gap: bool = False):
    outside = "#D8D8D8" if background == "#FFFFFF" else "#FFFFFF"
    ink = "#000000" if background == "#FFFFFF" else "#FFFFFF"
    image = Image.new("RGB", (220, 180), outside)
    draw = ImageDraw.Draw(image)
    draw.ellipse((45, 20, 175, 160), fill=background, outline=ink, width=4)
    draw.text((90, 78), "OLD", fill=ink)
    if open_gap:
        draw.rectangle((103, 16, 117, 24), fill=outside)
    bubble = {
        "box_2d": [280, 340, 720, 660],
        "placement_box_2d": [180, 180, 820, 820],
        "placement_polygon_2d": ellipse_polygon(110, 200, 890, 800),
        "translated_text": "Nghe tin cả làng bị tấn công nên ta đến xem thử.",
        "bg_color_hex": background,
        "text_color_hex": ink,
        "source_text_color_hex": ink,
        "source_outline_color_hex": ink,
    }
    return image, bubble


class ImageRenderingTests(unittest.TestCase):
    def test_pixel_box_clamps_and_swaps_normalized_coordinates(self):
        self.assertEqual(_pixel_box([800, 1100, -100, -50], 100, 200), (0, 0, 100, 200))
        self.assertEqual(_pixel_box([0.1, 0.2, 0.3, 0.4], 100, 200), (20, 20, 40, 60))
        self.assertEqual(_pixel_box([100, 200, 300, 400], 100, 200), (20, 20, 40, 60))
        self.assertEqual(_pixel_box([1100, 1200, 1500, 1600], 3000, 2000), (1200, 1100, 1600, 1500))

    def test_word_wrap_never_splits_a_word(self):
        font = ImageFont.truetype(_font_path(), 18)
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        self.assertEqual(_wrap_text(draw, "Trao yêu thương", font, 10), ["Trao", "yêu", "thương"])

    def test_normalizes_gemini_ellipsis_and_extra_whitespace(self):
        self.assertEqual(
            _normalize_translated_text("  Nghe   nói ...,...   "),
            "Nghe nói...",
        )

    def test_prefers_be_vietnam_pro_medium_from_fonts_directory(self):
        arial = Path("C:/Windows/Fonts/arial.ttf")
        if not arial.is_file():
            self.skipTest("Windows Arial font is unavailable for this preference test")
        with tempfile.TemporaryDirectory() as temp_dir:
            preferred_font = Path(temp_dir) / "BeVietnamPro-Medium.ttf"
            comic_font = Path(temp_dir) / "comic-viet.ttf"
            shutil.copyfile(arial, preferred_font)
            shutil.copyfile(arial, comic_font)
            with patch("app.imaging.FONT_DIR", Path(temp_dir)), patch("app.imaging._FONT_PATH", None):
                self.assertEqual(_font_path(), str(preferred_font))

    def test_oval_layout_uses_inset_polygon_and_smaller_font_cap(self):
        bubble = {
            "box_2d": [400, 450, 600, 550],
            "placement_box_2d": [200, 200, 800, 800],
            "placement_polygon_2d": ellipse_polygon(100, 200, 900, 800),
            "translated_text": "Nghe nói cô ấy vẫn còn sống.",
            "text_color_hex": "#000000",
        }
        metrics = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        layout, _ = _layout_text(bubble, (713, 1009), _font_path(), metrics)

        self.assertIsNotNone(layout)
        original_xs = [point[0] for point in _pixel_polygon(bubble["placement_polygon_2d"], 713, 1009)]
        original_ys = [point[1] for point in _pixel_polygon(bubble["placement_polygon_2d"], 713, 1009)]
        inset_xs = [point[0] for point in layout.polygon]
        inset_ys = [point[1] for point in layout.polygon]
        self.assertGreater(min(inset_xs), min(original_xs))
        self.assertLess(max(inset_xs), max(original_xs))
        self.assertAlmostEqual(
            (max(inset_ys) - min(inset_ys)) / (max(original_ys) - min(original_ys)),
            0.86,
            delta=0.02,
        )
        self.assertLessEqual(layout.font.size, 20)

    def test_vertical_japanese_box_expands_for_vietnamese_typesetting(self):
        source = io.BytesIO()
        Image.new("RGB", (120, 200), "#FFFFFF").save(source, format="PNG")
        bubble = {
            "box_2d": [300, 490, 700, 510],
            "placement_box_2d": [200, 480, 800, 520],
            "placement_polygon_2d": rectangle_polygon(100, 350, 900, 650),
            "translated_text": "Trao yêu thương",
            "bg_color_hex": "#FFFFFF",
            "text_color_hex": "#000000",
        }
        metrics = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        layout, _ = _layout_text(bubble, (120, 200), _font_path(), metrics)
        self.assertIsNotNone(layout)
        self.assertGreater(layout.text_box[2] - layout.text_box[0], 5)
        self.assertAlmostEqual((layout.text_box[0] + layout.text_box[2]) / 2, 60, delta=1)

        result, stats = render_translated_image(
            source.getvalue(),
            [bubble],
        )

        self.assertEqual(stats.drawn_bubbles, 1)
        self.assertEqual(stats.skipped_geometry, 0)
        with Image.open(io.BytesIO(result)) as rendered:
            self.assertNotEqual(rendered.tobytes(), Image.new("RGB", (120, 200), "#FFFFFF").tobytes())

    def test_outside_placement_polygon_does_not_replace_source_x_anchor(self):
        bubble = {
            "box_2d": [400, 200, 600, 400],
            "placement_box_2d": [200, 400, 800, 600],
            "placement_polygon_2d": rectangle_polygon(100, 400, 900, 800),
            "translated_text": "Tiếng Việt",
            "bg_color_hex": "#FFFFFF",
            "text_color_hex": "#000000",
        }
        metrics = ImageDraw.Draw(Image.new("RGB", (1, 1)))

        layout, _ = _layout_text(bubble, (200, 100), _font_path(), metrics)

        self.assertIsNotNone(layout)
        self.assertAlmostEqual((layout.text_box[0] + layout.text_box[2]) / 2, 100, delta=1)

    def test_long_translation_expands_into_available_bubble_width(self):
        bubble = {
            "box_2d": [400, 300, 600, 500],
            "placement_box_2d": [350, 300, 650, 500],
            "placement_polygon_2d": rectangle_polygon(200, 200, 800, 800),
            "translated_text": "This is a very long translation that needs more room",
            "bg_color_hex": "#FFFFFF",
            "text_color_hex": "#000000",
        }
        metrics = ImageDraw.Draw(Image.new("RGB", (1, 1)))

        layout, _ = _layout_text(bubble, (300, 160), _font_path(), metrics)

        self.assertIsNotNone(layout)
        self.assertGreater(layout.text_box[2] - layout.text_box[0], 60)

    def test_font_size_scales_with_page_width_for_long_dialogue(self):
        bubble = {
            "box_2d": [400, 450, 600, 550],
            "placement_box_2d": [250, 250, 750, 750],
            "placement_polygon_2d": rectangle_polygon(250, 250, 750, 750),
            "translated_text": "Ta cũng giống cô rồi đấy, trông ngầu đúng không?",
            "bg_color_hex": "#FFFFFF",
            "text_color_hex": "#000000",
        }
        metrics = ImageDraw.Draw(Image.new("RGB", (1, 1)))

        layout, _ = _layout_text(bubble, (713, 1009), _font_path(), metrics)

        self.assertIsNotNone(layout)
        self.assertLessEqual(layout.font.size, 22)
        self.assertLessEqual(len(layout.lines), 4)

    def test_original_text_erasure_does_not_require_placement_geometry(self):
        image = Image.new("RGB", (160, 100))
        pixels = image.load()
        for y in range(100):
            for x in range(160):
                shade = 150 + x // 4
                pixels[x, y] = (shade, shade, shade)
        ImageDraw.Draw(image).text((25, 40), "OLD", fill="#000000")
        bubble = {
            "box_2d": [390, 140, 620, 370],
            "bg_color_hex": "#B0B0B0",
            "source_text_color_hex": "#000000",
            "source_outline_color_hex": "#B0B0B0",
        }

        cleaned, status = _erase_original_text(image, bubble)

        self.assertEqual(status, "inpainted")
        restored_pixel = cleaned.getpixel((30, 45))
        self.assertLessEqual(max(abs(channel - 157) for channel in restored_pixel), 2)
        self.assertEqual(cleaned.getpixel((10, 45)), image.getpixel((10, 45)))

    def test_erase_box_padding_catches_ink_just_outside_source_box(self):
        image = Image.new("RGB", (160, 100))
        pixels = image.load()
        for y in range(100):
            for x in range(160):
                shade = 150 + x // 4
                pixels[x, y] = (shade, shade, shade)
        draw = ImageDraw.Draw(image)
        draw.text((30, 40), "OLD", fill="#000000")
        draw.point((31, 37), fill="#000000")
        bubble = {
            "box_2d": [390, 200, 620, 340],
            "bg_color_hex": "#9D9D9D",
            "source_text_color_hex": "#000000",
            "source_outline_color_hex": "#9D9D9D",
        }

        cleaned, status = _erase_original_text(image, bubble)

        self.assertEqual(status, "inpainted")
        for point in ((31, 37), (31, 45)):
            restored_pixel = cleaned.getpixel(point)
            expected_shade = 150 + point[0] // 4
            self.assertLessEqual(max(abs(channel - expected_shade) for channel in restored_pixel), 3)

    def test_expands_erase_mask_for_faint_ink_on_uniform_background(self):
        image = Image.new("RGB", (100, 80), "#FFFFFF")
        draw = ImageDraw.Draw(image)
        draw.rectangle((49, 39, 50, 41), fill="#000000")
        draw.point((51, 40), fill="#A0A0A0")
        bubble = {
            "box_2d": [300, 300, 700, 700],
            "placement_polygon_2d": rectangle_polygon(200, 200, 800, 800),
            "bg_color_hex": "#FFFFFF",
            "source_text_color_hex": "#000000",
            "source_outline_color_hex": "#FFFFFF",
        }

        cleaned, status = _erase_original_text(image, bubble)

        self.assertEqual(status, "inpainted")
        self.assertGreater(min(cleaned.getpixel((51, 40))), 200)

    def test_closed_white_bubble_is_filled_and_translation_uses_per_line_widths(self):
        source, bubble = closed_bubble_fixture()
        interior = _detect_closed_bubble_interior(source, bubble)

        self.assertIsNotNone(interior)
        self.assertGreaterEqual(interior.area_ratio, 0.4)
        self.assertLessEqual(interior.area_ratio, 4.0)
        cleaned, erase_status = _erase_original_text(source, bubble, interior)
        x1, y1, x2, y2 = interior.bounds
        cleaned_pixels = np.asarray(cleaned)[y1:y2, x1:x2]
        self.assertEqual(erase_status, "filled_closed_bubble")
        self.assertTrue((cleaned_pixels[interior.fill_mask > 0] == (255, 255, 255)).all())
        self.assertEqual(cleaned.getpixel((45, 90)), (0, 0, 0))

        metrics = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        layout, status = _layout_text(
            bubble,
            source.size,
            _font_path(),
            metrics,
            interior,
        )
        self.assertEqual(status, "ready_closed_bubble")
        self.assertIsNotNone(layout)
        self.assertEqual(len(layout.lines), len(layout.line_centers))
        self.assertIsNotNone(layout.clip_mask)

        source_buffer = io.BytesIO()
        source.save(source_buffer, format="PNG")
        output, stats = render_translated_image(source_buffer.getvalue(), [bubble])
        self.assertEqual(stats.closed_bubble_fills, 1)
        self.assertEqual(stats.inpainted_bubbles, 0)
        self.assertEqual(stats.drawn_bubbles, 1)
        with Image.open(io.BytesIO(output)) as rendered:
            self.assertEqual(rendered.getpixel((45, 90)), (0, 0, 0))

    def test_closed_black_bubble_uses_black_fill(self):
        source, bubble = closed_bubble_fixture("#000000")
        interior = _detect_closed_bubble_interior(source, bubble)

        self.assertIsNotNone(interior)
        cleaned, status = _erase_original_text(source, bubble, interior)
        x1, y1, x2, y2 = interior.bounds
        cleaned_pixels = np.asarray(cleaned)[y1:y2, x1:x2]

        self.assertEqual(status, "filled_closed_bubble")
        self.assertTrue((cleaned_pixels[interior.fill_mask > 0] == (0, 0, 0)).all())
        self.assertEqual(cleaned.getpixel((45, 90)), (255, 255, 255))

    def test_closed_bubble_touching_image_edge_keeps_outline_and_page_art(self):
        edge_cases = [
            ((-45, 20, 115, 160), (35, 90), (113, 90)),
            ((105, 20, 265, 160), (185, 90), (107, 90)),
            ((40, -40, 180, 100), (110, 30), (110, 97)),
            ((40, 80, 180, 220), (110, 150), (110, 83)),
        ]
        for ellipse_bounds, center, outline_point in edge_cases:
            with self.subTest(edge=ellipse_bounds):
                image = Image.new("RGB", (220, 180), "#D8D8D8")
                draw = ImageDraw.Draw(image)
                draw.ellipse(ellipse_bounds, fill="#FFFFFF", outline="#000000", width=4)
                draw.text((center[0] - 15, center[1] - 5), "OLD", fill="#000000")
                x1, x2 = center[0] - 20, center[0] + 20
                y1, y2 = center[1] - 18, center[1] + 18
                bubble = {
                    "box_2d": [
                        round(y1 / 180 * 1000),
                        round(x1 / 220 * 1000),
                        round(y2 / 180 * 1000),
                        round(x2 / 220 * 1000),
                    ],
                    "translated_text": "Ngoan lắm.",
                    "bg_color_hex": "#FFFFFF",
                    "text_color_hex": "#000000",
                    "source_text_color_hex": "#000000",
                    "source_outline_color_hex": "#000000",
                }

                interior = _detect_closed_bubble_interior(image, bubble)

                self.assertIsNotNone(interior)
                cleaned, status = _erase_original_text(image, bubble, interior)

                self.assertEqual(status, "filled_closed_bubble")
                self.assertEqual(cleaned.getpixel(outline_point), image.getpixel(outline_point))
                self.assertEqual(cleaned.getpixel((5, 5)), image.getpixel((5, 5)))

    def test_vertical_narration_erases_neighboring_column_without_touching_art(self):
        image = Image.new("RGB", (180, 200), "#FFFFFF")
        draw = ImageDraw.Draw(image)
        for y in range(50, 151, 25):
            draw.rectangle((84, y, 87, y + 8), fill="#000000")
            draw.rectangle((66, y, 69, y + 8), fill="#000000")
        draw.line((49, 45, 49, 155), fill="#000000", width=3)
        bubble = {
            "box_2d": [200, 450, 800, 510],
            "is_narration": True,
            "bg_color_hex": "#FFFFFF",
            "source_text_color_hex": "#000000",
            "source_outline_color_hex": "#FFFFFF",
        }

        cleaned, status = _erase_original_text(image, bubble)

        self.assertEqual(status, "inpainted")
        for y in range(54, 160, 25):
            self.assertEqual(cleaned.getpixel((67, y)), (255, 255, 255))
            self.assertEqual(cleaned.getpixel((85, y)), (255, 255, 255))
        self.assertEqual(cleaned.getpixel((49, 100)), (0, 0, 0))

    def test_open_bubble_falls_back_to_box_based_renderer(self):
        source, bubble = closed_bubble_fixture(open_gap=True)

        self.assertIsNone(_detect_closed_bubble_interior(source, bubble))

    def test_debug_draw_boxes_adds_red_outline_at_normalized_box(self):
        source = io.BytesIO()
        original = Image.new("RGB", (100, 100), "#FFFFFF")
        original.save(source, format="PNG")
        bubble = {
            "box_2d": [100, 100, 900, 900],
            "placement_box_2d": [200, 200, 800, 800],
            "placement_polygon_2d": rectangle_polygon(200, 200, 800, 800),
            "translated_text": "OK",
            "bg_color_hex": "#FFFFFF",
            "text_color_hex": "#000000",
        }

        with patch("app.imaging.DEBUG_DRAW_BOXES", True):
            result, stats = render_translated_image(source.getvalue(), [bubble])

        self.assertEqual(stats.drawn_bubbles, 1)
        with Image.open(io.BytesIO(result)) as rendered:
            self.assertEqual(rendered.getpixel((10, 10)), (255, 0, 0))

    def test_color_fallback_and_invalid_bubble_do_not_block_other_bubbles(self):
        source = io.BytesIO()
        Image.new("RGB", (120, 80), "#b0b0b0").save(source, format="PNG")
        valid_bubble = {
            "box_2d": [600, 600, 400, 400],
            "placement_box_2d": [700, 700, 300, 300],
            "placement_polygon_2d": rectangle_polygon(300, 300, 700, 700),
            "translated_text": "Tiếng Việt",
            "bg_color_hex": "#000000",
            "text_color_hex": "#000000",
        }
        normalized = _normalize_bubble_colors(valid_bubble)
        self.assertEqual(normalized["bg_color_hex"], "#FFFFFF")
        self.assertEqual(normalized["text_color_hex"], "#000000")

        with self.assertLogs("app.imaging", level="INFO") as captured:
            result, stats = render_translated_image(
                source.getvalue(),
                [
                    {
                        **valid_bubble,
                        "box_2d": None,
                        "placement_box_2d": None,
                        "placement_polygon_2d": None,
                    },
                    valid_bubble,
                ],
            )

        self.assertTrue(_font_path())
        self.assertEqual(stats.drawn_bubbles, 1)
        self.assertEqual(stats.skipped_geometry, 1)
        logs = "\n".join(captured.output)
        self.assertIn("skipped: invalid_geometry", logs)
        self.assertIn("box_2d=", logs)
        self.assertIn("box_2d_pixels=", logs)
        self.assertIn("bg_color_hex=", logs)
        self.assertIn("text_color_hex=", logs)
        self.assertIn("translated_text=", logs)
        self.assertIn("font_path=", logs)
        with Image.open(io.BytesIO(result)) as rendered:
            self.assertNotEqual(rendered.tobytes(), Image.new("RGB", (120, 80), "#b0b0b0").tobytes())

    def test_removes_original_text_without_replacing_bubble_background(self):
        source = io.BytesIO()
        base = Image.new("RGB", (160, 100))
        pixels = base.load()
        for y in range(100):
            for x in range(160):
                shade = 150 + x // 4
                pixels[x, y] = (shade, shade, shade)
        draw = ImageDraw.Draw(base)
        draw.text((25, 40), "OLD", fill="#000000")
        base.save(source, format="PNG")

        result, stats = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [390, 140, 620, 370],
                "placement_box_2d": [300, 300, 700, 700],
                "placement_polygon_2d": ellipse_polygon(100, 100, 900, 900),
                "translated_text": "OK",
                "bg_color_hex": "#B0B0B0",
                "text_color_hex": "#000000",
                "source_text_color_hex": "#000000",
                "source_outline_color_hex": "#B0B0B0",
            }],
        )

        with Image.open(io.BytesIO(result)) as rendered:
            self.assertEqual(rendered.format, "PNG")
            self.assertEqual(rendered.size, (160, 100))
            self.assertEqual(rendered.getpixel((5, 5)), (151, 151, 151))
            self.assertEqual(rendered.getpixel((60, 30)), (165, 165, 165))
            restored_pixel = rendered.getpixel((30, 45))
            self.assertLessEqual(max(abs(channel - 157) for channel in restored_pixel), 2)
        self.assertEqual(stats.inpainted_bubbles, 1)
        self.assertEqual(stats.drawn_bubbles, 1)

    def test_renders_sfx_when_passed_for_translation(self):
        source = io.BytesIO()
        original = Image.new("RGB", (120, 80), "#b0b0b0")
        source_image = io.BytesIO()
        original.save(source_image, format="PNG")

        result, stats = render_translated_image(
            source_image.getvalue(),
            [{
                "box_2d": [400, 400, 600, 600],
                "placement_box_2d": [300, 300, 700, 700],
                "placement_polygon_2d": rectangle_polygon(100, 100, 900, 900),
                "translated_text": "ẦM",
                "is_sfx": True,
                "bg_color_hex": "#FFFFFF",
                "text_color_hex": "#000000",
                "source_text_color_hex": "#000000",
                "source_outline_color_hex": "#FFFFFF",
            }],
        )

        with Image.open(io.BytesIO(result)) as rendered:
            self.assertNotEqual(rendered.tobytes(), original.tobytes())
        self.assertEqual(stats.drawn_bubbles, 1)

    def test_removes_colored_ink_when_model_reports_text_outline_color(self):
        source = io.BytesIO()
        base = Image.new("RGB", (160, 100), "#303030")
        ImageDraw.Draw(base).text((25, 40), "OLD", fill="#B41414")
        ImageDraw.Draw(base).rectangle((68, 49, 72, 53), fill="#583030")
        base.save(source, format="PNG")

        result, stats = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [390, 140, 620, 500],
                "placement_box_2d": [300, 300, 700, 700],
                "placement_polygon_2d": ellipse_polygon(100, 100, 900, 900),
                "translated_text": "OK",
                "bg_color_hex": "#303030",
                "text_color_hex": "#FFFFFF",
                "source_text_color_hex": "#B41414",
                "source_outline_color_hex": "#FFFFFF",
            }],
        )

        with Image.open(io.BytesIO(result)) as rendered:
            pixel = rendered.getpixel((30, 45))
            self.assertNotEqual(pixel, (180, 20, 20))
            self.assertEqual(rendered.getpixel((70, 51)), (88, 48, 48))
        self.assertEqual(stats.inpainted_bubbles, 1)
        self.assertEqual(stats.drawn_bubbles, 1)

    def test_keeps_long_translation_inside_ellipse_mask(self):
        source = io.BytesIO()
        Image.new("RGB", (120, 80), "#b0b0b0").save(source, format="PNG")

        result, stats = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [400, 400, 600, 600],
                "placement_box_2d": [300, 300, 700, 700],
                "placement_polygon_2d": ellipse_polygon(100, 100, 900, 900),
                "translated_text": "MỘT CÂU THOẠI DÀI ĐƯỢC TỰ ĐỘNG NGẮT DÒNG",
                "bg_color_hex": "#FFFFFF",
                "text_color_hex": "#000000",
                "source_text_color_hex": "#000000",
                "source_outline_color_hex": "#FFFFFF",
            }],
        )

        expected_mask = Image.new("L", (120, 80), 0)
        expected_points = [
            (int(x * 120 / 1000), int(y * 80 / 1000))
            for y, x in ellipse_polygon(100, 100, 900, 900)
        ]
        ImageDraw.Draw(expected_mask).polygon(expected_points, fill=255)
        with Image.open(io.BytesIO(result)) as rendered:
            for y in range(80):
                for x in range(120):
                    if not expected_mask.getpixel((x, y)):
                        self.assertEqual(rendered.getpixel((x, y)), (176, 176, 176))
        self.assertEqual(stats.drawn_bubbles, 1)

    def test_clips_translation_to_bubble_polygon_when_safe_box_is_too_large(self):
        source = io.BytesIO()
        original = Image.new("RGB", (120, 80), "#FFFFFF")
        ImageDraw.Draw(original).text((50, 35), "OLD", fill="#000000")
        original.save(source, format="PNG")

        result, stats = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [100, 100, 900, 900],
                "placement_box_2d": [100, 100, 900, 900],
                "placement_polygon_2d": rectangle_polygon(300, 300, 700, 700),
                "translated_text": "Ngoài bong bóng",
                "bg_color_hex": "#FFFFFF",
                "text_color_hex": "#000000",
                "source_text_color_hex": "#000000",
                "source_outline_color_hex": "#FFFFFF",
            }],
        )

        with Image.open(io.BytesIO(result)) as rendered:
            self.assertNotEqual(rendered.tobytes(), original.tobytes())
            expected_mask = Image.new("L", (120, 80), 0)
            points = [
                (int(x * 120 / 1000), int(y * 80 / 1000))
                for y, x in rectangle_polygon(300, 300, 700, 700)
            ]
            ImageDraw.Draw(expected_mask).polygon(points, fill=255)
            for y in range(80):
                for x in range(120):
                    if not expected_mask.getpixel((x, y)):
                        self.assertEqual(rendered.getpixel((x, y)), original.getpixel((x, y)))
        self.assertEqual(stats.drawn_bubbles, 1)


if __name__ == "__main__":
    unittest.main()
