import io
import unittest

from PIL import Image, ImageDraw

from app.imaging import render_translated_image


class ImageRenderingTests(unittest.TestCase):
    def test_fills_only_inside_ellipse_bubble_and_renders_translation(self):
        source = io.BytesIO()
        Image.new("RGB", (240, 160), "#b0b0b0").save(source, format="PNG")

        result = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [250, 250, 750, 750],
                "bubble_shape": "ellipse",
                "translated_text": "Xin chào bạn",
                "bg_color_hex": "#FFFFFF",
                "text_color_hex": "#000000",
            }],
        )

        with Image.open(io.BytesIO(result)) as rendered:
            self.assertEqual(rendered.format, "PNG")
            self.assertEqual(rendered.size, (240, 160))
            self.assertEqual(rendered.getpixel((0, 0)), (176, 176, 176))
            self.assertEqual(rendered.getpixel((120, 50)), (255, 255, 255))
            self.assertEqual(rendered.getpixel((64, 42)), (176, 176, 176))

    def test_does_not_render_sfx_or_fill_its_box(self):
        source = io.BytesIO()
        Image.new("RGB", (120, 80), "#b0b0b0").save(source, format="PNG")

        result = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [200, 200, 800, 800],
                "bubble_shape": "rectangle",
                "translated_text": "ẦM",
                "is_sfx": True,
                "bg_color_hex": "#FFFFFF",
                "text_color_hex": "#000000",
            }],
        )

        with Image.open(io.BytesIO(result)) as rendered:
            self.assertEqual(rendered.getpixel((60, 40)), (176, 176, 176))

    def test_keeps_long_translation_inside_ellipse_mask(self):
        source = io.BytesIO()
        Image.new("RGB", (120, 80), "#b0b0b0").save(source, format="PNG")

        result = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [200, 200, 800, 800],
                "bubble_shape": "ellipse",
                "translated_text": "MỘT CÂU THOẠI DÀI ĐƯỢC TỰ ĐỘNG NGẮT DÒNG",
                "bg_color_hex": "#FFFFFF",
                "text_color_hex": "#000000",
            }],
        )

        expected_mask = Image.new("L", (120, 80), 0)
        ImageDraw.Draw(expected_mask).ellipse((25, 17, 95, 63), fill=255)
        with Image.open(io.BytesIO(result)) as rendered:
            for y in range(80):
                for x in range(120):
                    if not expected_mask.getpixel((x, y)):
                        self.assertEqual(rendered.getpixel((x, y)), (176, 176, 176))


if __name__ == "__main__":
    unittest.main()
