import io
import unittest

from PIL import Image

from app.imaging import render_translated_image


class ImageRenderingTests(unittest.TestCase):
    def test_renders_translation_and_returns_png(self):
        source = io.BytesIO()
        Image.new("RGB", (240, 160), "#b0b0b0").save(source, format="PNG")

        result = render_translated_image(
            source.getvalue(),
            [{
                "box_2d": [200, 200, 800, 800],
                "translated_text": "Xin chào bạn",
                "bg_color_hex": "#FFFFFF",
                "text_color_hex": "#000000",
            }],
        )

        with Image.open(io.BytesIO(result)) as rendered:
            self.assertEqual(rendered.format, "PNG")
            self.assertEqual(rendered.size, (240, 160))
            self.assertEqual(rendered.getpixel((0, 0)), (176, 176, 176))
            self.assertEqual(rendered.getpixel((55, 39)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
