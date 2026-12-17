import base64
import io
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException
from PIL import Image

from app.imaging import RenderStats
from app.main import TranslateRequest, translate


def png_bytes() -> bytes:
    image = io.BytesIO()
    Image.new("RGB", (4, 4), "#FFFFFF").save(image, format="PNG")
    return image.getvalue()


class TranslationEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.request = TranslateRequest(image_url="https://example.com/page.png")
        self.bubble = {
            "id": 1,
            "box_2d": [100, 100, 300, 300],
            "original_text": "Hello",
            "translated_text": "Xin chào",
            "is_sfx": False,
        }

    def patches(self, stats: RenderStats):
        return (
            patch("app.main.validate_public_url"),
            patch("app.main.fetch_image", new=AsyncMock(return_value=(png_bytes(), "image/png"))),
            patch("app.main.analyze_page", new=Mock(return_value={"bubbles": [self.bubble]})),
            patch(
                "app.main.render_translated_image",
                new=Mock(return_value=(png_bytes(), stats)),
            ),
        )

    async def test_rejects_response_when_no_text_was_drawn(self):
        stats = RenderStats(1, 0, 0, 0, 0, 1, 0, "font.ttf")
        patches = self.patches(stats)
        with patches[0], patches[1], patches[2], patches[3]:
            with self.assertRaises(HTTPException) as context:
                await translate(self.request)

        self.assertEqual(context.exception.status_code, 502)
        self.assertIn("No translated text was rendered", context.exception.detail)

    async def test_returns_rendered_png_and_counts(self):
        stats = RenderStats(1, 1, 1, 0, 0, 0, 0, "font.ttf")
        patches = self.patches(stats)
        with patches[0], patches[1], patches[2], patches[3]:
            response = await translate(self.request)

        self.assertEqual(response["mime_type"], "image/png")
        self.assertEqual(response["detected_bubble_count"], 1)
        self.assertEqual(response["rendered_bubble_count"], 1)
        self.assertTrue(response["render_id"])
        self.assertEqual(base64.b64decode(response["image_base64"]), png_bytes())


if __name__ == "__main__":
    unittest.main()
