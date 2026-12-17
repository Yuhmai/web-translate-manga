import unittest

from app.scraper import _extract_images


class ChapterImageExtractionTests(unittest.TestCase):
    def test_extracts_lazy_loaded_images_in_document_order(self):
        html = """
        <main>
          <img data-src="/pages/1.jpg" src="placeholder.gif">
          <img src="/pages/2.png">
          <img data-src="/pages/1.jpg">
        </main>
        """

        self.assertEqual(
            _extract_images(html, "https://manga.example/chapter/4"),
            [
                "https://manga.example/pages/1.jpg",
                "https://manga.example/pages/2.png",
            ],
        )

    def test_uses_first_srcset_candidate(self):
        html = '<img srcset="/p/1.webp 1x, /p/2.webp 2x">'

        self.assertEqual(
            _extract_images(html, "https://manga.example/chapter/4"),
            ["https://manga.example/p/1.webp"],
        )


if __name__ == "__main__":
    unittest.main()
