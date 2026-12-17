import unittest

from app.scraper import (
    _extract_images,
    _mangadex_chapter_id,
    _pixiv_image_urls,
    _pixiv_illustration_id,
    _is_mangadex_challenge_redirect,
    _mangadex_image_urls,
)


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

    def test_extracts_pixiv_artwork_id_and_rejects_non_artwork_pages(self):
        self.assertEqual(
            _pixiv_illustration_id("https://www.pixiv.net/en/artworks/67350861#1"),
            "67350861",
        )
        self.assertIsNone(_pixiv_illustration_id("https://www.pixiv.net/users/123"))
        self.assertIsNone(_pixiv_illustration_id("https://evil.example/en/artworks/67350861"))

    def test_uses_pixiv_original_urls_instead_of_service_icons(self):
        payload = {
            "error": False,
            "body": [
                {"urls": {
                    "original": "https://i.pximg.net/img-original/page_0.png",
                    "regular": "https://i.pximg.net/img-master/page_0.jpg",
                }},
                {"urls": {
                    "original": "",
                    "regular": "https://i.pximg.net/img-master/page_1.jpg",
                }},
                {"urls": {
                    "original": "https://s.pximg.net/common/images/services/pixiv20250124.png",
                }},
            ],
        }

        self.assertEqual(
            _pixiv_image_urls(payload),
            [
                "https://i.pximg.net/img-original/page_0.png",
                "https://i.pximg.net/img-master/page_1.jpg",
            ],
        )

    def test_ignores_mangadex_challenge_assets(self):
        html = """
        <img src="/edge/challenge-assets/favicon.svg">
        <img src="/pages/1.jpg">
        """

        self.assertEqual(
            _extract_images(html, "https://mangadex.org/chapter/abc"),
            ["https://mangadex.org/pages/1.jpg"],
        )

    def test_extracts_naver_episode_images_without_episode_list_thumbnails(self):
        html = """
        <div class="episode_list">
          <img src="https://image-comic.pstatic.net/webtoon/747271/1/thumbnail_1.jpg">
          <img src="https://image-comic.pstatic.net/webtoon/747271/336/thumbnail_336.jpg">
        </div>
        <div id="sectionContWide" class="wt_viewer">
          <img src="https://image-comic.pstatic.net/webtoon/747271/336/page_1.jpg">
          <img src="https://image-comic.pstatic.net/webtoon/747271/336/page_2.jpg">
        </div>
        """

        self.assertEqual(
            _extract_images(
                html,
                "https://comic.naver.com/webtoon/detail?titleId=747271&no=336&week=thu",
            ),
            [
                "https://image-comic.pstatic.net/webtoon/747271/336/page_1.jpg",
                "https://image-comic.pstatic.net/webtoon/747271/336/page_2.jpg",
            ],
        )

    def test_naver_page_without_viewer_does_not_fall_back_to_thumbnails(self):
        html = """
        <div class="episode_list">
          <img src="https://image-comic.pstatic.net/webtoon/747271/1/thumbnail_1.jpg">
        </div>
        """

        self.assertEqual(
            _extract_images(
                html,
                "https://comic.naver.com/webtoon/detail?titleId=747271&no=336&week=thu",
            ),
            [],
        )

    def test_extracts_mangadex_chapter_id_only_from_chapter_urls(self):
        chapter_id = "fb8d7dea-a5b6-42c2-9939-c922aa8e674a"

        self.assertEqual(
            _mangadex_chapter_id(f"https://mangadex.org/chapter/{chapter_id}"),
            chapter_id,
        )
        self.assertIsNone(_mangadex_chapter_id("https://mangadex.org/title/abc"))
        self.assertIsNone(_mangadex_chapter_id(f"https://evil.example/chapter/{chapter_id}"))

    def test_detects_mangadex_anti_bot_challenge_redirects(self):
        self.assertTrue(
            _is_mangadex_challenge_redirect(
                "https://mangadex.org/edge/challenge?src=api"
            )
        )
        self.assertFalse(
            _is_mangadex_challenge_redirect(
                "https://uploads.mangadex.org/data/chapter/page.jpg"
            )
        )

    def test_builds_mangadex_page_urls_from_at_home_response(self):
        payload = {
            "baseUrl": "https://uploads.mangadex.org",
            "chapter": {
                "hash": "0123456789abcdef",
                "data": ["page-1.jpg", "page 2.webp"],
            },
        }

        self.assertEqual(
            _mangadex_image_urls(payload),
            [
                "https://uploads.mangadex.org/data/0123456789abcdef/page-1.jpg",
                "https://uploads.mangadex.org/data/0123456789abcdef/page%202.webp",
            ],
        )

    def test_rejects_untrusted_mangadex_image_host(self):
        payload = {
            "baseUrl": "https://127.0.0.1",
            "chapter": {"hash": "0123456789abcdef", "data": ["page.jpg"]},
        }

        with self.assertRaises(ValueError):
            _mangadex_image_urls(payload)


if __name__ == "__main__":
    unittest.main()
