import re
from urllib.parse import quote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from fastapi import HTTPException

from app.config import MAX_CHAPTER_IMAGES, MAX_IMAGE_BYTES, MAX_PAGE_BYTES
from app.security import validate_public_url

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
MANGADEX_CHAPTER_PATH = re.compile(
    r"^/chapter/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})/?$"
)
PIXIV_ARTWORK_PATH = re.compile(r"^/(?:[a-z]{2}/)?artworks/(\d+)/?$")


async def _get_page(url: str) -> tuple[str, str]:
    current = validate_public_url(url)
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
    async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
        for _ in range(6):
            async with client.stream("GET", current, headers=headers) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Trang trả về chuyển hướng không hợp lệ")
                    current = validate_public_url(urljoin(current, location))
                    continue
                response.raise_for_status()
                chunks = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > MAX_PAGE_BYTES:
                        raise ValueError("Trang chương vượt quá giới hạn kích thước")
                    chunks.append(chunk)
                return b"".join(chunks).decode(response.encoding or "utf-8", errors="replace"), current
    raise ValueError("Trang có quá nhiều lần chuyển hướng")


def _extract_images(html: str, page_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    candidates: list[str] = []
    page_host = urlparse(page_url).hostname
    images = soup.select("img")
    if page_host == "comic.naver.com":
        viewer = soup.select_one("#sectionContWide")
        if viewer is None:
            return []
        images = viewer.select("img")

    for image in images:
        for attribute in ("data-src", "data-original", "data-lazy-src", "src"):
            source = image.get(attribute)
            if source and not source.startswith(("data:", "blob:")):
                resolved = urljoin(page_url, source.strip())
                parsed_source = urlparse(resolved)
                if parsed_source.path.lower().endswith(".svg"):
                    continue
                if (
                    parsed_source.hostname == "s.pximg.net"
                    and parsed_source.path.startswith("/common/images/services/")
                ):
                    continue
                if parsed_source.hostname == "embed.pixiv.net" and parsed_source.path == "/decorate.php":
                    continue
                if (
                    page_host in {"mangadex.org", "www.mangadex.org"}
                    and parsed_source.path.startswith("/edge/challenge-assets/")
                ):
                    continue
                candidates.append(resolved)
                break
        srcset = image.get("data-srcset") or image.get("srcset")
        if srcset:
            candidates.append(urljoin(page_url, srcset.split(",")[0].strip().split()[0]))

    unique: list[str] = []
    seen = set()
    for candidate in candidates:
        if candidate not in seen:
            unique.append(candidate)
            seen.add(candidate)
        if len(unique) >= MAX_CHAPTER_IMAGES:
            break
    return unique


def _mangadex_chapter_id(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.hostname not in {"mangadex.org", "www.mangadex.org"}:
        return None
    match = MANGADEX_CHAPTER_PATH.fullmatch(parsed.path)
    return match.group(1) if match else None


def _pixiv_illustration_id(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.hostname not in {"pixiv.net", "www.pixiv.net"}:
        return None
    match = PIXIV_ARTWORK_PATH.fullmatch(parsed.path)
    return match.group(1) if match else None


def _pixiv_image_urls(payload: dict) -> list[str]:
    if payload.get("error"):
        raise ValueError(f"Pixiv could not return artwork pages: {payload.get('message', 'unknown error')}")
    pages = payload.get("body")
    if not isinstance(pages, list):
        raise ValueError("Pixiv returned an invalid artwork page list")

    images: list[str] = []
    for page in pages[:MAX_CHAPTER_IMAGES]:
        urls = page.get("urls") if isinstance(page, dict) else None
        if not isinstance(urls, dict):
            continue
        candidate = urls.get("original") or urls.get("regular")
        if not isinstance(candidate, str):
            continue
        parsed = urlparse(candidate)
        if parsed.scheme != "https" or parsed.hostname != "i.pximg.net":
            continue
        images.append(validate_public_url(candidate))
    if not images:
        raise ValueError("Pixiv returned no accessible illustration images")
    return images


async def _pixiv_images(illustration_id: str) -> list[str]:
    endpoint = f"https://www.pixiv.net/ajax/illust/{illustration_id}/pages?lang=en"
    headers = {
        "User-Agent": USER_AGENT,
        "Referer": "https://www.pixiv.net/",
        "Accept": "application/json",
        "X-Requested-With": "XMLHttpRequest",
    }
    async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
        response = await client.get(endpoint, headers=headers)
        response.raise_for_status()
        payload = response.json()
    return _pixiv_image_urls(payload)


def _is_mangadex_challenge_redirect(location: str) -> bool:
    parsed = urlparse(location)
    return (
        parsed.hostname in {"mangadex.org", "www.mangadex.org"}
        and parsed.path.startswith("/edge/challenge")
    )


def _mangadex_image_urls(payload: dict) -> list[str]:
    try:
        base_url = payload["baseUrl"].rstrip("/")
        chapter_hash = payload["chapter"]["hash"]
        filenames = payload["chapter"]["data"]
    except (KeyError, TypeError) as exc:
        raise ValueError("MangaDex returned an invalid chapter response") from exc

    parsed_base = urlparse(base_url)
    if parsed_base.scheme != "https" or parsed_base.hostname != "uploads.mangadex.org":
        raise ValueError("MangaDex returned an unexpected image host")
    if not isinstance(chapter_hash, str) or not re.fullmatch(r"[a-fA-F0-9]+", chapter_hash):
        raise ValueError("MangaDex returned an invalid chapter hash")
    if not isinstance(filenames, list) or not all(
        isinstance(filename, str) and filename and "/" not in filename and "\\" not in filename
        for filename in filenames
    ):
        raise ValueError("MangaDex returned an invalid page list")

    return [
        f"{base_url}/data/{chapter_hash}/{quote(filename, safe='')}"
        for filename in filenames[:MAX_CHAPTER_IMAGES]
    ]


async def _mangadex_images(chapter_id: str) -> list[str]:
    endpoint = f"https://api.mangadex.org/at-home/server/{chapter_id}"
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
        response = await client.get(endpoint, headers=headers)
        if response.is_redirect and _is_mangadex_challenge_redirect(
            response.headers.get("location", "")
        ):
            raise ValueError(
                "MangaDex is blocking automated chapter access with an anti-bot challenge. "
                "This app does not bypass that restriction."
            )
        response.raise_for_status()
        payload = response.json()
    return _mangadex_image_urls(payload)


async def _playwright_images(url: str) -> list[str]:
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise ValueError(
            "Không tìm thấy ảnh trong HTML tĩnh. Hãy cài Playwright và chạy "
            "`playwright install chromium` để bật chế độ dự phòng trang JavaScript."
        ) from exc

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page(user_agent=USER_AGENT)

        async def guard(route):
            try:
                validate_public_url(route.request.url)
                await route.continue_()
            except Exception:
                await route.abort()

        await page.route("**/*", guard)
        try:
            await page.goto(validate_public_url(url), wait_until="domcontentloaded", timeout=25000)
            await page.wait_for_timeout(1200)
            html = await page.content()
            final_url = page.url
            validate_public_url(final_url)
            return _extract_images(html, final_url)
        finally:
            await browser.close()


async def extract_chapter_images(url: str) -> list[str]:
    chapter_id = _mangadex_chapter_id(url)
    if chapter_id:
        return [validate_public_url(image) for image in await _mangadex_images(chapter_id)]
    pixiv_illustration_id = _pixiv_illustration_id(url)
    if pixiv_illustration_id:
        return await _pixiv_images(pixiv_illustration_id)

    try:
        html, final_url = await _get_page(url)
        images = _extract_images(html, final_url)
    except (httpx.HTTPError, ValueError):
        images = []
    if not images:
        images = await _playwright_images(url)
    safe_images = []
    for image in images:
        try:
            safe_images.append(validate_public_url(image))
        except HTTPException:
            continue
    return safe_images


async def fetch_image(url: str, referer: str | None = None) -> tuple[bytes, str]:
    current = validate_public_url(url)
    headers = {"User-Agent": USER_AGENT, "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"}
    if referer:
        headers["Referer"] = validate_public_url(referer)

    async with httpx.AsyncClient(timeout=25, follow_redirects=False) as client:
        for _ in range(6):
            async with client.stream("GET", current, headers=headers) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Ảnh trả về chuyển hướng không hợp lệ")
                    current = validate_public_url(urljoin(current, location))
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";")[0].lower()
                if content_type not in {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}:
                    raise ValueError("URL không trả về nội dung ảnh")
                length = response.headers.get("content-length")
                if length and int(length) > MAX_IMAGE_BYTES:
                    raise ValueError("Ảnh vượt quá giới hạn 20 MB")
                chunks = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > MAX_IMAGE_BYTES:
                        raise ValueError("Ảnh vượt quá giới hạn 20 MB")
                    chunks.append(chunk)
                return b"".join(chunks), content_type
    raise ValueError("Ảnh có quá nhiều lần chuyển hướng")
