from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from fastapi import HTTPException

from app.config import MAX_CHAPTER_IMAGES, MAX_IMAGE_BYTES, MAX_PAGE_BYTES
from app.security import validate_public_url

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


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
    for image in soup.select("img"):
        for attribute in ("data-src", "data-original", "data-lazy-src", "src"):
            source = image.get(attribute)
            if source and not source.startswith(("data:", "blob:")):
                candidates.append(urljoin(page_url, source.strip()))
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
