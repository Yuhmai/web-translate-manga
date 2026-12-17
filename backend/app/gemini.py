import json
import logging
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL

logger = logging.getLogger(__name__)
MAX_GEMINI_ATTEMPTS = 3
RETRYABLE_GEMINI_CODES = {429, 500, 502, 503, 504}

BUBBLE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "bubbles": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    "original_text": {"type": "STRING"},
                    "translated_text": {"type": "STRING"},
                    "is_sfx": {"type": "BOOLEAN"},
                    "bg_color_hex": {"type": "STRING"},
                    "text_color_hex": {"type": "STRING"},
                },
                "required": [
                    "id", "box_2d", "original_text", "translated_text",
                    "is_sfx", "bg_color_hex", "text_color_hex",
                ],
            },
        }
    },
    "required": ["bubbles"],
}

TRANSLATION_PROMPT = """Phân tích trang truyện tranh này. Tìm từng vùng chữ đọc được (lời thoại, suy nghĩ, lời dẫn và hiệu ứng âm thanh), không bỏ sót vùng nào.
Trả về vị trí mỗi vùng dưới dạng box_2d [ymin, xmin, ymax, xmax], tọa độ nguyên chuẩn hóa trong khoảng 0..1000 theo thứ tự trên xuống dưới, trái sang phải.
Dịch tự nhiên sang tiếng Việt, giữ sắc thái và tên riêng nhất quán. Với SFX, dịch ngắn gọn phù hợp hình ảnh. Nếu không đọc được chữ, không tự đoán và bỏ qua vùng đó.
Ước lượng màu nền và màu chữ hiện tại trong vùng. Chỉ trả JSON đúng schema."""


def analyze_page(image_bytes: bytes, mime_type: str) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("Chưa cấu hình GEMINI_API_KEY trong backend/.env")
    client = genai.Client(api_key=GEMINI_API_KEY)
    contents = [
        TRANSLATION_PROMPT,
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
    ]
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=BUBBLE_SCHEMA,
        temperature=0.2,
    )
    for attempt in range(MAX_GEMINI_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=config,
            )
            break
        except genai_errors.APIError as exc:
            if exc.code not in RETRYABLE_GEMINI_CODES or attempt == MAX_GEMINI_ATTEMPTS - 1:
                raise
            delay = 2 ** attempt
            logger.warning(
                "Gemini returned HTTP %s; retrying request in %s seconds (%s/%s)",
                exc.code,
                delay,
                attempt + 1,
                MAX_GEMINI_ATTEMPTS - 1,
            )
            time.sleep(delay)
    if not response.text:
        raise RuntimeError("Gemini không trả về nội dung")
    return json.loads(response.text)
