import json
import logging
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_FALLBACK_MODELS, GEMINI_MODEL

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
    model_chain = list(dict.fromkeys([GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]))
    response = None
    last_error = None
    for model_index, model in enumerate(model_chain):
        for attempt in range(MAX_GEMINI_ATTEMPTS):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                break
            except genai_errors.APIError as exc:
                if exc.code not in RETRYABLE_GEMINI_CODES:
                    raise
                last_error = exc
                if attempt < MAX_GEMINI_ATTEMPTS - 1:
                    delay = 2 ** attempt
                    logger.warning(
                        "Gemini model %s returned HTTP %s; retrying in %s seconds (%s/%s)",
                        model,
                        exc.code,
                        delay,
                        attempt + 1,
                        MAX_GEMINI_ATTEMPTS - 1,
                    )
                    time.sleep(delay)
                    continue
                if model_index < len(model_chain) - 1:
                    logger.warning(
                        "Gemini model %s remained unavailable; trying fallback model %s",
                        model,
                        model_chain[model_index + 1],
                    )
        if response is not None:
            break
    if response is None:
        if last_error is not None:
            raise last_error
        raise RuntimeError("Không có model Gemini nào được cấu hình")
    if not response.text:
        raise RuntimeError("Gemini không trả về nội dung")
    return json.loads(response.text)
