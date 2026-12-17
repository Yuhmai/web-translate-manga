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
                    "text_box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    "bubble_polygon_2d": {
                        "type": "ARRAY",
                        "items": {
                            "type": "ARRAY",
                            "items": {"type": "INTEGER"},
                        },
                    },
                    "original_text": {"type": "STRING"},
                    "translated_text": {"type": "STRING"},
                    "is_sfx": {"type": "BOOLEAN"},
                    "bg_color_hex": {"type": "STRING"},
                    "text_color_hex": {"type": "STRING"},
                    "text_outline_color_hex": {"type": "STRING"},
                },
                "required": [
                    "id", "box_2d", "text_box_2d", "bubble_polygon_2d",
                    "original_text", "translated_text", "is_sfx", "bg_color_hex",
                    "text_color_hex", "text_outline_color_hex",
                ],
            },
        }
    },
    "required": ["bubbles"],
}

TRANSLATION_PROMPT = """Chỉ tìm lời thoại hoặc suy nghĩ nằm bên trong bong bóng hội thoại. Bỏ qua hoàn toàn SFX, chữ trang trí, biển hiệu, lời dẫn, chữ trên quần áo/nền và mọi chữ không nằm trong bong bóng thoại.
Mỗi mục phải tương ứng với đúng một bong bóng có chữ đọc được. Không đoán chữ mờ hoặc không đọc được.
box_2d là [ymin, xmin, ymax, xmax] chuẩn hóa 0..1000, là hình chữ nhật an toàn nằm HOÀN TOÀN bên trong vùng đặt chữ của bong bóng. Chừa lề ít nhất 15% so với viền và không bao gồm đuôi.
text_box_2d là [ymin, xmin, ymax, xmax] bao trọn TẤT CẢ ký tự gốc, kể cả dấu câu và viền chữ, thêm khoảng đệm khoảng 10% quanh chữ. Không được bỏ sót ký tự ở đầu/cuối hoặc các dòng phía trên/dưới; không mở rộng ra toàn bộ bong bóng.
bubble_polygon_2d là 8-32 đỉnh [y, x] chuẩn hóa 0..1000 theo chiều kim đồng hồ, vẽ sát phía TRONG của viền bong bóng. Không gồm đuôi, viền đen, chữ, SFX hay hình minh họa phía sau. Bốn góc của box_2d phải nằm sâu bên trong đa giác này. Nếu không thể xác định đa giác và vùng chữ an toàn thì bỏ qua bong bóng.
Dịch tự nhiên sang tiếng Việt, giữ sắc thái và tên riêng. Ước lượng màu nền ngay sau chữ, màu phần mực chính bên trong nét chữ (không phải viền), và màu viền chữ nếu có. Nếu không có viền thì text_outline_color_hex phải trùng màu nền. is_sfx luôn false. Chỉ trả JSON đúng schema."""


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
