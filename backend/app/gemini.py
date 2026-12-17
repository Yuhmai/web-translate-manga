import json

from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL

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
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            TRANSLATION_PROMPT,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BUBBLE_SCHEMA,
            temperature=0.2,
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini không trả về nội dung")
    return json.loads(response.text)
