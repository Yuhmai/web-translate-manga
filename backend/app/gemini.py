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
                    "placement_box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    "placement_polygon_2d": {
                        "type": "ARRAY",
                        "items": {
                            "type": "ARRAY",
                            "items": {"type": "INTEGER"},
                        },
                    },
                    "original_text": {"type": "STRING"},
                    "translated_text": {"type": "STRING"},
                    "is_sfx": {"type": "BOOLEAN"},
                    "is_narration": {"type": "BOOLEAN"},
                    "bg_color_hex": {"type": "STRING"},
                    "text_color_hex": {"type": "STRING"},
                    "source_text_color_hex": {"type": "STRING"},
                    "source_outline_color_hex": {"type": "STRING"},
                },
                "required": [
                    "id", "box_2d", "placement_box_2d", "placement_polygon_2d",
                    "original_text", "translated_text", "is_sfx", "is_narration",
                    "bg_color_hex", "text_color_hex", "source_text_color_hex",
                    "source_outline_color_hex",
                ],
            },
        }
    },
    "required": ["bubbles"],
}

TRANSLATION_PROMPT = """Bạn là chuyên gia biên dịch và typeset truyện tranh Manga/Manhwa/Manhua sang tiếng Việt. Quét toàn bộ ảnh, tìm mọi vùng chữ cần dịch: bóng thoại, bóng suy nghĩ, ô dẫn truyện/narration hình chữ nhật và lời thoại nằm ngoài bóng thoại. Bỏ qua logo, watermark, số trang, tên web scan và chữ không thuộc nội dung truyện.
Tọa độ phải đo trên toàn bộ ảnh gốc, không dùng khung crop hoặc vùng vuông tưởng tượng. Trục X chia theo chiều rộng ảnh; trục Y chia theo chiều cao ảnh: x_norm = x_pixel / image_width * 1000, y_norm = y_pixel / image_height * 1000. box_2d = [ymin, xmin, ymax, xmax]. Trước khi trả JSON, đối chiếu trực quan từng box với nét chữ gốc: box phải phủ kín mọi ký tự/dấu câu, không được đặt lên mặt nhân vật hay vùng trống. BẮT BUỘC: với MỌI bóng thoại và ô dẫn truyện có tiếng Nhật xếp dọc thành nhiều cột cạnh nhau, box_2d phải bao trọn toàn bộ cụm chữ — từ cột ngoài cùng bên phải tới cột ngoài cùng bên trái, đồng thời từ ký tự trên cùng tới ký tự dưới cùng. Tuyệt đối không chỉ bắt một cột hoặc bỏ sót ký tự ở cột bên cạnh; đọc đủ các cột theo thứ tự phải-sang-trái trước khi dịch. Nếu các cột thuộc cùng một bóng thoại/ô dẫn truyện thì gộp vào một box_2d.
placement_box_2d = [ymin, xmin, ymax, xmax], là vùng chữ nhật an toàn để đặt bản dịch, nằm hoàn toàn bên trong lòng bóng thoại/ô narration. Đây là vùng đặt bản dịch, KHÔNG phải box chữ gốc: không sao chép box_2d vào placement_box_2d nếu vùng đó quá hẹp. Với chữ Nhật xếp dọc, hãy mở rộng placement_box_2d theo chiều ngang vào khoảng trống của bóng thoại để bản dịch không bị bóp thành một từ mỗi dòng. Chừa lề đủ để không đè lên viền hoặc tranh.
placement_polygon_2d là 8-32 đỉnh [y, x] chuẩn hóa 0..1000, theo chiều kim đồng hồ, bám theo toàn bộ vùng nền an toàn được phép đặt chữ, không chỉ bao quanh cụm chữ gốc. Với bóng thoại/narration, chỉ bao phần nền bên trong, không gồm đuôi, viền hoặc hình phía sau; với lời thoại ngoài bóng, bao vùng trống an toàn. Kiểm tra placement_box và polygon thuộc cùng bóng thoại với box_2d, không được lấn sang mặt nhân vật, bóng khác hoặc khung truyện lân cận. Bốn góc placement_box_2d phải nằm sâu bên trong đa giác. Nếu không thể xác định vùng an toàn thì bỏ qua mục đó.
Dịch tự nhiên, súc tích và giữ mạch truyện. Giữ cách xưng hô nhất quán cho từng cặp nhân vật xuyên suốt cả chương theo Glossary và ngữ cảnh được cung cấp; Glossary là ưu tiên cao nhất, không tự ý đổi đại từ/xưng hô giữa các trang. Nếu chưa đủ ngữ cảnh để xác định, chọn cách phù hợp với vai vế và giữ nhất quán, không đổi tùy tiện. Nối câu bị cắt giữa các bóng liền nhau.
Trước khi trả JSON, tự đọc soát từng bản dịch để câu tiếng Việt tự nhiên, đúng ngữ pháp và chính tả. Đối chiếu nguyên văn với mạch câu, đặc biệt kiểm tra các từ ngắn dễ đọc nhầm hoặc chọn nhầm như “Tới”, “Tôi”, “Rồi”; không đoán theo riêng nghĩa chung. Narration dùng giọng kể ngắn gọn. Chỉ dịch SFX khi hướng dẫn theo trang yêu cầu. Không giải thích hoặc thêm chú thích.
is_sfx=true chỉ với hiệu ứng âm thanh vẽ cách điệu; is_narration=true với ô dẫn truyện. bg_color_hex là màu nền vùng chữ. text_color_hex là màu bản dịch có độ tương phản rõ với nền. source_text_color_hex và source_outline_color_hex là màu mực chính/viền của chữ gốc để xóa chữ; nếu không có viền thì source_outline_color_hex trùng bg_color_hex.
Chỉ trả JSON đúng schema."""


def _request_context(source_lang: str, translate_sfx: bool, glossary: str) -> str:
    source_language = source_lang.strip() or "Tự nhận diện"
    glossary_text = glossary.strip() or "Không có"
    sfx_instruction = "Có" if translate_sfx else "Không (chỉ bắt lời thoại và dẫn truyện)"
    return f"""Ngôn ngữ nguồn: {source_language}
Ngôn ngữ đích: Tiếng Việt
Dịch SFX: {sfx_instruction}
Bảng thuật ngữ / xưng hô bắt buộc (Glossary):
{glossary_text}

Hãy quét kỹ từ mép trên xuống mép dưới, cả 2 bên trái/phải của ảnh để không bỏ sót bất kỳ bóng thoại hay ô dẫn truyện nào. Trả về đúng JSON theo schema."""


def analyze_page(
    image_bytes: bytes,
    mime_type: str,
    source_lang: str = "Tự nhận diện",
    translate_sfx: bool = False,
    glossary: str = "",
) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("Chưa cấu hình GEMINI_API_KEY trong backend/.env")
    client = genai.Client(api_key=GEMINI_API_KEY)
    contents = [
        TRANSLATION_PROMPT,
        _request_context(source_lang, translate_sfx, glossary),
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
    logger.info("Gemini analysis completed using model=%s", model)
    return json.loads(response.text)
