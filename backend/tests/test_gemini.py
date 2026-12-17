import unittest
from unittest.mock import patch

from google.genai.errors import ClientError, ServerError

from app.gemini import analyze_page


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = 0
        self.models_used = []
        self.requests = []

    def generate_content(self, **kwargs):
        self.calls += 1
        self.models_used.append(kwargs["model"])
        self.requests.append(kwargs)
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class GeminiRetryTests(unittest.TestCase):
    def test_attaches_source_language_sfx_and_glossary_context_to_image_request(self):
        response = type("Response", (), {"text": '{"bubbles": []}'})()
        models = FakeModels([response, response])
        client = type("Client", (), {"models": models})()

        with (
            patch("app.gemini.GEMINI_API_KEY", "test-key"),
            patch("app.gemini.genai.Client", return_value=client),
        ):
            with self.assertLogs("app.gemini", level="INFO") as captured:
                analyze_page(
                    b"image-bytes",
                    "image/png",
                    source_lang="Japanese",
                    translate_sfx=True,
                    glossary="主人公 = nhân vật chính",
                )
            analyze_page(b"image-bytes", "image/png")

        prompt = models.requests[0]["contents"][0]
        self.assertIn("image_width", prompt)
        self.assertIn("đối chiếu trực quan", prompt)
        self.assertIn("không được lấn sang mặt nhân vật", prompt)
        self.assertIn("xuyên suốt cả chương theo Glossary", prompt)
        self.assertIn("Glossary là ưu tiên cao nhất", prompt)
        self.assertIn("“Tới”, “Tôi”, “Rồi”", prompt)
        self.assertIn("completed using model", "\n".join(captured.output))
        enabled_context = models.requests[0]["contents"][1]
        self.assertIn("Ngôn ngữ nguồn: Japanese", enabled_context)
        self.assertIn("Dịch SFX: Có", enabled_context)
        self.assertIn("主人公 = nhân vật chính", enabled_context)
        self.assertIn("quét kỹ từ mép trên", enabled_context)

        default_context = models.requests[1]["contents"][1]
        self.assertIn("Ngôn ngữ nguồn: Tự nhận diện", default_context)
        self.assertIn("Dịch SFX: Không (chỉ bắt lời thoại và dẫn truyện)", default_context)
        self.assertIn("Bảng thuật ngữ / xưng hô bắt buộc (Glossary):\nKhông có", default_context)

    def test_retries_primary_then_fails_over_to_backup_model(self):
        models = FakeModels([
            ServerError(503, {"error": {"message": "temporarily unavailable"}}),
            ServerError(503, {"error": {"message": "temporarily unavailable"}}),
            ServerError(503, {"error": {"message": "temporarily unavailable"}}),
            type("Response", (), {"text": '{"bubbles": []}'})(),
        ])
        client = type("Client", (), {"models": models})()

        with (
            patch("app.gemini.GEMINI_API_KEY", "test-key"),
            patch("app.gemini.GEMINI_MODEL", "primary"),
            patch("app.gemini.GEMINI_FALLBACK_MODELS", ("backup",)),
            patch("app.gemini.genai.Client", return_value=client),
            patch("app.gemini.time.sleep") as sleep,
        ):
            result = analyze_page(b"image-bytes", "image/png")

        self.assertEqual(result, {"bubbles": []})
        self.assertEqual(models.models_used, ["primary"] * 3 + ["backup"])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])

    def test_raises_after_all_models_exhaust_retry_attempts(self):
        error = ServerError(503, {"error": {"message": "busy"}})
        models = FakeModels([error] * 6)
        client = type("Client", (), {"models": models})()

        with (
            patch("app.gemini.GEMINI_API_KEY", "test-key"),
            patch("app.gemini.GEMINI_MODEL", "primary"),
            patch("app.gemini.GEMINI_FALLBACK_MODELS", ("backup",)),
            patch("app.gemini.genai.Client", return_value=client),
            patch("app.gemini.time.sleep") as sleep,
        ):
            with self.assertRaises(ServerError):
                analyze_page(b"image-bytes", "image/png")

        self.assertEqual(models.models_used, ["primary"] * 3 + ["backup"] * 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 1, 2])

    def test_does_not_fall_back_for_non_retryable_errors(self):
        error = ClientError(400, {"error": {"message": "bad request"}})
        models = FakeModels([error])
        client = type("Client", (), {"models": models})()

        with (
            patch("app.gemini.GEMINI_API_KEY", "test-key"),
            patch("app.gemini.GEMINI_MODEL", "primary"),
            patch("app.gemini.GEMINI_FALLBACK_MODELS", ("backup",)),
            patch("app.gemini.genai.Client", return_value=client),
        ):
            with self.assertRaises(ClientError):
                analyze_page(b"image-bytes", "image/png")

        self.assertEqual(models.models_used, ["primary"])


if __name__ == "__main__":
    unittest.main()
