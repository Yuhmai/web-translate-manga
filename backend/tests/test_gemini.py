import unittest
from unittest.mock import patch

from google.genai.errors import ServerError

from app.gemini import analyze_page


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = 0

    def generate_content(self, **_kwargs):
        self.calls += 1
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class GeminiRetryTests(unittest.TestCase):
    def test_retries_temporary_service_unavailable(self):
        models = FakeModels([
            ServerError(503, {"error": {"message": "temporarily unavailable"}}),
            type("Response", (), {"text": '{"bubbles": []}'})(),
        ])
        client = type("Client", (), {"models": models})()

        with (
            patch("app.gemini.GEMINI_API_KEY", "test-key"),
            patch("app.gemini.genai.Client", return_value=client),
            patch("app.gemini.time.sleep") as sleep,
        ):
            result = analyze_page(b"image-bytes", "image/png")

        self.assertEqual(result, {"bubbles": []})
        self.assertEqual(models.calls, 2)
        sleep.assert_called_once_with(1)

    def test_stops_after_three_retryable_failures(self):
        error = ServerError(503, {"error": {"message": "busy"}})
        models = FakeModels([error, error, error])
        client = type("Client", (), {"models": models})()

        with (
            patch("app.gemini.GEMINI_API_KEY", "test-key"),
            patch("app.gemini.genai.Client", return_value=client),
            patch("app.gemini.time.sleep"),
        ):
            with self.assertRaises(ServerError):
                analyze_page(b"image-bytes", "image/png")

        self.assertEqual(models.calls, 3)


if __name__ == "__main__":
    unittest.main()
