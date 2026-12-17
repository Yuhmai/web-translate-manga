import unittest

from fastapi import HTTPException

from app.security import validate_public_url


class PublicUrlValidationTests(unittest.TestCase):
    def test_rejects_non_http_scheme(self):
        with self.assertRaises(HTTPException):
            validate_public_url("file:///C:/Windows/win.ini")

    def test_rejects_loopback_addresses(self):
        with self.assertRaises(HTTPException):
            validate_public_url("http://127.0.0.1:8000/api/health")

    def test_accepts_public_ip_address(self):
        self.assertEqual(validate_public_url("https://8.8.8.8/image.png"), "https://8.8.8.8/image.png")


if __name__ == "__main__":
    unittest.main()
