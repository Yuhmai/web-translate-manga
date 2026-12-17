import ipaddress
import socket
from urllib.parse import urlparse

from fastapi import HTTPException


def validate_public_url(value: str) -> str:
    """Allow only public HTTP(S) hosts to reduce SSRF exposure."""
    try:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("URL must use http or https")
        if parsed.username or parsed.password:
            raise ValueError("Credentials in URLs are not supported")
        host = parsed.hostname.rstrip(".")
        if host.lower() == "localhost":
            raise ValueError("Local hosts are not allowed")

        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            addresses = [
                ipaddress.ip_address(result[4][0])
                for result in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
            ]
        if not addresses or any(
            not address.is_global
            or address.is_loopback
            or address.is_private
            or address.is_link_local
            or address.is_reserved
            for address in addresses
        ):
            raise ValueError("Private or reserved network addresses are not allowed")
        return value
    except (ValueError, socket.gaierror, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"URL không hợp lệ hoặc không truy cập được: {exc}") from exc
