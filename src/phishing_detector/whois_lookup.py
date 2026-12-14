"""Optional WHOIS domain age lookup utility.

As noted in the project challenges, WHOIS lookups are slow and sometimes
privacy-redacted or blocked on the network, so real-time scoring does not
depend on WHOIS and this helper fails gracefully.
"""

from __future__ import annotations

import socket
from datetime import datetime, timezone
from typing import Optional

from .features import parse_url_components


def lookup_domain_age_days(url: str, timeout_seconds: float = 3.0) -> Optional[int]:
    """Query WHOIS creation date if available; return age in days or None.

    Uses a lightweight port-43 WHOIS query to whois.iana.org / registrar when
    reachable, returning None whenever WHOIS is unavailable, hidden, or times out.
    """
    comp = parse_url_components(url)
    hostname = comp.hostname
    if not hostname or "." not in hostname:
        return None

    parts = hostname.split(".")
    registrable = ".".join(parts[-2:])

    try:
        response = _query_whois_server("whois.verisign-grs.com", registrable, timeout_seconds)
    except OSError:
        return None

    for line in response.splitlines():
        lower = line.lower()
        if "creation date" in lower or "created:" in lower:
            _, _, value = line.partition(":")
            parsed = _parse_iso_date(value.strip())
            if parsed is not None:
                delta = datetime.now(timezone.utc) - parsed
                return max(0, delta.days)
    return None


def _query_whois_server(server: str, domain: str, timeout: float) -> str:
    """Send a single raw WHOIS query over TCP port 43."""
    with socket.create_connection((server, 43), timeout=timeout) as sock:
        sock.sendall(f"{domain}\r\n".encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    return b"".join(chunks).decode("utf-8", errors="ignore")


def _parse_iso_date(raw_date: str) -> Optional[datetime]:
    """Parse common WHOIS ISO-8601 date strings into a UTC datetime."""
    candidate = raw_date.split("T")[0].strip()
    for fmt in ("%Y-%m-%d", "%Y.%m.%d", "%d-%b-%Y"):
        try:
            dt = datetime.strptime(candidate, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None
