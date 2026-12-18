"""Privacy Guard for preventing storage of secrets and credentials in memory."""

import re
from typing import Optional, Tuple


class PrivacyViolationError(ValueError):
    """Raised when a memory write attempts to store sensitive credentials."""


_SENSITIVE_KEY_NAMES = {
    "password",
    "passwd",
    "passphrase",
    "api_key",
    "apikey",
    "secret_key",
    "secret",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
    "private_key",
    "client_secret",
    "encryption_key",
    "signing_key",
    "credit_card",
    "card_number",
    "cvv",
    "cvc",
    "pin",
    "pin_code",
    "bank_pin",
    "otp",
    "ssn",
    "social_security_number",
}

_SECRET_VALUE_PATTERNS = [
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("Google Auth key", re.compile(r"\bAQ\.[0-9A-Za-z\-_]{20,}\b")),
    ("Provider secret key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9\-_]{16,}\b")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9\-_]{16,}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("JWT token", re.compile(r"\beyJ[A-Za-z0-9\-_]{10,}\.eyJ[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}\b")),
    ("Bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9\-_\.]{16,}\b", re.IGNORECASE)),
    (
        "Database URI with password",
        re.compile(r"\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s]+:[^@\s]+@", re.IGNORECASE),
    ),
    (
        "Explicit password or PIN assignment",
        re.compile(
            r"\b(?:my\s+)?(?:password|passphrase|passwd|pin\s+code|bank\s+pin|otp|cvv)\s*(?:is|=|:)\s*\S+",
            re.IGNORECASE,
        ),
    ),
    (
        "Explicit API key or secret assignment",
        re.compile(
            r"\b(?:api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|auth[_\s-]?token|private[_\s-]?key|client[_\s-]?secret)\s*(?:is|=|:)\s*[A-Za-z0-9\-_\.\/+=]{8,}",
            re.IGNORECASE,
        ),
    ),
    (
        "Payment card number",
        re.compile(
            r"\b(?:card|visa|mastercard|amex|debit|credit)[^\n]{0,20}\b(?:\d[ -]?){13,16}\b",
            re.IGNORECASE,
        ),
    ),
]


def _normalize_key_name(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")


def check_memory_privacy(key: str, value: str) -> Tuple[bool, Optional[str]]:
    """
    Check whether a memory key/value pair is safe to store.

    Returns (True, None) if safe, or (False, reason) if blocked.
    """
    normalized_key = _normalize_key_name(key or "")
    if normalized_key in _SENSITIVE_KEY_NAMES:
        return False, f"Blocked sensitive memory key '{normalized_key}'."

    combined = f"{key or ''}\n{value or ''}"
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(combined):
            return False, f"Blocked sensitive content matching {label}."

    return True, None


def validate_memory_content(key: str, value: str) -> None:
    """Validate non-empty key/value and enforce Privacy Guard rules."""
    if not key or not key.strip():
        raise ValueError("Memory key must not be empty.")
    if not value or not value.strip():
        raise ValueError("Memory value must not be empty.")

    allowed, reason = check_memory_privacy(key, value)
    if not allowed:
        raise PrivacyViolationError(reason or "Blocked sensitive content.")
