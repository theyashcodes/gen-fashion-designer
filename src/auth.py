"""Email/password authentication, input validation and HMAC-signed session tokens."""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DEFAULT_SECRET = secrets.token_hex(32)
_SESSION_TTL = 7 * 24 * 3600


def _secret() -> bytes:
    return os.environ.get("GFD_SESSION_SECRET", _DEFAULT_SECRET).encode("utf-8")


def normalize_email(email: str) -> str:
    """Validate and normalize an email address."""
    clean = (email or "").strip().lower()
    if not clean or len(clean) > 254 or not _EMAIL_RE.match(clean):
        raise ValueError("Please enter a valid email address.")
    return clean


def validate_password(password: str) -> str:
    """Enforce password length bounds (8 to 128 characters)."""
    pwd = password or ""
    if len(pwd) < 8:
        raise ValueError("Password must be at least 8 characters.")
    if len(pwd) > 128:
        raise ValueError("Password must be at most 128 characters.")
    return pwd


def hash_password(password: str) -> str:
    """Hash password with per-user random salt using scrypt."""
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verification against a stored scrypt hash."""
    try:
        scheme, salt_hex, dk_hex = stored.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.scrypt((password or "").encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def create_session_token(user_id: int, email: str) -> str:
    """Create an HMAC-SHA256 signed session token."""
    payload = {"uid": int(user_id), "email": email, "exp": int(time.time()) + _SESSION_TTL}
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_session_token(token: str) -> dict | None:
    """Verify signature and expiry of a session token; returns payload dict or None."""
    if not token or "." not in token:
        return None
    try:
        body, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        payload = json.loads(base64.urlsafe_b64decode(body.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
