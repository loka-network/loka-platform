"""Verify the user's Privy access token, independently of the proxy credential."""

from dataclasses import dataclass
from functools import lru_cache
import os

import jwt
from cryptography.hazmat.primitives.asymmetric.ec import EllipticCurvePublicKey, SECP256R1
from cryptography.hazmat.primitives.serialization import load_pem_public_key


@dataclass(frozen=True)
class PrivyConfig:
    app_id: str
    client_id: str | None
    key: EllipticCurvePublicKey


def demo_mode() -> bool:
    return os.getenv("LOKA_TWIN_AUTH_MODE", "privy") == "demo"


@lru_cache(maxsize=4)
def _load_config(app_id: str, client_id: str | None, pem: str) -> PrivyConfig | None:
    if not app_id or not pem:
        return None
    try:
        key = load_pem_public_key(pem.replace("\\n", "\n").encode())
    except ValueError:
        return None
    if not isinstance(key, EllipticCurvePublicKey) or not isinstance(key.curve, SECP256R1):
        return None
    return PrivyConfig(app_id, client_id, key)


def privy_config() -> PrivyConfig | None:
    return _load_config(
        os.getenv("LOKA_TWIN_PRIVY_APP_ID", ""),
        os.getenv("LOKA_TWIN_PRIVY_CLIENT_ID") or None,
        os.getenv("LOKA_TWIN_PRIVY_VERIFICATION_KEY", ""),
    )


def bearer(header: str | None) -> str:
    scheme, _, value = (header or "").partition(" ")
    return value.strip() if scheme.lower() == "bearer" else ""


def verified_subject(config: PrivyConfig, token: str) -> str | None:
    if not token:
        return None
    try:
        claims = jwt.decode(
            token, config.key, algorithms=["ES256"], issuer="privy.io", audience=config.app_id,
            options={"require": ["iss", "aud", "sub", "iat", "exp", "sid"], "strict_aud": True},
        )
    except jwt.InvalidTokenError:
        return None
    subject, session = claims["sub"], claims["sid"]
    if not isinstance(session, str) or not session:
        return None
    if not isinstance(subject, str) or not subject.startswith("did:privy:") or len(subject) <= 10:
        return None
    return subject
