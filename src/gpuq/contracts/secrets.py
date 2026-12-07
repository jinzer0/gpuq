"""Secret masking shared by every component that outputs env vars (PLAN §12.2)."""

from __future__ import annotations

SECRET_NAME_MARKERS: tuple[str, ...] = ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL")
MASK = "***"


def is_secret_name(name: str) -> bool:
    upper = name.upper()
    return any(marker in upper for marker in SECRET_NAME_MARKERS)


def mask_env(env: dict[str, str]) -> dict[str, str]:
    """Copy of ``env`` with secret values replaced by ``***``."""
    return {k: (MASK if is_secret_name(k) else v) for k, v in env.items()}
