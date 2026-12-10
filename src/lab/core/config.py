"""Configuration in three sizes: tiny (CPU, CI), small (one L4), full (multi-GPU on GCP)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from lab.core.mode import Mode, get_mode

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"

SIZES = ("tiny", "small", "full")


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a hard dependency, but stay robust
        return
    load_dotenv(REPO_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    mode: Mode
    size: str
    fixtures_dir: Path = FIXTURES_DIR
    api_keys: dict[str, str] = field(default_factory=dict)
    local_base_url: str = "http://localhost:8000/v1"
    local_model: str = "Qwen/Qwen3-0.6B"

    def key(self, provider: str) -> str:
        value = self.api_keys.get(provider, "")
        if not value and self.mode is not Mode.SAMPLE:
            env = f"{provider.upper()}_API_KEY"
            raise RuntimeError(f"{env} is missing. Set it in .env or use EXTERNAL_MODE=sample.")
        return value


def get_settings() -> Settings:
    _load_dotenv()
    size = os.environ.get("LAB_SIZE", "tiny")
    if size not in SIZES:
        raise ValueError(f"LAB_SIZE={size!r} is invalid, allowed: {', '.join(SIZES)}")
    keys = {
        p: os.environ.get(f"{p.upper()}_API_KEY", "") for p in ("anthropic", "openai", "gemini")
    }
    return Settings(
        mode=get_mode(),
        size=size,
        # A trial recording (scripts/record_fixtures.py --smoke) writes elsewhere.
        fixtures_dir=Path(os.environ.get("LAB_FIXTURES_DIR") or FIXTURES_DIR),
        api_keys=keys,
        local_base_url=os.environ.get("LOCAL_BASE_URL", "http://localhost:8000/v1"),
        local_model=os.environ.get("LOCAL_MODEL", "Qwen/Qwen3-0.6B"),
    )
