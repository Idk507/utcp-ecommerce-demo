
"""Configuration management for the Nebius UTCP learning project."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Immutable application configuration."""

    api_key: str
    base_url: str
    model: str


def get_settings() -> Settings:
    """Load and validate configuration from environment variables."""

    load_dotenv()

    api_key = os.getenv("NEBIUS_API_KEY")
    base_url = os.getenv("NEBIUS_BASE_URL")
    model = os.getenv("NEBIUS_MODEL_PRIMARY")

    missing = [
        name
        for name, value in {
            "NEBIUS_API_KEY": api_key,
            "NEBIUS_BASE_URL": base_url,
            "NEBIUS_MODEL_PRIMARY": model,
        }.items()
        if not value
    ]

    if missing:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing)}"
        )

    if not base_url.startswith("https://"):
        raise ValueError("NEBIUS_BASE_URL must use HTTPS.")

    return Settings(
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        model=model,
    )
