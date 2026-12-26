"""Configuration, loaded from environment variables (prefix PROOFDRIVEN_) and an optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PROOFDRIVEN_", env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # --- LLM -----------------------------------------------------------------------------
    provider: str = "anthropic"  # anthropic | gemini
    # Gemini: key from GEMINI_API_KEY / GOOGLE_API_KEY env vars, else from this dotenv file.
    gemini_model: str = "gemini-2.5-flash"
    gemini_env_file: Path | None = None
    gemini_max_retries: int = 6  # rate-limit (429) / server-error retries with backoff
    gemini_price_in_per_m: float = 0.0  # USD per 1M tokens; 0 = free tier / not configured
    gemini_price_out_per_m: float = 0.0
    # The API key is read from ANTHROPIC_API_KEY by the SDK itself; we never store it.
    model: str = "claude-opus-5-6"
    effort: str = "medium"  # low | medium | high | xhigh | max
    max_tokens_per_call: int = 16000
    # Base URL is pinned explicitly so that an ambient ANTHROPIC_BASE_URL (e.g. from another
    # tool's environment) can never silently reroute experiment traffic.
    anthropic_base_url: str = "https://api.anthropic.com"
    # Server-side refusal fallback. Off by default for experiments: a fallback swaps the model
    # mid-run, which would confound model comparisons. Every response's served model is logged.
    enable_refusal_fallback: bool = False
    llm_max_retries: int = 4
    llm_timeout_s: float = 600.0

    # --- Investigation budgets -------------------------------------------------------------
    max_steps: int = 25  # LLM turns in the investigation loop
    max_tool_calls: int = 60
    max_input_tokens: int = 600_000  # cumulative over the investigation
    max_output_tokens: int = 80_000
    max_wall_seconds: float = 900.0
    min_hypotheses: int = 2
    max_hypotheses: int = 3

    # --- Verification ------------------------------------------------------------------------
    docker_binary: str = "docker"
    default_python_image: str = "python:3.12-slim"
    container_memory: str = "1g"
    container_cpus: float = 1.0
    container_pids_limit: int = 256
    test_timeout_s: float = 120.0
    regression_timeout_s: float = 600.0
    env_build_timeout_s: float = 900.0
    max_patch_changed_lines: int = 40
    max_patch_files: int = 3
    repro_runs: int = 2  # each verification phase is executed this many times
    max_test_repairs: int = 1  # only for tests that are invalid *before* producing evidence

    # --- Storage -------------------------------------------------------------------------------
    work_dir: Path = Field(default=PROJECT_ROOT / ".proofdriven" / "work")
    database_url: str = f"sqlite:///{PROJECT_ROOT / '.proofdriven' / 'proofdriven.db'}"
    # The API may only investigate repositories located under this directory.
    repos_dir: Path = Field(default=PROJECT_ROOT / ".proofdriven" / "repos")

    # --- Evaluation ------------------------------------------------------------------------------
    confident_threshold: float = 0.8  # pre-registered, see docs/PREREGISTRATION.md
    seed: int = 1234


def active_model(s: "Settings") -> str:
    return s.gemini_model if s.provider == "gemini" else s.model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.work_dir.mkdir(parents=True, exist_ok=True)
    s.repos_dir.mkdir(parents=True, exist_ok=True)
    return s
