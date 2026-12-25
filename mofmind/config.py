"""Central configuration for Casio MofMind (PRD Section 6.1)."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

MOFLIN_EVENTS: tuple[str, ...] = (
    "stroke_head",
    "hug",
    "pat_tap",
    "play",
    "rough_handling",
    "startle_noise",
    "upside_down_flip",
    "picked_up",
    "set_down",
)

TACTILE_CLASSES: tuple[str, ...] = (
    "stroke_head",
    "hug",
    "pat_tap",
    "play",
    "rough_handling",
    "idle_hold",
)

GESTURE_PRIMITIVES: tuple[str, ...] = (
    "tilt_up_slow",
    "tilt_left",
    "tilt_right",
    "nuzzle_left",
    "shake_small",
    "curl_down",
    "look_around",
    "freeze",
    "chirp_happy_short",
    "chirp_happy_long",
    "chirp_sleepy",
    "chirp_startle",
)

PERSONALITY_TRAITS: tuple[str, ...] = (
    "cheerful",
    "shy",
    "energetic",
    "affectionate",
)

CARE_STYLES: tuple[str, ...] = (
    "attentive",
    "busy_evenings",
    "playful_family",
    "inconsistent",
    "elderly_calm",
)


class Settings(BaseSettings):
    """Application settings loaded from environment or defaults."""

    model_config = SettingsConfigDict(env_prefix="MOFMIND_", extra="ignore")

    root_dir: Path = Path(__file__).resolve().parent.parent
    seed: int = 50
    n_speakers: int = 91
    n_households_train: int = 120
    n_households_val: int = 20
    n_households_test: int = 20
    days_per_household: int = 50
    prosody_dim: int = 128
    embed_dim: int = 64
    llm_provider: str = "local"
    ble_aes_key_hex: str = "0123456789abcdef0123456789abcdef"

    @property
    def configs_dir(self) -> Path:
        return self.root_dir / "configs"

    @property
    def data_manuals_dir(self) -> Path:
        return self.root_dir / "data" / "manuals"

    @property
    def data_store_dir(self) -> Path:
        return self.root_dir / "data" / "store"

    @property
    def artifacts_dir(self) -> Path:
        return self.root_dir / "artifacts"

    @property
    def eval_sets_dir(self) -> Path:
        return self.root_dir / "eval_sets"

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / "reports"


def get_settings() -> Settings:
    """Return default application settings."""
    return Settings()