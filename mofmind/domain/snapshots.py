"""Memory-efficient LatentSnapshot with slots=True (PRD Sec 6.3)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class LatentSnapshot:
    ts_ms: int
    valence: float
    arousal: float
    personality: tuple[float, float, float, float]  # cheerful, shy, energetic, affectionate
    familiarity: float | None
    day: int