"""Pydantic Discriminated Union BusEvent with strict extra='forbid' (PRD Sec 3.4 & 6.3)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class SnapshotModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: str
    va: tuple[float, float]
    personality: tuple[float, float, float, float]
    familiarity: float | None = None
    gesture: str
    event: str


class SnapshotEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["snapshot"] = "snapshot"
    moflin_id: str
    snapshot: SnapshotModel


class HealthEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["health"] = "health"
    battery_pct: int = Field(ge=0, le=100)
    shell_temp_c: float


class DiaryRequested(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["diary_requested"] = "diary_requested"
    moflin_id: str
    day: int = Field(ge=1)


BusEvent = Annotated[SnapshotEvent | HealthEvent | DiaryRequested, Field(discriminator="kind")]
BUS_EVENT_ADAPTER: TypeAdapter[BusEvent] = TypeAdapter(BusEvent)