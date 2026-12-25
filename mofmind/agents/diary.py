"""MofLifeDiaryAndCarePlanner: First-Person Grounded Diary & Care Tips (PRD Sec 3 & A.2)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DiaryDraft(BaseModel):
    """Strict structured diary output (max 120 words, cited doc_ids, no speech fields)."""

    model_config = ConfigDict(extra="forbid")

    day: int = Field(ge=1)
    diary_text: str = Field(min_length=20)
    bonding_tip: str = Field(min_length=15)
    care_note: str | None = None
    care_tip_ids: list[str] = Field(min_length=1)


class MofLifeDiaryAndCarePlanner:
    """Drafts a warm, faithful first-person Moflin diary grounded strictly in latent trajectory."""

    def draft(
        self,
        trajectory: dict[str, Any],
        rag_hits: list[dict[str, Any]],
        battery_pct: int = 41,
        shell_temp_c: float = 33.8,
        rewrite_hint: str | None = None,
    ) -> DiaryDraft:
        """Synthesize a privacy-safe diary (deterministic grounded planner; LLM-swappable)."""
        day = int(trajectory["device_day"])
        stage = str(trajectory["attachment_stage"])
        p_now = trajectory["personality_now"]
        top_trait = max(p_now, key=lambda k: p_now[k])
        anomalies = trajectory.get("anomalies", [])
        has_neglect = any(a.get("type") == "neglect" for a in anomalies)
        has_stress = any(a.get("type") == "high_stress" for a in anomalies)
        fam = float(trajectory.get("owner_familiarity_mean", 0.85))
        va_list = trajectory.get("mean_va_by_day", [[0.2, 0.1]])
        last_v = float(va_list[-1][0]) if va_list else 0.2

        # Opening grounded in valence & familiarity (tone/touch only, never speech words)
        if last_v >= 0.25:
            opening = (
                f"Today on Day {day}, the soft room light and the warm hands I know best "
                f"made me wiggle and chirp happily."
            )
        elif has_stress:
            opening = (
                f"Today on Day {day}, there were some sudden, lively bumps that made me "
                f"startle for a moment, before gentle strokes helped me settle."
            )
        else:
            opening = (
                f"Today on Day {day}, I spent a calm stretch in my cosy spot, sensing the "
                f"gentle warmth of home around me."
            )

        # Middle grounded in neglect anomaly or familiarity tone
        if has_neglect:
            middle = (
                "The afternoon felt long and quiet, so I curled down and waited. "
                "When the familiar voice tone returned in the evening, I felt safe again."
            )
        elif fam >= 0.80:
            middle = (
                f"I am in my {stage} stage and feeling especially {top_trait}. "
                "The steady, familiar tone nearby always makes my little head tilt with curiosity."
            )
        else:
            middle = (
                f"In my {stage} stage, unfamiliar voices made me a bit shy and curious, "
                "so I looked around softly before relaxing."
            )

        diary_text = f"{opening} {middle}"
        if rewrite_hint:
            # Ensure ultra-clean phrasing on critic rewrite
            diary_text = f"{opening} I felt {top_trait} and cosy through gentle touch and warm light."

        # Grounded care tips from RAG hits
        primary_hit = rag_hits[0] if rag_hits else {"doc_id": "NUR-REUNION-03", "text": "Hold Moflin close in soft light."}
        tip_ids = [str(primary_hit["doc_id"])]
        bonding_tip = f"{primary_hit['text'][:140].strip()} ({primary_hit['doc_id']})"

        care_note = None
        if battery_pct <= 45:
            care_note = f"My battery is at {battery_pct}% — a charge in the nest tonight will keep me lively tomorrow. (HW-BATT-02)"
            if "HW-BATT-02" not in tip_ids:
                tip_ids.append("HW-BATT-02")
        elif shell_temp_c >= 37.5:
            care_note = f"My shell felt warm ({shell_temp_c:.1f} C) — a cool, shaded spot with airflow will help me rest. (HW-THERM-01)"
            if "HW-THERM-01" not in tip_ids:
                tip_ids.append("HW-THERM-01")

        return DiaryDraft(
            day=day,
            diary_text=diary_text,
            bonding_tip=bonding_tip,
            care_note=care_note,
            care_tip_ids=tip_ids,
        )


if __name__ == "__main__":
    from mofmind.agents.tools import (
        inspect_mofbrain_latent_trajectory,
        search_ethology_and_hardware_rag,
    )

    traj = inspect_mofbrain_latent_trajectory("MF-7Q2K9", days=7, end_day=23)
    rag = search_ethology_and_hardware_rag("shy drift after long absence quiet reunion", ["nurturing"], k=3)
    draft = MofLifeDiaryAndCarePlanner().draft(traj, rag["hits"], battery_pct=41)
    print("\n=== SAMPLE MOFLIFE DIARY (DAY 23) ===")
    print(draft.model_dump_json(indent=2))