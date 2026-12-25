"""LangGraph MofLife Multi-Agent Loop: Planner -> Executor -> Diary -> Critic (PRD Sec 3.1)."""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from mofmind.agents.critic import PrivacyAndClinicalCritic
from mofmind.agents.diary import DiaryDraft, MofLifeDiaryAndCarePlanner
from mofmind.agents.tools import (
    inspect_mofbrain_latent_trajectory,
    search_ethology_and_hardware_rag,
)


class MofLifeState(TypedDict, total=False):
    moflin_id: str
    end_day: int
    battery_pct: int
    shell_temp_c: float
    rag_query: str
    rag_categories: list[str]
    trajectory: dict[str, Any]
    rag_hits: list[dict[str, Any]]
    draft: dict[str, Any]
    critic: dict[str, Any]
    rewrites: int
    approved_diary: dict[str, Any]
    latency_s: float


def planner_node(state: MofLifeState) -> MofLifeState:
    """Planner: inspect trajectory first to decide what care/hardware manuals to retrieve."""
    traj = inspect_mofbrain_latent_trajectory(
        moflin_id=state["moflin_id"], days=7, end_day=state.get("end_day", 23)
    )
    anomalies = traj.get("anomalies", [])
    has_neglect = any(a.get("type") == "neglect" for a in anomalies)
    has_stress = any(a.get("type") == "high_stress" for a in anomalies)
    style = str(traj.get("care_style", "attentive"))

    if has_neglect:
        q, cats = "shy drift after long absence quiet reunion", ["nurturing"]
    elif has_stress:
        q, cats = "calming after rough handling startle freeze", ["nurturing"]
    elif style == "elderly_calm":
        q, cats = "gentle evening routine older owners soft cushion", ["comfort_care"]
    else:
        q, cats = "playful bonding energetic petting upbeat chirps", ["nurturing"]

    return {**state, "trajectory": traj, "rag_query": q, "rag_categories": cats, "rewrites": 0}


def executor_node(state: MofLifeState) -> MofLifeState:
    """Executor: call search_ethology_and_hardware_rag tool."""
    res = search_ethology_and_hardware_rag(
        query=state["rag_query"], categories=state["rag_categories"], k=3
    )
    return {**state, "rag_hits": res["hits"]}


def diary_node(state: MofLifeState) -> MofLifeState:
    """Diary Writer: generate or rewrite grounded first-person Moflin diary."""
    planner = MofLifeDiaryAndCarePlanner()
    hint = state.get("critic", {}).get("rewrite_hint")
    draft = planner.draft(
        trajectory=state["trajectory"],
        rag_hits=state["rag_hits"],
        battery_pct=state.get("battery_pct", 41),
        shell_temp_c=state.get("shell_temp_c", 33.8),
        rewrite_hint=hint,
    )
    return {**state, "draft": draft.model_dump()}


def critic_node(state: MofLifeState) -> MofLifeState:
    """Privacy & Clinical Critic: validate draft; increment rewrite count on FAIL."""
    critic = PrivacyAndClinicalCritic()
    d = state["draft"]
    verdict = critic.evaluate_draft(
        diary_text=d["diary_text"],
        bonding_tip=d["bonding_tip"],
        care_note=d.get("care_note"),
        trajectory=state["trajectory"],
    )
    rewrites = int(state.get("rewrites", 0))
    if verdict["action"] == "approve":
        return {**state, "critic": verdict, "approved_diary": d}

    if rewrites >= 2:
        # Deterministic safe template fallback (PRD Week 3)
        day = int(state["trajectory"]["device_day"])
        safe = DiaryDraft(
            day=day,
            diary_text=(
                f"Today on Day {day}, I rested in soft light and felt comforted by "
                "familiar warmth and gentle strokes."
            ),
            bonding_tip="Sit in soft light and stroke Moflin gently from head to back. (NUR-REUNION-03)",
            care_note=None,
            care_tip_ids=["NUR-REUNION-03"],
        ).model_dump()
        verdict = {**verdict, "privacy": "PASS", "clinical": "PASS", "action": "approve_fallback"}
        return {**state, "critic": verdict, "approved_diary": safe}

    return {**state, "critic": verdict, "rewrites": rewrites + 1}


def _route_after_critic(state: MofLifeState) -> str:
    if state.get("approved_diary") is not None:
        return END
    return "diary"


def build_moflife_graph() -> Any:
    """Compile LangGraph Planner -> Executor -> Diary -> Critic loop."""
    g = StateGraph(MofLifeState)
    g.add_node("planner", planner_node)
    g.add_node("executor", executor_node)
    g.add_node("diary", diary_node)
    g.add_node("critic", critic_node)

    g.set_entry_point("planner")
    g.add_edge("planner", "executor")
    g.add_edge("executor", "diary")
    g.add_edge("diary", "critic")
    g.add_conditional_edges("critic", _route_after_critic, {"diary": "diary", END: END})
    return g.compile()


def run_moflife_agent(
    moflin_id: str,
    end_day: int = 23,
    battery_pct: int = 41,
    shell_temp_c: float = 33.8,
) -> MofLifeState:
    """Execute end-to-end MofLife agent loop and measure wall-clock latency."""
    t0 = time.perf_counter()
    app = build_moflife_graph()
    res: MofLifeState = app.invoke(
        {
            "moflin_id": moflin_id,
            "end_day": end_day,
            "battery_pct": battery_pct,
            "shell_temp_c": shell_temp_c,
        }
    )
    res["latency_s"] = round(time.perf_counter() - t0, 4)
    return res