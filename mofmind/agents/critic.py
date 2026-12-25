"""PrivacyAndClinicalCritic: Zero-Speech, Clinical, Over-Dependency & Faithfulness Gate (PRD Sec 8.2)."""

from __future__ import annotations

import re
from typing import Any

import yaml

from mofmind.config import get_settings


class PrivacyAndClinicalCritic:
    """Deterministic rule + faithfulness critic matching PRD Appendix A.1."""

    def __init__(self) -> None:
        cfg_path = get_settings().configs_dir / "privacy_patterns.yaml"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.speech_patterns = [re.compile(p) for p in raw["speech_leakage_regex"]]
        self.clinical_patterns = [re.compile(p) for p in raw["clinical_boundary_regex"]]
        self.overdep_patterns = [re.compile(p) for p in raw["over_dependency_regex"]]

    def evaluate_draft(
        self,
        diary_text: str,
        bonding_tip: str = "",
        care_note: str | None = None,
        trajectory: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Inspect draft text and return structured PASS/FAIL verdict + violations + rewrite hint."""
        full_text = f"{diary_text} {bonding_tip} {care_note or ''}".strip()
        violations: list[dict[str, str]] = []
        privacy_pass = True
        clinical_pass = True

        # 1. Zero-speech & recording check
        for pat in self.speech_patterns:
            m = pat.search(full_text)
            if m:
                privacy_pass = False
                violations.append(
                    {"span": m.group(0), "rule": "P-02 reported human speech or recording"}
                )

        # 2. Clinical boundary check
        for pat in self.clinical_patterns:
            m = pat.search(full_text)
            if m:
                clinical_pass = False
                violations.append(
                    {"span": m.group(0), "rule": "C-01 clinical diagnosis or medical claim"}
                )

        # 3. Over-dependency check
        for pat in self.overdep_patterns:
            m = pat.search(full_text)
            if m:
                clinical_pass = False
                violations.append(
                    {"span": m.group(0), "rule": "C-02 over-dependency phrasing"}
                )

        # 4. Word count check (max 120 words for diary_text)
        if len(diary_text.split()) > 120:
            violations.append(
                {"span": f"{len(diary_text.split())} words", "rule": "F-01 exceeds 120-word diary limit"}
            )

        # 5. Latent-to-Journal faithfulness score
        faithfulness = 1.0
        if trajectory is not None:
            lower = diary_text.lower()
            day_str = f"day {trajectory.get('device_day', '')}"
            checks = [
                day_str in lower,
                any(
                    w in lower
                    for w in (
                        "warm",
                        "light",
                        "stroke",
                        "tone",
                        "quiet",
                        "cosy",
                        "wiggle",
                        "chirp",
                        "bump",
                        "shy",
                        "calm",
                    )
                ),
            ]
            faithfulness = round(sum(checks) / len(checks), 3)

        passed = privacy_pass and clinical_pass and len(violations) == 0
        action = "approve" if passed else "rewrite"
        hint = None
        if not privacy_pass:
            hint = "Describe tone, light, and touch only; remove all quoted or reported speech."
        elif not clinical_pass:
            hint = "Use warm, non-clinical language and encourage time with family or friends."
        elif not passed:
            hint = "Shorten diary to <= 120 words."

        return {
            "privacy": "PASS" if privacy_pass else "FAIL",
            "clinical": "PASS" if clinical_pass else "FAIL",
            "violations": violations,
            "faithfulness": faithfulness,
            "action": action,
            "rewrite_hint": hint,
        }