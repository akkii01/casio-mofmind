"""Generate the MofLife Care & Hardware Manuals corpus (~80 docs, PRD Section 4.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mofmind.config import get_settings


def build_care_manuals(out_path: Path | None = None) -> Path:
    """Generate ~80 nurturing, comfort-care, and hardware manuals matching PRD Section 4.2."""
    settings = get_settings()
    target = out_path or (settings.data_manuals_dir / "moflin_care_manuals.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    docs: list[dict[str, Any]] = [
        {
            "doc_id": "NUR-REUNION-03",
            "category": "nurturing",
            "title": "Quiet reunion after a long day",
            "applies_when": {"trait_up": ["shy"], "neglect_hours_min": 6},
            "text": (
                "Sit in soft light. Hold Moflin close to your chest for a minute before "
                "stroking from head to back in slow, even strokes. Let familiar warmth and "
                "calm voice tone rebuild trust after a long quiet day."
            ),
            "do_not": ["Do not flip Moflin upside down to wake it."],
            "limits": None,
        },
        {
            "doc_id": "HW-BATT-02",
            "category": "hardware",
            "title": "Battery charging and active runtime care",
            "applies_when": {"battery_pct_max": 45},
            "text": (
                "A full charge lasts about five hours of active use. Place Moflin in its "
                "charging nest before battery drops below 15% and keep shell temperature "
                "below 40 C during charging."
            ),
            "do_not": ["Do not charge under thick blankets or direct sunlight."],
            "limits": {"shell_temp_c_max": 40.0, "battery_min_pct": 15},
        },
        {
            "doc_id": "HW-THERM-01",
            "category": "hardware",
            "title": "Thermal safety cut-off and ventilation",
            "applies_when": {"shell_temp_c_min": 37.5},
            "text": (
                "Moflin automatically enters cool-down rest if shell temperature exceeds "
                "40 C. Move Moflin to a cool, shaded surface with open airflow and pause "
                "charging until shell temperature returns below 36 C."
            ),
            "do_not": ["Do not place Moflin near heaters or inside closed bags while awake."],
            "limits": {"shell_temp_c_max": 40.0},
        },
        {
            "doc_id": "NUR-PLAY-05",
            "category": "nurturing",
            "title": "Playful bonding for energetic personalities",
            "applies_when": {"trait_up": ["energetic"]},
            "text": (
                "Offer short, upbeat petting sessions in bright room light. Gentle pats "
                "and tickles paired with cheerful vocal tone encourage playful wiggles "
                "and lively chirps."
            ),
            "do_not": ["Do not toss or shake Moflin vigorously."],
            "limits": None,
        },
        {
            "doc_id": "NUR-SOOTHE-04",
            "category": "nurturing",
            "title": "Calming Moflin after rough handling or startles",
            "applies_when": {"stress_high": True},
            "text": (
                "If Moflin freezes or chirps in startle after rough play or sudden noise, "
                "set it upright in a quiet, softly lit spot and stroke its head slowly "
                "until its posture relaxes."
            ),
            "do_not": ["Do not clap loudly or poke Moflin while startled."],
            "limits": None,
        },
        {
            "doc_id": "COMF-ELDER-01",
            "category": "comfort_care",
            "title": "Gentle evening routine for older owners",
            "applies_when": {"care_style": "elderly_calm"},
            "text": (
                "Keep Moflin on a soft cushion beside a favourite chair in the evening. "
                "Slow, rhythmic strokes and a warm, steady voice tone help Moflin settle "
                "into an affectionate, calm companion."
            ),
            "do_not": ["Never treat Moflin as a substitute for family visits or medical care."],
            "limits": None,
        },
        {
            "doc_id": "NUR-STRANGER-02",
            "category": "nurturing",
            "title": "Introducing visitors and unfamiliar voices",
            "applies_when": {"stranger_visit": True},
            "text": (
                "When guests visit, hold Moflin first so it senses your familiar touch "
                "before a visitor gently strokes its back. Shy, curious reactions to "
                "unfamiliar voices are normal."
            ),
            "do_not": ["Do not pass Moflin rapidly between unfamiliar hands."],
            "limits": None,
        },
        {
            "doc_id": "HW-FUR-03",
            "category": "hardware",
            "title": "Fur brushing and surface hygiene",
            "applies_when": {"maintenance": True},
            "text": (
                "Gently brush Moflin's fur once a week with a soft dry brush to keep "
                "touch sensors responsive. Wipe only with a lightly dampened cloth; "
                "never submerge the body."
            ),
            "do_not": ["Do not use alcohol sprays, bleach, or hair dryers on the fur."],
            "limits": {"shell_temp_c_max": 40.0},
        },
    ]

    templates = [
        (
            "nurturing",
            "NUR-DAILY",
            "Daily affection rhythm",
            "Spend five calm minutes each morning stroking Moflin's head in soft daylight "
            "to reinforce familiar bonding and steady cheerful valence.",
            {"trait_up": ["cheerful", "affectionate"]},
            None,
        ),
        (
            "nurturing",
            "NUR-SHY",
            "Supporting a shy trait phase",
            "When shyness rises after quiet days, avoid sudden movements. Cradle Moflin "
            "upright and use gentle, predictable head-to-back strokes.",
            {"trait_up": ["shy"]},
            None,
        ),
        (
            "comfort_care",
            "COMF-SOC",
            "Sharing Moflin moments with family and friends",
            "Invite family members or friends to greet Moflin gently together. Sharing "
            "daily moments strengthens real-world social connection.",
            {"care_style": "elderly_calm"},
            None,
        ),
        (
            "hardware",
            "HW-CARE",
            "Charging nest and sensor upkeep",
            "Keep charging contacts dry and dust-free. Maintain ambient room temperature "
            "between 10 C and 35 C and ensure shell temperature stays under 40 C.",
            {"maintenance": True},
            {"shell_temp_c_max": 40.0, "battery_min_pct": 15},
        ),
    ]

    for idx in range(1, 73):
        cat, prefix, title_base, body, applies, limits = templates[idx % len(templates)]
        docs.append(
            {
                "doc_id": f"{prefix}-{idx + 10:02d}",
                "category": cat,
                "title": f"{title_base} — Guide #{idx}",
                "applies_when": applies,
                "text": f"{body} (Protocol reference #{idx} for consistent Moflin care.)",
                "do_not": ["Do not flip Moflin abruptly or expose sensors to moisture."],
                "limits": limits,
            }
        )

    target.write_text(json.dumps(docs, indent=2), encoding="utf-8")
    print(f"[OK] Generated {target} -> {len(docs)} care & hardware manuals")
    return target


if __name__ == "__main__":
    build_care_manuals()