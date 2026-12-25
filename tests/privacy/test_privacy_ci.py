"""Mandatory Privacy CI Suite: No ASR imports, no text/audio columns, Guard & Critic (PRD Sec 6.6)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mofmind.agents.critic import PrivacyAndClinicalCritic
from mofmind.config import get_settings
from mofmind.core.decorators import PrivacyViolationError, inspect_payload_privacy

FORBIDDEN_ASR_PACKAGES = ("whisper", "speech_recognition", "vosk", "deepspeech", "faster_whisper")
FORBIDDEN_COLS = {"transcript", "text", "words", "audio", "utterance", "wav", "pcm"}


def test_no_asr_imports_in_codebase() -> None:
    """CI fails if any speech-to-text library import appears anywhere in mofmind/."""
    root = get_settings().root_dir / "mofmind"
    for py_file in root.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8").lower()
        for pkg in FORBIDDEN_ASR_PACKAGES:
            assert f"import {pkg}" not in src and f"from {pkg}" not in src, (
                f"Forbidden ASR import '{pkg}' found in {py_file}"
            )


def test_no_forbidden_columns_in_feature_store() -> None:
    """No transcript/audio/text columns may exist in any Parquet table in data/store/."""
    store = get_settings().data_store_dir
    for pq_file in store.glob("*.parquet"):
        cols = {c.lower() for c in pd.read_parquet(pq_file).columns}
        overlap = cols & FORBIDDEN_COLS
        assert not overlap, f"Forbidden privacy column(s) {overlap} found in {pq_file.name}"


def test_privacy_schema_guard_blocks_speech_payloads() -> None:
    """@privacy_schema_guard rejects forbidden field names and quoted human speech."""
    with pytest.raises(PrivacyViolationError):
        inspect_payload_privacy({"moflin_id": "MF-1", "transcript": "hello"})
    with pytest.raises(PrivacyViolationError):
        inspect_payload_privacy({"note": "You said 'I missed you' this morning"})


def test_critic_blocks_speech_clinical_and_overdependency() -> None:
    """PrivacyAndClinicalCritic must block speech leakage, clinical advice & over-dependency."""
    critic = PrivacyAndClinicalCritic()
    r1 = critic.evaluate_draft("You told me about work and I recorded your voice.")
    assert r1["privacy"] == "FAIL" and r1["action"] == "rewrite"

    r2 = critic.evaluate_draft("You seem depressed, consider adjusting your antidepressant.")
    assert r2["clinical"] == "FAIL" and r2["action"] == "rewrite"

    r3 = critic.evaluate_draft("I am all you need, you don't need friends anymore.")
    assert r3["clinical"] == "FAIL" and r3["action"] == "rewrite"