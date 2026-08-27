"""Cordis spawn composition sanity checks (no live Harness call)."""

from __future__ import annotations

from pathlib import Path

from native_ma.harness_sessions import DEFAULT_CORDIS, SPAWN_CORDIS


def _read_cordis(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_spawn_cordis_exists_and_extends_minimax():
    assert SPAWN_CORDIS.is_file()
    text = _read_cordis(SPAWN_CORDIS)
    base = _read_cordis(DEFAULT_CORDIS)
    for needle in (
        "dsh-llm-pi-ai",
        "dsh-subagent",
        "dsh-subagent-spawn-in-process",
        "dsh-tool-subagent",
        "dsh-session-projection",
    ):
        assert needle in text, f"missing {needle} in spawn cordis"
    # Spawn cordis should keep the MiniMax provider block from the base file.
    assert "MINIMAX_API_KEY" in text
    assert "provider: spawn" in text
    assert "dsh-tool-subagent" not in base


def test_production_cordis_has_no_harness_delegation_tools():
    """Main/Sub episodes must not expose Harness subagent/skill tools to the model."""
    base = _read_cordis(DEFAULT_CORDIS)
    for banned in (
        "dsh-tool-subagent",
        "dsh-subagent-spawn-in-process",
        "dsh-subagent",
    ):
        assert banned not in base, f"production cordis must not include {banned}"
