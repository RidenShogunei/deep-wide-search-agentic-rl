"""Main Planner agent: ANSWER or SPAWN (no direct tools)."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from .schemas import MAIN_SYSTEM_PROMPT, MainAction, parse_main_action


class MainAgent:
    def __init__(
        self,
        generate_fn: Callable[..., dict[str, Any]],
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ):
        """
        generate_fn(role, messages, max_new_tokens=..., temperature=...) -> {text, ...}
        """
        self.generate_fn = generate_fn
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def build_messages(self, observation: dict[str, Any]) -> list[dict[str, str]]:
        payload = {
            "question": observation.get("question"),
            "state": observation.get("state"),
            "search_state": observation.get("search_state"),
            "reports": observation.get("reports"),
            "budget": observation.get("budget"),
        }
        user = (
            "Current planner observation (JSON):\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
            + "\n\nUse SearchState (unknown_constraints / hypotheses). "
            "SPAWN focused multi-hop goals or ANSWER. Output one JSON object only."
        )
        return [
            {"role": "system", "content": MAIN_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    def act(self, observation: dict[str, Any]) -> tuple[MainAction, dict[str, Any]]:
        messages = self.build_messages(observation)
        gen = self.generate_fn(
            "main",
            messages,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        action = parse_main_action(gen.get("text") or "")
        return action, gen
