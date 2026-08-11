"""Rollout backends for Main/Sub generate (Route B).

LocalHFBackend: current DualLoRA / PEFT path (default).
VerlServerBackend: token-in/out via veRL LLMServerClient (optional; no veRL fork).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class RolloutBackend(ABC):
    """Uniform generate API used by MultiAgentSearchWrapper.generate_fn."""

    @abstractmethod
    def generate(
        self,
        role: str,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """Return at least ``text``, ``token_ids``, ``prompt_ids``."""


class LocalHFBackend(RolloutBackend):
    """Wrap DualLoRAModel or any object with ``.generate(role, messages, ...)``."""

    def __init__(self, dual: Any):
        self.dual = dual

    def generate(
        self,
        role: str,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        return self.dual.generate(
            role,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )


class VerlServerBackend(RolloutBackend):
    """Generate via veRL ``LLMServerClient`` (or compatible async client).

    Expected setup (B2):
      - One server (or LoRA route) per role, **preferred**:
          clients = {"main": client_main, "sub": client_sub}
      - Tokenizer must match training tokenizer; use token-in/token-out
        to avoid chat-template encode drift (see veRL agent_loop docs).

    This class is sync-facing for Wrapper; internally it may run an event loop
    around async ``client.generate``.
    """

    def __init__(
        self,
        clients: dict[str, Any],
        tokenizer: Any,
        *,
        request_id_prefix: str = "mainsub",
    ):
        if not clients:
            raise ValueError("clients must map role -> LLMServerClient (or duck-typed)")
        self.clients = clients
        self.tokenizer = tokenizer
        self.request_id_prefix = request_id_prefix
        self._counter = 0

    def _client(self, role: str) -> Any:
        if role in self.clients:
            return self.clients[role]
        if "shared" in self.clients:
            return self.clients["shared"]
        raise KeyError(f"No LLM client for role={role!r}; have {list(self.clients)}")

    def generate(
        self,
        role: str,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        import asyncio

        client = self._client(role)
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        if hasattr(prompt_ids, "tolist"):
            prompt_ids = prompt_ids.tolist()
        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]

        self._counter += 1
        request_id = f"{self.request_id_prefix}-{role}-{self._counter}"
        sampling_params = {
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature) if temperature > 0 else 0.0,
            "top_p": 0.95,
        }

        async def _run() -> list[int]:
            # veRL LLMServerClient.generate(request_id=..., prompt_ids=..., sampling_params=...)
            return await client.generate(
                request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
            )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Nested event loop (e.g. already inside AgentLoop): prefer caller using async API.
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                response_ids = pool.submit(asyncio.run, _run()).result()
        else:
            response_ids = asyncio.run(_run())

        if not isinstance(response_ids, list):
            response_ids = list(response_ids)

        text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        return {
            "text": text,
            "token_ids": response_ids,
            "prompt_ids": prompt_ids,
            "role": role,
            "backend": "verl_server",
        }


def build_backend(
    kind: str,
    *,
    dual: Any = None,
    clients: Optional[dict[str, Any]] = None,
    tokenizer: Any = None,
) -> RolloutBackend:
    kind = (kind or "local_hf").lower()
    if kind in {"local", "local_hf", "hf", "dual"}:
        if dual is None:
            raise ValueError("local_hf backend requires dual=")
        return LocalHFBackend(dual)
    if kind in {"verl", "verl_server", "server"}:
        if not clients or tokenizer is None:
            raise ValueError("verl_server backend requires clients= and tokenizer=")
        return VerlServerBackend(clients, tokenizer)
    raise ValueError(f"Unknown rollout backend: {kind!r}")
