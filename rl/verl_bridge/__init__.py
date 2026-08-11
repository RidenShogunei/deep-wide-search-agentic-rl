"""Route B: use veRL as rollout/GRPO library without forking veRL.

See ``docs/ROUTE_B_VERL_BRIDGE.md``.
"""

from .backends import LocalHFBackend, RolloutBackend, VerlServerBackend

__all__ = [
    "LocalHFBackend",
    "RolloutBackend",
    "VerlServerBackend",
]
