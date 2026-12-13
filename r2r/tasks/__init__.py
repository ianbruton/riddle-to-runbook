"""Registry of dynamically seeded Riddle-to-Runbook task families."""

from __future__ import annotations

from typing import Any, Protocol

from r2r.schema import TaskInstance
from r2r.tasks import (
    r0_port_normalizer,
    r1_ledger_runbook,
    r2_incident_forensics,
    r3_modular_knapsack_riddle,
)


class TaskFamily(Protocol):
    FAMILY: str

    def generate(self, seed: int) -> TaskInstance: ...
    def build_test_cases(self, instance: TaskInstance) -> list[dict[str, Any]]: ...
    def static_ast_checks(self, instance: TaskInstance, source: str) -> list[tuple[str, bool, str]]: ...
    def reference_solution(self, instance: TaskInstance) -> str: ...
    def strict_alternative_solution(self, instance: TaskInstance) -> str: ...
    def buggy_mutants(self, instance: TaskInstance) -> dict[str, str]: ...


REGISTRY: dict[str, Any] = {
    r0_port_normalizer.FAMILY: r0_port_normalizer,
    r1_ledger_runbook.FAMILY: r1_ledger_runbook,
    r2_incident_forensics.FAMILY: r2_incident_forensics,
    r3_modular_knapsack_riddle.FAMILY: r3_modular_knapsack_riddle,
}


def get_family(name: str) -> Any:
    if name not in REGISTRY:
        raise KeyError(f"Unknown task family: {name!r} (available: {sorted(REGISTRY)})")
    return REGISTRY[name]
