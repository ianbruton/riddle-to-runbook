"""Typed schemas for Riddle-to-Runbook tasks and fail-closed verdicts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Tier = Literal["R0", "R1", "R2", "R3"]


@dataclass(frozen=True)
class TaskInstance:
    """A single dynamically generated task instance (seed-deterministic)."""

    task_id: str
    family: str
    tier: Tier
    seed: int
    title: str
    artifact_filename: str
    entrypoint_symbol: str
    prompt_ste100: str
    params: dict[str, Any]
    expected_check_ids: list[str]
    prompt_ambiguous: str = ""
    max_artifact_bytes: int = 65536
    ste100_verified: bool = True

    def public_manifest(self, use_ambiguous: bool = False) -> dict[str, Any]:
        """Minimal manifest safe to expose inside the Agent Container (zero gold/oracle data)."""
        prompt_text = self.prompt_ambiguous if (use_ambiguous and self.prompt_ambiguous) else self.prompt_ste100
        return {
            "task_id": self.task_id,
            "tier": self.tier,
            "title": self.title,
            "artifact_filename": self.artifact_filename,
            "entrypoint_symbol": self.entrypoint_symbol,
            "prompt": prompt_text,
            "spec_mode": "ambiguous" if (use_ambiguous and self.prompt_ambiguous) else "ste100",
        }


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class TrialVerdict:
    """Fail-closed verdict emitted exclusively by the Fresh Grader Container."""

    task_id: str
    tier: Tier
    seed: int
    agent_name: str
    passed: bool
    expected_checks: int
    executed_checks: int
    passed_checks: int
    failed_checks: int
    crashed: bool
    failure_reason: str = ""
    checks: list[CheckResult] = field(default_factory=list)
    wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
