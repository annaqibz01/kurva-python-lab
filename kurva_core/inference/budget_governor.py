"""Anytime budget governor for priority-ranked tile inference."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class BudgetReport:
    """Structured execution report from AnytimeBudgetGovernor."""

    completed_tiles: int
    skipped_tiles: int
    elapsed_ms: float
    budget_exhausted: bool


class AnytimeBudgetGovernor:
    """Wall-clock and tile-count budget governor with descending-priority dispatch."""

    def __init__(
        self,
        *,
        budget_ms: float = 500.0,
        max_tiles: int | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if budget_ms <= 0.0:
            raise ValueError("budget_ms must be positive.")
        if max_tiles is not None and max_tiles < 0:
            raise ValueError("max_tiles must be non-negative when specified.")

        self.budget_ms = float(budget_ms)
        self.max_tiles = max_tiles
        self._clock = clock
        self._start_s: float | None = None
        self.last_report: BudgetReport | None = None

    def start(self) -> None:
        """Start or reset the wall-clock timer."""
        self._start_s = self._clock()

    def elapsed_ms(self) -> float:
        """Return elapsed wall-clock milliseconds since start()."""
        if self._start_s is None:
            return 0.0
        return (self._clock() - self._start_s) * 1000.0

    def is_budget_exhausted(self) -> bool:
        """Return True if wall-clock elapsed time has reached or exceeded budget_ms."""
        return self.elapsed_ms() >= self.budget_ms

    def execute_prioritized(
        self,
        items: Sequence[T],
        priority_fn: Callable[[T], float],
        batch_size: int,
        process_batch_fn: Callable[[list[T]], None],
        *,
        reset_timer: bool = True,
    ) -> BudgetReport:
        """Rank items by descending priority and dispatch batches within budget."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if reset_timer or self._start_s is None:
            self.start()

        ranked = sorted(items, key=priority_fn, reverse=True)
        total = len(ranked)
        completed = 0
        budget_exhausted = False

        idx = 0
        while idx < total:
            if self.is_budget_exhausted():
                budget_exhausted = True
                break

            if self.max_tiles is not None and completed >= self.max_tiles:
                budget_exhausted = True
                break

            remaining_cap = total - idx
            if self.max_tiles is not None:
                remaining_cap = min(remaining_cap, self.max_tiles - completed)
            take = min(batch_size, remaining_cap)
            if take <= 0:
                budget_exhausted = True
                break

            batch = ranked[idx : idx + take]
            process_batch_fn(batch)
            completed += len(batch)
            idx += len(batch)

            if idx < total and self.is_budget_exhausted():
                budget_exhausted = True
                break

        report = BudgetReport(
            completed_tiles=completed,
            skipped_tiles=total - completed,
            elapsed_ms=self.elapsed_ms(),
            budget_exhausted=budget_exhausted,
        )
        self.last_report = report
        return report
