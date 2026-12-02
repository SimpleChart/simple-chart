"""
app/basis_resolver.py

Interactive resolution of cached pre-window history after a provider
adjustment-basis change (split or dividend).
"""

from __future__ import annotations

import logging
import math
import sqlite3
from collections.abc import Callable

from PyQt6.QtWidgets import QWidget

from app.dialogs import ask_basis_change_choice, show_warning
from app.errors import ErrorContext, report_error
from data import history_policy
from data.adjustment import BasisChangeChoice, BasisChangeRecord
from data.cache import Cache
from data.models import Timeframe
from data.provider.routing import DataRoute

_LOGGER = logging.getLogger(__name__)

type AskBasisChoiceFn = Callable[
    [QWidget | None, str], tuple[BasisChangeChoice, bool] | None
]


class BasisResolver:
    """
    Tracks per-session user choices for adjustment-basis changes and
    applies rescale or discard operations to the cache.
    """

    def __init__(self, cache: Cache) -> None:
        self._cache = cache
        # Answers this session by (cache_namespace, symbol): (ratio, choice or None if dismissed).
        self._answers: dict[
            tuple[str, str],
            list[tuple[float, BasisChangeChoice | None]],
        ] = {}

    def resolve(
        self,
        route: DataRoute,
        symbol: str,
        parent: QWidget,
        *,
        ask_choice: AskBasisChoiceFn = ask_basis_change_choice,
        show_warning_fn: Callable[[QWidget | None, str, str], None] = show_warning,
    ) -> bool:
        """
        Resolve ready basis-change records for (route, symbol).
        Returns True when older history was rescaled and the chart should reload.
        """
        cache_namespace = route.cache_namespace
        newest: dict[Timeframe, BasisChangeRecord] = {}
        for record in self._cache.get_basis_changes(cache_namespace, symbol):
            current = newest.get(record.timeframe)
            if current is None or record.boundary_ms > current.boundary_ms:
                newest[record.timeframe] = record
        ready: list[BasisChangeRecord] = []
        for timeframe, record in newest.items():
            coverage = self._cache.get_bar_fetch_coverage(
                cache_namespace, symbol, timeframe,
            )
            if coverage is not None and coverage[0] == record.boundary_ms:
                ready.append(record)
        if not ready:
            return False

        choices: dict[Timeframe, BasisChangeChoice] = {}
        remembered = self._cache.get_basis_change_choice()
        answers = self._answers.setdefault((cache_namespace, symbol), [])
        unasked: list[BasisChangeRecord] = []
        for record in ready:
            if remembered is not None:
                choices[record.timeframe] = remembered
                continue
            answered = [
                choice
                for ratio, choice in answers
                if math.isclose(
                    ratio, record.ratio, rel_tol=history_policy.SAME_BASIS_EVENT_TOLERANCE,
                )
            ]
            if not answered:
                unasked.append(record)
            elif answered[0] is not None:
                choices[record.timeframe] = answered[0]

        if unasked:
            # Record as dismissed before asking: the modal dialog runs a nested
            # event loop where another load may call resolve() again.
            first = len(answers)
            answers.extend((record.ratio, None) for record in unasked)
            answer = ask_choice(
                parent,
                history_policy.basis_change_message(symbol, unasked[0]),
            )
            if answer is not None:
                answers[first:first + len(unasked)] = [
                    (record.ratio, answer[0]) for record in unasked
                ]
                if answer[1]:
                    self._cache.set_basis_change_choice(answer[0])
                for record in unasked:
                    choices[record.timeframe] = answer[0]

        try:
            for timeframe, choice in choices.items():
                dependents = history_policy.dependent_timeframes(
                    route.aggregator, timeframe,
                )
                if choice == BasisChangeChoice.RESCALE:
                    self._cache.rescale_basis_changes(
                        cache_namespace, symbol, timeframe, dependents,
                    )
                else:
                    self._cache.discard_basis_changes(
                        cache_namespace, symbol, timeframe, dependents,
                    )
        except sqlite3.Error as exc:
            self._answers.pop((cache_namespace, symbol), None)
            context = ErrorContext(f"Updating {symbol}'s older cached history")
            show_warning_fn(
                parent, "Cache Update Failed", report_error(_LOGGER, exc, context),
            )
            return False

        return BasisChangeChoice.RESCALE in choices.values()
