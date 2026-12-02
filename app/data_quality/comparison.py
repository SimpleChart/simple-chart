"""
app/data_quality/comparison.py

Cross-source bar comparison worker, detached thread lifecycle owner, and
comparison table panel for the Data Quality tab.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.bar_comparison import (
    BarComparisonResult,
    BarComparisonRow,
    BarComparisonRowKind,
    BarField,
)
from app.data_quality.models import BarComparisonServiceLike, format_number
from app.theme import active_colors
from data.aggregator import SYNTHESIZED_TIMEFRAMES
from data.errors import describe
from data.models import Bar, BarInspection, Timeframe

_LOGGER = logging.getLogger(__name__)
_COMPARISON_ROW_ROLE = int(Qt.ItemDataRole.UserRole) + 1
_COMPARISON_FIELDS: dict[int, BarField] = {
    1: "open",
    2: "high",
    3: "low",
    4: "close",
    5: "volume",
}


@dataclass(frozen=True)
class ComparisonKey:
    cache_namespace: str
    symbol: str
    timeframe: Timeframe
    timestamp: datetime


@dataclass(frozen=True)
class ComparisonRequest:
    key: ComparisonKey
    cached_bar: Bar


class ComparisonWorker(QObject):
    completed: pyqtSignal = pyqtSignal(object, object)
    failed: pyqtSignal = pyqtSignal(object, str)

    def __init__(
        self,
        service: BarComparisonServiceLike,
        request: ComparisonRequest,
    ) -> None:
        super().__init__()
        self._service = service
        self._request = request

    @pyqtSlot()
    def run(self) -> None:
        try:
            thread = QThread.currentThread()
            assert thread is not None
            result = self._service.compare(
                self._request.key.cache_namespace,
                self._request.key.symbol,
                self._request.key.timeframe,
                self._request.cached_bar,
                should_cancel=thread.isInterruptionRequested,
            )
        except Exception as exc:
            _LOGGER.warning("Source comparison failed: %s", describe(exc))
            self.failed.emit(self._request, "The source comparison failed.")
            return
        self.completed.emit(self._request, result)


class ComparisonThreadOwner(QObject):
    """Retains interrupted comparison threads until exit after the dialog closes."""

    def __init__(self, application: QApplication) -> None:
        super().__init__(application)
        self._tasks: dict[QThread, ComparisonWorker] = {}
        application.aboutToQuit.connect(self.shutdown)

    def adopt(self, thread: QThread, worker: ComparisonWorker) -> None:
        thread.setParent(self)
        self._tasks[thread] = worker
        thread.finished.connect(self._release_finished_thread)

    def active_count(self) -> int:
        return len(self._tasks)

    @pyqtSlot()
    def shutdown(self) -> None:
        threads = tuple(self._tasks)
        for thread in threads:
            if thread.isRunning():
                thread.requestInterruption()
                thread.quit()
        for thread in threads:
            if thread.isRunning():
                thread.wait()
        self._tasks.clear()

    @pyqtSlot()
    def _release_finished_thread(self) -> None:
        thread = self.sender()
        if isinstance(thread, QThread):
            self._tasks.pop(thread, None)


_COMPARISON_THREAD_OWNER: ComparisonThreadOwner | None = None


def active_thread_owner() -> ComparisonThreadOwner | None:
    return _COMPARISON_THREAD_OWNER


def comparison_thread_owner() -> ComparisonThreadOwner:
    global _COMPARISON_THREAD_OWNER
    application = QApplication.instance()
    if not isinstance(application, QApplication):
        raise RuntimeError("Source comparison requires a running application.")
    if _COMPARISON_THREAD_OWNER is None:
        _COMPARISON_THREAD_OWNER = ComparisonThreadOwner(application)
    return _COMPARISON_THREAD_OWNER


def _comparison_key(inspection: BarInspection) -> ComparisonKey:
    return ComparisonKey(
        inspection.cache_namespace,
        inspection.symbol,
        inspection.timeframe,
        inspection.raw_bar.timestamp,
    )


def _comparison_value_is_copyable(
    row: BarComparisonRow | None, column: int,
) -> bool:
    if row is None or row.bar is None or column not in _COMPARISON_FIELDS:
        return False
    return column != 5 or row.kind != BarComparisonRowKind.CORROBORATION


def _refreshed_origin_bar(result: BarComparisonResult) -> Bar | None:
    return next(
        (
            row.bar
            for row in result.rows
            if row.kind == BarComparisonRowKind.REFRESHED_ORIGIN
        ),
        None,
    )


def _comparison_row_values(
    row: BarComparisonRow, result: BarComparisonResult,
) -> tuple[str, ...]:
    bar = row.bar
    if bar is None:
        prices = ("-", "-", "-", "-", "-")
    else:
        prices = (
            format_number(bar.open),
            format_number(bar.high),
            format_number(bar.low),
            format_number(bar.close),
            format_number(bar.volume),
        )
    return (row.label, *prices, _comparison_row_status(row, result))


def _comparison_row_status(
    row: BarComparisonRow, result: BarComparisonResult,
) -> str:
    if row.error is not None:
        return row.error
    if row.adjustment_basis_difference:
        return "Possible adjustment-basis difference"
    if row.kind == BarComparisonRowKind.CACHED_ORIGIN:
        return "Cached provider value"
    if row.kind == BarComparisonRowKind.REFRESHED_ORIGIN:
        if result.origin_unchanged:
            return "Unchanged"
        if any(s.corroborating_sources for s in result.suggestions):
            return "Provider revision — corroborated"
        return "Provider revision"
    if any(
        row.source_namespace in s.corroborating_sources for s in result.suggestions
    ):
        return "Corroborates provider revision"
    return "Comparison only"


def _comparison_message(result: BarComparisonResult) -> str:
    cached_row = next(
        row for row in result.rows if row.kind == BarComparisonRowKind.CACHED_ORIGIN
    )
    origin_label = cached_row.label.removeprefix("Cached ")
    if result.origin_unchanged:
        has_comparison_source = any(
            row.kind == BarComparisonRowKind.CORROBORATION for row in result.rows
        )
        suffix = (
            "Other sources are shown for comparison."
            if has_comparison_source
            else "No other comparison source is available."
        )
        return f"{origin_label} is unchanged since it was cached — {suffix}"
    if not result.suggestions:
        return (
            f"{origin_label} could not provide a revised value. Other sources "
            "are shown for comparison."
        )
    fields = ", ".join(s.field for s in result.suggestions)
    corroborated = [s for s in result.suggestions if s.corroborating_sources]
    if not corroborated:
        return f"The refreshed provider changed: {fields}."
    corroborated_fields = ", ".join(s.field for s in corroborated)
    return (
        f"The refreshed provider changed: {fields}. Corroborated fields: "
        f"{corroborated_fields}."
    )


class BarComparisonPanel(QGroupBox):
    """Cross-source bar comparison table, worker runner, and value-copy controls."""

    copy_value_requested: pyqtSignal = pyqtSignal(str, object)
    refresh_provider_bar_requested: pyqtSignal = pyqtSignal(object)

    def __init__(
        self,
        comparison_service: BarComparisonServiceLike | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Compare sources", parent)
        self._service = comparison_service
        self._selected_inspection: BarInspection | None = None
        self._cache: dict[ComparisonKey, BarComparisonResult] = {}
        self._displayed_result: BarComparisonResult | None = None
        self._thread: QThread | None = None
        self._worker: ComparisonWorker | None = None
        self._request: ComparisonRequest | None = None
        self._accept_results = True

        layout = QVBoxLayout(self)

        self._message = QLabel("Select a bar to compare sources.", self)
        self._message.setObjectName("dataQualityComparisonMessage")
        self._message.setWordWrap(True)
        layout.addWidget(self._message)

        self._table = QTableWidget(self)
        self._table.setObjectName("dataQualityComparisonTable")
        self._table.setColumnCount(7)
        self._table.setHorizontalHeaderLabels(
            ["Source", "Open", "High", "Low", "Close", "Volume", "Status"]
        )
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self._table.horizontalHeader()
        assert header is not None
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self._table.currentCellChanged.connect(self._update_copy_button)
        layout.addWidget(self._table)

        buttons = QHBoxLayout()
        self._compare_button = QPushButton("Compare sources", self)
        self._compare_button.setObjectName("compareBarSources")
        self._compare_button.clicked.connect(self._compare_selected_bar)
        buttons.addWidget(self._compare_button)

        self._copy_button = QPushButton("Use selected value", self)
        self._copy_button.setObjectName("useComparisonValue")
        self._copy_button.clicked.connect(self._copy_selected_value)
        self._copy_button.setEnabled(False)
        buttons.addWidget(self._copy_button)

        self._refresh_button = QPushButton("Refresh provider bar", self)
        self._refresh_button.setObjectName("refreshProviderBar")
        self._refresh_button.clicked.connect(self._emit_refresh_provider_bar)
        self._refresh_button.setEnabled(False)
        buttons.addWidget(self._refresh_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    def running(self) -> bool:
        return self._thread is not None

    def clear(self) -> None:
        self._selected_inspection = None
        self._table.clearContents()
        self._table.setRowCount(0)
        self._displayed_result = None
        self._message.setText("Select a bar to compare sources.")
        self._compare_button.setText("Compare sources")
        self._compare_button.setEnabled(False)
        self._copy_button.setEnabled(False)
        self._refresh_button.setEnabled(False)

    def load_inspection(self, inspection: BarInspection) -> None:
        self._selected_inspection = inspection
        self._table.clearContents()
        self._table.setRowCount(0)
        self._displayed_result = None
        self._copy_button.setEnabled(False)
        self._refresh_button.setEnabled(False)
        timeframe = inspection.timeframe
        if timeframe in SYNTHESIZED_TIMEFRAMES:
            self._message.setText(
                f"{timeframe.value} bars are synthesized by SimpleChart and "
                "have no directly comparable provider bar. Edit this "
                "synthesized bar manually."
            )
            self._compare_button.setText("Compare sources")
            self._compare_button.setEnabled(False)
            return
        if self._service is None:
            self._message.setText("Source comparison is unavailable.")
            self._compare_button.setText("Compare sources")
            self._compare_button.setEnabled(False)
            return

        cached = self._cache.get(_comparison_key(inspection))
        if cached is not None:
            self._display_result(cached)
            self._compare_button.setText("Compare again")
        else:
            self._message.setText(
                "Fetch this bar from its provider and available comparison "
                "sources."
            )
            self._compare_button.setText("Compare sources")
        self._compare_button.setEnabled(not self.running())

    def discard_symbol(self, cache_namespace: str, symbol: str) -> None:
        scope = (cache_namespace, symbol)
        self._cache = {
            key: value
            for key, value in self._cache.items()
            if (key.cache_namespace, key.symbol) != scope
        }
        request = self._request
        if request is not None and (request.key.cache_namespace, request.key.symbol) == scope:
            self._request = None

    def invalidate_scope(self, inspection: BarInspection) -> None:
        scope = (inspection.cache_namespace, inspection.symbol, inspection.timeframe)
        self._cache = {
            key: value
            for key, value in self._cache.items()
            if (key.cache_namespace, key.symbol, key.timeframe) != scope
        }

    def shutdown(self) -> None:
        self._accept_results = False
        thread = self._thread
        if thread is not None and thread.isRunning():
            worker = self._worker
            assert worker is not None
            comparison_thread_owner().adopt(thread, worker)
            thread.requestInterruption()
            thread.quit()
        self._thread = None
        self._worker = None

    def _compare_selected_bar(self) -> None:
        inspection = self._selected_inspection
        service = self._service
        if (
            inspection is None
            or service is None
            or inspection.timeframe in SYNTHESIZED_TIMEFRAMES
            or self.running()
        ):
            return
        request = ComparisonRequest(_comparison_key(inspection), inspection.raw_bar)
        worker = ComparisonWorker(service, request)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_completed)
        worker.failed.connect(self._on_failed)
        worker.completed.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.completed.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._worker = worker
        self._thread = thread
        self._request = request
        self._compare_button.setEnabled(False)
        self._copy_button.setEnabled(False)
        self._refresh_button.setEnabled(False)
        self._message.setText("Comparing provider bars...")
        thread.start()

    def _on_completed(self, request_value: object, result_value: object) -> None:
        if (
            not self._accept_results
            or not isinstance(request_value, ComparisonRequest)
            or not isinstance(result_value, BarComparisonResult)
            or request_value is not self._request
        ):
            return
        self._cache[request_value.key] = result_value
        inspection = self._selected_inspection
        if inspection is None or _comparison_key(inspection) != request_value.key:
            return
        self._display_result(result_value)
        self._compare_button.setText("Compare again")

    def _on_failed(self, request_value: object, message: str) -> None:
        if (
            not self._accept_results
            or not isinstance(request_value, ComparisonRequest)
            or request_value is not self._request
        ):
            return
        inspection = self._selected_inspection
        if inspection is not None and _comparison_key(inspection) == request_value.key:
            self._message.setText(message)

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self._request = None
        if not self._accept_results:
            return
        if self._selected_inspection is not None:
            self.load_inspection(self._selected_inspection)

    def _display_result(self, result: BarComparisonResult) -> None:
        self._displayed_result = result
        self._table.clearContents()
        self._table.setRowCount(len(result.rows))
        suggestion_by_field = {s.field: s for s in result.suggestions}
        colors = active_colors()
        for row_index, comparison_row in enumerate(result.rows):
            values = _comparison_row_values(comparison_row, result)
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(_COMPARISON_ROW_ROLE, comparison_row)
                field = _COMPARISON_FIELDS.get(column)
                suggestion = None if field is None else suggestion_by_field.get(field)
                if (
                    suggestion is not None
                    and comparison_row.kind == BarComparisonRowKind.REFRESHED_ORIGIN
                ):
                    item.setBackground(QColor(colors["revision_highlight"]))
                    item.setToolTip("Refreshed provider revision")
                elif (
                    suggestion is not None
                    and comparison_row.source_namespace in suggestion.corroborating_sources
                ):
                    item.setBackground(QColor(colors["corroboration_highlight"]))
                    item.setToolTip("Corroborates refreshed provider value")
                self._table.setItem(row_index, column, item)

        self._message.setText(_comparison_message(result))
        self._copy_button.setEnabled(False)
        self._refresh_button.setEnabled(_refreshed_origin_bar(result) is not None)

    def _update_copy_button(
        self,
        current_row: int,
        current_column: int,
        _previous_row: int,
        _previous_column: int,
    ) -> None:
        self._copy_button.setEnabled(
            _comparison_value_is_copyable(self._row_at(current_row), current_column)
        )

    def _row_at(self, row: int) -> BarComparisonRow | None:
        if row < 0:
            return None
        item = self._table.item(row, 0)
        if item is None:
            return None
        value = item.data(_COMPARISON_ROW_ROLE)
        return value if isinstance(value, BarComparisonRow) else None

    def _copy_selected_value(self) -> None:
        row = self._table.currentRow()
        column = self._table.currentColumn()
        comparison_row = self._row_at(row)
        if not _comparison_value_is_copyable(comparison_row, column):
            return
        assert comparison_row is not None and comparison_row.bar is not None
        field = _COMPARISON_FIELDS[column]
        self.copy_value_requested.emit(field, getattr(comparison_row.bar, field))

    def _emit_refresh_provider_bar(self) -> None:
        if self._displayed_result is None:
            return
        refreshed_bar = _refreshed_origin_bar(self._displayed_result)
        if refreshed_bar is not None:
            self.refresh_provider_bar_requested.emit(refreshed_bar)
