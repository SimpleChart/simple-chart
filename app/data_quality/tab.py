"""
app/data_quality/tab.py

Data Quality settings tab coordinating symbol/timeframe inspection, bar
corrections, cross-source comparison, and symbol refresh from source.
"""

from __future__ import annotations

import logging
from datetime import UTC
from typing import cast

from PyQt6.QtCore import QDate, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.bar_comparison import BarField
from app.data_quality.bar_editor import BarEditorWidget
from app.data_quality.comparison import BarComparisonPanel
from app.data_quality.models import (
    BarComparisonServiceLike,
    SymbolRefresher,
    format_deviation,
    format_number,
    inspection_status,
)
from app.data_quality.refresh_dialog import SymbolRefreshDialog
from app.dialogs import show_information, show_warning
from app.errors import ErrorContext, report_error
from app.theme import active_theme, render_stylesheet
from data.aggregator import SYNTHESIS_BASES, SYNTHESIZED_TIMEFRAMES
from data.cache import Cache, IdenticalCorrectionError
from data.calendar import MARKET_TIMEZONE
from data.models import Bar, BarInspection, CHART_TIMEFRAMES, Timeframe
from data.session import daily_bar_date

_LOGGER = logging.getLogger(__name__)
_INSPECTION_ROLE = int(Qt.ItemDataRole.UserRole)

_REFRESH_STATUS_STYLE = """
QLabel#symbolRefreshStatus {
    padding: 6px 10px;
    border-left: 4px solid;
    border-radius: 3px;
    font-weight: 600;
}
QLabel#symbolRefreshStatus[refreshState="running"] {
    background: $panel;
    color: $info_strong;
    border-left-color: $pending;
}
QLabel#symbolRefreshStatus[refreshState="done"] {
    background: $accent;
    color: $primary;
    border-left-color: $primary;
}
QLabel#symbolRefreshStatus[refreshState="failed"] {
    background: $error_background;
    color: $error_strong;
    border-left-color: $error;
}
"""


class DataQualityTab(QWidget):
    bars_changed: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        cache: Cache,
        parent: QWidget | None = None,
        *,
        comparison_service: BarComparisonServiceLike | None = None,
        initial_cache_namespace: str | None = None,
        initial_symbol: str | None = None,
        initial_timeframe: Timeframe | None = None,
        symbol_refresh: SymbolRefresher | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("dataQualityTab")
        self._cache = cache
        self._symbol_refresh = symbol_refresh
        self._selected_inspection: BarInspection | None = None
        self._selected_deviation: float | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(12)
        layout.addLayout(
            self._build_scope_controls(initial_cache_namespace, initial_symbol)
        )

        self._refresh_status = QLabel("", self)
        self._refresh_status.setObjectName("symbolRefreshStatus")
        self._refresh_status.setWordWrap(True)
        self._refresh_status.setStyleSheet(
            render_stylesheet(_REFRESH_STATUS_STYLE, active_theme())
        )
        layout.addWidget(self._refresh_status)

        layout.addWidget(
            self._build_inspection(initial_timeframe, comparison_service),
            1,
        )
        self._clear_selection()

        if symbol_refresh is not None:
            symbol_refresh.connect_symbol_rewound(self.discard_symbol_state)
            symbol_refresh.connect_symbol_refresh_status(
                self._symbol_refresh_status_changed
            )
        self._source.currentIndexChanged.connect(self._show_refresh_status)
        self._symbol.textChanged.connect(self._show_refresh_status)
        self._show_refresh_status()

    def _build_scope_controls(
        self,
        initial_cache_namespace: str | None,
        initial_symbol: str | None,
    ) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel("Data source", self))
        self._source = QComboBox(self)
        self._source.setObjectName("dataQualitySource")
        namespaces = set(self._cache.get_bar_cache_namespaces())
        if initial_cache_namespace is not None:
            namespaces.add(initial_cache_namespace)
        for namespace in sorted(namespaces):
            self._source.addItem(
                self._cache.registry.namespace_label(namespace), namespace,
            )
        if initial_cache_namespace is not None:
            self._source.setCurrentIndex(
                self._source.findData(initial_cache_namespace)
            )
        row.addWidget(self._source, 2)

        row.addWidget(QLabel("Symbol", self))
        self._symbol = QLineEdit(self)
        self._symbol.setObjectName("dataQualitySymbol")
        self._symbol.setMaximumWidth(120)
        self._symbol.setText("" if initial_symbol is None else initial_symbol)
        row.addWidget(self._symbol)

        self._refresh_button = QPushButton("Refresh symbol from source", self)
        self._refresh_button.setObjectName("refreshSymbolFromSource")
        self._refresh_button.clicked.connect(self._refresh_symbol)
        row.addWidget(self._refresh_button)
        return row

    def _build_inspection(
        self,
        initial_timeframe: Timeframe | None,
        comparison_service: BarComparisonServiceLike | None,
    ) -> QGroupBox:
        group = QGroupBox("Inspect and correct bars", self)
        layout = QVBoxLayout(group)
        layout.addLayout(self._build_search_controls(initial_timeframe))

        self._bars = self._build_results_table()
        layout.addWidget(self._bars, 1)

        self._editor = BarEditorWidget(group)
        self._editor.apply_requested.connect(self._apply_correction)
        self._editor.restore_requested.connect(self._restore_provider_bar)
        layout.addWidget(self._editor)

        self._comparison = BarComparisonPanel(comparison_service, group)
        self._comparison.copy_value_requested.connect(self._on_copy_comparison_value)
        self._comparison.refresh_provider_bar_requested.connect(
            self._refresh_provider_bar
        )
        layout.addWidget(self._comparison, 1)
        return group

    def _build_search_controls(
        self, initial_timeframe: Timeframe | None,
    ) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel("Timeframe", self))
        self._timeframe = QComboBox(self)
        self._timeframe.setObjectName("dataQualityTimeframe")
        for timeframe in CHART_TIMEFRAMES:
            self._timeframe.addItem(timeframe.value, timeframe)
        selected_timeframe = initial_timeframe or Timeframe.DAILY
        self._timeframe.setCurrentIndex(
            self._timeframe.findData(selected_timeframe)
        )
        row.addWidget(self._timeframe)
        row.addSpacing(20)

        row.addWidget(QLabel("Minimum deviation", self))
        self._deviation = QDoubleSpinBox(self)
        self._deviation.setObjectName("dataQualityDeviation")
        self._deviation.setRange(0.01, 1_000_000.0)
        self._deviation.setDecimals(2)
        self._deviation.setSuffix("%")
        self._deviation.setValue(100.0)
        row.addWidget(self._deviation)

        find_button = QPushButton("Find suspicious bars", self)
        find_button.setObjectName("findSuspiciousBars")
        find_button.clicked.connect(self._find_suspicious_bars)
        row.addWidget(find_button)
        row.addSpacing(20)

        row.addWidget(QLabel("Date", self))
        self._date = QDateEdit(QDate.currentDate(), self)
        self._date.setObjectName("dataQualityDate")
        self._date.setCalendarPopup(True)
        self._date.setDisplayFormat("yyyy-MM-dd")
        row.addWidget(self._date)

        load_button = QPushButton("Load date", self)
        load_button.setObjectName("loadBarsForDate")
        load_button.clicked.connect(self._load_date)
        row.addWidget(load_button)
        row.addStretch(1)
        return row

    def _build_results_table(self) -> QTableWidget:
        table = QTableWidget(self)
        table.setObjectName("dataQualityBars")
        table.setColumnCount(9)
        table.setHorizontalHeaderLabels(
            [
                "Date",
                "Time",
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Deviation",
                "Status",
            ]
        )
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        vertical_header = table.verticalHeader()
        horizontal_header = table.horizontalHeader()
        assert vertical_header is not None and horizontal_header is not None
        vertical_header.setVisible(False)
        horizontal_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        horizontal_header.setSectionResizeMode(8, QHeaderView.ResizeMode.Stretch)
        table.itemSelectionChanged.connect(self._select_result)
        return table

    # ------------------------------------------------------------------
    # Search & symbol refresh
    # ------------------------------------------------------------------

    def _find_suspicious_bars(self) -> None:
        scope = self._scope()
        if scope is None:
            return
        namespace, symbol, timeframe = scope
        candidates = self._cache.find_suspicious_bars(
            namespace, symbol, timeframe, self._deviation.value(),
        )
        self._set_results(
            [(c.inspection, c.deviation_percent) for c in candidates]
        )

    def _load_date(self) -> None:
        scope = self._scope()
        if scope is None:
            return
        namespace, symbol, timeframe = scope
        inspections = self._cache.get_bar_inspections_for_date(
            namespace,
            symbol,
            timeframe,
            self._date.date().toPyDate(),
            self._cache.registry.trading_hours_for_namespace(namespace, symbol),
        )
        self._set_results([(inspection, None) for inspection in inspections])

    def _refresh_symbol(self) -> None:
        scope = self._scope()
        refresher = self._symbol_refresh
        if scope is None or refresher is None:
            return
        namespace, symbol, _timeframe = scope
        registry = self._cache.registry
        plan = refresher.plan_symbol_refresh(namespace, symbol)
        if plan is None:
            show_information(
                self,
                "Refresh Unavailable",
                f"{registry.namespace_label(namespace)} is not connected in this session. "
                f"Make it the active data source, then refresh {symbol}.",
            )
            return
        dialog = SymbolRefreshDialog(namespace, symbol, plan, self, registry=registry)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        plan.refresh()

    @pyqtSlot(str, str)
    def _symbol_refresh_status_changed(
        self, _cache_namespace: str, _symbol: str,
    ) -> None:
        self._show_refresh_status()

    def _show_refresh_status(self) -> None:
        refresher = self._symbol_refresh
        namespace = self._source.currentData()
        symbol = self._symbol.text().strip().upper()
        status = (
            refresher.symbol_refresh_status(namespace, symbol)
            if refresher is not None and isinstance(namespace, str) and symbol
            else None
        )
        label = self._refresh_status
        label.setText("" if status is None else status.text)
        label.setHidden(status is None)
        label.setProperty("refreshState", None if status is None else status.state)
        style = label.style()
        assert style is not None
        style.unpolish(label)
        style.polish(label)
        self._refresh_button.setEnabled(
            refresher is not None and (status is None or not status.running)
        )

    @pyqtSlot(str, str)
    def discard_symbol_state(self, cache_namespace: str, symbol: str) -> None:
        """Forget rows and comparisons read before the symbol was rewound."""
        self._comparison.discard_symbol(cache_namespace, symbol)
        item = self._bars.item(0, 0)
        if item is None:
            return
        inspection, _deviation = item.data(_INSPECTION_ROLE)
        if (inspection.cache_namespace, inspection.symbol) == (cache_namespace, symbol):
            self._set_results([])

    def _scope(self) -> tuple[str, str, Timeframe] | None:
        namespace = self._source.currentData()
        if not isinstance(namespace, str):
            show_warning(self, "No Data Source", "No cached data source is available.")
            return None
        symbol = self._symbol.text().strip().upper()
        if not symbol:
            show_warning(self, "Symbol Required", "Enter a symbol to inspect.")
            return None
        self._symbol.setText(symbol)
        timeframe = self._timeframe.currentData()
        if not isinstance(timeframe, Timeframe):
            raise RuntimeError("No data-quality timeframe is selected.")
        return (namespace, symbol, timeframe)

    # ------------------------------------------------------------------
    # Results table & selection
    # ------------------------------------------------------------------

    def _set_results(
        self, results: list[tuple[BarInspection, float | None]],
    ) -> None:
        self._bars.clearContents()
        self._bars.setRowCount(len(results))
        self._clear_selection()
        for row, (inspection, deviation) in enumerate(results):
            self._set_result_row(row, inspection, deviation)

    def _set_result_row(
        self,
        row: int,
        inspection: BarInspection,
        deviation: float | None,
    ) -> None:
        raw = inspection.raw_bar
        hours = self._cache.registry.trading_hours_for_namespace(
            inspection.cache_namespace, inspection.symbol,
        )
        if inspection.timeframe.is_intraday:
            zone = MARKET_TIMEZONE if hours is None else hours.timezone
            local = raw.timestamp.astimezone(zone)
            day = local.date()
        else:
            local = raw.timestamp.astimezone(UTC)
            day = daily_bar_date(raw.timestamp, hours)
        values = (
            day.isoformat(),
            local.strftime("%H:%M"),
            format_number(raw.open),
            format_number(raw.high),
            format_number(raw.low),
            format_number(raw.close),
            format_number(raw.volume),
            format_deviation(deviation),
            inspection_status(inspection),
        )
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            if column == 0:
                item.setData(_INSPECTION_ROLE, (inspection, deviation))
            self._bars.setItem(row, column, item)

    def _select_result(self) -> None:
        row = self._bars.currentRow()
        if row < 0:
            self._clear_selection()
            return
        item = self._bars.item(row, 0)
        if item is None:
            return
        data = item.data(_INSPECTION_ROLE)
        if not isinstance(data, tuple) or len(data) != 2:
            raise RuntimeError("Selected data-quality row has no bar inspection.")
        inspection, deviation = data
        if not isinstance(inspection, BarInspection):
            raise RuntimeError("Selected data-quality row is invalid.")
        self._selected_inspection = inspection
        self._selected_deviation = deviation
        self._load_selection(inspection)

    def _load_selection(self, inspection: BarInspection) -> None:
        self._editor.load_inspection(inspection)
        self._comparison.load_inspection(inspection)

    def _clear_selection(self) -> None:
        self._selected_inspection = None
        self._selected_deviation = None
        self._editor.clear()
        self._comparison.clear()

    # ------------------------------------------------------------------
    # Corrections & provider refresh
    # ------------------------------------------------------------------

    def comparison_running(self) -> bool:
        return self._comparison.running()

    def shutdown_comparison(self) -> None:
        self._comparison.shutdown()

    def _on_copy_comparison_value(self, field: str, value: object) -> None:
        if isinstance(value, (int, float)):
            self._editor.set_field_value(cast(BarField, field), value)

    def _refresh_provider_bar(self, refreshed_bar: object) -> None:
        inspection = self._selected_inspection
        if inspection is None or not isinstance(refreshed_bar, Bar):
            return
        dependents = tuple(
            tf for tf in SYNTHESIZED_TIMEFRAMES if inspection.timeframe in SYNTHESIS_BASES[tf]
        )
        try:
            self._cache.refresh_provider_bar(
                inspection.cache_namespace,
                inspection.symbol,
                inspection.timeframe,
                inspection.raw_bar.timestamp,
                refreshed_bar,
                dependents,
                hours=self._cache.registry.trading_hours_for_namespace(
                    inspection.cache_namespace, inspection.symbol,
                ),
            )
        except ValueError as exc:
            context = ErrorContext(
                f"Refreshing the {inspection.symbol} provider bar"
            )
            show_warning(
                self,
                "Provider Refresh Failed",
                report_error(_LOGGER, exc, context),
            )
            return

        self._comparison.invalidate_scope(inspection)
        row = self._bars.currentRow()
        refreshed_inspection = self._cache.get_bar_inspection(
            inspection.cache_namespace,
            inspection.symbol,
            inspection.timeframe,
            refreshed_bar.timestamp,
        )
        if refreshed_inspection is None:
            raise RuntimeError("The refreshed provider bar no longer exists.")
        self._selected_inspection = refreshed_inspection
        self._selected_deviation = None
        self._set_result_row(row, refreshed_inspection, None)
        self._bars.setCurrentCell(row, 0)
        self._load_selection(refreshed_inspection)
        self.bars_changed.emit()

    def _apply_correction(self) -> None:
        inspection = self._selected_inspection
        if inspection is None:
            return
        correction = self._editor.build_correction(inspection)
        if correction is None:
            show_warning(
                self,
                "Invalid Volume",
                "Corrected volume must be a nonnegative integer.",
            )
            return
        try:
            self._cache.put_bar_correction(correction)
        except IdenticalCorrectionError:
            show_information(
                self,
                "No Correction",
                "The edited values match the provider bar.",
            )
            return
        except ValueError as exc:
            context = ErrorContext("Saving the bar correction")
            show_warning(
                self,
                "Invalid Correction",
                report_error(_LOGGER, exc, context),
            )
            return
        self._refresh_selected_row()
        self.bars_changed.emit()

    def _restore_provider_bar(self) -> None:
        inspection = self._selected_inspection
        if inspection is None or inspection.correction is None:
            return
        self._cache.delete_bar_correction(
            inspection.cache_namespace,
            inspection.symbol,
            inspection.timeframe,
            inspection.raw_bar.timestamp,
        )
        self._refresh_selected_row()
        self.bars_changed.emit()

    def _refresh_selected_row(self) -> None:
        inspection = self._selected_inspection
        row = self._bars.currentRow()
        if inspection is None or row < 0:
            return
        refreshed = self._cache.get_bar_inspection(
            inspection.cache_namespace,
            inspection.symbol,
            inspection.timeframe,
            inspection.raw_bar.timestamp,
        )
        if refreshed is None:
            raise RuntimeError("The selected provider bar no longer exists.")
        self._selected_inspection = refreshed
        self._set_result_row(row, refreshed, self._selected_deviation)
        self._bars.setCurrentCell(row, 0)
        self._load_selection(refreshed)
