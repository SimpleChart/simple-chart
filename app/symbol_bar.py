"""
app/symbol_bar.py

Symbol entry bar and timeframe selector.

Displayed at the top of the main window. The user types a ticker symbol
and presses Enter (or clicks Go), then clicks a timeframe button to
switch the chart.

Signals emitted to the controller:
  symbol_changed(symbol: str)       — user submitted a new symbol
  timeframe_changed(tf: Timeframe)  — user clicked a timeframe button

The currently active timeframe button is highlighted. The symbol field
shows the last successfully loaded symbol.
"""

from pathlib import Path

from PyQt6.QtCore import QModelIndex, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFocusEvent, QIcon, QStandardItem, QStandardItemModel
from PyQt6.QtWidgets import (
    QCompleter,
    QHBoxLayout,
    QLineEdit,
    QToolButton,
    QWidget,
)

from app.symbol_search import SymbolSearch
from app.timeframe_bar import STOCK_ONLY_TIMEFRAMES as STOCK_ONLY_TIMEFRAMES, TimeframeBar
from data.models import SymbolMatch, Timeframe
from data.provider.routing import CapabilityRouter


_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
_SETTINGS_ICON_PATH = _ASSETS_DIR / "settings.svg"
_SPLIT_VIEW_ICON_PATH = _ASSETS_DIR / "split-view.svg"
_SPLIT_VIEW_OFF_TOOLTIP = "Split view: off"
_SPLIT_VIEW_ON_TOOLTIP = "Split view: on"


class _SymbolInput(QLineEdit):
    """
    Line edit that selects its contents on focus, so typing a new ticker
    replaces the displayed symbol instead of appending to it.
    """

    focus_departed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._select_on_focus = QTimer(self)
        self._select_on_focus.setSingleShot(True)
        self._select_on_focus.timeout.connect(self.selectAll)

    def focusInEvent(self, a0: QFocusEvent | None) -> None:
        super().focusInEvent(a0)
        # Deferred: a focusing mouse click would otherwise clear the
        # selection when it places the text cursor after this event.
        if a0 is not None and a0.reason() != Qt.FocusReason.PopupFocusReason:
            self._select_on_focus.start(0)

    def focusOutEvent(self, event: QFocusEvent | None) -> None:
        super().focusOutEvent(event)
        if event is not None and event.reason() != Qt.FocusReason.PopupFocusReason:
            self.focus_departed.emit()

    def begin_chart_entry(self, first_character: str) -> None:
        self.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self._select_on_focus.stop()
        self.setText(first_character)
        self.setModified(True)


class SymbolBar(QWidget):
    """
    Top bar containing the symbol input and timeframe buttons.
    """

    symbol_changed:    pyqtSignal = pyqtSignal(str)
    timeframe_changed: pyqtSignal = pyqtSignal(object)   # emits Timeframe
    split_view_toggled: pyqtSignal = pyqtSignal(bool)
    settings_requested: pyqtSignal = pyqtSignal()
    search_idle: pyqtSignal = pyqtSignal()

    def __init__(self, router: CapabilityRouter, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build()
        self._search = SymbolSearch(router, self)
        self._search.results.connect(self._show_search_results)
        self._search.idle.connect(self.search_idle.emit)
        self._result_model = QStandardItemModel(self)
        self._completer = QCompleter(self._result_model, self)
        self._completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        self._completer.setCompletionRole(Qt.ItemDataRole.UserRole.value)
        self._completer.setWidget(self._symbol_input)
        self._completer.activated[str].connect(self._submit_symbol)
        self._symbol_input.textEdited.connect(self._on_search_edit)
        self._symbol_input.focus_departed.connect(self.stop_search)

    def _build(self) -> None:
        self.setObjectName("symbolBar")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        # Symbol input
        self._symbol_input = _SymbolInput()
        self._symbol_input.setPlaceholderText("Symbol or company name")
        self._symbol_input.setMaximumWidth(184)
        self._symbol_input.setObjectName("symbolInput")
        self._symbol_input.returnPressed.connect(self._on_symbol_submitted)
        layout.addWidget(self._symbol_input)

        self._timeframe_bar = TimeframeBar(compact=False, parent=self)
        self._timeframe_bar.timeframe_changed.connect(self.timeframe_changed.emit)
        self._tf_buttons = self._timeframe_bar._tf_buttons
        layout.addWidget(self._timeframe_bar)

        layout.addStretch()

        self._split_view_button = QToolButton(self)
        self._split_view_button.setObjectName("splitViewButton")
        self._split_view_button.setCheckable(True)
        self._split_view_button.setIcon(QIcon(str(_SPLIT_VIEW_ICON_PATH)))
        self._split_view_button.setIconSize(QSize(16, 16))
        self._split_view_button.setFixedSize(24, 24)
        self._split_view_button.setToolTip(_SPLIT_VIEW_OFF_TOOLTIP)
        self._split_view_button.toggled.connect(self._on_split_view_toggled)
        layout.addWidget(self._split_view_button)

        settings_button = QToolButton(self)
        settings_button.setObjectName("applicationSettingsButton")
        settings_button.setIcon(QIcon(str(_SETTINGS_ICON_PATH)))
        settings_button.setIconSize(QSize(16, 16))
        settings_button.setFixedSize(24, 24)
        settings_button.setToolTip("Application settings")
        settings_button.clicked.connect(self.settings_requested.emit)
        layout.addWidget(settings_button)

        self.setLayout(layout)

    def set_symbol(self, symbol: str, *, preserve_edit: bool = False) -> None:
        """Update the field from the chart or an explicit symbol selection."""
        if preserve_edit and self._symbol_input.hasFocus() and self._symbol_input.isModified():
            return
        self.stop_search()
        self._symbol_input.setText(symbol.upper())

    def set_timeframe(self, tf: Timeframe) -> None:
        self._timeframe_bar.set_timeframe(tf)

    def set_stock_timeframes_enabled(self, enabled: bool) -> None:
        self._timeframe_bar.set_stock_timeframes_enabled(enabled)

    def set_timeframes_visible(self, visible: bool) -> None:
        self._timeframe_bar.setVisible(visible)

    def set_split_view_checked(self, checked: bool) -> None:
        was_blocked = self._split_view_button.blockSignals(True)
        try:
            self._split_view_button.setChecked(checked)
        finally:
            self._split_view_button.blockSignals(was_blocked)
        self._split_view_button.setToolTip(
            _SPLIT_VIEW_ON_TOOLTIP if checked else _SPLIT_VIEW_OFF_TOOLTIP
        )

    def begin_chart_entry(self, first_character: str) -> None:
        self._symbol_input.begin_chart_entry(first_character)
        self._on_search_edit(first_character)

    @property
    def search(self) -> SymbolSearch:
        return self._search

    def stop_search(self) -> None:
        self._search.cancel()
        self._clear_suggestions()

    def _clear_suggestions(self) -> None:
        popup = self._completer.popup()
        if popup is not None:
            popup.hide()
        self._result_model.clear()

    def _on_search_edit(self, text: str) -> None:
        self._clear_suggestions()
        self._search.edit(text)

    def _show_search_results(self, matches: tuple[SymbolMatch, ...]) -> None:
        if not matches or not self._symbol_input.hasFocus():
            return
        for match in matches:
            label = "  ·  ".join(part for part in (match.symbol, match.name, match.exchange) if part)
            item = QStandardItem(label)
            item.setData(match.symbol, Qt.ItemDataRole.UserRole)
            self._result_model.appendRow(item)
        field = self._symbol_input
        self._completer.complete(QRect(0, 0, max(400, field.width()), field.height()))
        popup = self._completer.popup()
        if popup is not None:
            popup.setCurrentIndex(QModelIndex())

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _on_symbol_submitted(self) -> None:
        text = self._symbol_input.text().strip().upper()
        if not text:
            return
        popup = self._completer.popup()
        if popup is not None and popup.isVisible() and popup.currentIndex().isValid():
            return
        self._submit_symbol(text)

    def _submit_symbol(self, symbol: str) -> None:
        self.stop_search()
        self._symbol_input.setText(symbol)
        self._symbol_input.setModified(False)
        self.symbol_changed.emit(symbol)

    def _on_split_view_toggled(self, checked: bool) -> None:
        self._split_view_button.setToolTip(
            _SPLIT_VIEW_ON_TOOLTIP if checked else _SPLIT_VIEW_OFF_TOOLTIP
        )
        self.split_view_toggled.emit(checked)
