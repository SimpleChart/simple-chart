"""
app/timeframe_bar.py

Reusable row of checkable timeframe buttons used in the full SymbolBar and in
compact per-pane strips in split view.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from data.models import Timeframe

_TIMEFRAME_LABELS: list[tuple[Timeframe, str]] = [
    (Timeframe.MIN5,   "5m"),
    (Timeframe.MIN15,  "15m"),
    (Timeframe.MIN30,  "30m"),
    (Timeframe.MIN39,  "39m"),
    (Timeframe.MIN65,  "65m"),
    (Timeframe.DAILY,  "D"),
    (Timeframe.WEEKLY, "W"),
]

STOCK_ONLY_TIMEFRAMES = frozenset((Timeframe.MIN39, Timeframe.MIN65))
_STOCK_ONLY_TOOLTIP = "Available for stocks only."


class TimeframeBar(QWidget):
    """Row of checkable timeframe buttons."""

    timeframe_changed: pyqtSignal = pyqtSignal(object)  # emits Timeframe

    def __init__(self, compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._compact = compact
        self._active_timeframe: Timeframe = Timeframe.DAILY
        self._tf_buttons: dict[Timeframe, QPushButton] = {}
        self._build()

    def _build(self) -> None:
        self.setObjectName("timeframeBar")
        self.setProperty("compact", self._compact)
        self.setProperty("focusedPane", False)
        if self._compact:
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QHBoxLayout(self)
        if self._compact:
            layout.setContentsMargins(6, 2, 6, 2)
            layout.setSpacing(3)
        else:
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)

        button_width = 32 if self._compact else 40
        for tf, label in _TIMEFRAME_LABELS:
            btn = QPushButton(label, self)
            btn.setObjectName("timeframeButton")
            btn.setCheckable(True)
            btn.setFixedWidth(button_width)
            btn.clicked.connect(lambda _checked, t=tf: self._on_timeframe_clicked(t))
            self._tf_buttons[tf] = btn
            layout.addWidget(btn)

        if self._compact:
            layout.addStretch()

        self.setLayout(layout)
        self._highlight(self._active_timeframe)

    def set_timeframe(self, tf: Timeframe) -> None:
        self._active_timeframe = tf
        self._highlight(tf)

    def set_stock_timeframes_enabled(self, enabled: bool) -> None:
        tooltip = "" if enabled else _STOCK_ONLY_TOOLTIP
        for tf in STOCK_ONLY_TIMEFRAMES:
            btn = self._tf_buttons[tf]
            btn.setEnabled(enabled)
            btn.setToolTip(tooltip)

    def set_focused(self, focused: bool) -> None:
        if self.property("focusedPane") == focused:
            return
        self.setProperty("focusedPane", focused)
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)
        self.update()

    def _on_timeframe_clicked(self, tf: Timeframe) -> None:
        if tf == self._active_timeframe:
            self._tf_buttons[tf].setChecked(True)
            return
        self._active_timeframe = tf
        self._highlight(tf)
        self.timeframe_changed.emit(tf)

    def _highlight(self, active: Timeframe) -> None:
        for tf, btn in self._tf_buttons.items():
            btn.setChecked(tf == active)
