"""
app/data_quality/bar_editor.py

Selected-bar provider vs. corrected OHLCV editor widget.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from app.bar_comparison import BarField
from app.data_quality.models import format_number
from data.models import BarCorrection, BarInspection


def _price_editor(object_name: str, parent: QWidget) -> QDoubleSpinBox:
    editor = QDoubleSpinBox(parent)
    editor.setObjectName(object_name)
    editor.setRange(0.000001, 1_000_000_000.0)
    editor.setDecimals(6)
    editor.setGroupSeparatorShown(True)
    return editor


class BarEditorWidget(QGroupBox):
    """Displays raw provider values alongside editable corrected OHLCV fields."""

    apply_requested: pyqtSignal = pyqtSignal()
    restore_requested: pyqtSignal = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Selected bar", parent)
        self._displayed_prices: dict[str, float] = {}

        grid = QGridLayout(self)
        headings = ("Open", "High", "Low", "Close", "Volume")
        for column, heading in enumerate(headings, start=1):
            grid.addWidget(QLabel(heading, self), 0, column)
        grid.addWidget(QLabel("Provider", self), 1, 0)

        self._raw_fields: list[QLabel] = []
        for column, name in enumerate(headings, start=1):
            label = QLabel("-", self)
            label.setObjectName(f"dataQualityRaw{name}")
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._raw_fields.append(label)
            grid.addWidget(label, 1, column)

        grid.addWidget(QLabel("Corrected", self), 2, 0)
        self._open = _price_editor("dataQualityOpen", self)
        self._high = _price_editor("dataQualityHigh", self)
        self._low = _price_editor("dataQualityLow", self)
        self._close = _price_editor("dataQualityClose", self)
        self._volume = QLineEdit(self)
        self._volume.setObjectName("dataQualityVolume")
        self._price_editors: dict[str, QDoubleSpinBox] = {
            "open": self._open,
            "high": self._high,
            "low": self._low,
            "close": self._close,
        }
        for column, editor in enumerate(
            (self._open, self._high, self._low, self._close, self._volume),
            start=1,
        ):
            grid.addWidget(editor, 2, column)

        self._correction_status = QLabel("", self)
        self._correction_status.setObjectName("dataQualityCorrectionStatus")
        grid.addWidget(self._correction_status, 3, 0, 1, 4)

        buttons = QHBoxLayout()
        self._apply_button = QPushButton("Apply correction", self)
        self._apply_button.setObjectName("applyBarCorrection")
        self._apply_button.clicked.connect(self.apply_requested)
        buttons.addWidget(self._apply_button)

        self._restore_button = QPushButton("Restore provider values", self)
        self._restore_button.setObjectName("restoreProviderBar")
        self._restore_button.clicked.connect(self.restore_requested)
        buttons.addWidget(self._restore_button)
        grid.addLayout(buttons, 3, 4, 1, 2)

    def load_inspection(self, inspection: BarInspection) -> None:
        raw = inspection.raw_bar
        effective = inspection.effective_bar
        for label, value in zip(
            self._raw_fields,
            (raw.open, raw.high, raw.low, raw.close, raw.volume),
        ):
            label.setText(format_number(value))
        self._open.setValue(effective.open)
        self._high.setValue(effective.high)
        self._low.setValue(effective.low)
        self._close.setValue(effective.close)
        self._displayed_prices = {
            name: editor.value() for name, editor in self._price_editors.items()
        }
        self._volume.setText(str(effective.volume))
        if inspection.correction_error is not None:
            self._correction_status.setText(
                f"Correction conflict: {inspection.correction_error}"
            )
        elif inspection.correction is not None:
            self._correction_status.setText("Corrected")
        else:
            self._correction_status.setText("Provider values")
        self._set_enabled(True)
        self._restore_button.setEnabled(inspection.correction is not None)

    def clear(self) -> None:
        for label in self._raw_fields:
            label.setText("-")
        for editor in self._price_editors.values():
            editor.setValue(editor.minimum())
        self._volume.clear()
        self._correction_status.clear()
        self._displayed_prices.clear()
        self._set_enabled(False)

    def set_field_value(self, field: BarField, value: float | int) -> None:
        editor = self._price_editors.get(field)
        if editor is not None:
            editor.setValue(float(value))
        else:
            self._volume.setText(str(value))

    def build_correction(self, inspection: BarInspection) -> BarCorrection | None:
        """
        Build a BarCorrection from the current inputs, returning None if
        volume is not a valid integer. Unedited price fields keep the exact
        floating-point precision from effective_bar.
        """
        try:
            volume = int(self._volume.text().strip().replace(",", ""))
        except ValueError:
            return None
        effective = inspection.effective_bar
        return BarCorrection(
            cache_namespace=inspection.cache_namespace,
            symbol=inspection.symbol,
            timeframe=inspection.timeframe,
            timestamp=inspection.raw_bar.timestamp,
            open=self._edited_price("open", effective.open),
            high=self._edited_price("high", effective.high),
            low=self._edited_price("low", effective.low),
            close=self._edited_price("close", effective.close),
            volume=volume,
        )

    def _edited_price(self, field: str, exact_value: float) -> float:
        editor = self._price_editors[field]
        displayed = self._displayed_prices.get(field)
        if displayed is not None and editor.value() == displayed:
            return exact_value
        return editor.value()

    def _set_enabled(self, enabled: bool) -> None:
        for editor in (*self._price_editors.values(), self._volume):
            editor.setEnabled(enabled)
        self._apply_button.setEnabled(enabled)
        if not enabled:
            self._restore_button.setEnabled(False)
