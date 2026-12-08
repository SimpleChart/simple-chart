from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from enum import Enum
from functools import lru_cache
from pathlib import Path
from string import Template

from PyQt6.QtCore import QDate, Qt
from PyQt6.QtGui import QColor, QMouseEvent, QPalette
from PyQt6.QtWidgets import (
    QCheckBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from data.adjustment import BasisChangeChoice


class MessageKind(Enum):
    WARNING = "warning"
    INFORMATION = "information"


@dataclass(frozen=True)
class _DialogColors:
    window: str
    text: str
    title: str
    border: str
    divider: str
    hover: str


_FRAME_WIDTH = 2


@lru_cache(maxsize=1)
def _dialog_stylesheet_template() -> Template:
    return Template(
        (Path(__file__).with_name("themes") / "dialog.qss").read_text(encoding="utf-8")
    )


class DialogTitleBar(QFrame):
    def __init__(
        self,
        title: str,
        on_close: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("dialogTitleBar")
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 4, 5, 4)
        row.setSpacing(4)

        label = QLabel(title, self)
        label.setObjectName("dialogTitle")
        row.addWidget(label)
        row.addStretch(1)

        self._close_button = QToolButton(self)
        self._close_button.setObjectName("dialogCloseButton")
        self._close_button.setToolTip("Close")
        self._close_button.setFixedSize(20, 20)
        self._close_button.clicked.connect(on_close)
        row.addWidget(self._close_button)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        style = self.style()
        if style is None:
            raise RuntimeError("The application style is unavailable.")
        self._close_button.setIcon(
            style.standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton)
        )

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            window = self.window()
            window_handle = None if window is None else window.windowHandle()
            if window_handle is not None:
                window_handle.startSystemMove()
            event.accept()


def apply_dialog_theme(dialog: QDialog) -> None:
    parent = dialog.parentWidget()
    if parent is not None:
        dialog.setPalette(parent.palette())
    colors = _dialog_colors(dialog)
    dialog.setStyleSheet(
        _dialog_stylesheet_template().substitute(
            asdict(colors),
            object_name=dialog.objectName(),
            frame_width=_FRAME_WIDTH,
        )
    )
    title_bar = dialog.findChild(DialogTitleBar)
    if title_bar is not None:
        title_bar.refresh_theme()


def build_dialog_content(
    dialog: QDialog,
    object_name: str,
    title: str,
) -> QVBoxLayout:
    dialog.setWindowFlags(
        Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint
    )
    dialog.setObjectName(object_name)
    apply_dialog_theme(dialog)

    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(
        _FRAME_WIDTH,
        _FRAME_WIDTH,
        _FRAME_WIDTH,
        _FRAME_WIDTH,
    )
    outer.setSpacing(0)
    outer.addWidget(DialogTitleBar(title, dialog.reject, dialog))

    content = QWidget(dialog)
    content.setObjectName("dialogContent")
    layout = QVBoxLayout(content)
    layout.setContentsMargins(12, 10, 12, 10)
    outer.addWidget(content)
    return layout


class ApplicationMessageDialog(QDialog):
    def __init__(
        self,
        title: str,
        message: str,
        kind: MessageKind,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setMaximumWidth(680)
        layout = build_dialog_content(
            self,
            "applicationMessageDialog",
            title,
        )

        message_row = QHBoxLayout()
        message_row.setSpacing(12)
        icon = QLabel(self)
        icon.setObjectName("applicationMessageIcon")
        icon.setFixedSize(36, 36)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        style = self.style()
        if style is None:
            raise RuntimeError("The application style is unavailable.")
        standard_icon = (
            QStyle.StandardPixmap.SP_MessageBoxWarning
            if kind == MessageKind.WARNING
            else QStyle.StandardPixmap.SP_MessageBoxInformation
        )
        icon.setPixmap(style.standardIcon(standard_icon).pixmap(32, 32))
        message_row.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)

        text = QLabel(message, self)
        text.setObjectName("applicationMessageText")
        text.setWordWrap(True)
        text.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        text.setMinimumWidth(320)
        message_row.addWidget(text, 1)
        layout.addLayout(message_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok,
            parent=self,
        )
        buttons.setObjectName("applicationMessageButtons")
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


def show_warning(
    parent: QWidget | None,
    title: str,
    message: str,
) -> None:
    ApplicationMessageDialog(
        title,
        message,
        MessageKind.WARNING,
        parent,
    ).exec()


def show_information(
    parent: QWidget | None,
    title: str,
    message: str,
) -> None:
    ApplicationMessageDialog(
        title,
        message,
        MessageKind.INFORMATION,
        parent,
    ).exec()


def _dialog_colors(widget: QWidget) -> _DialogColors:
    palette = widget.palette()
    window = palette.color(QPalette.ColorRole.Window)
    text = palette.color(QPalette.ColorRole.WindowText)
    light = window.lightnessF() >= 0.5
    title = _shade(window, 108, 120, light)
    border = _shade(window, 170, 170, light)
    divider = _shade(window, 125, 145, light)
    hover = _shade(window, 115, 135, light)
    return _DialogColors(
        window.name(),
        text.name(),
        title.name(),
        border.name(),
        divider.name(),
        hover.name(),
    )


def _shade(
    color: QColor,
    darker_factor: int,
    lighter_factor: int,
    light: bool,
) -> QColor:
    return color.darker(darker_factor) if light else color.lighter(lighter_factor)


class BasisChangeDialog(QDialog):
    """
    Asks whether to rescale or discard cached history that a data source
    has moved to a new adjustment basis but no longer returns.
    """

    def __init__(self, message: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._choice: BasisChangeChoice | None = None
        title = "Price History Adjusted"
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setMaximumWidth(680)
        layout = build_dialog_content(self, "basisChangeDialog", title)

        text = QLabel(message, self)
        text.setObjectName("basisChangeMessage")
        text.setWordWrap(True)
        layout.addWidget(text)
        help_text = QLabel(
            "Rescaling keeps the older bars and adjusts their prices and "
            "volumes to match. Drawings at fixed prices are not moved.",
            self,
        )
        help_text.setObjectName("basisChangeHelp")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self._remember = QCheckBox("Remember my choice", self)
        self._remember.setObjectName("basisChangeRemember")
        self._remember.setToolTip("You can change it later in Settings, UI.")
        layout.addWidget(self._remember)

        buttons = QDialogButtonBox(self)
        buttons.setObjectName("basisChangeButtons")
        rescale = buttons.addButton(
            "Rescale",
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        discard = buttons.addButton(
            "Discard",
            QDialogButtonBox.ButtonRole.DestructiveRole,
        )
        assert rescale is not None and discard is not None
        rescale.setObjectName("basisChangeRescale")
        discard.setObjectName("basisChangeDiscard")
        rescale.clicked.connect(
            lambda: self._choose(BasisChangeChoice.RESCALE)
        )
        discard.clicked.connect(
            lambda: self._choose(BasisChangeChoice.DISCARD)
        )
        layout.addWidget(buttons)

    def answer(self) -> tuple[BasisChangeChoice, bool] | None:
        if self._choice is None:
            return None
        return (self._choice, self._remember.isChecked())

    def _choose(self, choice: BasisChangeChoice) -> None:
        self._choice = choice
        self.accept()


def ask_basis_change_choice(
    parent: QWidget | None,
    message: str,
) -> tuple[BasisChangeChoice, bool] | None:
    """The chosen action and whether to remember it; None when dismissed."""
    dialog = BasisChangeDialog(message, parent)
    dialog.exec()
    return dialog.answer()


class GoToDateDialog(QDialog):
    def __init__(
        self,
        initial_date: date,
        parent: QWidget | None = None,
        *,
        title: str = "Go to Date",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        layout = build_dialog_content(self, "goToDateDialog", title)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(QLabel("Date", self))
        self._date = QDateEdit(
            QDate(initial_date.year, initial_date.month, initial_date.day),
            self,
        )
        self._date.setObjectName("goToDateEdit")
        self._date.setCalendarPopup(True)
        self._date.setDisplayFormat("yyyy-MM-dd")
        row.addWidget(self._date, 1)
        layout.addLayout(row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.setObjectName("goToDateButtons")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._date.setFocus()

    def selected_date(self) -> date:
        return self._date.date().toPyDate()


def ask_go_to_date(
    parent: QWidget | None,
    initial_date: date,
    *,
    title: str = "Go to Date",
) -> date | None:
    dialog = GoToDateDialog(initial_date, parent, title=title)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.selected_date()
