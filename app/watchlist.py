"""
app/watchlist.py

Watchlist sidebar — a scrollable list of user-curated symbols.

Clicking a symbol or navigating with Up and Down emits symbol_selected.
Dragging symbols reorders the list and emits the full ordered symbol set.
Right-clicking a symbol shows a context menu with a Remove option.
The "+" button at the bottom opens an input dialog to add a new symbol.

The widget does not talk to the database directly. The controller owns
all persistence — it passes callbacks for add/remove/reorder and calls
add_symbol() / remove_symbol() / set_active_symbol() to keep the list
in sync after its own DB writes succeed.
"""

from collections.abc import Callable
from typing import cast

from PyQt6.QtCore import QEvent, QObject, QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QDropEvent, QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.theme import active_colors


def _format_percent_change(percent_change: float | None) -> str:
    if percent_change is None:
        return "--"
    sign = "+" if percent_change > 0 else ""
    return f"{sign}{percent_change:.2f}%"


def _percent_color(percent_change: float | None) -> str:
    colors = active_colors()
    if percent_change is None:
        return colors["percent_unknown"]
    if percent_change > 0:
        return colors["percent_up"]
    if percent_change < 0:
        return colors["percent_down"]
    return colors["percent_flat"]


class SymbolTileWidget(QWidget):
    def __init__(self, symbol: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._symbol = symbol
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setObjectName("watchlistSymbolTile")
        self.setStyleSheet("QWidget#watchlistSymbolTile { background: transparent; }")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(4)

        self._symbol_label = QLabel(symbol, self)
        self._symbol_label.setObjectName("watchlistSymbolLabel")
        layout.addWidget(self._symbol_label)

        layout.addStretch(1)

        self._percent_label = QLabel("--", self)
        self._percent_label.setObjectName("watchlistPercentLabel")
        self._percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._percent_label.setMinimumWidth(52)
        layout.addWidget(self._percent_label)
        self._percent_change: float | None = None
        self.set_percent_change(None)

    @property
    def symbol(self) -> str:
        return self._symbol

    def percent_text(self) -> str:
        return self._percent_label.text()

    def set_percent_change(self, percent_change: float | None) -> None:
        self._percent_change = percent_change
        self._percent_label.setText(_format_percent_change(percent_change))
        self._percent_label.setStyleSheet(
            f"color: {_percent_color(percent_change)}; font-size: 11px; font-weight: 600;"
        )

    def refresh_theme(self) -> None:
        self.set_percent_change(self._percent_change)


class SymbolListWidget(QListWidget):
    """Flat watchlist symbol list with selection, context menu, and drag order."""

    def _symbol_for_item(self, item: QListWidgetItem) -> str:
        return cast(str, item.data(Qt.ItemDataRole.UserRole))

    symbol_selected: pyqtSignal = pyqtSignal(str)
    remove_requested: pyqtSignal = pyqtSignal(str)
    order_changed: pyqtSignal = pyqtSignal(list)

    def __init__(self, symbols: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("watchlistSymbols")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        self.itemClicked.connect(self._handle_item_clicked)
        self.customContextMenuRequested.connect(self._show_context_menu)

        self._symbol_set: set[str] = set()
        for symbol in symbols:
            self.add_symbol(symbol)

    def symbols(self) -> list[str]:
        return [
            self._symbol_for_item(item)
            for index in range(self.count())
            if (item := self.item(index)) is not None
        ]

    def add_symbol(self, symbol: str) -> None:
        if symbol in self._symbol_set:
            return
        self._symbol_set.add(symbol)
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, symbol)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsDragEnabled)
        item.setSizeHint(QSize(0, 30))
        self.addItem(item)
        self.setItemWidget(item, SymbolTileWidget(symbol, self))

    def remove_symbol(self, symbol: str) -> None:
        self._symbol_set.discard(symbol)
        for index in range(self.count()):
            item = self.item(index)
            if item is not None and self._symbol_for_item(item) == symbol:
                self.takeItem(index)
                return

    def set_active_symbol(self, symbol: str) -> None:
        for index in range(self.count()):
            item = self.item(index)
            if item is not None and self._symbol_for_item(item) == symbol:
                self.setCurrentRow(index)
                return
        self.clearSelection()

    def set_percent_changes(self, percent_changes: dict[str, float | None]) -> None:
        for index in range(self.count()):
            item = self.item(index)
            if item is None:
                continue
            tile = self.itemWidget(item)
            if isinstance(tile, SymbolTileWidget) and self._symbol_for_item(item) in percent_changes:
                tile.set_percent_change(percent_changes[self._symbol_for_item(item)])

    def refresh_theme(self) -> None:
        for index in range(self.count()):
            item = self.item(index)
            if item is None:
                continue
            tile = self.itemWidget(item)
            if isinstance(tile, SymbolTileWidget):
                tile.refresh_theme()

    def tile_for_symbol(self, symbol: str) -> SymbolTileWidget | None:
        for index in range(self.count()):
            item = self.item(index)
            if item is None or self._symbol_for_item(item) != symbol:
                continue
            tile = self.itemWidget(item)
            return tile if isinstance(tile, SymbolTileWidget) else None
        return None

    def dropEvent(self, event: QDropEvent | None) -> None:
        if event is None:
            return
        before = self.symbols()
        super().dropEvent(event)
        after = self.symbols()
        if after != before:
            self.order_changed.emit(after)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        previous = self.currentItem()
        super().keyPressEvent(event)
        if event is None or event.key() not in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            return
        current = self.currentItem()
        if current is not None and current is not previous and current.isSelected():
            self.symbol_selected.emit(self._symbol_for_item(current))

    def _handle_item_clicked(self, item: QListWidgetItem) -> None:
        self.symbol_selected.emit(self._symbol_for_item(item))

    def _show_context_menu(self, pos: QPoint) -> None:
        item = self.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        remove_action = menu.addAction("Remove")
        action = menu.exec(self.mapToGlobal(pos))
        if action == remove_action:
            self.remove_requested.emit(self._symbol_for_item(item))


class WatchlistWidget(QWidget):
    """
    Narrow sidebar showing the user's watchlist.

    Signals:
        symbol_selected(str) — emitted on click or Up/Down navigation.
    """

    symbol_selected: pyqtSignal = pyqtSignal(str)

    def __init__(
        self,
        symbols: list[str],
        on_add:     Callable[[str], None],
        on_remove:  Callable[[str], None],
        on_reorder: Callable[[list[str]], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_add     = on_add
        self._on_remove  = on_remove
        self._on_reorder = on_reorder
        # Lazy-created on first click: at __init__ time the WatchlistWidget has
        # no parent yet (the controller adds it to a layout afterwards), and the
        # popup needs to be parented to that wider container so it isn't
        # clipped by the 148px-wide watchlist column.
        self._popup: AddSymbolPopup | None = None
        self._build(symbols)
        self.setFixedWidth(148)

    def _build(self, symbols: list[str]) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QLabel("Watchlist")
        header.setFixedHeight(26)
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setObjectName("watchlistHeader")
        layout.addWidget(header)

        self._list = SymbolListWidget(symbols, self)
        self._list.symbol_selected.connect(self.symbol_selected.emit)
        self._list.remove_requested.connect(self._on_remove)
        self._list.order_changed.connect(self._on_reorder)
        layout.addWidget(self._list)

        self._add_btn = QPushButton("+ Add Symbol")
        self._add_btn.setFixedHeight(28)
        self._add_btn.setObjectName("watchlistAddButton")
        self._add_btn.clicked.connect(self._toggle_add_popup)
        layout.addWidget(self._add_btn)

    def symbols(self) -> list[str]:
        return self._list.symbols()

    def add_symbol(self, symbol: str) -> None:
        self._list.add_symbol(symbol)

    def remove_symbol(self, symbol: str) -> None:
        self._list.remove_symbol(symbol)

    def set_active_symbol(self, symbol: str) -> None:
        self._list.set_active_symbol(symbol)

    def set_percent_changes(self, percent_changes: dict[str, float | None]) -> None:
        self._list.set_percent_changes(percent_changes)

    def refresh_theme(self) -> None:
        self._list.refresh_theme()

    def _toggle_add_popup(self) -> None:
        if self._popup is None:
            popup_parent = self.parentWidget() if self.parentWidget() is not None else self
            self._popup = AddSymbolPopup(self._handle_popup_submit, popup_parent)
        if self._popup.isVisible():
            self._popup.hide()
            return
        self._popup.show_above(self._add_btn)

    def _handle_popup_submit(self, symbol: str) -> None:
        if symbol:
            self._on_add(symbol)


class AddSymbolPopup(QWidget):
    """
    Floating panel for entering a new watchlist symbol.

    Styled to match the Tools palette in the chart legend: framed box, gray
    title bar with a drag handle and an 'x' close button. Enter or the Add
    button submits; the popup hides itself afterwards.
    """

    def __init__(
        self,
        on_submit: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("addSymbolPopup")
        self._on_submit = on_submit
        self._drag_offset: QPoint | None = None
        self.hide()

        frame = QFrame(self)
        frame.setObjectName("addSymbolPopupFrame")
        frame.installEventFilter(self)

        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(0, 0, 0, 6)
        frame_layout.setSpacing(5)

        title_bar = QFrame(frame)
        title_bar.setObjectName("addSymbolPopupTitleBar")
        title_bar.setCursor(Qt.CursorShape.SizeAllCursor)
        title_bar.installEventFilter(self)

        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(6, 3, 5, 3)
        title_layout.setSpacing(4)

        title = QLabel("Add Symbol", title_bar)
        title.setObjectName("addSymbolPopupTitle")
        title.setCursor(Qt.CursorShape.SizeAllCursor)
        title.installEventFilter(self)
        title_layout.addWidget(title)
        title_layout.addStretch(1)

        close_button = QToolButton(title_bar)
        close_button.setObjectName("addSymbolPopupClose")
        close_button.setText("x")
        close_button.setToolTip("Close")
        close_button.setFixedSize(18, 18)
        close_button.clicked.connect(self.hide)
        title_layout.addWidget(close_button)
        frame_layout.addWidget(title_bar)

        input_row = QFrame(frame)
        input_row.setObjectName("addSymbolPopupInputRow")

        input_layout = QHBoxLayout(input_row)
        input_layout.setContentsMargins(6, 0, 6, 0)
        input_layout.setSpacing(4)

        self._line_edit = QLineEdit(input_row)
        self._line_edit.setPlaceholderText("Symbol")
        self._line_edit.setFixedHeight(24)
        self._line_edit.setObjectName("addSymbolPopupInput")
        self._line_edit.returnPressed.connect(self._submit)
        input_layout.addWidget(self._line_edit)

        add_button = QToolButton(input_row)
        add_button.setObjectName("addSymbolPopupAdd")
        add_button.setText("Add")
        add_button.setFixedHeight(24)
        add_button.clicked.connect(self._submit)
        input_layout.addWidget(add_button)
        frame_layout.addWidget(input_row)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(frame)

    def show_above(self, anchor: QWidget) -> None:
        """Position so the popup's bottom sits just above `anchor`, then show."""
        self.adjustSize()
        anchor_top_left = anchor.mapToGlobal(QPoint(0, 0))
        target_global = QPoint(anchor_top_left.x(), anchor_top_left.y() - self.height())
        parent_widget = self.parentWidget()
        position = (
            parent_widget.mapFromGlobal(target_global)
            if parent_widget is not None
            else target_global
        )
        self.move(position)
        self.show()
        self.raise_()
        self._line_edit.setFocus()
        self._line_edit.selectAll()

    def _submit(self) -> None:
        text = self._line_edit.text().strip().upper()
        self._line_edit.clear()
        self.hide()
        if text:
            self._on_submit(text)

    # Drag-to-move via the title bar (same pattern as DrawingToolPalette).

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        if isinstance(event, QMouseEvent):
            if event.type() == QEvent.Type.MouseButtonPress:
                self._begin_drag(event)
                return True
            if event.type() == QEvent.Type.MouseMove:
                self._continue_drag(event)
                return True
            if event.type() == QEvent.Type.MouseButtonRelease:
                self._end_drag(event)
                return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event: object) -> None:
        if not isinstance(event, QMouseEvent):
            return
        self._begin_drag(event)

    def mouseMoveEvent(self, event: object) -> None:
        if not isinstance(event, QMouseEvent):
            return
        self._continue_drag(event)

    def mouseReleaseEvent(self, event: object) -> None:
        if not isinstance(event, QMouseEvent):
            return
        self._end_drag(event)

    def _begin_drag(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = (
                event.globalPosition().toPoint()
                - self.mapToGlobal(QPoint(0, 0))
            )
            event.accept()

    def _continue_drag(self, event: QMouseEvent) -> None:
        if self._drag_offset is None:
            return
        if event.buttons() & Qt.MouseButton.LeftButton:
            position = event.globalPosition().toPoint() - self._drag_offset
            parent = self.parentWidget()
            if parent is not None:
                position = parent.mapFromGlobal(position)
            self.move(position)
            event.accept()

    def _end_drag(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
            event.accept()
