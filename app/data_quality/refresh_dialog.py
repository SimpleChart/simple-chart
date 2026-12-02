"""
app/data_quality/refresh_dialog.py

Confirmation dialog summarizing the intraday and daily windows that
refreshing a symbol from its source will replace.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QWidget

from app.data_quality.models import SymbolRefreshPlan
from app.dialogs import build_dialog_content
from data.provider.registry import ProviderRegistry


class SymbolRefreshDialog(QDialog):
    def __init__(
        self,
        cache_namespace: str,
        symbol: str,
        plan: SymbolRefreshPlan,
        parent: QWidget | None = None,
        *,
        registry: ProviderRegistry,
    ) -> None:
        super().__init__(parent)
        title = f"Refresh {symbol}?"
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(460)
        layout = build_dialog_content(self, "symbolRefreshDialog", title)

        source = registry.namespace_label(cache_namespace)
        hidden = (
            "Cached intraday data older than that will no longer be shown, "
            f"because {source} does not provide it. "
            if plan.hides_older_intraday
            else ""
        )
        message = QLabel(
            f"{plan.intraday_days} days of intraday data and daily history "
            f"since {plan.daily_since.year} can safely be refreshed from "
            f"{source}. {hidden}Proceed?",
            self,
        )
        message.setObjectName("symbolRefreshMessage")
        message.setTextFormat(Qt.TextFormat.PlainText)
        message.setWordWrap(True)
        layout.addWidget(message)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        refresh = QPushButton("Yes", self)
        refresh.setObjectName("confirmSymbolRefresh")
        refresh.setAutoDefault(False)
        refresh.clicked.connect(self.accept)
        buttons.addWidget(refresh)
        cancel = QPushButton("No", self)
        cancel.setObjectName("cancelSymbolRefresh")
        cancel.setDefault(True)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)
