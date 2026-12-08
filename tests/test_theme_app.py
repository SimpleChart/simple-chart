"""
Theme wiring: the saved theme reaches the application stylesheet, palette and
chart at MainWindow startup, the Settings dropdown saves the choice, and a
broken user theme is announced instead of crashing. Uses the live-refresh
window harness.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PyQt6.QtCore import QRect
from PyQt6.QtGui import QColor, QImage, QPainter, QPalette
from PyQt6.QtWidgets import QApplication, QComboBox, QDialog, QLabel, QToolButton, QWidget

import app.controller as controller_module
import app.theme as theme_module
from app.application_settings import ApplicationSettingsDialog
from app.controller import MainWindow
from app.symbol_details import SymbolDetailsDialog
from app.theme import active_colors, app_stylesheet, load_themes
from app.window_chrome import MainWindowTitleBar
from data.cache import Cache
from data.models import NewsArticle, Timeframe
from data.provider import ProviderAvailability
from data.provider.credentials import UnavailableCredentialStore
from simplechart.extensions._guard import take_notices
from test_basis_change import (  # noqa: F401  (fixture)
    _show,
    _window,
)
from test_live_refresh import _LiveSource
from provider_support import startup_registry

_BROKEN_THEME = 'name = "Broken"\n[colors]\nnope = "#000000"\n'
_MINE = 'name = "Mine"\ninherits = "dark"\n[colors]\nbackground = "#ff00ff"\n'


def _window_with_theme(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved: str | None,
) -> MainWindow:
    db_path = tmp_path / "test.db"
    if saved is not None:
        with Cache(str(db_path), registry=startup_registry()) as cache:
            cache.set_theme(saved)
    return _window(qtbot, db_path, monkeypatch, _LiveSource())


def test_theme_setting_defaults_to_light_and_round_trips(tmp_path: Path) -> None:
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        assert cache.get_theme() == "Light"
        cache.set_theme("Dark")
        assert cache.get_theme() == "Dark"


def test_both_builtin_themes_render_the_app_stylesheet() -> None:
    themes, notices = load_themes(Path("/nonexistent-themes"))
    assert notices == []
    assert set(themes) == {"Light", "Dark"}
    for theme in themes.values():
        assert "$" not in app_stylesheet(theme)


def test_saved_dark_theme_reaches_the_stylesheet_palette_and_chart(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    app.setStyleSheet("")  # a stylesheet hides the base style's name
    initial_style = app.style()
    assert initial_style is not None
    original_style = initial_style.objectName()
    app.setStyle("Windows")  # offscreen already defaults to fusion
    try:
        window = _window_with_theme(qtbot, tmp_path, monkeypatch, "Dark")
        _show(qtbot, window, Timeframe.DAILY)
        assert active_colors()["background"] == "#16181d"
        assert active_colors()["success"] in window._data_source_status._source_dot.styleSheet()
        assert "#16181d" in app.styleSheet()
        app.setStyleSheet("")  # a stylesheet hides the base style's name
        dark_style = app.style()
        assert dark_style is not None and dark_style.objectName() == "fusion"
    finally:
        app.setStyleSheet("")
        app.setStyle(original_style)
    app.setStyleSheet("")  # a stylesheet hides the base style's name
    restored_style = app.style()
    assert restored_style is not None and restored_style.objectName() == "fusion"
    assert app.palette().color(QPalette.ColorRole.Window) == QColor("#16181d")
    assert app.palette().color(QPalette.ColorRole.WindowText) == QColor("#d1d4dc")
    assert app.palette().color(QPalette.ColorRole.Mid) == QColor("#3a3f4b")
    assert app.palette().color(QPalette.ColorRole.Link) == QColor(
        active_colors()["primary_lighten_2"]
    )
    chart: Any = window._single_pane._chart
    assert chart.plot_manager._colors.background == "#16181d"
    assert chart._master.backgroundBrush().color().name() == "#16181d"
    assert chart.plot_manager._last_price_line.opts["pen"].color().name() == "#2962ff"
    assert chart.plot_manager._candle_plot.colors["bear_body"] == "#f23645"
    assert chart.plot_manager._candle_plot.colors["bull_body"] == "#16181d"
    assert chart.plot_manager._volume_plot.colors["bull_body"] == "#0bb37a66"


def test_light_keeps_the_platform_style_and_palette(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    app.setStyleSheet("")  # a stylesheet hides the base style's name
    initial_style = app.style()
    assert initial_style is not None
    style, palette = initial_style.objectName(), app.palette()

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, None)

    assert "#ffffff" in app.styleSheet()
    app.setStyleSheet("")
    after_style = app.style()
    assert after_style is not None and after_style.objectName() == style
    assert app.palette() == palette
    assert window._single_pane._chart.plot_manager._colors.background == "#ffffff"


def test_a_missing_saved_theme_falls_back_to_light_with_a_notice(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window_with_theme(qtbot, tmp_path, monkeypatch, "Gone")

    assert window._single_pane._chart.plot_manager._colors.background == "#ffffff"
    assert any('"Gone"' in notice for notice in take_notices())


def test_a_broken_user_theme_is_announced_and_does_not_stop_startup(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    (themes_dir / "broken.toml").write_text(_BROKEN_THEME, encoding="utf-8")
    (themes_dir / "mine.toml").write_text(_MINE, encoding="utf-8")
    monkeypatch.setattr(controller_module, "USER_THEMES_DIR", themes_dir)

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, "Mine")

    notices = take_notices()
    assert len(notices) == 1
    assert "broken.toml" in notices[0]
    assert "unknown color key" in notices[0]
    assert "#ff00ff" in QApplication.instance().styleSheet()  # type: ignore[union-attr]
    assert window._theme_names == ["Light", "Dark", "Mine"]


@pytest.fixture
def theme_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    project, user = tmp_path / "project-themes", tmp_path / "user-themes"
    project.mkdir()
    user.mkdir()
    monkeypatch.setattr(controller_module, "PROJECT_THEMES_DIR", project)
    monkeypatch.setattr(controller_module, "USER_THEMES_DIR", user)
    return project, user


def test_project_themes_path_is_independent_of_working_directory(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from app.controller import PROJECT_THEMES_DIR\n"
            "print(PROJECT_THEMES_DIR)",
            str(root),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(root / "themes")


@pytest.mark.parametrize(
    ("user_copy", "selected", "background"),
    [
        (None, "Slate", "#334455"),
        ('name = "sLaTe"\n[colors]\nbackground = "#667788"\n', "sLaTe", "#667788"),
        ('name = "sLaTe"\n[colors\n', "Slate", "#334455"),
    ],
    ids=["project-only", "personal-override", "malformed-override"],
)
def test_project_themes_reach_startup_and_settings(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme_folders: tuple[Path, Path],
    user_copy: str | None,
    selected: str,
    background: str,
) -> None:
    project, user = theme_folders
    (project / "a.toml").write_text('name = "Slate"\n[colors]\nbackground = "#334455"\n', encoding="utf-8")
    (project / "b.toml").write_text('name = "Amber"\n', encoding="utf-8")
    (user / "a.toml").write_text(_MINE, encoding="utf-8")
    if user_copy is not None:
        (user / "z.toml").write_text(user_copy, encoding="utf-8")

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, selected)
    assert window._single_pane._chart._master.backgroundBrush().color().name() == background
    notices = take_notices()
    if user_copy is not None and selected == "Slate":
        assert len(notices) == 1
        assert str(user) in notices[0] and "z.toml" in notices[0]
    else:
        assert notices == []

    def run(dialog: ApplicationSettingsDialog) -> int:
        combo = dialog.findChild(QComboBox, "theme")
        assert combo is not None
        assert [combo.itemText(i) for i in range(combo.count())] == ["Light", "Dark", selected, "Amber", "Mine"]
        assert combo.currentText() == selected
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(ApplicationSettingsDialog, "exec", run)
    window._on_application_settings()


def test_builtin_theme_names_are_reserved_in_both_folders(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme_folders: tuple[Path, Path],
) -> None:
    for folder in theme_folders:
        (folder / "one.toml").write_text('name = "lIgHt"\n', encoding="utf-8")
        (folder / "two.toml").write_text('name = "dArK"\n', encoding="utf-8")

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, None)

    assert window._theme_names == ["Light", "Dark"]
    notices = take_notices()
    assert len(notices) == 4
    for folder in theme_folders:
        for filename in ("one.toml", "two.toml"):
            assert any(str(folder) in notice and filename in notice for notice in notices)


@pytest.mark.parametrize("source", ["project", "user"])
def test_first_valid_theme_within_a_folder_wins(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme_folders: tuple[Path, Path],
    source: str,
) -> None:
    project, user = theme_folders
    folder = project if source == "project" else user
    (folder / "a.toml").write_text('name = "Mine"\n[variables]\nunknown = "#112233"\n', encoding="utf-8")
    (folder / "b.toml").write_text(_MINE, encoding="utf-8")
    (folder / "c.toml").write_text('name = "mINE"\n', encoding="utf-8")

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, "Mine")

    assert window._theme_names == ["Light", "Dark", "Mine"]
    assert window._single_pane._chart._master.backgroundBrush().color().name() == "#ff00ff"
    notices = take_notices()
    assert len(notices) == 2
    assert str(folder) in notices[0] and "a.toml" in notices[0] and "unknown variable" in notices[0]
    assert str(folder) in notices[1] and "c.toml" in notices[1] and "duplicate theme name" in notices[1]


def test_missing_project_themes_folder_is_silent(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme_folders: tuple[Path, Path],
) -> None:
    _, user = theme_folders
    monkeypatch.setattr(controller_module, "PROJECT_THEMES_DIR", tmp_path / "missing")
    (user / "mine.toml").write_text(_MINE, encoding="utf-8")

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, "Mine")

    assert window._theme_names == ["Light", "Dark", "Mine"]
    assert window._single_pane._chart._master.backgroundBrush().color().name() == "#ff00ff"
    assert take_notices() == []


def _settings_dialog(cache: Cache, names: list[str]) -> ApplicationSettingsDialog:
    return ApplicationSettingsDialog(
        cache,
        UnavailableCredentialStore("test"),
        {
            "yfinance": ProviderAvailability(True, None),
            "alpaca": ProviderAvailability(True, None),
        },
        theme_names=names,
    )


def test_settings_theme_dropdown_lists_themes_and_ok_saves_the_choice(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    (themes_dir / "mine.toml").write_text(_MINE, encoding="utf-8")
    names = list(load_themes(themes_dir)[0])
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        dialog = _settings_dialog(cache, names)
        qtbot.addWidget(dialog)
        combo = dialog.findChild(QComboBox, "theme")
        assert combo is not None
        assert [combo.itemText(i) for i in range(combo.count())] == ["Light", "Dark", "Mine"]
        assert combo.currentText() == "Light"

        combo.setCurrentText("Mine")
        dialog.accept()

        assert cache.get_theme() == "Mine"
        reopened = _settings_dialog(cache, names)
        qtbot.addWidget(reopened)
        reopened_combo = reopened.findChild(QComboBox, "theme")
        assert reopened_combo is not None
        assert reopened_combo.currentText() == "Mine"


def test_settings_cancel_does_not_save_the_theme(qtbot: Any, tmp_path: Path) -> None:
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        dialog = _settings_dialog(cache, ["Light", "Dark"])
        qtbot.addWidget(dialog)
        combo = dialog.findChild(QComboBox, "theme")
        assert combo is not None

        combo.setCurrentText("Dark")
        dialog.reject()

        assert cache.get_theme() == "Light"


def test_settings_ok_keeps_a_saved_theme_missing_from_the_list(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        cache.set_theme("Missing")
        dialog = ApplicationSettingsDialog(
            cache,
            UnavailableCredentialStore("unavailable"),
            {"yfinance": ProviderAvailability(True, None)},
        )
        qtbot.addWidget(dialog)

        dialog.accept()

        assert cache.get_theme() == "Missing"


def _choose_theme_in_settings(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    choice: str | None = None,
    *,
    accepted: bool = True,
) -> None:
    def run(dialog: ApplicationSettingsDialog) -> int:
        combo = dialog.findChild(QComboBox, "theme")
        assert combo is not None
        assert dialog.findChild(QLabel, "themeHint") is None
        if choice is not None:
            combo.setCurrentText(choice)
        if accepted:
            dialog.accept()
            return int(QDialog.DialogCode.Accepted)
        dialog.reject()
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(ApplicationSettingsDialog, "exec", run)
    window._on_application_settings()


def test_light_child_paints_settings_and_switching_to_light_restores_platform(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    app.setStyleSheet("")
    platform_style = app.setStyle("Windows")
    assert platform_style is not None and platform_style.objectName() == "windows"
    platform_palette = QPalette(app.palette())
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    (themes_dir / "gray.toml").write_text(
        'name = "Gray"\ninherits = "light"\n[colors]\nbackground = "#e3e5e8"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(controller_module, "USER_THEMES_DIR", themes_dir)

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, "Gray")
    assert not theme_module.active_theme().dark
    sheet = app.styleSheet()
    app.setStyleSheet("")
    style = app.style()
    assert style is not None and style.objectName() == "fusion"
    app.setStyleSheet(sheet)

    def run(dialog: ApplicationSettingsDialog) -> int:
        content = dialog.findChild(QWidget, "dialogContent")
        combo = dialog.findChild(QComboBox, "theme")
        assert content is not None and combo is not None
        dialog.show()
        pixel = dialog.grab(QRect(content.x() + 4, content.y() + 4, 1, 1)).toImage()
        assert pixel.pixelColor(0, 0) == QColor("#e3e5e8")
        assert combo.currentText() == "Gray"
        combo.setCurrentText("Light")
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ApplicationSettingsDialog, "exec", run)
    window._on_application_settings()
    assert window._cache.get_theme() == "Light"
    assert app.palette() == platform_palette
    app.setStyleSheet("")
    restored_style = app.style()
    assert restored_style is not None and restored_style.objectName() == "windows"


def test_last_price_tag_contrasts_with_composited_fill(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    (themes_dir / "gray.toml").write_text(
        'name = "Gray"\ninherits = "light"\n[colors]\nlast_price = "#666666"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(controller_module, "USER_THEMES_DIR", themes_dir)
    window = _window_with_theme(qtbot, tmp_path, monkeypatch, "Gray")
    _show(qtbot, window, Timeframe.DAILY)

    assert active_colors()["last_price_text"] == "#ffffff"
    manager = window._single_pane._chart.plot_manager
    label = manager._last_price_label
    assert label is not None and label.text_item.color.name() == "#000000"

    _choose_theme_in_settings(window, monkeypatch, "Dark")
    label = manager._last_price_label
    assert label is not None and label.text_item.color.name() == "#ffffff"


def test_settings_theme_roundtrip_light_dark_light_restores_platform_style_and_palette(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    themes, _ = load_themes(Path("/nonexistent-themes"))
    app.setStyleSheet("")
    initial_style = app.style()
    assert initial_style is not None
    original_style = initial_style.objectName()
    app.setStyle("Windows")  # offscreen already defaults to fusion
    try:
        platform_style_obj = app.style()
        assert platform_style_obj is not None
        platform_style = platform_style_obj.objectName()
        platform_palette = QPalette(app.palette())

        window = _window_with_theme(qtbot, tmp_path, monkeypatch, None)
        _show(qtbot, window, Timeframe.DAILY)
        assert app.styleSheet() == app_stylesheet(themes["Light"])

        _choose_theme_in_settings(window, monkeypatch, "Dark", accepted=True)
        assert app.styleSheet() == app_stylesheet(themes["Dark"])
        assert app.palette().color(QPalette.ColorRole.Window) == QColor("#16181d")

        _choose_theme_in_settings(window, monkeypatch, "Light", accepted=True)
        assert app.styleSheet() == app_stylesheet(themes["Light"])
        assert app.palette() == platform_palette
        app.setStyleSheet("")
        restored = app.style()
        assert restored is not None and restored.objectName() == platform_style

        app.setStyleSheet(app_stylesheet(themes["Light"]))
        _choose_theme_in_settings(window, monkeypatch, "Dark", accepted=True)
        app.setStyleSheet("")
        dark_style = app.style()
        assert dark_style is not None and dark_style.objectName() == "fusion"
    finally:
        app.setStyleSheet("")
        app.setStyle(original_style)


def test_settings_theme_start_dark_switch_to_light_restores_platform_style_and_palette(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    themes, _ = load_themes(Path("/nonexistent-themes"))
    app.setStyleSheet("")
    initial_style = app.style()
    assert initial_style is not None
    original_style = initial_style.objectName()
    app.setStyle("Windows")  # offscreen already defaults to fusion
    try:
        light_dir = tmp_path / "light"
        light_dir.mkdir()
        light_window = _window_with_theme(qtbot, light_dir, monkeypatch, "Light")
        _show(qtbot, light_window, Timeframe.DAILY)
        assert app.styleSheet() == app_stylesheet(themes["Light"])
        light_palette = QPalette(app.palette())
        app.setStyleSheet("")
        light_style_obj = app.style()
        assert light_style_obj is not None
        light_style = light_style_obj.objectName()
        assert light_style == "windows"
        assert theme_module._platform_theme is None

        dark_dir = tmp_path / "dark"
        dark_dir.mkdir()
        window = _window_with_theme(qtbot, dark_dir, monkeypatch, "Dark")
        _show(qtbot, window, Timeframe.DAILY)
        assert app.styleSheet() == app_stylesheet(themes["Dark"])
        assert app.palette().color(QPalette.ColorRole.Window) == QColor("#16181d")
        app.setStyleSheet("")
        dark_style = app.style()
        assert dark_style is not None and dark_style.objectName() == "fusion"

        app.setStyleSheet(app_stylesheet(themes["Dark"]))
        _choose_theme_in_settings(window, monkeypatch, "Light", accepted=True)
        assert app.styleSheet() == app_stylesheet(themes["Light"])
        assert app.palette() == light_palette
        app.setStyleSheet("")
        restored = app.style()
        assert restored is not None and restored.objectName() == light_style
    finally:
        app.setStyleSheet("")
        app.setStyle(original_style)


def test_settings_theme_switch_updates_chart_colors_and_preserves_viewport(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _LiveSource()
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, source)
    _show(qtbot, window, Timeframe.DAILY)

    chart: Any = window._single_pane._chart
    chart.legend.add_extension("sma", "SMA 20", "#ff8800")
    chart.legend.set_extension_visible("sma", False)
    price_vb = chart.plot_manager.price_viewbox()
    price_vb.pan_x_fraction(-0.2)
    before_rect = price_vb.viewRect()
    fetches_before = len(source.calls)

    _choose_theme_in_settings(window, monkeypatch, "Dark", accepted=True)

    assert not window._single_pane._load_state.awaiting_first_draw
    assert window._single_pane._load_state.pending_request is None
    assert not window._single_pane._chart_load_timer.isActive()
    assert len(source.calls) == fetches_before
    after_rect = price_vb.viewRect()
    assert after_rect.left() == pytest.approx(before_rect.left())
    assert after_rect.right() == pytest.approx(before_rect.right())
    assert after_rect.top() == pytest.approx(before_rect.top())
    assert after_rect.bottom() == pytest.approx(before_rect.bottom())

    assert chart._master.backgroundBrush().color().name() == "#16181d"
    right_axis = chart._price_panel.ax.getAxis("right")
    assert right_axis.pen().color().name() == "#d1d4dc"
    assert right_axis.textPen().color().name() == "#d1d4dc"
    assert chart._price_panel.ax.crosshair.vline.pen.color().name() == "#5d606b"
    assert chart._price_panel.ax.crosshair.xtext.color.name() == "#d1d4dc"
    assert "#5d616c" in chart.legend._labels["sma"].styleSheet()
    assert chart.plot_manager._candle_plot.colors["bear_body"] == "#f23645"
    assert chart.plot_manager._candle_plot.colors["bull_body"] == "#16181d"
    assert chart.plot_manager._volume_plot.colors["bull_body"] == "#0bb37a66"
    assert chart.plot_manager._last_price_line.opts["pen"].color().name() == "#2962ff"
    assert chart.plot_manager._last_price_label.text_item._tag_brush.color().name() == "#2962ff"

    series = window._single_pane._current_series
    assert series is not None
    chart.plot_manager.clear_all()
    chart.plot_manager.draw_candles(series)
    candle_plot = chart.plot_manager._candle_plot
    assert candle_plot is not None
    assert candle_plot.colors["bear_body"] == "#f23645"
    assert candle_plot.colors["bull_body"] == "#16181d"
    image = QImage(64, 64, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    candle_plot.paint(painter)
    painter.end()


def test_settings_theme_switch_refreshes_header_watchlist_status_and_chrome(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    (themes_dir / "custom.toml").write_text(
        'name = "Custom"\ninherits = "dark"\n[colors]\nearnings_highlight = "#33aa55"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(controller_module, "USER_THEMES_DIR", themes_dir)

    window = _window_with_theme(qtbot, tmp_path, monkeypatch, None)
    _show(qtbot, window, Timeframe.DAILY)
    title_bar = MainWindowTitleBar(window)
    qtbot.addWidget(title_bar)
    window._window_title_bar = title_bar

    window._app_header.set_earnings_date("Nov 5", highlight=True)
    window._watchlist.add_symbol("SPY")
    symbol = "SPY"
    window._watchlist.set_percent_changes({symbol: 2.5})
    tile = window._watchlist._list.tile_for_symbol(symbol)
    assert tile is not None

    assert "#ffdc58" in window._app_header._quote_label.text()
    assert "#1f8f45" in tile._percent_label.styleSheet()
    assert "#198754" in window._data_source_status._source_dot.styleSheet()
    light_icon = title_bar._close_button.icon().pixmap(16, 16).toImage()

    _choose_theme_in_settings(window, monkeypatch, "Custom", accepted=True)

    assert "#33aa55" in window._app_header._quote_label.text()
    assert "#8a93a0" in window._app_header._quote_label.text()
    assert "#0bb37a" in tile._percent_label.styleSheet()
    assert "#26a269" in window._data_source_status._source_dot.styleSheet()
    dark_icon = title_bar._close_button.icon().pixmap(16, 16).toImage()
    assert dark_icon != light_icon

    _choose_theme_in_settings(window, monkeypatch, "Light", accepted=True)

    assert "#ffdc58" in window._app_header._quote_label.text()
    assert "#1f8f45" in tile._percent_label.styleSheet()
    assert "#198754" in window._data_source_status._source_dot.styleSheet()


def test_settings_cancel_and_ok_without_change_do_not_reapply_or_redraw(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window_with_theme(qtbot, tmp_path, monkeypatch, None)
    _show(qtbot, window, Timeframe.DAILY)

    calls: list[str] = []
    real_apply = theme_module.apply_theme
    real_set_colors = window._single_pane._chart.set_colors

    def track_apply(app: QApplication, theme: Any) -> None:
        calls.append(f"apply:{theme.name}")
        real_apply(app, theme)

    def track_set_colors(colors: Any) -> None:
        calls.append("set_colors")
        real_set_colors(colors)

    monkeypatch.setattr(controller_module, "apply_theme", track_apply)
    monkeypatch.setattr(theme_module, "apply_theme", track_apply)
    monkeypatch.setattr(window._single_pane._chart, "set_colors", track_set_colors)

    _choose_theme_in_settings(window, monkeypatch, "Dark", accepted=False)
    assert calls == []
    assert window._cache.get_theme() == "Light"
    assert active_colors()["background"] == "#ffffff"

    _choose_theme_in_settings(window, monkeypatch, "Light", accepted=True)
    assert calls == []
    assert active_colors()["background"] == "#ffffff"

    window._cache.set_theme("Missing")
    _choose_theme_in_settings(window, monkeypatch, None, accepted=True)
    assert calls == []
    assert window._cache.get_theme() == "Missing"


def _open_symbol_details(qtbot: Any, window: MainWindow) -> SymbolDetailsDialog:
    banner = window._app_header.findChild(QLabel, "level1Quote")
    assert banner is not None
    assert 'href="symbol-details"' in banner.text()
    banner.linkActivated.emit("symbol-details")
    dialog = window._symbol_details.dialog
    assert dialog is not None
    qtbot.waitUntil(lambda: not window._symbol_details.busy)
    return dialog


def _first_news_link_color(dialog: SymbolDetailsDialog) -> str:
    document = dialog._news.document()
    assert document is not None
    fragment = document.begin().begin().fragment()
    return fragment.charFormat().foreground().color().name()


def test_settings_theme_switch_refreshes_open_and_hidden_symbol_details(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    app.setStyleSheet("")
    initial_style = app.style()
    assert initial_style is not None
    original_style = initial_style.objectName()
    app.setStyle("Windows")
    try:
        window = _window_with_theme(qtbot, tmp_path, monkeypatch, None)
        _show(qtbot, window, Timeframe.DAILY)

        dialog = _open_symbol_details(qtbot, window)
        close_button = dialog.findChild(QToolButton, "dialogCloseButton")
        assert close_button is not None
        article = (NewsArticle("Headline", "Pub", None, "https://example.com"),)
        dialog.set_news(article, "Yahoo")

        light_window = app.palette().color(QPalette.ColorRole.Window)
        light_link = app.palette().color(QPalette.ColorRole.Link).name()
        light_sheet = dialog.styleSheet()
        light_close_icon = close_button.icon().pixmap(16, 16).toImage()
        assert dialog.isVisible()
        assert dialog.palette().color(QPalette.ColorRole.Window) == light_window
        assert light_window.name() in light_sheet
        assert _first_news_link_color(dialog) == light_link

        _choose_theme_in_settings(window, monkeypatch, "Dark", accepted=True)
        dark_window = QColor("#16181d")
        dark_link = active_colors()["primary_lighten_2"]
        fresh_dark = SymbolDetailsDialog(window)
        qtbot.addWidget(fresh_dark)
        dark_sheet = fresh_dark.styleSheet()
        fresh_dark_close = fresh_dark.findChild(QToolButton, "dialogCloseButton")
        assert fresh_dark_close is not None
        dark_close_icon = fresh_dark_close.icon().pixmap(16, 16).toImage()

        assert dialog.isVisible()
        assert dialog.palette().color(QPalette.ColorRole.Window) == dark_window
        assert dialog.styleSheet() == dark_sheet
        assert "#16181d" in dialog.styleSheet()
        assert "#d1d4dc" in dialog.styleSheet()
        assert close_button.icon().pixmap(16, 16).toImage() == dark_close_icon
        assert dark_close_icon != light_close_icon
        assert _first_news_link_color(dialog) == dark_link

        dialog.hide()
        assert not dialog.isVisible()
        reopened = _open_symbol_details(qtbot, window)
        assert reopened is dialog
        assert dialog.isVisible()
        assert dialog.palette().color(QPalette.ColorRole.Window) == dark_window
        assert dialog.styleSheet() == dark_sheet

        dialog.set_news(article, "Yahoo")
        _choose_theme_in_settings(window, monkeypatch, "Light", accepted=True)
        assert dialog.isVisible()
        assert dialog.palette().color(QPalette.ColorRole.Window) == light_window
        assert dialog.styleSheet() == light_sheet
        assert close_button.icon().pixmap(16, 16).toImage() == light_close_icon
        assert _first_news_link_color(dialog) == light_link

        dialog.hide()
        assert not dialog.isVisible()
        _choose_theme_in_settings(window, monkeypatch, "Dark", accepted=True)
        assert dialog.palette().color(QPalette.ColorRole.Window) == dark_window
        assert dialog.styleSheet() == dark_sheet
        assert close_button.icon().pixmap(16, 16).toImage() == dark_close_icon

        reopened = _open_symbol_details(qtbot, window)
        assert reopened is dialog
        assert dialog.isVisible()
        assert dialog.palette().color(QPalette.ColorRole.Window) == dark_window
        assert dialog.styleSheet() == dark_sheet

        dialog.hide()
        _choose_theme_in_settings(window, monkeypatch, "Light", accepted=True)
        reopened = _open_symbol_details(qtbot, window)
        assert reopened is dialog
        assert dialog.isVisible()
        assert dialog.palette().color(QPalette.ColorRole.Window) == light_window
        assert dialog.styleSheet() == light_sheet
        assert close_button.icon().pixmap(16, 16).toImage() == light_close_icon
    finally:
        app.setStyleSheet("")
        app.setStyle(original_style)
