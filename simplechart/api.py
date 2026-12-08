"""
simplechart/api.py

Public API for SimpleChart extension plugins (indicators and tools).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHO THIS IS FOR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This module is the only import surface plugin authors ever need. Import
everything from here — never from the internal packages (indicators.*,
tools.*, data.*, etc.). Internal paths may change across versions; this
module will not.

A ChartExtension is the single base class for everything that draws on the
chart: compute-style indicators (SMA, EMA, RSI) and interactive tools
(vertical line, Fibonacci retracement) alike.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXTENSIONS ARE STATELESS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

An extension instance is pure behavior — never store mutable state on `self`.
All state flows through method arguments (`params`, the event/session objects)
and your `DrawingStore`. The framework constructs, discards, and may share
instances freely, so any `self`-held state would bleed across drawings,
symbols, and timeframes.

Registration checks that name() and label() return non-empty strings and
default_params() returns a dict with string keys. identity_params() returns
a tuple of keys from that dict. Dialog-added indicators default to one
instance per registered name. Return keys such as ("days",) to distinguish
instances by settings. ChoiceParam and FloatParam compare by value.
Render keys must start with the extension's name.
A returned extension_name must match the answering extension's registered name. String subclasses such as StrEnum are accepted.
Registration rejects names owned by another module and permits a module to register its own name again.
Line series and fill boundaries align one value per loaded bar. When an
extension's drawing data causes a failure, the host turns off the extension
for the session and clears its drawings.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXTENSION CATEGORIES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Chart extensions — draw directly on the price chart (time × price axes).
  Examples: SMA, EMA, AVWAP.
  These do not override render_target(); the default RENDER_CHART applies.

Panel extensions — draw in a dedicated panel below the chart, sharing
  only the x (time) axis with the price chart. Their y-axis is scaled
  independently to the extension's value range.
  Examples: RSI, MACD, RVOL.
  These override render_target() and return a short lowercase string
  naming their panel (e.g. "rsi", "macd"). Each unique string gets its
  own panel. Two instances returning the same string share one panel.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MINIMAL EXAMPLE — a 20-day simple moving average
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from typing import Any
    import numpy as np
    from simplechart.api import ChartExtension, OHLCVSeries, PeriodUnit, register_extension

    class MySMA(ChartExtension):

        def name(self) -> str:
            return "my_sma"

        def label(self) -> str:
            return "My Simple Moving Average"

        def default_params(self) -> dict[str, Any]:
            return {"days": 20, "color": "#00BFFF"}

        def period_unit(self) -> PeriodUnit:
            return PeriodUnit.DAYS

        def lookback_periods(self, params: dict[str, Any]) -> int | None:
            return int(params["days"])

        def compute(
            self,
            series: OHLCVSeries,
            params: dict[str, Any],
        ) -> dict[str, np.ndarray]:
            days = int(params["days"])
            view = self.period_view(series, params)
            return {f"my_sma_{days}": view.rolling(days, lambda windows: windows.mean(axis=1))}

    register_extension(MySMA)

For a panel extension (e.g. RSI), add one override:

    def render_target(self) -> str:
        return "my_rsi"   # unique string → dedicated panel below the chart

Drop the file into ~/.simplechart/plugins/ — no other steps needed.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HISTORY WHILE A CHART IS LOADING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

A first load renders recent bars, then adds the rest of the history window
in the background. lookback_periods(params) declares how many prior values
the extension needs in the unit returned by period_unit(). Days extensions
use daily references on intraday and weekly charts. When lookback_periods()
returns None, history_lookback_days(params) remains the trading-day fallback.
The first fetch is sized to cover the longest lookback on the chart (up to
a cap), and while history loads an extension renders as soon as the loaded
bars cover its lookback. None (the default) means "any older bar may
matter": not rendered or hit-tested until the full window arrives.

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        return int(params["days"])   # a window average needs its window
        # return 0 for price-only lines or values from daily reference bars

Timestamp-anchored extensions can return 0 instead, skip anchors older than
the first loaded bar while params["_history_complete"] is False, and set
ChartExtensionRender.pending_history_start_ms to the newest skipped anchor
timestamp (UTC ms). params["_history_complete"] is False while older bars can
still arrive (a load filling in history, or older history the chart can load
on demand); the chart then loads older history until it reaches the anchor
and re-renders. It is True only once nothing older exists, when such an
anchor starts at the first bar.

ChartExtensionRender.notice is a short status-bar message about content the
extension chose not to draw on this chart (for example an AVWAP anchored too
far back for an intraday chart); the chart clears it once no extension
reports one.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PERIOD VIEWS AND LEGEND LABELS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

period_unit() defaults to PeriodUnit.BARS. Override it with PeriodUnit.DAYS
to use daily closes and the chart bar's live price, or the week's last
daily close on weekly charts. Call self.period_view(series, params) to
build the view for the extension's unit. Its arrays are read-only.
history is oldest-first. The remaining fields align with the chart:
counts indexes the end of completed history and current holds the live
price. contiguous_from gives the start of consecutive history. unbroken
marks rows whose entire history is usable by a recurrence.

ready(prior) marks rows with enough consecutive prior values.
rolling(n, fn) passes 2D chunks of n-value windows to fn, which returns
one value per row. prior_close() evaluates the same rows as of their
previous close, keeping the live row's gap constraints. Pass a formula
taking a PeriodView to smooth_intraday(formula, view, series) to blend
from its previous-close value on intraday charts.

intraday_session_dates(timestamps_ms, hours, daily_bars) returns a NumPy
date per intraday timestamp. Pass oldest-first UTC milliseconds, series.hours
and the daily reference bars. The bar provider supplies series.hours. Unknown
hours use Eastern dates. For declarations that allow it, dates without a
daily row roll forward to the next available row. Dates after the newest
daily row keep their original session date.

daily_bar_date(timestamp, series.hours) returns the date of a daily or weekly
bar. Use it instead of reading the timestamp's own date, which is wrong for
exchanges east of UTC.

bars_for_n_days(days, timeframe, hours=None) estimates a count from nominal
session lengths. Pass series.hours to use the chart's declaration. Unknown
hours and callers that omit hours use the US equity estimate.

legend_label(series_key, params) defaults to the series key and controls
labels created by the default render method.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXPORTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Name                         Description
  ───────────────────────────  ───────────────────────────────────────────
  ChartExtension               ABC to subclass for every extension
  ChartExtensionAddMode        Declares where/how an extension can be added
  ChoiceParam                  Dropdown parameter (value + allowed options)
  FloatParam                   Float parameter with range/step/decimals (spinner config)
  LINE_STYLE_OPTIONS           Standard line style strings for ChoiceParam
  RENDER_CHART                 render_target() constant for chart extensions
  SeriesRender                 Render description for a line series
  HorizontalSegmentRender      Render description for a horizontal line segment
  VerticalLineRender           Render description for a full-height vertical line
  HorizontalLineRender         Render description for a full-width horizontal line
  PolylineRender               Render description for a connected multi-point path
  AxisPriceLabelRender         Render description for a price label on the price axis
  ToolIconLine                 One line segment in a toolbar icon
  ToolIconSpec                 Declarative spec for a tool's toolbar icon
  MarkerRender                 Render description for a price-chart text marker, optionally boxed
  FillBetweenRender            Legend-free shading between two bar-aligned arrays
  ChartExtensionRender         Render output produced by an extension
  ChartEvent                   Generic chart interaction event
  ChartExtensionAction         User-triggered extension action
  ChartExtensionMutation       Requested extension state mutation
  ChartExtensionConfig         Extension-owned config form for a render series
  DrawingSession               Active toolbar drawing-tool state
  DrawingToolResult            Result of advancing a toolbar drawing tool
  ChartExtensionStoreRecord    Opaque plugin-owned persistence record
  ChartExtensionStoreContext   Store-handler access to app persistence/state services
  ChartExtensionStoreHandler   Store-handler protocol
  DrawingStore                 Generic per-tool persistence store base
  AxisPolicy                   FIXED_ON | FIXED_OFF | USER per persistence axis
  HitTestResult                Interactive handle hit-test result
  DragSession                  Active extension drag state
  register_extension           Register a ChartExtension class at import time
  register_store_handler       Register an extension-owned store handler
  all_extensions               Return registered extension classes
  get_extension                Instantiate a registered extension
  OHLCVSeries                  Bar series type passed to compute()
  TradingHours                 Frozen source declaration carried by OHLCVSeries
  US_EQUITY                    Default trading hours for constructed series
  Bar                          Single OHLCV bar
  Timeframe                    Chart timeframe enum
  bars_for_n_days              Estimate bars from days, timeframe and optional hours
  daily_bar_date               Date of a daily or weekly bar's timestamp
  daily_date_start             First instant with a given daily date
  intraday_session_dates       Map intraday timestamps to their daily sessions
  timestamp_ms_to_bar_index    Convert a UTC ms timestamp to a bar index
  series_arrays                Read-only NumPy arrays of a series' timestamps,
                               prices and volumes, built once per series and
                               cached; treat series.bars as immutable
  SeriesArrays                 Return type of series_arrays()
  PeriodUnit                   DAYS or BARS
  PeriodView                   Read-only history and chart-aligned inputs
  smooth_intraday              Blend a formula from the previous close
"""

from simplechart.extensions._base import (
    RENDER_CHART,               # "chart" — default render_target() return value
    AxisPriceLabelRender,       # axis-anchored price label render primitive
    ChartEvent,                 # generic chart interaction event
    ChartExtension,             # ABC: subclass this for every extension
    ChartExtensionAction,       # user-triggered extension action
    ChartExtensionAddMode,      # declares where/how an extension can be added
    ChartExtensionConfig,       # extension-owned config form for a render series
    ChartExtensionMutation,     # requested extension state mutation
    ChartExtensionRender,       # render output: series + markers
    ChartExtensionStoreContext, # store-handler access to app persistence/state services
    ChartExtensionStoreHandler, # store-handler protocol
    ChoiceParam,                # dropdown param: ChoiceParam(value, options)
    DrawingSession,             # active toolbar drawing-tool state
    DrawingToolResult,          # drawing-tool advance result
    DragSession,                # active extension drag state
    FillBetweenRender,          # shaded region render primitive
    FloatParam,                 # float param with range/step/decimals
    HitTestResult,              # interactive handle hit-test result
    HorizontalLineRender,       # full-width horizontal line render primitive
    HorizontalSegmentRender,    # horizontal line segment render primitive
    LINE_STYLE_OPTIONS,         # ["solid", "dash", "dot", "dash_dot"]
    MarkerRender,               # price-chart marker render primitive
    PolylineRender,             # connected multi-point path render primitive
    SeriesRender,               # line series render primitive
    ToolIconLine,               # one line segment of a toolbar icon
    ToolIconSpec,                # declarative toolbar icon for a tool
    VerticalLineRender,         # full-height vertical line render primitive
)
from simplechart.extensions._period import PeriodUnit, PeriodView, smooth_intraday
from simplechart.extensions._registry import (
    all_extensions,
    get_extension,
    register_extension,
)
from simplechart.extensions._store_registry import register_store_handler
from simplechart.extensions._series_arrays import (
    SeriesArrays,               # read-only NumPy views of a series' bars
    series_arrays,              # series_arrays(series) -> SeriesArrays, built once per series
)
from simplechart.extensions._drawing_store import (
    AxisPolicy,                 # FIXED_ON | FIXED_OFF | USER per persistence axis
    DrawingStore,               # generic per-tool persistence store base
)
from data.models import (
    Bar,                          # single OHLCV bar
    ChartExtensionStoreRecord,    # opaque plugin-owned persistence record
    OHLCVSeries,                  # full bar series passed to compute()
    Timeframe,                    # chart timeframe enum
)
from data.calendar import (
    bars_for_n_days,           # bars_for_n_days(days, timeframe, hours=None) -> int
    timestamp_ms_to_bar_index, # timestamp_ms_to_bar_index(ts_ms, bar_timestamps_ms) -> int
)
from data.session import daily_bar_date, daily_date_start, intraday_session_dates
from data.trading_hours import US_EQUITY, TradingHours


__all__: list[str] = [
    "AxisPolicy",
    "AxisPriceLabelRender",
    "Bar",
    "ChartEvent",
    "ChartExtension",
    "ChartExtensionAction",
    "ChartExtensionAddMode",
    "ChartExtensionConfig",
    "ChartExtensionMutation",
    "ChartExtensionRender",
    "ChartExtensionStoreContext",
    "ChartExtensionStoreHandler",
    "ChartExtensionStoreRecord",
    "ChoiceParam",
    "DrawingSession",
    "DrawingStore",
    "DrawingToolResult",
    "DragSession",
    "FillBetweenRender",
    "FloatParam",
    "HitTestResult",
    "HorizontalLineRender",
    "HorizontalSegmentRender",
    "LINE_STYLE_OPTIONS",
    "MarkerRender",
    "OHLCVSeries",
    "PeriodUnit",
    "PeriodView",
    "PolylineRender",
    "RENDER_CHART",
    "SeriesArrays",
    "SeriesRender",
    "Timeframe",
    "ToolIconLine",
    "ToolIconSpec",
    "TradingHours",
    "US_EQUITY",
    "VerticalLineRender",
    "bars_for_n_days",
    "daily_bar_date",
    "daily_date_start",
    "intraday_session_dates",
    "register_extension",
    "register_store_handler",
    "series_arrays",
    "smooth_intraday",
    "all_extensions",
    "get_extension",
    "timestamp_ms_to_bar_index",
]
