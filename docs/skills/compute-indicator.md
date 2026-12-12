# Compute Indicator Skill

Use this when creating or refactoring a compute-style SimpleChart indicator: an
ordinary chart overlay or panel indicator that primarily converts OHLCV data into
one or more aligned numpy arrays.

Use `docs/skills/drawing-tool.md` for drawing tools and
`docs/skills/interactive-indicator.md` for indicators that need chart context
actions, drag handles, persistent state, or per-series configuration/removal.

Read this entire file before writing any code.

**Core rule — extensions are stateless.** Pass state through `params` and method
arguments and keep it off `self` (checked by C7).

---

## Step 1 — Orient yourself

Read these files before classifying the work:

- `simplechart/api.py` — import extension APIs from here
- `simplechart/extensions/_base.py` — the ChartExtension ABC, compute() and
  render() contracts, interaction hooks, and default legacy render behavior
- `simplechart/extensions/_primitives.py` — render primitives
- `simplechart/extensions/_events.py` — interaction events, sessions, mutations,
  and store protocols

After the indicator is classified in Step 2, read the reference files that match
the capability you are about to build:

- `indicators/sma.py` — canonical example of a simple vectorized chart
  indicator that calculates from trading-day closes and projects daily values
  onto intraday and weekly charts
- `indicators/ema/__init__.py` — a recurrence kernel where each value depends on
  the previous one
- `indicators/avwap/__init__.py` — canonical example of a multi-output indicator
  with anchor-based series keys, custom render output, interaction hooks, and
  `series_arrays` with NumPy cumulative sums (no kernel). Read it here for stable key/render examples; use
  `interactive-indicator.md` for the full interactive process.
- `indicators/rsi/__init__.py` — reference example of panel routing: it
  overrides `render_target()` and draws in a dedicated panel below the chart
- `indicators/rsi/_kernel.py` — another recurrence-relation kernel example,
  using Wilder smoothing for RSI

These files are reference implementations for specific capabilities. Model the
parts that match the indicator you are building: SMA for vectorized chart
overlays, EMA/RSI for recurrence kernels, RSI for panel routing, and AVWAP for
stable keys/custom render output. Do not proceed until you have read the
required files for the relevant capability.

---

## Step 2 — Clarify requirements

Include these questions with the research summary:

1. **What does the indicator compute?** Get a clear description of the math/logic.
2. **Chart indicator or panel indicator?** Does it plot on the price chart (sharing
   the price y-axis), or does it need its own panel below with an independent y-axis?
   - Chart indicators: SMA, EMA, AVWAP — plotted at price scale
   - Panel indicators: RSI, MACD, RVOL — values on a different scale (0–100, etc.)
   - If panel: what short lowercase string should `render_target()` return?
     (e.g. `"rsi"`, `"macd"`) — this names the panel.
3. **Parameters?** What should the user be able to configure (period, color, etc.)?
4. **Default indicator?** Should it appear automatically for every symbol, or only when added?
5. **Plugin location?** Project plugins live in `indicators/`. User plugins can
   be dropped into `~/.simplechart/plugins/`.
   - Project plugins may be `.py` files or packages with `__init__.py`.
   - User plugins are currently loaded as `.py` files only.
6. **Does it need interactivity or persistence?** If it needs context actions,
   drag handles, persistent state, or per-series config/removal, switch to
   `docs/skills/interactive-indicator.md`.

---

## Step 3 — Research the indicator

Before producing the implementation spec, research the indicator's accepted
definition and calculation method. Use primary or authoritative technical
references when available, and cite the sources used.

Distill the research into a concise user-facing summary that establishes shared
understanding before implementation. Include:

- What the indicator measures or shows
- The exact equations or algorithm
- Required input data
- Timeframe/session assumptions
- Known variants and which variant(s) are in scope
- External libraries checked, including name, URL, license, and whether they
  were used as formula references, validation references, adapted code, copied
  code, or proposed dependencies
- Ambiguities or choices the user must resolve

Prefer external libraries for formulas and validation.

---

## Step 4 — Produce the indicator spec

Put these decisions in one spec for approval before editing code.

```text
Indicator type:
Plot target:
Inputs:
Outputs / series keys:
Parameters:
Formula / algorithm:
Timeframe / session assumptions:
Kernel decision:
Plugin location:
Persistence:
Default indicator:
File plan:
Test plan:
```

---

## Step 5 — Decide: compiled kernel or not?

A compiled kernel is only justified when the computation involves a loop over
thousands of bars that cannot be expressed as a simple numpy vectorized operation.

Use this decision table:

| Computation shape | Kernel? | Rule |
|-------------------|---------|------|
| Simple array math such as ratios, differences, sums, comparisons, masks, or constant/reference arrays | No | Keep it in `compute()` with numpy. |
| Numpy already provides the operation clearly in one or a few vectorized calls | No | Prefer the numpy operation over a custom loop. |
| Rolling/windowed calculation that can use an existing project helper or clear vectorized numpy implementation | No | Do not add a kernel unless profiling shows this indicator is hot. |
| Recurrence relation where `result[i]` depends on `result[i-1]` | Yes | Use `_kernel.py` for EMA-style smoothing, Wilder smoothing, and similar loops. |
| Long per-bar loop that cannot be expressed clearly with numpy | Yes | Use `_kernel.py` and keep all I/O and object work outside it. |
| Interaction, persistence, key construction, labels, or small render-array assembly | No | Kernels are only for numeric hot paths. |

Include the decision and its reasoning in the spec.

---

## Step 6 — Phase gates

1. Share the questions and research summary. Wait for the user's answers.
2. Submit one spec for approval covering the formula, settings, keys, kernel
   decision, file plan, and test plan.
3. Build to the end without stopping, including tests and the indicator check.
4. The user tries the indicator in the app and accepts it.

If an extension requires changes outside its own package or module, stop and
treat each app, chart, runtime, data, or public API change as a separate
boundary-specific side task. The same rule applies to new dependencies,
copied or adapted code, and changes to approved behavior. Before editing,
produce a short plan that names the boundary, explains why the extension-only
change is insufficient, lists the proposed files, identifies behavioral risk,
and defines focused tests. Wait for approval.

If building needs a workaround, stop and report the cause.

---

## Step 7 — Implement

### 7a. The kernel (if needed)

For single-file indicators: `indicators/your_indicator.py` (no kernel file needed —
put all logic in `compute()`).

For directory-form indicators (kernel needed):
```
indicators/
  your_indicator/
    __init__.py     # ChartExtension subclass + register_extension()
    _kernel.py      # compiled kernel
```

File: `indicators/your_indicator/_kernel.py`

Rules — required for mypyc compilation:
- Every parameter and return value must have an explicit type annotation
- Accept `np.ndarray` and plain Python scalars (`int`, `float`) only
- Return `np.ndarray` (or `list[np.ndarray]` for multiple outputs)
- Use `float()` and `int()` to convert numpy scalars in loop bodies
- Pre-compute loop-invariant values outside the loop
- No I/O of any kind (no files, no SQLite, no network, no print)
- No `Any`, no `Union` in function signatures
- No `ABCMeta`, no `getattr`/`setattr`, no `**kwargs`
- No default mutable arguments

Include the `pyproject.toml` change in the spec's file plan. Add the kernel module
path to the compile targets.
```toml
[tool.simplechart.compile]
targets = [
    ...
    "indicators.your_indicator._kernel",
]
```

Reference kernels:
- `indicators/ema/_kernel.py` — single-output kernel (`np.ndarray` return)
- `indicators/rsi/_kernel.py` — Wilder-smoothed kernel

A running sum (cumulative totals, like AVWAP's price x volume over volume) is
not a recurrence: use `np.cumsum` and no kernel (see `indicators/avwap`).
Read input arrays with `series_arrays(series)` instead of rebuilding them from
`series.bars` on every render.

### 7b. The ChartExtension subclass

File: `indicators/your_indicator.py` (single-file) or
      `indicators/your_indicator/__init__.py` (directory form with kernel)

Imports come from `simplechart.api`:
```python
from simplechart.api import (
    ChartExtension,
    ChoiceParam,
    LINE_STYLE_OPTIONS,
    register_extension,
    OHLCVSeries,
)
```

Required methods:
- `name(self) -> str` — unique registry key (e.g. `"sma"`, `"avwap"`)
- `label(self) -> str` — human-readable name for the Add menu and config dialog
- `default_params(self) -> dict[str, Any]` — parameter defaults; the config
  dialog infers input widget types automatically:
  - `int` → spin box
  - `float` → decimal spin box
  - `str` starting with `"#"` → color picker
  - `ChoiceParam` → dropdown
  - Parameter names should be `snake_case`

  Use `FloatParam` for decimal settings with bounds, a step, or a fixed decimal
  precision. See `BoundedIndicator` in `tests/test_duplicate_line_guard.py`.

  Standard visual params — include these for every indicator that draws lines:
  ```python
  "color":       "#RRGGBB",
  "line_width":  1.0,
  "line_style":  ChoiceParam("solid", LINE_STYLE_OPTIONS),
  ```

- `compute(self, series, params) -> dict[str, np.ndarray]` — returns named
  arrays with `np.nan` for unavailable values

Use `identity_params()` to return the names of settings that distinguish
instances, as `indicators/sma.py` does with `("days",)` and `("bars",)`. Add and
Configure use these settings to detect duplicates. With no identity settings,
only one dialog-added instance per registered name is allowed.

Return one value per bar in compute arrays, line values, fill endpoints, and
per-bar fill colors (checked by C4).

Treat bars, arrays, daily references, and settings as read-only (checked by C8).

Key rules for `compute()`:
- Prefix render keys with `name()`, keep them unique within each primitive kind,
  keep line keys stable across timeframes and calendars where lines are drawn,
  and keep all keys and kinds stable when only the forming bar changes
  (checked by C5).
- Override `legend_label(series_key, params)` to label lines from the default
  render method. It uses the series key by default. Custom render output sets
  its own labels.
- Day-based settings count trading sessions. Half days count as one session.
  The bar provider supplies the calendar through `series.hours`. The stock
  default and unknown hours use Eastern time. Daily and weekly bars use
  the later of the stamp's UTC date and exchange-local date. The futures
  declaration rolls at 18:00 ET, and the crypto declaration uses UTC dates
  and a seven-day week. The Daily chart calculates from daily bars.
  Each intraday bar shows the daily value as of that bar, using
  its close as the session's close so far. The closing bar matches Daily when
  their closes agree. Each weekly bar shows the daily value as of
  that week's latest daily row, including today's forming row when available.
  For declarations that allow it, dates without a daily row roll into the
  next available row and keep their own date after the newest row. A missing futures row
  breaks history for an observed weekday with a bar between 09:30 and 16:00 ET.
  A missing crypto row breaks history for any observed UTC day before the
  newest observed day. Custom overlays that need the assigned dates can use
  `intraday_session_dates(timestamps_ms, series.hours, daily_bars)` from
  `simplechart.api`. Use `bars_for_n_days(days, series.timeframe, series.hours)`
  for nominal bar counts.
- Delegate heavy numeric work to the kernel; `compute()` is called on every
  symbol load and timeframe switch

`period_unit()` defaults to `PeriodUnit.BARS` for chart bars. Return
`PeriodUnit.DAYS` for trading days. In either unit, `period_view(series, params)`
supplies the history and current close for each bar. See
`tests/fixtures/shaded_bollinger.py` for `PeriodView.rolling()` in both units.
In Days mode, a weekly bar with no daily row has `np.nan` as its current close.

To shade between two lines, override `render()` and return a `ChartExtensionRender`
with a `FillBetweenRender` in `fills`, as `tests/fixtures/shaded_bollinger.py` does.

**For panel indicators only** — override `render_target()`:
```python
def render_target(self) -> str:
    return "your_panel_name"   # e.g. "rsi", "macd"
```

Chart indicators do not override this method.
Panel indicators stay on across symbol switches with their settings, and overlay indicators are remembered per symbol.

**History while a chart loads**

| Method | What to return |
|--------|----------------|
| `lookback_periods(params)` | For a window of `N` periods, return `N` in the indicator's own unit, Bars or Days, from `period_unit()`. |
| `history_lookback_days(params)` | Used only when `lookback_periods()` returns `None`. Return trading days on any timeframe, for example five days of bars. |

A bar window declared with `history_lookback_days()` is sized as days. For
example, declaring a 20-bar Bollinger window this way gives it four weekly bars
of lookback on a five-day calendar.

Recursive smoothing needs time for its seed to decay. EMA uses `days * 4` and
Wilder smoothing (RSI) uses `days * 8`. When an indicator draws with partial
history, C9 holds it to 0.1% of each output's scale on the first visible bars
compared with full history. The scale is the largest absolute finite value
across the compared bars.

Return `0` when values on a truncated chart series are exact. Days indicators
on intraday and weekly charts use daily reference history and a chart-bar
lookback of `0`. In other cases, if both methods return `None`, the indicator
waits for the full history window.

End the file with: `register_extension(YourIndicator)`

`simplechart.plugins` loads every `.py` file and sub-package in the project
plugin package whose name does not start with `_`, plus user plugin `.py` files
from `~/.simplechart/plugins/`. No app/controller import wiring is needed — the
`register_extension()` call at the bottom of the file fires on import.
Project plugins load first. A module can register its own name again. If
another module already owns the name, the loader rolls back and skips the file
and shows a notice with the file name and the registered label.

### 7c. Add to DEFAULT_INITIAL_EXTENSIONS (optional)

File: `app/extension_presenter.py`

Include this change in the spec's file plan if the indicator should appear on
every chart automatically.
```python
("your_indicator", {"days": 14, "color": "#DA70D6", "line_width": 1.0}),
```
Params not listed here fall back to `default_params()`. `line_style` is a
`ChoiceParam` and is not set here — it comes from `default_params()` as-is.

---

## Step 8 — Verify

Run the automated checks yourself before installing the indicator or handing
it to the user. They need no window or network.

1. Run these checks:
   `python -m compileall main.py app chart data indicators providers simplechart tools tests`
   `python -m pytest`
2. For a focused mypy check in the approved test plan, run
   `python -m mypy --follow-imports=skip path/to/touched_file.py`
3. Run the indicator check on the project module or the user plugin file.
   Check a user plugin while it is still a draft outside
   `~/.simplechart/plugins/`, because the app loads plugins from that folder
   at launch. Copy it there only after the check reports no `FAIL`.

   ```sh
   python -m simplechart.check_indicator indicators.sma
   python -m simplechart.check_indicator path/to/draft/my_indicator.py
   ```

   The check uses bars, daily references, and settings to verify dialog-added
   indicators. It prints `NOT COVERED` if the module registers a store handler,
   the indicator overrides a chart interaction hook, or it uses another add
   mode. A failing check leaves the indicator unfinished.
4. If a kernel was added, optionally compile it: `python scripts/build_compiled.py`

Then the user tries the indicator in the app:

1. Launch the app: `simplechart`
2. Load any symbol
3. Confirm the indicator appears (if default) or can be added via the UI
4. For panel indicators: confirm it appears in a dedicated panel below volume
5. Switch timeframes and confirm the values remain correct

---

## Engineering rules (apply throughout)

- All new and modified functions must be fully typed: parameters and return values
- Do not add error handling for scenarios that cannot happen
- Do not add docstrings, type hints, or comments to existing code you did not change
- Build only what is needed — no speculative parameters or future-proofing
- Prefer simple, readable code over clever code
- Errors are handled by the host. Do not catch exceptions just to keep the
  app alive. When an extension or store-handler method raises, or an extension's
  drawing fails, SimpleChart logs the failure with secrets removed (exception
  type names and code locations, never the message text) and turns that
  extension off until restart, along
  with every extension registered by the same module when its store handler
  raises. Other extensions keep working. A plugin that raises while loading is
  rolled back and skipped. The host shows a notice naming the affected
  extension or skipped plugin file. The exception's text stays out of the notice.
- Plugins never receive credentials, and must not try to read them. Plugins
  are trusted code: they run in the app's process with its permissions.
