# SimpleChart — Agent Guidelines

For installation and environment setup, see `AGENT-SETUP.md`.
For step-by-step indicator building, see the skill files in `docs/skills/`.

## Project

Desktop stock charting application. Swing trading focus; no transaction management.  Includes popular swing trading indicators like the SMA/EMA, AVWAP, Pivot Points, Fibonacci Retracement, and RSI. 

## Stack

- Python 3.14+
- pyqtgraph for charting
- yfinance for development data, Alpaca API for production
- SQLite for the local cache
- mypyc for hot numeric paths

## Layers

Data → Indicator engine → Charting (pyqtgraph) → Glue/orchestration

## Timeframes

5m, 15m, 30m, 39m, 65m, daily, weekly.
39m and 65m are non-standard and synthesized by aggregating smaller bars.
They are offered on stock sessions (and symbols with unknown hours), aligned
to the declared session open.

## Domain vocabulary

- **AVWAP** — Anchored VWAP: volume-weighted average price anchored to a
  specific bar (UTC ms timestamp, never a bar index).
- **Day-based indicator (Days)** — settings count trading sessions and use
  daily closes. On an intraday chart each bar's close stands in for the
  session's close. The closing bar matches the Daily chart when their closes
  agree. Sessions without a daily row can roll forward to the next daily
  row when the declaration allows it. Each weekly bar uses its week's last
  daily close. Daily SMA, Daily EMA and Daily RSI use Days.
- **Period-based indicator (Bars)** — settings count bars of the chart's
  timeframe. Simple Moving Average uses Bars, so its span changes with the
  timeframe.
- **Trading day** — defined by the bar provider's `TradingHours` declaration
  and carried on `OHLCVSeries.hours`. Intraday dates use the declared
  timezone and rollover. The default and unknown hours use Eastern time.
  Futures roll at 18:00 ET and crypto uses UTC dates seven days a week.
  Daily and weekly bars use the later of the stored stamp's UTC date and
  exchange-local date. A half day counts as one day.
- **`_kernel.py`** — pure numeric kernel file eligible for mypyc compilation.
  Lives inside its indicator's directory (e.g. `indicators/ema/_kernel.py`).
  Accepts and returns numpy arrays; no I/O. Only reach for a kernel when the
  computation involves a tight loop where each value depends on the previous
  one (e.g. recurrence-relation smoothing). Simple vectorized math does not
  need one.
- **session** — a trading day, not a user login session.

## Engineering philosophy

- Build only what is actually needed right now. No speculative abstractions or
  "just in case" helpers, but build with the highest degree of professional
  quality.
- Question every dependency before adding it. Reach for the standard library
  first.
- Prefer simple, readable code over clever or defensive code.
- Do not add error handling for scenarios that cannot happen. Validate at
  system boundaries only.
- No docstrings, type hints, or comments on existing code that was not part of
  the current task; don't add annotation churn outside the touched area.
- All new and modified functions must be fully typed (parameters, return
  values). Full typing is required for mypyc compatibility.

## Credential security (non-negotiable)

- Production provider credentials may be stored only in the current user's
  operating-system credential store through `CredentialStore`.
- Never store or load credentials from environment variables, SQLite, config
  files, command-line arguments, source files, logs, or an automatic in-memory
  fallback.
- If secure storage or a provider dependency is unavailable, disable that
  credential-requiring provider and keep Yahoo available. Never weaken the
  storage policy to make the provider work.
- Credential values must not appear in object representations, errors, logs,
  telemetry, or persisted test artifacts.
- Read and follow `docs/credential-security.md` before changing credential
  handling, provider registration, dependency checks, or connection settings.

## Integration completeness

- Infrastructure is not complete until a production call site uses it and an
  integration test exercises that path.
- Before reporting a unit complete, name the production call site under
  `app/` (or the executable entry point) and the test that proves it is wired.
- Passing library-level tests alone is not evidence that an application
  feature is connected.

## Debugging discipline

For non-obvious bugs, use analysis-first mode: read the relevant path and reason
from first principles before editing. Present the causal model and wait for
approval. Include the symptom, reproduction path, violated invariant, smallest
plausible mechanism, touched files/functions, proposed minimal fix, and a
falsification check.

Label claims as **Observed**, **Inferred**, **Hypothesis**, or **Verified**.
Confidence may increase only after a falsifiable check passes, not because a
theory sounds coherent.

Fix only the bug. Avoid broad speculative changes, unrelated cleanup, defensive
branches for impossible cases, and performance-costly "just in case" fixes. If a
change does not fix the bug, undo it before trying another approach.

After two failed hypotheses, stop proposing fixes and retrace from first
principles. If the bug is still not understood after 25-30 minutes, report
hypotheses, evidence, ruled-out paths, and the next diagnostic experiment. If
there is no verified fix after 60 minutes, stop regardless of confidence.

## Collaboration style

- For explicitly approved agentic or multi-agent work, read and follow
  `docs/agentic-workflow.md` before delegating or editing.
- Before preparing, sending, monitoring, retrying, or diagnosing a Claude-QC
  review, read and follow `docs/skills/claude-collaboration.md`.
- The default approval profile is **gated autonomy**. Once the user approves
  the objective, specification, boundaries, and implementation graph, continue
  across logical units without waiting after each one. Report what was written,
  why, and the verification evidence as work proceeds.
- Stop for explicit approval when work would change approved user-visible
  behavior, acceptance criteria, architecture, dependencies, security or
  credential policy, external-data scope, destructive actions, or another
  boundary named in the approved graph. Also stop for unresolved product
  choices, unavailable required reviewers, and final acceptance.
- Evidence-driven implementation adjustments may proceed autonomously when
  they remain inside the approved objective and boundaries. Record the change,
  reason, and falsification evidence in the durable project artifact.
- Use high-touch approval after every logical unit when the user requests it or
  when the approved graph explicitly requires it.
- Read files before proposing changes to them.
- Do not make unrequested changes — bug fix means fix the bug, not clean up the
  surrounding code.

## Tooling

- git, GitHub, and source control are the user's responsibility; don't offer to manage this.
- Temporary and project working files go in `docs/agentic-projects/`.
  This includes specs, hand-offs, backlogs, review notes, and scratch
  scripts. The `docs/` root and `docs/skills/` hold permanent guides only,
  such as `credential-security.md`. Never move or delete those during
  cleanup. Session scratch output stays outside the repository.

## External indicator libraries

During indicator research, use mature technical-analysis libraries as reference
material when useful, but do not treat them as automatic dependencies.

- Prefer formulas, behavior notes, and test vectors over adding runtime
  dependencies.
- Do not add a dependency without explicit user approval.
- Do not copy or adapt implementation code from another project without
  checking its license, documenting attribution requirements, and getting
  explicit user approval.
- If an external library is used only for validation, document that in the
  research summary and test plan.

## Extension API

`simplechart.api` is the stable public import path for extension authors
(indicators and tools). It re-exports everything a plugin needs:
`ChartExtension`, `ChoiceParam`, `FloatParam`, `LINE_STYLE_OPTIONS`, `RENDER_CHART`,
`SeriesRender`, `HorizontalSegmentRender`, `VerticalLineRender`,
`HorizontalLineRender`, `PolylineRender`, `AxisPriceLabelRender`,
`FillBetweenRender`, `ToolIconLine`, `ToolIconSpec`,
`MarkerRender`, `ChartExtensionRender`, `ChartEvent`, `ChartExtensionAction`,
`ChartExtensionMutation`, `ChartExtensionConfig`, `ChartExtensionAddMode`,
`HitTestResult`, `DragSession`, `DrawingSession`, `DrawingToolResult`,
`register_extension`, `register_store_handler`, `all_extensions`,
`get_extension`, `OHLCVSeries`, `Bar`, `Timeframe`, `TradingHours`, `US_EQUITY`, `ChartExtensionStoreRecord`,
`ChartExtensionStoreContext`, `ChartExtensionStoreHandler`, `DrawingStore`,
`AxisPolicy`, `bars_for_n_days`, `daily_bar_date`, `daily_date_start`, `intraday_session_dates`, `timestamp_ms_to_bar_index`,
`SeriesArrays`, `series_arrays`, `PeriodUnit`, `PeriodView`, and
`smooth_intraday`. `ChartExtension` is the single base class for both
indicators and tools.

Internal package paths (`simplechart.extensions._base`,
`simplechart.extensions._registry`, etc.) are not part of the public
contract — they may change. External plugins must import only from
`simplechart.api`. Internal code (app layer, built-in indicators and tools)
may import from internals directly.

New extensions, including project indicators under `indicators/` and tools
under `tools/`, should import extension-facing APIs from `simplechart.api`
unless the task is explicitly to change framework internals.

## Where indicators live

- **Project indicators** — `indicators/`, as a `.py` file or a package directory
  with `__init__.py`. Use the dev install (see `AGENT-SETUP.md`).
- **Project tools** — interactive drawing tools (horizontal line, vertical line,
  trend line, poly-line, Fibonacci retracement, erase) live in `tools/`, as a
  package directory with `__init__.py`. Tools are chart extensions too; they
  load the same way indicators do.
- **User plugins** — `.py` files under `~/.simplechart/plugins/`. The normal
  install is sufficient when no compiled kernel is needed.

All locations load automatically on next launch — no manual controller
wiring required. The `register_extension()` call at the bottom of the
indicator file fires on import.

## Where themes live

- **Built-in themes** live in `app/themes/`. Use `app/themes/light.toml` as
  the reference for theme keys.
- **Project themes** live in the repository's root `themes/` folder and are
  available in development installs only. The folder is excluded from packaged installs.
- **Personal themes** live in `~/.simplechart/themes/` and override project
  themes with the same name, regardless of case.

## Where data providers live

Project data sources are packages under `providers/` with a module-level
`PROVIDER: ProviderSpec`. Startup discovers them before loading chart
extensions. Read the data provider skill and credential security contract
before adding or changing a source.

## Building new indicators, tools, and data providers

Canonical skill files walk through the full process: reading the right
reference files, deciding whether a compiled kernel is needed, implementing
each piece in order, and verifying the result.

| Extension type | Skill location | When to use |
|----------------|----------------|-------------|
| Compute indicator | `docs/skills/compute-indicator.md` | Ordinary chart overlays or panel indicators that primarily convert OHLCV data into arrays (SMA, EMA, RSI, MACD). |
| Interactive indicator | `docs/skills/interactive-indicator.md` | Indicators with context-menu actions, drag handles, persistent drawing state, per-series configuration/removal, or custom render output (AVWAP). |
| Drawing tool | `docs/skills/drawing-tool.md` | Interactive overlays the user places and manipulates on-chart via the toolbar (vertical line, Fibonacci retracement), with `DrawingStore`-backed persistence (`AxisPolicy` per timeframe/session axis). |
| Data provider | `docs/skills/data-provider.md` | Project data sources with declarative capabilities, connection settings, and an offline conformance test. |

Agent-specific skill directories (`.codex/skills`, `.claude/skills`,
`.gemini/skills`, and `.grok/skills`) contain forwarding files that point to
the canonical docs above.

Read the appropriate skill file before starting any indicator, tool, or
data provider work.
Before editing code, produce the spec requested by that skill file and
wait for approval.
Before installing an indicator or handing it to the user, run
`python -m simplechart.check_indicator <plugin.py | module.name>` and fix every `FAIL`.
