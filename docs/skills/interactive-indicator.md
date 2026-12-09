# Interactive Indicator Skill

Use this when creating or refactoring an interactive SimpleChart indicator:
drag handles, chart context actions, persistent drawing state, per-series
configuration/removal, or indicator-owned store behavior.

If the indicator only computes arrays from OHLCV data and is configured through
the normal indicator dialog, use `docs/skills/compute-indicator.md` instead.

If the work is a **toolbar drawing tool** the user places and manipulates on the
chart (vertical line, Fibonacci retracement) with `DrawingStore`-backed
timeframe/session persistence, use `docs/skills/drawing-tool.md` instead. This
skill is for interactive *indicators* (e.g. Anchored VWAP), which compute from
data, are added via context menu, and always persist.

**Core rule — extensions are stateless.** Keep state off `self` and pass it
through `params`, event or session objects, and store handlers as needed
(checked by C7 for covered indicators).

## Read First

Read these files before classifying the work:

- `simplechart/api.py` — public plugin API. Indicator behavior imports from here.
- `simplechart/plugins.py` — plugin loading model.
- `app/extension_runtime.py` — generic event/render/config/remove routing.
- `app/extension_store.py` — generic store-handler boundary.

After the indicator is classified, read only the reference files needed for the
capabilities you will implement:

- `indicators/avwap/__init__.py` — reference interactive indicator behavior.
- `indicators/avwap/anchor_store.py` — reference persistent store handler.
- `chart/plot_manager.py` and `chart/interactions.py` — generic chart rendering/input.

## Research

Before producing the implementation spec, research the indicator's accepted
definition, interaction model, and calculation method. Use primary or
authoritative technical references when available, and cite the sources used.

Distill the research into a concise user-facing summary that establishes shared
understanding before implementation. Include:

- What the indicator, tool, or drawing shows
- The exact equations, algorithm, or interaction rules
- Required input data and chart coordinates
- Timeframe/session assumptions
- Known variants and which variant(s) are in scope
- Persistence assumptions, if any
- External libraries checked, including name, URL, license, and whether they
  were used as formula references, validation references, adapted code, copied
  code, or proposed dependencies
- Ambiguities or choices the user must resolve

Prefer external libraries for formulas and validation.

## Indicator Spec

Put these decisions in one spec for approval before editing code.

```text
Indicator type:
Add mode:
Plot target:
Inputs:
Outputs / render keys:
Parameters:
Formula / algorithm:
Timeframe / session assumptions:
Context actions:
Drag / hit testing:
Per-series config / removal:
Persistence:
Kernel decision:
Plugin location:
Default indicator:
File plan:
Test plan:
```

## Non-Negotiable Boundaries

- Chart code renders primitives only. Never add indicator-specific chart branches.
- Chart interactions emit generic coordinates/events only.
- Runtime routes generic capabilities only. Never parse indicator-specific series keys.
- Controller orchestrates UI flow only. Never branch on indicator names.
- Indicator behavior imports from `simplechart.api`.
- Extension packages register themselves:
  - `register_extension(YourIndicator)`
  - `register_store_handler(YourStoreHandler)` when persistent/runtime state is needed
- Store handlers live with the indicator package, not in `app/`.
- Errors are handled by the host. Do not catch exceptions just to keep the
  app alive. When an extension or store-handler method raises, or an extension's
  drawing fails, SimpleChart logs the failure with secrets removed (exception
  type names and code locations, never the message text) and turns that
  extension off until restart, along
  with every extension registered by the same module when its store handler
  raises. Other extensions keep working. A plugin that raises while loading is
  rolled back and skipped. The exception's text is never displayed; the user
  sees only a fixed notice naming the extension's label.
- Plugins never receive credentials, and must not try to read them. Plugins
  are trusted code: they run in the app's process with its permissions.
- Numeric hot paths live in `_kernel.py` and take/return numpy arrays.
- Project plugins may be `.py` files or packages under `indicators/`. User
  plugins under `~/.simplechart/plugins/` are currently loaded as `.py` files.
- If an extension requires changes outside its own package or module, stop and
  treat each app, chart, runtime, data, or public API change as a separate
  boundary-specific side task. The same rule applies to new dependencies,
  copied or adapted code, and changes to approved behavior. Before editing,
  produce a short plan that names the boundary, explains why the extension-only
  change is insufficient, lists the proposed files, identifies behavioral risk,
  and defines focused tests. Wait for approval.

## Phase Gates

1. Share the questions and research summary. Wait for the user's answers.
2. Submit one spec for approval covering the formula, settings, keys, kernel
   decision, file plan, and test plan.
3. Build to the end without stopping, including tests and the indicator check.
4. The user tries the indicator in the app and accepts it.

If building needs a workaround, stop and report the cause.

## Implementation Order

1. Define the indicator behavior.
   - Implement `name`, `label`, `default_params`, and `compute` (returning `{}` if `render` draws everything directly).
   - Use stable render keys. Persistent objects need stable IDs in keys.
   - Prefer `render` when labels, colors, markers, handles, or per-object
     visual settings cannot be represented cleanly by the default compute path.
   - Use `ChartExtensionRender`, `SeriesRender`, and `MarkerRender`; add new
     primitives only when a real extension needs them.

2. Declare add capability.
   - `ChartExtensionAddMode.DIALOG` for normal config-dialog indicators.
   - `ChartExtensionAddMode.CONTEXT` for right-click chart actions.
   - `ChartExtensionAddMode.TOOLBAR` for drawing-mode tools.
   - `ChartExtensionAddMode.HIDDEN` for internal/helper extensions.

3. Add context actions if needed.
   - Implement `context_actions(...)`.
   - Implement `apply_action(...)` to return a `ChartExtensionMutation`.
   - Do not persist inside the indicator.

4. Add hit testing and drag behavior if needed.
   - Implement `hit_test(...)`, `begin_drag(...)`, `drag_to(...)`,
     `finish_drag(...)`, and `cancel_drag(...)`.
   - Drag preview returns render primitives only.
   - Finish/cancel returns mutations only.

5. Decide `history_lookback_days(params)` (default `None`: neither rendered
   nor hit-tested until the full history window arrives). Return the trading
   days needed before the first visible bar, or `0` when output is exact on a
   truncated series. Timestamp-anchored content (AVWAP) returns `0`, omits
   anchors older than the first loaded bar while
   `params["_history_complete"]` is `False` (an older anchor would resolve to
   bar 0 and draw wrongly), and sets
   `ChartExtensionRender.pending_history_start_ms` to the newest omitted anchor
   timestamp. The chart then loads older history until it reaches the anchor
   and re-renders; `_history_complete` becomes `True` only once nothing older
   exists.
   Content the extension chooses not to draw on a chart can be explained with
   `ChartExtensionRender.notice`, shown in the status bar (AVWAP: anchors more
   than 600 days back on intraday charts).

6. Add per-series behavior if needed.
   - `toggles_series_independently(...)`
   - `config_for_series(...)`
   - `apply_config_to_series(...)`
   - `remove_series(...)`

7. Add a store handler only if state must persist or be injected at runtime.
   - Put it under the indicator package.
   - Register it from the indicator package.
   - It handles mutations, active-state creation, cleanup, and param injection.
   - Runtime and controller must not know the handler exists.

8. Build a compiled kernel if the spec calls for one.
   - Use a kernel for recurrence relations where `result[i]` depends on
     `result[i-1]`.
   - Use a kernel for long numeric per-bar loops that cannot be expressed clearly
     with numpy vector operations.
   - Do not use a kernel for vectorized numpy operations, existing project
     helpers, or rolling/windowed calculations that are already clear without a
     custom loop unless profiling shows the indicator is hot.
   - Do not create a kernel for interaction, persistence, key construction, or
     small render-array assembly.

9. Verify. Run these checks yourself before installing the indicator or
   handing it to the user. They need no window or network.
   - Add focused tests for render keys, context action, drag, config/remove, and store behavior.
   - Run:
     `python -m pytest`
     `python -m compileall main.py app chart data indicators providers simplechart tools tests`
   - For a focused mypy check in the approved test plan, run
     `python -m mypy --follow-imports=skip path/to/touched_file.py`
   - Run the indicator check on the project module or the user plugin file.
     Check a user plugin while it is still a draft outside
     `~/.simplechart/plugins/`, because the app loads plugins from that
     folder at launch. Copy it there only after the check reports no `FAIL`.

     ```sh
     python -m simplechart.check_indicator indicators.sma
     python -m simplechart.check_indicator path/to/draft/my_indicator.py
     ```

     The check uses bars, daily references, and settings to verify dialog-added
     indicators. It prints `NOT COVERED` if the module registers a store handler,
     the indicator overrides a chart interaction hook, or it uses another add
     mode. Verify AVWAP-style indicators outside that scope with their own tests.
     A failing check leaves the indicator unfinished.

## Anti-Patterns

- Importing Qt, pyqtgraph, chart, controller, or runtime from an indicator behavior file.
- Adding `if extension_name == ...` outside the extension package.
- Adding `if series_key.startswith(...)` outside the indicator package.
- Persisting directly from an indicator behavior method.
- Creating a generic abstraction before a real indicator needs it.
- Adding a chart primitive speculatively.

## Fibonacci Retracement Acceptance Bar

Use Fibonacci to validate the pattern:

- It registers as a plugin.
- It has no chart/controller/runtime branches.
- It uses generic render primitives for levels, labels, and handles. If a needed
  primitive is missing, add the smallest generic primitive required by the
  indicator rather than a Fibonacci-specific chart branch.
- It owns context or toolbar add mode.
- It owns hit testing and drag sessions.
- Any persistence lives in a registered store handler under its package.
