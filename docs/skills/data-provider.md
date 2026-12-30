# Data Provider Skill

Use this when adding or changing a project data source. Read this file in full
before writing code.

## Step 1 — Read the contracts and exemplar

- [Credential Security Contract](../credential-security.md) — mandatory
  storage, dependency, and error-output rules.
- [Provider declaration](../../data/provider/spec.py),
  [provider interface](../../data/provider/base.py), and
  [discovery and validation](../../data/provider/registry.py) — supported
  declarations, methods, and validation rules.
- [Alpaca declaration](../../providers/alpaca/__init__.py) and
  [Alpaca implementation](../../providers/alpaca/implementation.py) — the
  exemplar for a credentialed provider with an optional SDK, connection
  templates, and feed-specific cache namespaces.

## Step 2 — Specify the provider

Produce a short spec and wait for user approval before coding. Include the
provider name and label, supported symbols and capabilities, the trading
hours of each kind of symbol, native timeframes and history limits,
connection IDs, namespaces, non-secret option
choices and defaults, credential field names, optional dependencies, the
activation check, Yahoo fallback behavior, and the offline test plan. Get
explicit approval for any new dependency.

## Step 3 — Declare the package

Create `providers/<name>/` and export one module-level
`PROVIDER: ProviderSpec` in `__init__.py`. Keep the declaration, factory, and
any symbol eligibility predicate there. Put the `DataProvider` subclass and
SDK integration in `implementation.py`, which the factory imports lazily.
List optional dependencies as `(import_name, distribution_name)` pairs in
`required_modules`. A missing SDK must leave the app and Yahoo available.

- List only implemented capabilities in the `frozenset[Capability]`.
  Override every declared capability's method and `native_timeframes()` if
  you provide bars. Implement a provider-owned `check_connection()` that
  exercises the actual connection and works within the declared capabilities.
- Give every `ConnectionTemplate` a stable ID equal to the provider name
  or starting with `<name>-`. The `availability-probe-` prefix is reserved.
- Declare each `NamespaceSpec` with the provider name or `<name>:<suffix>`,
  a label, and the option values that select it. Every valid connection option
  combination must resolve to exactly one namespace. Use empty selectors for
  a single namespace and set `comparable` for sources suitable for Compare Bars.
- Declare non-secret settings as `OptionField` entries with distinct
  `(value, label)` choices and a default from those choices. Use
  `user_editable` and template `fixed_options` to control which settings
  appear in the connection dialog. SQLite persists these choices.
- Set `older_history=OlderHistorySource(connection_id, options)` to fetch
  older intraday bars from another connection once the chart needs history
  before its cached bars. Both providers must declare `Capability.BARS`.
  The target must be a registered connection owned by a different provider
  with no `older_history` declaration. Supply options as a tuple of
  `(key, value)` pairs with unique keys, declared values, and no conflicts
  with the target template's fixed options. Omitted options use the target
  connection's defaults. Discovery skips an invalid declaration and shows a
  notice.
- Declare each credential as a `CredentialField` with a label and a
  unique key matching `[a-z][a-z0-9_]*`. Settings generates a masked input
  for each field. The factory receives the connection's validated
  `ProviderCredentials | None` from the registry. Read values with
  `credentials.get(key)` and pass them directly to the SDK. Production
  storage goes through `CredentialStore` to the OS keyring. Keep credentials
  out of configuration, environment variables, SQLite, representations,
  and error or log output.

Discovery validates the declaration and seals the registry before extension
plugins load. The app builds Settings and routes from these declarations.
No controller wiring is needed. Project provider packages and user plugin
files execute in the application process with its permissions. Any module
in that process can import `keyring` directly. Sealing and declarative
registration protect supported application paths from accidental or casual
misuse. Treat code in the project tree and `~/.simplechart/plugins` as
trusted in-process code. The plugin folder is only for chart extensions.

## Step 4 — Implement and route data

Return the models from `data/models.py`. Return bars oldest-first with
UTC-aware timestamps. Return news timestamps normalized to aware UTC, or
`None` for missing timestamps. Keep symbol and timeframe context in method
arguments. One provider instance is created per route activation and shared
concurrently across worker threads (chart loads, live refreshes, older-history
paging, and quotes), so any mutable client or transport state must be
thread-safe. The aggregator synthesizes only 39m and 65m, from 5m or 1m bars.
Temporary daily bars need native 5m bars.

An `older_history` connection is used only for eligible intraday symbols
with matching declared trading hours. The registry opens it for each
older-history request using the target connection's current credentials.
It calls `DataProvider.close()` when the request ends, including on failure
or cancellation. The default `close()` does nothing. Override it to release
any pooled connections or other resources that the provider owns.

Translate SDK failures using the error types in `data/provider/base.py`.
Pass the application-controlled arguments those types expect. When an error
type accepts a message, pass a string literal or an f-string whose only
interpolations are a `display_name` name or attribute. Provider packages
must not subclass `UserFacingError` or display or log exception text.
Unexpected failures receive fixed UI messages and metadata-only diagnostics
through the app.

Yahoo supplies undeclared capabilities and requests for symbols excluded by
`serves_symbol`. For example, a bars-and-profile provider gets quotes,
snapshots, company names, news, search, earnings, and dividends from Yahoo.
An empty result from a declared capability stays empty.
Alpaca serves US stock symbols of one to five letters with an optional
`.A`, `.B`, `.C`, `.U`, or `.WS` suffix. Yahoo serves symbols outside
that format. Compare Bars applies the same eligibility rules.

## Price basis

Chart bars use split-only prices on every source and timeframe. Yahoo chart
history uses `Close` with `auto_adjust=False`. Alpaca chart requests use
`Adjustment.SPLIT`.

The watchlist and Level 1 quotes have their own data paths. On a dividend
ex-date, the watchlist can show a different change and percentage change from
the chart's close-to-close move.

**Short answer for a user who asks:** the watchlist's last price matches the
chart. On the day a stock goes ex-dividend, the watchlist's change can differ
from the chart. Yahoo's watchlist download compares today's price with a
previous close that has been lowered by the dividend. The chart shows the
previous close at the price that actually traded. Neither is wrong; they
answer different questions. The gap equals the dividend per share and
disappears the next trading day.

- Yahoo's batch watchlist download and its daily-history fallback request
  `auto_adjust=True`. The two latest valid closes from that adjusted series
  supply the snapshot's last price and previous close. SimpleChart subtracts
  the previous close from the last price and divides by the previous close
  to calculate the percentage change. A cash dividend can lower the prior
  close used in both calculations.
- Yahoo's fast-info path uses `lastPrice` and prefers
  `regularMarketPreviousClose` over `previousClose`. yfinance normally gets
  these fields from history with `auto_adjust=False`. The secondary
  `previousClose` field can come from extended-hours history. yfinance can
  also fall back to Yahoo quote metadata. SimpleChart computes change and
  percentage change from those fields. It tries the adjusted daily-history
  fallback when fast-info cannot provide a usable percentage change. Yahoo
  Level 1 uses Yahoo's quote fields. If the quoted change is missing, the
  app computes change and percentage change from the quote prices when
  available.
- Alpaca snapshots and Level 1 quotes use the latest trade price, or the
  daily bar's close when the trade is missing, and the previous daily bar's
  close. The app requests the snapshot feed and uses the prices as returned
  without applying a dividend adjustment. It computes both changes from
  those prices.

COST's USD 30 special dividend went ex on 2026-11-24. The chart's
2026-11-23 close was USD 1,097.91. Yahoo's dividend-adjusted history used
USD 1,067.91 for that previous close. If the ex-date last price were
USD 1,067.91, a Yahoo watchlist snapshot using adjusted history would show
USD 0.00 and 0.00%, while the move between the chart's split-only prices
would be minus USD 30.00 and about minus 2.73%.

Close the old application before opening the upgraded version. On first open,
the cache migration drops old-basis Yahoo daily and weekly history and all
Alpaca bar history, along with their fetch coverage, pending basis changes,
and bar corrections. Affected charts download history again on demand. Yahoo
intraday history and saved drawings are preserved. Horizontal lines, trend
lines, and polylines saved at old-basis prices can sit away from the repriced
candles by the accumulated dividend adjustments. AVWAP anchors and earnings
and dividend markers keep their existing behavior.

## Trading hours

Declare `trading_hours: Callable[[str], TradingHours | None]` on `ProviderSpec`
whenever a provider serves anything beyond US stocks; omitting it (default
`US_EQUITY`) only passes conformance if `serves_symbol` restricts the provider
to US stocks. Days-based indicators, pivots, smoothing, 5-Day Marker, and
temporary daily bars use this declaration alone. The callable must be offline,
pure, stable across repeated calls, case/whitespace insensitive, and must not
import the SDK or `implementation.py`. Return `None` for unknown hours (Eastern
dates, no temporary daily bars, `39m`/`65m` on the US-equity grid).

Fields on `TradingHours` (`data/trading_hours.py`):

- `timezone`, `open`, `close` — exchange `tzinfo` and local open/close times
  (`00:00` and `00:00` for a 24-hour session).
- `open_previous_day` — `True` when a session opens the evening before (e.g.
  futures at 18:00 ET).
- `weekdays` — `frozenset[int]` of session weekdays (`0` = Mon .. `6` = Sun).
- `rollover` — local time when the trading date advances (`00:00` day, `18:00`
  evening futures).
- `core` — optional `(start, end)` local daytime window that gates observed
  missing-session detection (`observed_session_dates`); it does **not** drive
  bar-to-date assignment, which rolls by `weekdays` and available daily rows
  when `regular_session_only=False`.
- `regular_session_only` — `True` selects regular-session bar filtering,
  smoothing, polling, and settlement (whose clocks assume same-day hours);
  `False` enables weekday/closure rolling and the 3-day recent daily refetch.
- `early_close` — callable returning a date's early local close time or `None`.
- `closing_gap` — `timedelta` before `close` where the venue sends no bars
  (used as the temporary-daily completeness threshold).
- `stock_session` — `True` enables synthesized `39m`/`65m` aligned to `open`;
  `False` disables them.

Daily and weekly dates are read as the **later of the UTC date and
exchange-local date** (`daily_bar_date`). Stamp daily bars at local or UTC
midnight of the session date (strictly increasing, declared weekdays) and
weekly bars at local or UTC midnight of Monday, covering the daily weeks.

Minimal declaration:

```python
_TOKYO = TradingHours(
    timezone=ZoneInfo("Asia/Tokyo"), open=time(9, 0), close=time(15, 30),
    open_previous_day=False, weekdays=frozenset(range(5)), rollover=time.min,
    core=None, regular_session_only=False, closing_gap=timedelta(minutes=5),
    stock_session=True,
)
PROVIDER = ProviderSpec(..., trading_hours=lambda s: _TOKYO if s.strip().upper().endswith(".T") else None)
```

Register at least one offline adapter sample in `SAMPLES_BY_PROVIDER` inside
`tests/test_trading_hours_conformance.py` (with any raw recordings under
`tests/fixtures/trading_hours/<provider>/`, real timestamps and synthetic OHLCV
preserving `null` gaps):

```python
"acme": (
    ConformanceSample("acme", "tokyo_week", "7203.T", TradingHoursFacts(
        frozenset(range(5)), stock_session=True, regular_session_only=False, core=None,
        complete_sessions=(_s("2026-11-24", "2026-11-24T00:00", "2026-11-24T06:30", "2026-11-24T06:15"),),
        closed_dates=_d("2026-11-23"),
        session_dates=(_p("2026-11-23T14:30", "2026-11-23"), _p("2026-11-23T15:30", "2026-11-24"), _p("2026-11-23T16:30", "2026-11-24")),
        daily_dates=_d("2026-11-20", "2026-11-24", "2026-11-25"),
    ), _fetch_acme_tokyo),
)
```

Write `TradingHoursFacts` from the exchange's published schedule, not from
production code. Choose dates that exercise the calendar: mark only full,
unclipped sessions in `complete_sessions` with UTC open/close bounds and one
complete date's last bar start (leave clipped, halted, thin, or unpublished
dates out so they get inside-bounds checks only); include a holiday or weekend
in `closed_dates`; include both sides of a clock change and an early close
where applicable; and put `session_dates` instants just before and after
rollover (plus inside the no-trade gap). The structural check runs discovery,
normalization, stability, and `early_close` in an isolated child process
(`-I -B`) with SDK/implementation imports and Python `socket` blocked — a
regression check, not a sandboxing proof.

## Step 5 — Verify

In the project's dev environment, run the discovered-provider conformance
checks and the application integration example.

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q -p no:cacheprovider tests/test_data_provider_boundaries.py
QT_QPA_PLATFORM=offscreen python -m pytest -q -p no:cacheprovider tests/test_trading_hours_conformance.py
QT_QPA_PLATFORM=offscreen python -m pytest -q -p no:cacheprovider tests/test_data_provider_integration.py
```

Model a provider-specific integration test on
`test_discovered_provider_works_through_mainwindow_settings`. Use the
production discovery function, the real MainWindow and Settings, an injected
in-memory keyring backend with synthetic credentials, and offline SDK
fixtures. For a provider declaring NEWS, add a raw response fixture to the
conformance test so it runs your real news parser.

- [ ] Discovery accepts the declaration, and every capability and the
  connection check have an implementation.
- [ ] Trading hours pass the conformance check with at least one registered
  sample.
- [ ] Settings shows the expected connection, choice controls, and masked
  credentials. Saving and activating work through the production path.
- [ ] Data and source labels come from the expected provider, including
  Yahoo fallback. News timestamps satisfy the UTC contract.
- [ ] Credential values stay out of SQLite and its sidecars, logs,
  representations, and error messages.
- [ ] Conformance and integration tests run offline. Ruff and mypy pass.
