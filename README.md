![The Simple Chart UI](img/simple-chart2.png?v=1)

# Simple Chart

Simple Chart is a free desktop stock charting application for swing traders with a 
clean and intuitive UI for works for equites, futures, and crypto.  No more paying 
for a subscription to use Anchored VWAP or limited configuration indicators. 
The app comes with customizable indicators and drawing tools, along with a robust API for creating
[custom extensions](#custom-extensions) using the AI agent of your choice.  
A single app that lets you use your favorite indicators on equities, crypto, and futures.  

Included indicators:

- Daily Simple Moving Average
- Simple Moving Average
- Daily Exponential Moving Average
- Anchored VWAP
- Daily Pivot Points
- Daily Relative Strength Index (RSI)
- 5-Day Moving Average
- 5-Day Marker
- Bollinger Bands

Included drawing tools:

- Horizontal Line
- Vertical Line
- Trend Line
- Poly-Line
- Fibonacci Retracement
- Erase

For usage guidance, see the [Simple Chart Help Guide](HELP.md).

The app runs locally from this source repository on Linux, MacOS, and Windows.
It uses Python 3.14, and was built natively on Linux and seems to work well on
both MacOS and Windows.

## Quick Start

The setup process has four basic steps:

1. Create a virtual environment with Python 3.14.
2. Clone this repository.
3. Install the app into the virtual environment.
4. Launch Simple Chart.

Windows users can use `setup.bat`. MacOS and Linux users can use `setup.sh`.
Manual setup commands are also included below.


## Linux Setup

For Linux, `setup.sh` installs `uv`, creates a Python 3.14 virtual environment, and installs
Simple Chart in that environment.

From the project folder, run:

```bash
sh setup.sh
```

To launch on Linux, or on macOS with terminal diagnostics:

```bash
. .venv/bin/activate
simplechart
```


## MacOS

For macOS, the easiest path is the included `setup.sh` file. It
installs `uv` if needed, creates a Python 3.14 virtual environment, and installs
Simple Chart in that environment.

On macOS, setup also creates **Simple Chart.app** on your desktop with the app icon. Double-click it to launch the app. 
If you move the project folder then rerun setup to refresh the environment and launcher. 
You can also drag the launcher to the Dock.

To "install" the app: 

1. Clone or download this repository.
2. Run `sh setup.sh`
3. Wait until it says setup is complete.  A shortcut will appear on your desktop.
4. Double-click the **Simple Chart** desktop shortcut to launch the app.



## Windows Setup

For Windows, the easiest path is the included `setup.bat` file. It installs
`uv` if needed, creates a Python 3.14 virtual environment, and installs Simple
Chart in that environment, then creates a desktop shortcut with the app icon.

1. Clone or download this repository.
2. Open the project folder in File Explorer.
3. Double-click `setup.bat`.
4. Wait until it says setup is complete.  A shortcut will appear on your desktop.
5. Double-click the **Simple Chart** desktop shortcut to launch the app.

Keep the project folder in place after setup. If you move it, rerun `setup.bat`
to refresh the environment and shortcut. 



## Manual Setup

Use this path if you prefer managing the environment yourself.

First, create and activate a Python 3.14 virtual environment.

macOS and Linux:

```bash
python3.14 -m venv .venv
. .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install and launch the app:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
simplechart
```

If `python3.14` or `py -3.14` is not available, install Python 3.14 first or use
a Python version manager such as `pyenv` or `uv`.

With `uv`, the setup can be as short as:

```bash
uv venv --python 3.14
uv pip install -e .
```

Then activate the environment and launch:

```bash
. .venv/bin/activate
simplechart
```

On Windows, you can launch the `uv` environment directly:

```powershell
.\.venv\Scripts\simplechart.exe
```

## Credential Security

Provider API credentials are stored only in the current user's operating-
system credential store: Windows Credential Locker, macOS Keychain, or a
supported Linux keyring. SimpleChart does not store credentials in its SQLite
database, environment variables, config files, command-line arguments, or an
automatic plaintext or in-memory fallback.

If secure credential storage or a provider dependency is unavailable, that
provider is disabled and Yahoo remains available. Each operating-system user
and computer must configure its own provider credentials.

See [Credential Security Contract](docs/credential-security.md) for the full
storage and provider implementation rules.

## Launch Options

By default, Simple Chart stores its local database here:

- macOS and Linux: `~/.simplechart/simplechart.db`
- Windows: `%USERPROFILE%\.simplechart\simplechart.db`

To use a different database file:

```bash
simplechart --db /path/to/simplechart.db
```

To launch with a specific registered data-provider connection ID (default is `yfinance`):

```bash
simplechart --provider yfinance
```

Alpaca supplies US stock data, including dot-suffixed class shares such as
`BRK.B`. Yahoo Finance supplies data for other symbols, including crypto,
futures, currencies, indexes, and foreign stocks. Company and fund names are
also resolved through Yahoo Finance, stored in the provider-neutral SQLite
reference table, and refreshed automatically after 30 days. A failed refresh
keeps the last known name and is retried later.

## Optional Linux Launcher

Running from a terminal after `pip install -e .` is enough to use the app.

On Linux, you can also install a desktop menu launcher:

```bash
python scripts/install_linux_desktop.py
```

Run that command from the same virtual environment where Simple Chart was
installed. If the launcher does not appear immediately, log out and back in or
restart the desktop shell.

## Troubleshooting

### `simplechart` command not found

The virtual environment is probably not active, or the install did not finish.
Activate the environment and reinstall:

```bash
python -m pip install -e .
```

On Windows, you can also launch directly without activating:

```powershell
.\.venv\Scripts\simplechart.exe
```

### Wrong Python version

Simple Chart requires Python 3.14. Check the active Python version:

```bash
python --version
```

If the version is not 3.14, create a new virtual environment using Python 3.14
and reinstall the app.

### The chart window does not open

If the desktop launcher fails during startup, it displays an error dialog and
writes stack locations to `~/.simplechart/startup-error.log` on macOS or
`%USERPROFILE%\.simplechart\startup-error.log` on Windows.
Exception messages and local variables are omitted to keep credentials out of
the diagnostic file.

Launch the app from a terminal so any error message stays visible. Common causes
are an incomplete dependency install, running outside a desktop environment, or
using the wrong Python environment.

### Windows setup cannot install `uv`

The setup script downloads `uv` using PowerShell. If that step fails, the most
common causes are no internet connection, antivirus quarantine, or organization
policy blocking PowerShell downloads. The script prints manual install options
when this happens.

## Custom Extensions

Simple Chart includes a public extension API at `simplechart.api`. Custom
indicators can be added as project plugins under `indicators/`; drawing tools
live under `tools/`. Plain user plugins can be added under
`~/.simplechart/plugins/`.

For extension development, install the development extras:

```bash
python -m pip install -e ".[dev]"
```

Then read:

- `AGENTS.md` for project conventions and the public extension API contract
- `docs/skills/compute-indicator.md` for standard computed indicators
- `docs/skills/interactive-indicator.md` for interactive indicators with drag
  handles, context actions, and persistent state (e.g. Anchored VWAP)
- `docs/skills/drawing-tool.md` for toolbar drawing tools (horizontal/vertical/trend
  lines, poly-line, Fibonacci retracement) with per-tool timeframe/session persistence
- `docs/skills/data-provider.md` for adding or modifying project data providers

## Development Notes

This repository is intentionally source-installed. It does not currently ship
native installers. Windows setup creates a desktop shortcut; macOS setup creates
a small `.app` launcher. Both use the source installation and its virtual
environment rather than bundling Python or dependencies.

Useful commands:

```bash
python -m pytest
python -m mypy main.py app chart data simplechart tools indicators providers tests
python -m ruff check .
python -m compileall main.py app chart data indicators providers simplechart tools tests
python scripts/build_compiled.py
```

`pytest` runs headless and in parallel across CPU cores; add `-n 0` to run in
one process, for example with `--pdb`.

For periodic dead-code review, run `python -m vulture main.py app chart data simplechart indicators tools providers` and review the findings manually; Qt callbacks, pyqtgraph overrides, and public extension APIs can appear as false positives.

### Chart-load timing log

An opt-in timing log records how long each step of a chart load takes, for
diagnosing slow loads in real sessions. It is off by default and costs nothing
when off. Enable it for one launch:

```bash
SIMPLECHART_LOAD_TIMING=1 simplechart
```

Each step is appended as one line to `~/.simplechart/diagnostics/load-timing.log`
(private directory and file, rotated at 1 MB with 3 backups):

```text
2026-11-06T14:13:57 gen=12 XBI 5m recent_delivered +842ms
```

Fields: wall-clock time, load generation, symbol, timeframe, step, and
milliseconds since the user action. Steps include `load_requested`,
`dispatched`, `worker_started`, `provider_ready`, `daily_refs_done`,
`recent_fetched`, `recent_delivered`, `render_done`, `event_loop_resumed`,
`interim_history_merged`, `history_fetched`, `history_delivered`, `merge_done`
and `error_delivered`. Nothing else is written: no URLs, request parameters,
provider details, errors, or credentials. Any write failure disables the log
for the session without affecting the load. Delete the file when finished.

Compiled `.so` extension files are build artifacts generated by mypyc for hot
numeric indicator kernels. The Python source files remain the source of truth.

## License

This project is licensed under the PolyForm Noncommercial License 1.0.0. It is free to use for personal, educational, and noncommercial purposes. Commercial use, repackaging, or selling of this software is strictly prohibited. See the [LICENSE](LICENSE) file for the full text.
