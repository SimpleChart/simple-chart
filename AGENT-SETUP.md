# Agent Setup Notes

This repository is installed from source, not packaged as a native installer.

## Default Agent Workflow

1. Clone the repository.
2. Read `README.md`.
3. Read `pyproject.toml`.
4. Create a Python 3.14 virtual environment.
5. Install with `python -m pip install -e .` for normal app use, or
   `python -m pip install -e ".[dev]"` if you will build extensions, run tests,
   type-check, or compile kernels.
6. Launch with `simplechart`.
7. On Linux only, if the user wants a menu launcher, run:
   `python scripts/install_linux_desktop.py`
8. On macOS, `setup.sh` creates a desktop `.app` launcher automatically. For an
   existing installation, run `.venv/bin/python scripts/install_macos_app.py`.
   Desktop launches discard routine output; use `simplechart` in a terminal
   for diagnostics.

## Dev install — when to use it

Use `pip install -e ".[dev]"` whenever you will:

- build a custom extension: compute indicator, interactive indicator, or drawing
  tool
- build any user plugin that needs a compiled kernel
- run `pytest`
- run `mypy`
- run `ruff` or audit dead code with `vulture`
- compile kernels via `scripts/build_compiled.py`

The dev extras add:

- `pytest`, `pytest-qt` and `pytest-xdist` — verification; tests run headless
  and in parallel by default (`-n 0` runs them in one process)
- `mypy` — type checking and mypyc compilation
- `ruff` — fast linting
- `vulture` — dead-code audit tool; review findings manually
- `setuptools` — required by the mypyc build step in
  `scripts/build_compiled.py`

The normal install is sufficient for plain `.py` user plugins dropped into
`~/.simplechart/plugins/` that do not need compiled kernels or tests.

## Agent Rules

- Prefer the documented install flow.
- Do not introduce PyInstaller, py2app, cx_Freeze, or other packaging tools
  unless the user explicitly asks for packaging work.
- Do not hard-code user-specific paths into source files.
- Keep platform-specific changes minimal and explain them before applying them.
- If setup fails, fix the smallest concrete issue blocking launch on that host.
- Never troubleshoot a provider by placing credentials in environment
  variables, SQLite, config files, command-line arguments, or source files.
  Follow the non-negotiable contract in `docs/credential-security.md`.

## Important Files

- `README.md` — human-facing install and troubleshooting instructions
- `AGENTS.md` — project conventions, domain vocabulary, and the
  `simplechart.api` contract; read this before editing code
- `pyproject.toml` — dependencies, dev extras, mypyc compile targets, and the
  `simplechart` CLI entry point
- `docs/credential-security.md` — mandatory credential storage and provider
  dependency rules
- `docs/skills/compute-indicator.md` — step-by-step skill file for compute
  indicators
- `docs/skills/interactive-indicator.md` — step-by-step skill file for
  interactive indicators (drag handles, context actions, persistent state)
- `docs/skills/drawing-tool.md` — step-by-step skill file for toolbar drawing
  tools (horizontal/vertical/trend lines, poly-line, Fibonacci retracement,
  erase)
- `docs/skills/data-provider.md` — step-by-step skill file for adding or
  modifying project data providers
- `scripts/build_compiled.py` — compiles mypyc indicator kernels listed in
  `pyproject.toml`
- `scripts/install_linux_desktop.py` — optional Linux desktop integration that
  writes the installed launcher with the active environment's `simplechart`
  path
- `scripts/install_macos_app.py` — creates the macOS desktop `.app` launcher
- `scripts/create_shortcut.ps1` — creates the Windows desktop shortcut
- `io.simplechart.SimpleChart.desktop` — generic desktop entry used by the
  Linux install helper
