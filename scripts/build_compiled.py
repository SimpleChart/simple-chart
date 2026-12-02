"""
scripts/build_compiled.py

Compiles the modules listed in pyproject.toml [tool.simplechart.compile]
to native C extensions using mypyc.

Run from the project root:
    python scripts/build_compiled.py

What it does:
  1. Reads the target module paths from pyproject.toml
  2. Converts dotted module paths to file paths (e.g. indicators.ema._kernel
     → indicators/ema/_kernel.py)
  3. Runs mypyc once per target

Each target gets its own mypyc invocation. Compiling several modules in
one invocation makes mypyc emit a shared runtime library at the project
root that every .so imports by name; that library is importable only when
the project root is on sys.path, which the console-script launcher does
not provide. A single-module build places its runtime library inside the
target's own package, where it imports through the package path.

The compiled .so files are placed alongside the .py source files.
Python imports the .so instead of the .py whenever the .so is present,
and does not fall back to the .py if the .so fails to import. Delete
the .so files to revert to interpreted mode.
"""

import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

# Project root is one level up from this script.
ROOT = Path(__file__).parent.parent


def read_targets() -> list[str]:
    """Read compile targets from pyproject.toml."""
    toml_path = ROOT / "pyproject.toml"
    with open(toml_path, "rb") as f:
        config = tomllib.load(f)

    raw_targets: Any = (
        config
        .get("tool", {})
        .get("simplechart", {})
        .get("compile", {})
        .get("targets", [])
    )

    if not raw_targets:
        print("No compile targets found in pyproject.toml. Nothing to do.")
        sys.exit(0)

    return [str(target) for target in raw_targets]


def module_to_path(module: str) -> Path:
    """Convert a dotted module path to a .py file path relative to ROOT."""
    return ROOT / Path(module.replace(".", "/")).with_suffix(".py")


def main() -> None:
    targets = read_targets()

    # Verify all target files exist before invoking mypyc.
    missing = [t for t in targets if not module_to_path(t).exists()]
    if missing:
        for m in missing:
            print(f"Error: source file not found for target '{m}'")
            print(f"  Expected: {module_to_path(m)}")
        sys.exit(1)

    print(f"Compiling {len(targets)} module(s) with mypyc:")
    for t in targets:
        print(f"  {t}")

    # mypyc is invoked as a module so it uses the same Python interpreter
    # that is running this script (important in virtual environments).
    target_paths = [
        str(module_to_path(target).relative_to(ROOT))
        for target in targets
    ]
    for target_path in target_paths:
        cmd = [sys.executable, "-m", "mypyc", target_path]
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            print(f"\nBuild failed for {target_path}. See mypyc output above for details.")
            sys.exit(result.returncode)

    print("\nBuild succeeded.")
    print("Run 'simplechart' to launch with compiled extensions.")


if __name__ == "__main__":
    main()
