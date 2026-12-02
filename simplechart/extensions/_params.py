"""Parameter descriptors and unwrapping helpers for chart extensions."""

from dataclasses import dataclass
from typing import Any


LINE_STYLE_OPTIONS: list[str] = ["solid", "dash", "dot", "dash_dot"]


@dataclass
class ChoiceParam:
    """
    A parameter that must be one of a fixed set of string options.

    Extensions put this in their default_params() for any field that maps to
    a dropdown in the config dialog. The value and choices travel together so
    the dialog can reconstruct the combo box without knowing anything about
    the specific extension.
    """

    value: str
    options: list[str]


@dataclass(frozen=True)
class FloatParam:
    value: float
    minimum: float = 0.0
    maximum: float = 1_000_000.0
    step: float = 1.0
    decimals: int = 2


def choice_value(value: Any) -> str:
    if isinstance(value, ChoiceParam):
        return value.value
    return str(value)


def float_value(value: Any) -> float:
    if isinstance(value, FloatParam):
        return value.value
    return float(value)
