from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AnchorRecord:
    symbol: str
    anchor_ts: int
    label: str
    color: str
    line_width: float = 2.0
    line_style: str = "solid"
    show_anchor: bool = False
    anchor_id: int | None = None


def avwap_anchor_key(anchor: AnchorRecord) -> str:
    if anchor.anchor_id is not None:
        return f"avwap_anchor_{anchor.anchor_id}"
    return f"avwap_anchor_ts_{anchor.anchor_ts}"
