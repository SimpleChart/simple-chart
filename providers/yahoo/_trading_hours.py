import re
from dataclasses import replace
from datetime import UTC, time, timedelta
from zoneinfo import ZoneInfo

from data.trading_hours import US_EQUITY, TradingHours


_FUTURES = TradingHours(
    timezone=US_EQUITY.timezone,
    open=time(18),
    close=time(17),
    open_previous_day=True,
    weekdays=US_EQUITY.weekdays,
    rollover=time(18),
    core=(US_EQUITY.open, US_EQUITY.close),
    regular_session_only=False,
    stock_session=False,
)
_CRYPTO = TradingHours(
    timezone=UTC,
    open=time.min,
    close=time.min,
    open_previous_day=False,
    weekdays=frozenset(range(7)),
    rollover=time.min,
    core=None,
    regular_session_only=False,
    stock_session=False,
)


def _weekday_hours(
    zone: str,
    opening: str,
    closing: str,
    gap_minutes: int = 0,
    *,
    stock_session: bool = True,
) -> TradingHours:
    return TradingHours(
        timezone=ZoneInfo(zone),
        open=time.fromisoformat(opening),
        close=time.fromisoformat(closing),
        open_previous_day=False,
        weekdays=US_EQUITY.weekdays,
        rollover=time.min,
        core=None,
        regular_session_only=False,
        closing_gap=timedelta(minutes=gap_minutes),
        stock_session=stock_session,
    )


# Checked against Yahoo's 5m bars on 2026-12-01. The last number is the closing
# auction, when Yahoo usually sends no bars.
_EXCHANGES = {
    "TO": _weekday_hours("America/Toronto", "09:30", "16:00"),
    "L": _weekday_hours("Europe/London", "08:00", "16:30"),
    "DE": _weekday_hours("Europe/Berlin", "09:00", "17:30"),
    "F": _weekday_hours("Europe/Berlin", "08:00", "22:00"),
    "PA": _weekday_hours("Europe/Paris", "09:00", "17:30"),
    "AS": _weekday_hours("Europe/Amsterdam", "09:00", "17:30"),
    "MI": _weekday_hours("Europe/Rome", "09:00", "17:30"),
    "MC": _weekday_hours("Europe/Madrid", "09:00", "17:30"),
    "SW": _weekday_hours("Europe/Zurich", "09:00", "17:30", 10),
    "ST": _weekday_hours("Europe/Stockholm", "09:00", "17:30"),
    "BR": _weekday_hours("Europe/Brussels", "09:00", "17:40"),
    "CO": _weekday_hours("Europe/Copenhagen", "09:00", "17:00"),
    "OL": _weekday_hours("Europe/Oslo", "09:00", "16:20"),
    "HE": _weekday_hours("Europe/Helsinki", "10:00", "18:30"),
    "AX": _weekday_hours("Australia/Sydney", "10:00", "16:15"),
    "NZ": _weekday_hours("Pacific/Auckland", "10:00", "17:00", 15),
    "T": _weekday_hours("Asia/Tokyo", "09:00", "15:30", 5),
    "HK": _weekday_hours("Asia/Hong_Kong", "09:30", "16:10"),
    "SS": _weekday_hours("Asia/Shanghai", "09:30", "15:00"),
    "SZ": _weekday_hours("Asia/Shanghai", "09:30", "15:00"),
    "TW": _weekday_hours("Asia/Taipei", "09:00", "13:30", 5),
    "NS": _weekday_hours("Asia/Kolkata", "09:15", "15:30"),
    "BO": _weekday_hours("Asia/Kolkata", "09:15", "15:30"),
    "SI": _weekday_hours("Asia/Singapore", "09:00", "17:00"),
    "SA": _weekday_hours("America/Sao_Paulo", "10:00", "17:00"),
    "IS": _weekday_hours("Europe/Istanbul", "09:30", "18:00"),
    "VI": _weekday_hours("Europe/Vienna", "09:00", "17:30"),
}

_US_INDEX = replace(US_EQUITY, regular_session_only=False)
_INDEXES = {
    "^GSPC": _US_INDEX,
    "^DJI": _US_INDEX,
    "^IXIC": _US_INDEX,
    "^NDX": _US_INDEX,
    "^RUT": _US_INDEX,
    "^SOX": _US_INDEX,
    "^VIX": _weekday_hours("America/Chicago", "02:00", "15:15", stock_session=False),
    "^FTSE": _EXCHANGES["L"],
    "^GDAXI": _EXCHANGES["DE"],
    "^N225": _weekday_hours("Asia/Tokyo", "09:00", "15:30"),
    "^HSI": _EXCHANGES["HK"],
}
_CURRENCIES = _weekday_hours("Europe/London", "00:00", "00:00", stock_session=False)
_US_STOCK = re.compile(r"[A-Z]{1,5}(?:-[A-Z]{1,2})?")
_CRYPTO_PAIR = re.compile(r"[A-Z0-9]+-(?:USD|EUR|GBP|JPY|CAD|AUD)")


def trading_hours(symbol: str) -> TradingHours | None:
    normalized = symbol.strip().upper()
    if normalized.endswith("=F"):
        return _FUTURES
    if _CRYPTO_PAIR.fullmatch(normalized):
        return _CRYPTO
    if _US_STOCK.fullmatch(normalized):
        return US_EQUITY
    if normalized.endswith("=X"):
        return _CURRENCIES
    if normalized.startswith("^"):
        return _INDEXES.get(normalized)
    return _EXCHANGES.get(normalized.rpartition(".")[2]) if "." in normalized else None
