import hashlib

from data.cache._migrations import _SCHEMA_PATH, _SCHEMA_SHA256, _SCHEMA_VERSION


def test_schema_sql_matches_recorded_digest() -> None:
    actual = hashlib.sha256(_SCHEMA_PATH.read_bytes()).hexdigest()
    assert actual == _SCHEMA_SHA256, (
        "data/schema.sql changed without bumping _SCHEMA_VERSION "
        f"(currently {_SCHEMA_VERSION}) and updating _SCHEMA_SHA256 "
        f"in data/cache/_migrations.py (actual digest: {actual})."
    )
