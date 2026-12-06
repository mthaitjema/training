from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import polars as pl
import pytest

from training.datamodels.activity import Activity
from training.ingest.ingest_fit_file import _fit_messages_to_dataframe, _get_activity_id

if TYPE_CHECKING:
    from garmin_fit_sdk.mesgs import FitMessages

START = datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)


def make_messages(records: list[dict[Any, Any]]) -> FitMessages:
    return cast("FitMessages", {"record_mesgs": records})


def record(second: int = 0, **fields: Any) -> dict[Any, Any]:
    """A record `second` seconds after START. Fields default to a plausible activity."""
    base: dict[Any, Any] = {
        "timestamp": START + timedelta(seconds=second),
        "power": 200,
        "heart_rate": 140,
        "cadence": 90,
    }
    base.update(fields)
    return base


def test_columns_match_schema_in_order_and_dtype():
    df = _fit_messages_to_dataframe(make_messages([record()]), "abc")

    expected = {str(n): c.dtype.type for n, c in Activity.schema.columns.items()}
    assert df.schema == pl.Schema(expected)


def test_activity_id_is_set_on_every_row():
    msgs = make_messages([record(0), record(1), record(2)])

    df = _fit_messages_to_dataframe(msgs, "abc")

    assert df[Activity.cols.activity_id].to_list() == ["abc"] * 3


def test_missing_fields_become_null():
    # no temperature, speed, gps etc. in the record
    df = _fit_messages_to_dataframe(make_messages([record()]), "abc")

    assert df[Activity.cols.temperature].to_list() == [None]
    assert df[Activity.cols.position_lat].to_list() == [None]


def test_unknown_int_keys_and_developer_fields_are_ignored():
    # regression: the SDK emits int-keyed unknown fields and a developer_fields dict
    rec = record(**{"253": 1, "developer_fields": {0: 12.5}})
    rec[104] = 42  # int key, as the SDK emits for unknown fields

    df = _fit_messages_to_dataframe(make_messages([rec]), "abc")

    assert df.columns == [str(n) for n in Activity.schema.columns]
    assert df.height == 1


def test_semicircles_are_converted_to_degrees():
    # 2**30 semicircles is a quarter turn: 90 degrees; 2**29 is 45 degrees
    rec = record(position_lat=2**30, position_long=-(2**29))

    df = _fit_messages_to_dataframe(make_messages([rec]), "abc")

    assert df[Activity.cols.position_lat][0] == pytest.approx(90.0)
    assert df[Activity.cols.position_long][0] == pytest.approx(-45.0)


def test_rows_without_timestamp_are_dropped():
    msgs = make_messages([record(0), record(1, timestamp=None), record(2)])

    df = _fit_messages_to_dataframe(msgs, "abc")

    assert df.height == 2


def test_duplicate_timestamps_keep_first():
    msgs = make_messages([record(0, power=100), record(0, power=999), record(1)])

    df = _fit_messages_to_dataframe(msgs, "abc")

    assert df.height == 2
    assert df[Activity.cols.power].to_list()[0] == 100


def test_output_is_sorted_by_timestamp():
    msgs = make_messages([record(2), record(0), record(1)])

    df = _fit_messages_to_dataframe(msgs, "abc")

    assert df[Activity.cols.timestamp].is_sorted()
    assert df.height == 3


def test_float_values_are_cast_to_schema_int_dtype():
    df = _fit_messages_to_dataframe(make_messages([record(power=200.0)]), "abc")

    assert df[Activity.cols.power].dtype == pl.Int16
    assert df[Activity.cols.power][0] == 200


@pytest.mark.parametrize("messages", [make_messages([]), cast("FitMessages", {})])
def test_no_records_returns_empty_typed_frame(messages):
    df = _fit_messages_to_dataframe(messages, "abc")

    assert df.height == 0
    assert df.schema == pl.Schema(
        {str(n): c.dtype.type for n, c in Activity.schema.columns.items()}
    )


def test_result_passes_schema_validation():
    msgs = make_messages(
        [record(i, position_lat=2**29, position_long=2**29) for i in range(3)]
    )

    df = _fit_messages_to_dataframe(msgs, "abc")

    Activity.schema.validate(df)  # raises if the output drifts from the schema


def test_get_activity_id_returns_unique_id_for_different_file_contents(
    tmp_path,
) -> None:
    # Given: two files with different contents
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    path1 = Path(tmp_path, "a.txt")
    path2 = Path(tmp_path, "b.txt")

    # When: the activity ID is created
    id1 = _get_activity_id(path1)
    id2 = _get_activity_id(path2)

    # Then: the IDs are not the same
    assert id1 != id2, "IDs must be unique based on file contents"
    # Then: the ID consists of 16 characters
    assert len(id1) == 16, "IDs must consist of 16 characters"


def test_get_activity_id_returns_same_id_for_same_file_contents(tmp_path) -> None:
    # Given: two files with the same contents
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("a")
    path1 = Path(tmp_path, "a.txt")
    path2 = Path(tmp_path, "b.txt")

    # When: the activity ID is created
    id1 = _get_activity_id(path1)
    id2 = _get_activity_id(path2)

    # Then: the IDs are the same
    assert id1 == id2, "IDs must be the same for same file contents"
