from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from garmin_fit_sdk import Decoder, Stream

from training.constants.settings import ACTIVITIES, RAW_DATA
from training.datamodels.activity import Activity

if TYPE_CHECKING:
    from garmin_fit_sdk.mesgs import FitMessages  # stub only, never runs

SEMICIRCLE = 180 / 2**31


def ingest(path: Path) -> None:
    """Read the .fit file at the specified path and write to the data/activities
    directory as parquet."""
    activity_id = _get_activity_id(path)
    out = ACTIVITIES / f"{activity_id}.parquet"
    if out.exists():
        return
    msgs = _parse_fit_file(path)
    _fit_messages_to_dataframe(msgs, activity_id).write_parquet(out)


def _get_activity_id(path: Path) -> str:
    """Create an ID based on a hash of the file contents."""
    return hashlib.blake2b(path.read_bytes(), digest_size=8).hexdigest()


def _parse_fit_file(path: Path) -> FitMessages:
    """Decode the fit file into FitMessages. Raises the first error it finds."""
    decoder = Decoder(Stream.from_file(str(path)))
    messages, errors = decoder.read(
        apply_scale_and_offset=True,
        convert_datetimes_to_dates=True,
        convert_types_to_strings=True,
        enable_crc_check=True,
        expand_sub_fields=True,
        expand_components=True,
        merge_heart_rates=True,
    )
    if errors:
        raise errors[0]

    return messages


def _fit_messages_to_dataframe(messages: FitMessages, activity_id: str) -> pl.DataFrame:
    """Convert the record messages to a DataFrame that conforms to the
    Activity schema."""
    dtypes = {
        str(name): col.dtype.type for name, col in Activity.schema.columns.items()
    }

    # Keep only wanted string-keyed fields. The SDK also emits unknown fields keyed
    # by int field ID and a "developer_fields" dict, which Polars can't ingest.
    wanted = [name for name in dtypes if name != Activity.cols.activity_id]
    rows = [
        {name: record.get(name) for name in wanted}
        for record in messages.get("record_mesgs", [])
    ]
    if not rows:
        return pl.DataFrame(schema=dtypes)

    raw = pl.DataFrame(rows, infer_schema_length=None)

    df = raw.with_columns(
        pl.col(name).cast(dtypes[name], strict=False) for name in wanted
    )

    df = (
        df.with_columns(
            pl.col(Activity.cols.position_lat) * SEMICIRCLE,
            pl.col(Activity.cols.position_long) * SEMICIRCLE,
            pl.lit(activity_id, dtype=pl.String).alias(Activity.cols.activity_id),
        )
        .drop_nulls(Activity.cols.timestamp)
        .unique(Activity.cols.timestamp, keep="first")
        .sort(Activity.cols.timestamp)
        .select(list(dtypes))
    )
    return Activity.schema.validate(df)


if __name__ == "__main__":
    for f in sorted(RAW_DATA.glob("*.fit")):
        ingest(f)
