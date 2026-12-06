from enum import StrEnum

import pandera.polars as pa
import polars as pl


class ActivityColumns(StrEnum):
    activity_id = "activity_id"
    timestamp = "timestamp"
    power = "power"
    heart_rate = "heart_rate"
    cadence = "cadence"
    speed = "enhanced_speed"
    altitude = "enhanced_altitude"
    distance = "distance"
    temperature = "temperature"
    position_lat = "position_lat"
    position_long = "position_long"


class Activity:
    cols = ActivityColumns
    schema = pa.DataFrameSchema(
        {
            ActivityColumns.activity_id: pa.Column(pl.String, nullable=False),
            ActivityColumns.timestamp: pa.Column(
                pl.Datetime("us", "UTC"), nullable=False
            ),
            ActivityColumns.power: pa.Column(pl.Int16, nullable=True),
            ActivityColumns.heart_rate: pa.Column(pl.Int16, nullable=True),
            ActivityColumns.cadence: pa.Column(pl.Int16, nullable=True),
            ActivityColumns.speed: pa.Column(pl.Float32, nullable=True),
            ActivityColumns.altitude: pa.Column(pl.Float32, nullable=True),
            ActivityColumns.distance: pa.Column(pl.Float32, nullable=True),
            ActivityColumns.temperature: pa.Column(pl.Int16, nullable=True),
            ActivityColumns.position_lat: pa.Column(pl.Float64, nullable=True),
            ActivityColumns.position_long: pa.Column(pl.Float64, nullable=True),
        },
        strict=True,
        coerce=False,
        ordered=True,
    )
