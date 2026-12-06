from enum import StrEnum

import pandera.polars as pa
import polars as pl


class RideColumns(StrEnum):
    ride_id = "ride_id"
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


class Ride:
    cols = RideColumns
    schema = pa.DataFrameSchema(
        {
            RideColumns.ride_id: pa.Column(pl.String, nullable=False),
            RideColumns.timestamp: pa.Column(pl.Datetime("us", "UTC"), nullable=False),
            RideColumns.power: pa.Column(pl.Int16, nullable=True),
            RideColumns.heart_rate: pa.Column(pl.Int16, nullable=True),
            RideColumns.cadence: pa.Column(pl.Int16, nullable=True),
            RideColumns.speed: pa.Column(pl.Float32, nullable=True),
            RideColumns.altitude: pa.Column(pl.Float32, nullable=True),
            RideColumns.distance: pa.Column(pl.Float32, nullable=True),
            RideColumns.temperature: pa.Column(pl.Int16, nullable=True),
            RideColumns.position_lat: pa.Column(pl.Float64, nullable=True),
            RideColumns.position_long: pa.Column(pl.Float64, nullable=True),
        },
        strict=True,
        coerce=False,
        ordered=True,
    )
