from pathlib import Path

from training.datamodels.activity import Activity
from training.ingest.ingest_fit_file import _fit_messages_to_dataframe, _parse_fit_file


def test_real_file_round_trip():
    msgs = _parse_fit_file(Path("tests/integration/data/fit_file.fit"))
    df = _fit_messages_to_dataframe(msgs, "abc")

    assert df.height > 0
    assert df[Activity.cols.timestamp].is_sorted()
    assert df[Activity.cols.activity_id][0] == "abc"
