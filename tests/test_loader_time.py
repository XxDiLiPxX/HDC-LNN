import csv

from hdlnn.data.loaders import _load_csv_as_flows


def _write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _load(path, schema_columns, entity_column="srcip"):
    return _load_csv_as_flows(
        csv_path=path,
        categorical_columns=[entity_column],
        numerical_columns=["dur"],
        label_column="label",
        entity_id_column=entity_column,
        schema_columns=schema_columns,
    )


def test_real_timestamp_column_produces_real_deltas(tmp_path):
    path = tmp_path / "flows.csv"
    _write(
        path,
        ["srcip", "stime", "dur", "label"],
        [
            ["10.1.1.1", 1000, 5, 0],
            ["10.1.1.1", 1007, 5, 0],
            ["10.1.1.1", 1021, 5, 1],
            ["10.2.2.2", 2000, 5, 0],
            ["10.2.2.2", 2003, 5, 0],
        ],
    )

    flows = _load(path, ["srcip", "stime", "dur", "label"])

    assert all(flow.time_source == "real" for flow in flows)
    assert [flow.timestamp for flow in flows] == [1000.0, 1007.0, 1021.0, 2000.0, 2003.0]
    # dt is the per-entity delta between real timestamps, not accumulated duration.
    assert [flow.dt for flow in flows] == [0.0, 7.0, 14.0, 0.0, 3.0]
    assert [flow.timestamp for flow in flows] != [5.0, 10.0, 15.0, 20.0, 25.0]


def test_missing_timestamp_column_falls_back_to_synthetic(tmp_path):
    path = tmp_path / "flows.csv"
    _write(
        path,
        ["srcip", "dur", "label"],
        [["10.1.1.1", 2, 0], ["10.1.1.1", 3, 0]],
    )

    flows = _load(path, ["srcip", "dur", "label"])

    assert all(flow.time_source == "synthetic" for flow in flows)
    assert [flow.timestamp for flow in flows] == [2.0, 5.0]
    assert [flow.dt for flow in flows] == [0.0, 0.0]


def test_declared_timestamp_column_absent_from_csv_stays_synthetic(tmp_path):
    path = tmp_path / "flows.csv"
    _write(path, ["srcip", "dur", "label"], [["10.1.1.1", 2, 0]])

    flows = _load(path, ["ts", "srcip", "dur", "label"])

    assert all(flow.time_source == "synthetic" for flow in flows)


def test_iso_timestamp_is_parsed(tmp_path):
    path = tmp_path / "flows.csv"
    _write(
        path,
        ["srcip", "ts", "dur", "label"],
        [
            ["10.1.1.1", "2024-01-01T00:00:00Z", 5, 0],
            ["10.1.1.1", "2024-01-01T00:00:10Z", 5, 0],
        ],
    )

    flows = _load(path, ["srcip", "ts", "dur", "label"])

    assert all(flow.time_source == "real" for flow in flows)
    assert flows[1].dt == 10.0


def test_millisecond_epoch_is_normalised(tmp_path):
    path = tmp_path / "flows.csv"
    _write(
        path,
        ["srcip", "stime", "dur", "label"],
        [
            ["10.1.1.1", 1700000000000, 5, 0],
            ["10.1.1.1", 1700000002500, 5, 0],
        ],
    )

    flows = _load(path, ["srcip", "stime", "dur", "label"])

    assert flows[1].timestamp - flows[0].timestamp == 2.5
    assert flows[1].dt == 2.5
