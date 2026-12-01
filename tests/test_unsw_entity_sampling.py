import csv

from scripts.sample_unsw_nb15_per_entity import sample_per_entity


def test_per_entity_sampling_spreads_selected_rows_over_timeline(tmp_path):
    source = tmp_path / "source.csv"
    output = tmp_path / "sample.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["srcip", "stime"])
        writer.writeheader()
        for entity, count in (("A", 10), ("B", 3), ("C", 1)):
            for timestamp in range(count):
                writer.writerow({"srcip": entity, "stime": timestamp})

    rows, counts = sample_per_entity(source, output, cap_per_entity=3)

    assert rows == 7
    assert counts == {"A": 3, "B": 3, "C": 1}
    with output.open(newline="", encoding="utf-8") as stream:
        sampled = list(csv.DictReader(stream))
    a_timestamps = [int(row["stime"]) for row in sampled if row["srcip"] == "A"]
    assert a_timestamps == [0, 5, 9]
