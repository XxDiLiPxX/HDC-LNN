"""Merge and globally sort the four headerless UNSW-NB15 raw CSV files."""

import argparse
import csv
import heapq
import math
import os
import tempfile
from pathlib import Path
from typing import Iterable, List, Tuple

import yaml


def _parse_stime(value: str, source: Path, row_number: int) -> float:
    try:
        timestamp = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid stime in {source} at row {row_number}: {value!r}") from exc
    if not math.isfinite(timestamp):
        raise ValueError(f"Invalid stime in {source} at row {row_number}: {value!r}")
    return timestamp


def _write_sorted_chunk(rows: List[Tuple[float, List[str]]], path: Path) -> None:
    rows.sort(key=lambda item: item[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows(([timestamp, *row] for timestamp, row in rows))


def merge_raw_files(
    input_files: Iterable[Path],
    output_path: Path,
    columns: List[str],
    chunk_size: int = 50_000,
) -> Tuple[int, int, int]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if "stime" not in columns or "srcip" not in columns:
        raise ValueError("The configured columns must include stime and srcip")

    stime_index = columns.index("stime")
    srcip_index = columns.index("srcip")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="unsw_nb15_raw49_sort_", dir=output_path.parent
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        chunk_paths = []
        rows: List[Tuple[float, List[str]]] = []
        chunk_number = 0

        for source in input_files:
            with source.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                for row_number, row in enumerate(reader, start=1):
                    if len(row) != len(columns):
                        raise ValueError(
                            f"Expected {len(columns)} columns in {source} row {row_number}, "
                            f"found {len(row)}"
                        )
                    timestamp = _parse_stime(row[stime_index], source, row_number)
                    rows.append((timestamp, row))
                    if len(rows) >= chunk_size:
                        chunk_path = temporary_path / f"chunk_{chunk_number:05d}.csv"
                        _write_sorted_chunk(rows, chunk_path)
                        chunk_paths.append(chunk_path)
                        chunk_number += 1
                        rows = []

        if rows:
            chunk_path = temporary_path / f"chunk_{chunk_number:05d}.csv"
            _write_sorted_chunk(rows, chunk_path)
            chunk_paths.append(chunk_path)

        chunk_streams = [path.open("r", encoding="utf-8", newline="") for path in chunk_paths]
        try:
            chunk_readers = [csv.reader(stream) for stream in chunk_streams]
            heap = []
            for chunk_index, reader in enumerate(chunk_readers):
                row = next(reader, None)
                if row is not None:
                    heapq.heappush(heap, (float(row[0]), chunk_index, row[1:]))

            temporary_output = temporary_path / "merged.csv"
            entity_counts = {}
            row_count = 0
            with temporary_output.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                while heap:
                    _, chunk_index, row = heapq.heappop(heap)
                    writer.writerow(row)
                    entity = row[srcip_index]
                    entity_counts[entity] = entity_counts.get(entity, 0) + 1
                    row_count += 1

                    next_row = next(chunk_readers[chunk_index], None)
                    if next_row is not None:
                        heapq.heappush(
                            heap,
                            (float(next_row[0]), chunk_index, next_row[1:]),
                        )
            os.replace(temporary_output, output_path)
        finally:
            for stream in chunk_streams:
                stream.close()

    return row_count, len(entity_counts), sum(count >= 17 for count in entity_counts.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    config_path = repository_root / "configs" / "dataset_unsw_nb15_raw49.yaml"
    with config_path.open("r", encoding="utf-8") as stream:
        columns = yaml.safe_load(stream)["columns"]

    input_files = [
        repository_root / "datasets" / f"UNSW-NB15_{part}.csv"
        for part in range(1, 5)
    ]
    for path in input_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required raw UNSW-NB15 file not found: {path}")

    output_path = repository_root / "datasets" / "UNSW-NB15_raw49_merged.csv"
    rows, entities, entities_ge_17 = merge_raw_files(
        input_files, output_path, columns, chunk_size=args.chunk_size
    )
    print(
        f"Merged {rows:,} rows, {entities} entities "
        f"({entities_ge_17} with at least 17 flows): {output_path}"
    )


if __name__ == "__main__":
    main()
