"""Create a time-spread UNSW-NB15 sample with a maximum row count per entity."""

import argparse
import csv
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Set, Tuple


def _spread_indices(count: int, cap: int) -> Set[int]:
    selected_count = min(count, cap)
    if selected_count == 1:
        return {(count - 1) // 2}
    return {
        math.floor(index * (count - 1) / (selected_count - 1) + 0.5)
        for index in range(selected_count)
    }


def sample_per_entity(
    input_path: Path,
    output_path: Path,
    cap_per_entity: int,
) -> Tuple[int, Dict[str, int]]:
    if cap_per_entity < 1:
        raise ValueError("cap_per_entity must be greater than zero")

    entity_counts: Counter[str] = Counter()
    with input_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "srcip" not in reader.fieldnames:
            raise ValueError(f"{input_path} must have a srcip column")
        for row in reader:
            entity_counts[row["srcip"]] += 1
        fieldnames = reader.fieldnames

    selected_indices = {
        entity: _spread_indices(count, cap_per_entity)
        for entity, count in entity_counts.items()
    }
    positions: Counter[str] = Counter()
    selected_counts: Counter[str] = Counter()
    output_rows = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="unsw_nb15_entity_sample_", dir=output_path.parent
    ) as temporary_directory:
        temporary_output = Path(temporary_directory) / output_path.name
        with input_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            with temporary_output.open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=fieldnames)
                writer.writeheader()
                for row in reader:
                    entity = row["srcip"]
                    position = positions[entity]
                    if position in selected_indices[entity]:
                        writer.writerow(row)
                        selected_counts[entity] += 1
                        output_rows += 1
                    positions[entity] += 1
        os.replace(temporary_output, output_path)

    if selected_counts != Counter({entity: len(indices) for entity, indices in selected_indices.items()}):
        raise RuntimeError("The sampled entity counts did not match the selected timeline positions")
    return output_rows, dict(selected_counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("datasets/UNSW-NB15_raw49_merged.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/UNSW-NB15_raw49_entity_sample.csv"),
    )
    parser.add_argument("--cap-per-entity", type=int, default=5_000)
    args = parser.parse_args()

    rows, counts = sample_per_entity(args.input, args.output, args.cap_per_entity)
    print(
        f"Selected {rows:,} rows from {len(counts)} entities "
        f"(cap={args.cap_per_entity:,} per entity): {args.output}"
    )


if __name__ == "__main__":
    main()
