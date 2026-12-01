"""Tests for the temporal split mode added in Wave 4.

Covers:
  * per-entity temporal windows never cross boundaries (train = past, test = future)
  * the per-entity time-ordering invariant holds under temporal mode
  * split_mode="entity" remains bit-for-bit unaffected (regression)
"""
from collections import Counter, defaultdict
import random

import pytest

from hdlnn.contracts.schemas import CanonicalFlow
from hdlnn.data.quality import audit_pipeline_leakage, verify_split_quality
from hdlnn.data.splitter import split_dataset


def _make_flows(entity_timestamps):
    """Build flows from {entity_id: [timestamps]} with label alternating."""
    flows = []
    for entity_id, timestamps in entity_timestamps.items():
        for i, ts in enumerate(timestamps):
            flows.append(
                CanonicalFlow(
                    entity_id=entity_id,
                    timestamp=float(ts),
                    dt=0.0,
                    categorical_fields={"proto": "tcp"},
                    numerical_fields={"dur": 1.0},
                    label=i % 2,
                    split="",
                )
            )
    return flows


def _assert_temporal_invariant(train, val, test):
    """Per entity: max(train.ts) <= min(val.ts) and max(val.ts) <= min(test.ts)."""
    by_split = {"train": train, "val": val, "test": test}
    by_entity = defaultdict(lambda: {s: [] for s in by_split})
    for split_name, flows in by_split.items():
        for f in flows:
            by_entity[f.entity_id][split_name].append(f)
    for entity_id, splits in by_entity.items():
        t, v, te = splits["train"], splits["val"], splits["test"]
        if not (t and v and te):
            continue
        assert max(f.timestamp for f in t) <= min(f.timestamp for f in v), entity_id
        assert max(f.timestamp for f in v) <= min(f.timestamp for f in te), entity_id


def test_temporal_windows_do_not_cross_entity_boundaries():
    """Each entity's flows are split by index into past/val/future; no future leak."""
    entities = {f"E{i}": list(range(i * 100, i * 100 + 20)) for i in range(5)}
    flows = _make_flows(entities)
    train, val, test = split_dataset(flows, split_mode="temporal")

    # Every flow keeps its original entity (no entity fabrication).
    assert Counter(f.entity_id for f in train + val + test) == Counter(
        f.entity_id for f in flows
    )

    # Per entity: flows are partitioned across the three splits.
    by_entity = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for split_name, flows_ in (("train", train), ("val", val), ("test", test)):
        for f in flows_:
            by_entity[f.entity_id][split_name] += 1

    for entity_id, counts in by_entity.items():
        total = sum(counts.values())
        assert total == 20, entity_id
        # Index-based 70/15/15 of 20 -> 14 / 3 / 3.
        assert counts["train"] == 14, (entity_id, counts)
        assert counts["val"] == 3, (entity_id, counts)
        assert counts["test"] == 3, (entity_id, counts)


def test_temporal_time_ordering_invariant_holds():
    """max(train.ts) <= min(val.ts) <= min(test.ts) for every entity."""
    entities = {f"E{i}": sorted(random.Random(i).sample(range(1000, 5000), 20)) for i in range(6)}
    flows = _make_flows(entities)
    train, val, test = split_dataset(flows, split_mode="temporal")
    _assert_temporal_invariant(train, val, test)


def test_temporal_split_assigns_one_flow_per_window_when_possible():
    flows = _make_flows({"small": [1.0, 2.0, 3.0]})

    train, val, test = split_dataset(flows, split_mode="temporal")

    assert [len(train), len(val), len(test)] == [1, 1, 1]
    _assert_temporal_invariant(train, val, test)


def test_temporal_quality_and_leakage_checks_pass():
    """verify_split_quality and audit_pipeline_leakage accept temporal mode."""
    entities = {f"E{i}": list(range(i * 50, i * 50 + 30)) for i in range(4)}
    flows = _make_flows(entities)
    train, val, test = split_dataset(flows, split_mode="temporal")
    assert verify_split_quality(train, val, test, split_mode="temporal") is True
    audit_pipeline_leakage(
        train, val, test,
        categorical_cols=["proto"],
        numerical_cols=["dur"],
        split_mode="temporal",
    )


def test_temporal_quality_and_audit_reject_out_of_order_flows():
    train = _make_flows({"E1": [10.0]})
    val = _make_flows({"E1": [9.0]})
    test = _make_flows({"E1": [11.0]})
    train[0].split = "train"
    val[0].split = "val"
    test[0].split = "test"

    assert verify_split_quality(train, val, test, split_mode="temporal") is False
    with pytest.raises(ValueError, match="CRITICAL TEMPORAL LEAKAGE"):
        audit_pipeline_leakage(
            train, val, test,
            categorical_cols=["proto"],
            numerical_cols=["dur"],
            split_mode="temporal",
        )


def test_temporal_quality_checks_train_test_order_when_validation_is_empty():
    train = _make_flows({"E1": [10.0]})
    test = _make_flows({"E1": [9.0]})
    train[0].split = "train"
    test[0].split = "test"

    assert verify_split_quality(train, [], test, split_mode="temporal") is False


def test_temporal_rejects_invalid_split_mode():
    flows = _make_flows({"E1": [1.0, 2.0]})
    with pytest.raises(ValueError):
        split_dataset(flows, split_mode="bogus")


def test_entity_mode_still_entity_disjoint():
    """Regression: entity mode keeps zero entity overlap between splits."""
    entities = {f"E{i}": list(range(i * 10, i * 10 + 10)) for i in range(12)}
    flows = _make_flows(entities)
    train, val, test = split_dataset(flows, split_mode="entity", seed=42)

    te = {f.entity_id for f in train}
    ve = {f.entity_id for f in val}
    te2 = {f.entity_id for f in test}
    assert not (te & ve)
    assert not (te & te2)
    assert not (ve & te2)
    assert verify_split_quality(train, val, test, split_mode="entity") is True
    audit_pipeline_leakage(
        train, val, test,
        categorical_cols=["proto"],
        numerical_cols=["dur"],
        split_mode="entity",
    )


def test_entity_mode_quality_still_rejects_entity_overlap():
    train = _make_flows({"E1": [1.0]})
    val = _make_flows({"E1": [2.0]})
    train[0].split = "train"
    val[0].split = "val"

    assert verify_split_quality(train, val, [], split_mode="entity") is False
    with pytest.raises(ValueError, match="Entity overlap"):
        audit_pipeline_leakage(
            train, val, [],
            categorical_cols=["proto"],
            numerical_cols=["dur"],
            split_mode="entity",
        )


def test_entity_mode_bit_for_bit_regression():
    """Same inputs + seed produce identical entity assignments across runs (deterministic)."""
    entities = {f"E{i}": list(range(i * 10, i * 10 + 10)) for i in range(12)}
    flows = _make_flows(entities)
    run1 = split_dataset([CanonicalFlow(
        entity_id=f.entity_id, timestamp=f.timestamp, dt=f.dt,
        categorical_fields=dict(f.categorical_fields), numerical_fields=dict(f.numerical_fields),
        label=f.label, split="") for f in flows], split_mode="entity", seed=42)
    run2 = split_dataset([CanonicalFlow(
        entity_id=f.entity_id, timestamp=f.timestamp, dt=f.dt,
        categorical_fields=dict(f.categorical_fields), numerical_fields=dict(f.numerical_fields),
        label=f.label, split="") for f in flows], split_mode="entity", seed=42)

    def signature(splits):
        return tuple(
            sorted((f.entity_id, round(f.timestamp, 6), f.label, f.split) for f in split_flows)
            for split_flows in splits
        )

    assert signature(run1) == signature(run2), "entity mode must be deterministic"


def test_entity_mode_preserves_seed_42_assignments():
    flows = _make_flows({f"E{i}": list(range(i * 10, i * 10 + 10)) for i in range(12)})
    train, val, test = split_dataset(flows, split_mode="entity", seed=42)

    assignments = {flow.entity_id: flow.split for split in (train, val, test) for flow in split}
    assert assignments == {
        "E0": "test",
        "E1": "test",
        "E2": "val",
        "E3": "train",
        "E4": "train",
        "E5": "train",
        "E6": "train",
        "E7": "train",
        "E8": "test",
        "E9": "train",
        "E10": "train",
        "E11": "train",
    }


def test_stratified_entity_mode_places_attack_entities_in_each_split():
    flows = _make_flows(
        {
            "normal_a": [1.0, 2.0],
            "normal_b": [3.0, 4.0],
            "normal_c": [5.0, 6.0],
            "normal_d": [7.0, 8.0],
            "attack_a": [9.0, 10.0],
            "attack_b": [11.0, 12.0],
            "attack_c": [13.0, 14.0],
            "attack_d": [15.0, 16.0],
        }
    )
    for flow in flows:
        flow.label = int(flow.entity_id.startswith("attack"))

    splits = split_dataset(
        flows,
        seed=42,
        split_mode="entity",
        stratify_attack_entities=True,
    )

    attack_entities_per_split = [
        {flow.entity_id for flow in split if flow.label == 1}
        for split in splits
    ]
    assert all(attack_entities_per_split)
    assert set.union(*attack_entities_per_split) == {
        "attack_a",
        "attack_b",
        "attack_c",
        "attack_d",
    }
    assert all(
        not ({flow.entity_id for flow in splits[i]} & {flow.entity_id for flow in splits[j]})
        for i, j in ((0, 1), (0, 2), (1, 2))
    )


def test_temporal_and_entity_modes_differ():
    """Temporal mode puts the same entity in all splits; entity mode does not."""
    entities = {f"E{i}": list(range(i * 10, i * 10 + 20)) for i in range(8)}
    flows = _make_flows(entities)

    t_train, t_val, t_test = split_dataset(flows, split_mode="temporal")
    e_train, e_val, e_test = split_dataset(flows, split_mode="entity", seed=42)

    # Temporal: every entity present in all three splits.
    all_t = set(f.entity_id for f in t_train + t_val + t_test)
    for entity_id in all_t:
        assert any(f.entity_id == entity_id for f in t_train)
        assert any(f.entity_id == entity_id for f in t_val)
        assert any(f.entity_id == entity_id for f in t_test)

    # Entity: each entity in exactly one split.
    e_all = {f.entity_id for f in e_train + e_val + e_test}
    for entity_id in e_all:
        in_splits = sum(
            1 for s in (e_train, e_val, e_test) if any(f.entity_id == entity_id for f in s)
        )
        assert in_splits == 1, entity_id


def test_default_split_mode_is_entity():
    """Calling without split_mode yields entity-disjoint behavior (backwards compatible)."""
    entities = {f"E{i}": list(range(i * 10, i * 10 + 10)) for i in range(6)}
    flows = _make_flows(entities)
    train, val, test = split_dataset(flows, seed=42)
    te = {f.entity_id for f in train}
    ve = {f.entity_id for f in val}
    te2 = {f.entity_id for f in test}
    assert not (te & ve or te & te2 or ve & te2)
