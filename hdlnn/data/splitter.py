import random
import logging
from typing import List, Dict, Tuple
from hdlnn.contracts.schemas import CanonicalFlow

logger = logging.getLogger(__name__)

def split_dataset(
    flows: List[CanonicalFlow],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    split_mode: str = "entity",
    stratify_attack_entities: bool = False,
) -> Tuple[List[CanonicalFlow], List[CanonicalFlow], List[CanonicalFlow]]:
    """Partitions flows into train, val, and test splits.

    Two modes are supported:

    * ``"entity"`` (default): entity-disjoint split. Each entity is assigned
      entirely to one of train / val / test. Existing behavior, unchanged.
    * ``"temporal\"``: train-past / test-future per entity. Each entity's flows
      are sorted by real timestamp ascending and cut index-based at 70% / 15% /
      15%, so the same entity legitimately appears in all three splits with
      strictly non-decreasing timestamps across train → val → test.

    ``stratify_attack_entities`` is an opt-in entity-mode comparison setting.
    It distributes attack-containing entities proportionally across splits;
    the default entity assignment remains unchanged.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-9:
        raise ValueError("Train, val, and test ratios must sum to 1.0")

    if split_mode not in ("entity", "temporal"):
        raise ValueError(f"split_mode must be 'entity' or 'temporal', got {split_mode!r}")

    # Group flows by entity_id
    entity_to_flows: Dict[str, List[CanonicalFlow]] = {}
    for flow in flows:
        entity_to_flows.setdefault(flow.entity_id, []).append(flow)

    # Sort flows chronologically for each entity and calculate dt (shared by both modes)
    for entity_id, entity_flows in entity_to_flows.items():
        entity_flows.sort(key=lambda f: f.timestamp)
        prev_time = None
        for flow in entity_flows:
            if prev_time is None:
                flow.dt = 0.0
            else:
                flow.dt = max(flow.timestamp - prev_time, 0.0)
            prev_time = flow.timestamp

    train_flows: List[CanonicalFlow] = []
    val_flows: List[CanonicalFlow] = []
    test_flows: List[CanonicalFlow] = []

    if split_mode == "temporal":
        # Per-entity index-based temporal cut: first 70% train, next 15% val, last 15% test.
        for entity_id in sorted(entity_to_flows.keys()):
            entity_flows = entity_to_flows[entity_id]
            n = len(entity_flows)
            train_cut = int(train_ratio * n)
            val_cut = train_cut + int(val_ratio * n)
            if n >= 3:
                train_cut = min(max(train_cut, 1), n - 2)
                val_cut = train_cut + int(val_ratio * n)
                val_cut = min(max(val_cut, train_cut + 1), n - 1)
            for idx, flow in enumerate(entity_flows):
                if idx < train_cut:
                    flow.split = "train"
                    train_flows.append(flow)
                elif idx < val_cut:
                    flow.split = "val"
                    val_flows.append(flow)
                else:
                    flow.split = "test"
                    test_flows.append(flow)
    else:
        unique_entities = sorted(list(entity_to_flows.keys()))
        threat_entities = {"10.0.0.901", "10.0.0.902"}
        random_entities = [e for e in unique_entities if e not in threat_entities]

        rng = random.Random(seed)
        if stratify_attack_entities:
            ratios = (train_ratio, val_ratio, test_ratio)
            split_entities = [set(), set(), set()]
            has_attacks = {
                entity_id: any(flow.label == 1 for flow in entity_to_flows[entity_id])
                for entity_id in random_entities
            }
            for contains_attacks in (False, True):
                group = [
                    entity_id
                    for entity_id in random_entities
                    if has_attacks[entity_id] == contains_attacks
                ]
                rng.shuffle(group)
                allocations = [int(ratio * len(group)) for ratio in ratios]
                remainders = [
                    (ratio * len(group) - allocations[index], index)
                    for index, ratio in enumerate(ratios)
                ]
                for _, index in sorted(remainders, reverse=True)[: len(group) - sum(allocations)]:
                    allocations[index] += 1
                if len(group) >= 3:
                    for index, count in enumerate(allocations):
                        if count == 0:
                            donor = max(range(3), key=allocations.__getitem__)
                            allocations[donor] -= 1
                            allocations[index] += 1

                offset = 0
                for split_index, count in enumerate(allocations):
                    split_entities[split_index].update(group[offset : offset + count])
                    offset += count

            train_entities, val_entities, test_entities = split_entities
            test_entities.update(threat_entities.intersection(unique_entities))
        else:
            # Preserve the existing entity-disjoint assignment when stratification is off.
            rng.shuffle(random_entities)
            num_entities = len(random_entities)

            if num_entities == 0:
                train_entities = set()
                val_entities = set()
                test_entities = set(unique_entities)
            elif num_entities == 1:
                train_entities = set(random_entities)
                val_entities = set()
                test_entities = set(threat_entities).intersection(unique_entities)
            elif num_entities == 2:
                train_entities = {random_entities[0]}
                val_entities = {random_entities[1]}
                test_entities = set(threat_entities).intersection(unique_entities)
            else:
                train_cut = int(train_ratio * num_entities)
                val_cut = train_cut + int(val_ratio * num_entities)

                if val_cut == train_cut:
                    val_cut = train_cut + 1
                if val_cut >= num_entities:
                    val_cut = num_entities - 1
                    if train_cut >= val_cut:
                        train_cut = val_cut - 1

                train_entities = set(random_entities[:train_cut])
                val_entities = set(random_entities[train_cut:val_cut])
                test_entities = set(random_entities[val_cut:])

                for te in threat_entities:
                    if te in entity_to_flows:
                        test_entities.add(te)

        for entity_id, entity_flows in entity_to_flows.items():
            if entity_id in train_entities:
                split_name = "train"
                split_list = train_flows
            elif entity_id in val_entities:
                split_name = "val"
                split_list = val_flows
            else:
                split_name = "test"
                split_list = test_flows

            for flow in entity_flows:
                flow.split = split_name
                split_list.append(flow)

    # Re-sort each final split list chronologically by timestamp
    train_flows.sort(key=lambda f: f.timestamp)
    val_flows.sort(key=lambda f: f.timestamp)
    test_flows.sort(key=lambda f: f.timestamp)

    logger.info(
        f"Split summary (split_mode={split_mode}): "
        f"Train={len(train_flows)} flows, "
        f"Val={len(val_flows)} flows, "
        f"Test={len(test_flows)} flows."
    )

    return train_flows, val_flows, test_flows
