import logging
from typing import Dict, List
from hdlnn.contracts.schemas import CanonicalFlow

logger = logging.getLogger(__name__)


def _temporal_ordering_issues(
    train_flows: List[CanonicalFlow],
    val_flows: List[CanonicalFlow],
    test_flows: List[CanonicalFlow],
) -> List[str]:
    flows_by_split: Dict[str, Dict[str, List[CanonicalFlow]]] = {
        "train": {},
        "val": {},
        "test": {},
    }
    for split_name, flows in (
        ("train", train_flows),
        ("val", val_flows),
        ("test", test_flows),
    ):
        for flow in flows:
            flows_by_split[split_name].setdefault(flow.entity_id, []).append(flow)

    issues = []
    entities = set().union(*(set(by_entity) for by_entity in flows_by_split.values()))
    for entity_id in entities:
        train = flows_by_split["train"].get(entity_id, [])
        val = flows_by_split["val"].get(entity_id, [])
        test = flows_by_split["test"].get(entity_id, [])

        if len(train) + len(val) + len(test) >= 3 and not (train and val and test):
            issues.append(
                f"entity {entity_id} has at least three flows but is missing a temporal split"
            )
        if train and val and max(f.timestamp for f in train) > min(f.timestamp for f in val):
            issues.append(
                f"entity {entity_id} max train timestamp exceeds min val timestamp"
            )
        if train and test and max(f.timestamp for f in train) > min(f.timestamp for f in test):
            issues.append(
                f"entity {entity_id} max train timestamp exceeds min test timestamp"
            )
        if val and test and max(f.timestamp for f in val) > min(f.timestamp for f in test):
            issues.append(
                f"entity {entity_id} max val timestamp exceeds min test timestamp"
            )
    return issues


def verify_split_quality(
    train_flows: List[CanonicalFlow],
    val_flows: List[CanonicalFlow],
    test_flows: List[CanonicalFlow],
    split_mode: str = "entity",
) -> bool:
    """Performs rigorous quality checks on dataset splits to ensure data integrity and prevent leakage.

    ``split_mode`` controls the entity-overlap rule:

    * ``"entity"`` (default): train / val / test must be entity-disjoint (zero overlap).
    * ``"temporal\"``: the same entity intentionally appears in all three splits
      (train-past / test-future). The overlap rule is replaced by a per-entity
      time-ordering invariant: max(train.timestamp) <= min(val.timestamp) and
      max(val.timestamp) <= min(test.timestamp).
    """
    success = True

    # 1. Entity overlap check (Leakage prevention) — entity mode only.
    if split_mode == "entity":
        train_entities = {f.entity_id for f in train_flows}
        val_entities = {f.entity_id for f in val_flows}
        test_entities = {f.entity_id for f in test_flows}

        overlap_train_val = train_entities.intersection(val_entities)
        overlap_train_test = train_entities.intersection(test_entities)
        overlap_val_test = val_entities.intersection(test_entities)

        if overlap_train_val:
            logger.error(f"Leakage detected: {len(overlap_train_val)} entities overlap between Train and Val splits.")
            success = False
        if overlap_train_test:
            logger.error(f"Leakage detected: {len(overlap_train_test)} entities overlap between Train and Test splits.")
            success = False
        if overlap_val_test:
            logger.error(f"Leakage detected: {len(overlap_val_test)} entities overlap between Val and Test splits.")
            success = False
    elif split_mode == "temporal":
        # Temporal mode allows overlap but validates each available time boundary.
        for issue in _temporal_ordering_issues(train_flows, val_flows, test_flows):
            logger.error("Temporal order violated: %s", issue)
            success = False
    else:
        raise ValueError(f"split_mode must be 'entity' or 'temporal', got {split_mode!r}")

    # 2. General constraints checks
    all_splits = [("Train", train_flows), ("Val", val_flows), ("Test", test_flows)]
    for split_name, flows in all_splits:
        for idx, flow in enumerate(flows):
            # Check split match
            if flow.split != split_name.lower():
                logger.error(f"[{split_name}] Flow at index {idx} has incorrect split tag: {flow.split}")
                success = False

            # Check binary label
            if flow.label not in (0, 1):
                logger.error(f"[{split_name}] Flow at index {idx} has invalid label: {flow.label}")
                success = False

            # Check delta time dt is valid
            if flow.dt < 0.0:
                logger.error(f"[{split_name}] Flow at index {idx} has negative dt: {flow.dt}")
                success = False

            # Check numeric values are valid (no NaN/Inf)
            for num_key, num_val in flow.numerical_fields.items():
                if num_val != num_val:  # NaN check
                    logger.error(f"[{split_name}] Flow at index {idx} numerical field '{num_key}' is NaN.")
                    success = False
                # check for inf
                if num_val == float('inf') or num_val == float('-inf'):
                    logger.error(f"[{split_name}] Flow at index {idx} numerical field '{num_key}' is Infinite.")
                    success = False

    if success:
        logger.info("All split quality and leakage checks passed successfully.")
    else:
        logger.error("Quality checks failed. Review error logs.")
    
    return success

def audit_pipeline_leakage(
    train_flows: List[CanonicalFlow],
    val_flows: List[CanonicalFlow],
    test_flows: List[CanonicalFlow],
    categorical_cols: List[str],
    numerical_cols: List[str],
    split_mode: str = "entity",
) -> None:
    """Rigorous cybersecurity audit to verify zero feature leakage of labels or post-attack artifacts."""
    # 1. Verify target columns are not in input feature lists
    target_cols = {"label", "attack_cat", "id", "response_status", "explicit_alert"}
    for col in categorical_cols:
        if col in target_cols:
            raise ValueError(f"CRITICAL LEAKAGE: Target column '{col}' is present in categorical_columns!")
    for col in numerical_cols:
        if col in target_cols:
            raise ValueError(f"CRITICAL LEAKAGE: Target column '{col}' is present in numerical_columns!")

    # 2. Entity-disjointness check — entity mode only.
    if split_mode == "entity":
        train_entities = {f.entity_id for f in train_flows}
        val_entities = {f.entity_id for f in val_flows}
        test_entities = {f.entity_id for f in test_flows}

        overlap_train_val = train_entities.intersection(val_entities)
        overlap_train_test = train_entities.intersection(test_entities)
        overlap_val_test = val_entities.intersection(test_entities)

        if overlap_train_val:
            raise ValueError(f"CRITICAL LEAKAGE: Entity overlap between Train and Val: {overlap_train_val}")
        if overlap_train_test:
            raise ValueError(f"CRITICAL LEAKAGE: Entity overlap between Train and Test: {overlap_train_test}")
        if overlap_val_test:
            raise ValueError(f"CRITICAL LEAKAGE: Entity overlap between Val and Test: {overlap_val_test}")
    elif split_mode == "temporal":
        for issue in _temporal_ordering_issues(train_flows, val_flows, test_flows):
            raise ValueError(f"CRITICAL TEMPORAL LEAKAGE: {issue}")
    else:
        raise ValueError(f"split_mode must be 'entity' or 'temporal', got {split_mode!r}")

    logger.info(
        f"Cybersecurity leakage audit passed (split_mode={split_mode}): "
        "target label isolation verified."
    )
