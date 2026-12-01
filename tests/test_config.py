from pathlib import Path

from hdlnn.common.config import load_config

REPO = Path(__file__).resolve().parents[1]


def test_dataset_yaml_name_propagates_into_data_block():
    cfg = load_config(REPO / "configs" / "base.yaml", REPO / "configs" / "dataset_kdd.yaml")
    assert cfg.get("dataset_name") == "kdd"
    assert cfg.data.get("dataset_name") == "kdd"


def test_base_default_is_kept_without_override():
    cfg = load_config(REPO / "configs" / "base.yaml")
    assert cfg.data.get("dataset_name") == "unsw_nb15"


def test_raw49_override_propagates():
    cfg = load_config(REPO / "configs" / "base.yaml", REPO / "configs" / "dataset_unsw_nb15_raw49.yaml")
    assert cfg.data.get("dataset_name") == "unsw_nb15_raw49"
