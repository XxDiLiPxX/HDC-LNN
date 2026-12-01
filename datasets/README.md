# Datasets Directory

This folder holds the cybersecurity benchmark flow datasets used for training, evaluation, and empirical comparison across all models.

## Pre-Packaged Benchmark Datasets

Primary benchmark datasets are included directly in this repository for out-of-the-box evaluation and reproduction:
- UNSW-NB15: `UNSW_NB15_testing-set.csv` (primary 30,000-flow evaluation benchmark)
- KDD and NSL-KDD: `kdd_test.csv` (primary KDD test benchmark)
- ToN-IoT: `ton-iot.csv` (IoT network telemetry benchmark)

## UNSW-NB15 Raw49 Temporal Experiment Data

The four raw flow files, `UNSW-NB15_1.csv` through `UNSW-NB15_4.csv`, are the only dataset currently verified end-to-end with real `stime` and `srcip` fields reaching the loader and supporting temporal splitting through `configs/dataset_unsw_nb15_raw49.yaml`. The merge utility, [`scripts/merge_unsw_nb15_raw49.py`](../scripts/merge_unsw_nb15_raw49.py), combines and globally sorts them into `UNSW-NB15_raw49_merged.csv` (2,540,047 rows, 43 entities; 41 entities have at least 17 flows).

The comparison dataset `UNSW-NB15_raw49_entity_sample.csv` was produced with [`scripts/sample_unsw_nb15_per_entity.py`](../scripts/sample_unsw_nb15_per_entity.py), using `--cap-per-entity 1000`. It contains 29,161 rows across all 43 entities, selected across each entity's timeline and the full recorded 2015 time range.

**Known limitation:** only 4 of the 43 raw49 entities contain attack flows. Results from temporal and stratified-entity splits on this sample are suggestive, not statistically conclusive; repeat across seeds or use a dataset with more entities before drawing firm conclusions. Training on the full 2.54-million-row merged corpus did not complete on the available machine after encoding, so the 1,000-per-entity sample is the reproducible comparison dataset for now.

## Extended Datasets and Acquisition

For citations, source repositories, and download instructions for full multi-gigabyte raw captures (IoT-23, UNSW Botnet, and multi-part raw flow dumps), see [`SOURCES.md`](SOURCES.md).
