from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path

from benchmark.inventory import build_experiment_matrix
from data_provider.data_factory import DATASET_REGISTRY
from models import MODEL_REGISTRY


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "CESNET",
    "FNSPID",
    "GDELT",
    "HumanActivity",
    "RepoHealth",
    "StudentLife",
    "USHCN_DeBrouwer2019",
}
MODELS = {
    "apn",
    "astgi",
    "gru_d",
    "grafiti",
    "hyperimts",
    "kafnet",
    "seft",
    "mtan",
    "tpatchgnn",
}
DATA_HASHES = {
    "datasets/processed/CESNET/CESNET.parquet":
        "1151c8e1451d98c22472d486285090bdb1a58bb93d9e4d5660fb67de1a51fdbc",
    "datasets/processed/FNSPID/FNSPID.parquet":
        "f258975ad0c88de8d11fc30ed735616050dbc8f2826efd939a26366d81441347",
    "datasets/processed/GDELT/GDELT.parquet":
        "9da24558d63d424dd19e9d894e68a46c6bb66b2a8b900d570b80c88ca1a09d61",
    "datasets/processed/HumanActivity/HumanActivity_sparse.parquet":
        "cf07728ab50b3580d2145ee271fe6a4b3e9d65ddf813775cf827f1b85107256d",
    "datasets/processed/RepoHealth/RepoHealth.parquet":
        "fea2824b2c8ca9603d2ef96203292b352979d11f327bf8d561eb2a8da7f98c0c",
    "datasets/processed/StudentLife/StudentLife_sparse.parquet":
        "fe3695698e71410417ddc77688462980f37cdfe0ae6d2e5e0d8fbbc2d0933e04",
    "datasets/processed/USHCN_DeBrouwer2019/USHCN_DeBrouwer2019_sparse.parquet":
        "a1632b98b319253b4a3ccb90bcc56ce908ead4df747a461259a68b7c5d314269",
}
RAW_INPUT_COUNTS = {
    "CESNET": 11,
    "FNSPID": 10,
    "GDELT": 8,
    "HumanActivity": 1,
    "RepoHealth": 4,
    "StudentLife": 20,
    "USHCN_DeBrouwer2019": 1,
}


def test_registries_are_restricted_to_the_review_scope():
    assert set(DATASET_REGISTRY) == DATASETS
    assert set(MODEL_REGISTRY) == MODELS


def test_every_baseline_module_imports():
    module_names = {
        "APN", "ASTGI", "GRU_D", "GraFITi", "HyperIMTS", "KAFNet",
        "SeFT", "mTAN", "tPatchGNN",
    }
    for module_name in module_names:
        module = import_module(f"models.{module_name}")
        assert module is not None


def test_processed_data_checksums():
    for relative_path, expected in DATA_HASHES.items():
        payload = (ROOT / relative_path).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == expected


def test_raw_preprocessing_inputs_are_packaged():
    raw_root = ROOT / "datasets" / "rawdata"
    for dataset, expected_count in RAW_INPUT_COUNTS.items():
        files = [path for path in (raw_root / dataset).rglob("*") if path.is_file()]
        assert len(files) == expected_count
    assert (raw_root / "HumanActivity" / "ConfLongDemo_JSI.txt").is_file()
    assert (
        raw_root / "USHCN_DeBrouwer2019" / "small_chunked_sporadic.csv"
    ).is_file()


def test_complete_model_dataset_script_matrix():
    scripts = sorted((ROOT / "scripts").glob("*/*.sh"))
    assert len(scripts) == 63
    combinations = {(path.parent.name, path.stem) for path in scripts}
    assert {model for model, _ in combinations} == {
        "APN", "ASTGI", "GRU_D", "GraFITi", "HyperIMTS", "KAFNet",
        "SeFT", "mTAN", "tPatchGNN",
    }
    assert {dataset for _, dataset in combinations} == {
        "CESNET", "FNSPID", "GDELT", "HumanActivity",
        "RepoHealth", "StudentLife", "USHCN",
    }
    for path in scripts:
        text = path.read_text(encoding="utf-8")
        assert "--train_epochs 50" in text
        assert "--patience 10" in text
        assert "--loss mse" in text
        assert "--benchmark_eval" in text


def test_default_queue_runs_each_model_dataset_pair_once():
    rows = build_experiment_matrix(ROOT)
    assert len(rows) == 63
    assert {int(row["seed"]) for row in rows} == {2024}
    run_all = (ROOT / "run_all.sh").read_text(encoding="utf-8")
    assert 'SEEDS="${SEEDS:-2024}"' in run_all
    assert "data_construction" not in run_all
