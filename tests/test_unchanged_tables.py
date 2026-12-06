import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
RUNS = (
    ("run_eval.py", "main"),
    ("run_eval.py", "confirm"),
    ("run_analysis.py", "main"),
    ("run_analysis.py", "confirm"),
    ("run_variants.py", "main"),
    ("run_variants.py", "confirm"),
    ("run_pooled.py", None),
)
# these two committed tables were written before compare_to_fixed gained its token columns
COLUMNS_ADDED_LATER = {
    f"{dataset}_main_vs_fixed.csv": ["d_tokens", "d_tokens_lo", "d_tokens_hi"] for dataset in ("hotpotqa", "musique")
}


def committed_tables(dataset: str) -> list[Path]:
    return sorted(
        path
        for split in ("main", "confirm", "pooled")
        for path in TABLES.glob(f"{dataset}_{split}_*.csv")
        if "_shared_" not in path.name and "_calibration_" not in path.name
    )


@pytest.mark.parametrize("dataset", ["hotpotqa", "musique"])
def test_existing_scripts_still_reproduce_every_committed_table(dataset, tmp_path):
    expected = committed_tables(dataset)
    trajectories = [
        path for path in (ROOT / "results" / "trajectories").glob(f"{dataset}_*.jsonl") if "_shared" not in path.name
    ]
    if not (expected and trajectories):
        pytest.skip("saved results are not available")

    results = tmp_path / "results"
    (results / "trajectories").mkdir(parents=True)
    for path in trajectories:
        shutil.copy(path, results / "trajectories" / path.name)
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = {"data_dir": str(tmp_path / "data"), "results_dir": str(results)}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    for script, split in RUNS:
        command = [sys.executable, str(ROOT / "scripts" / script), "--config", str(config), "--dataset", dataset]
        if split:
            command += ["--split", split]
        done = subprocess.run(command, capture_output=True, text=True)
        assert done.returncode == 0, f"{script} {split}: {done.stderr}"

    for path in expected:
        recomputed = results / "tables" / path.name
        assert recomputed.exists(), path.name
        actual, committed = pd.read_csv(recomputed), pd.read_csv(path)
        assert list(actual.columns) == [*committed.columns, *COLUMNS_ADDED_LATER.get(path.name, [])], path.name
        pd.testing.assert_frame_equal(
            actual[list(committed.columns)], committed, check_exact=False, rtol=1e-9, atol=1e-12, obj=path.name
        )
