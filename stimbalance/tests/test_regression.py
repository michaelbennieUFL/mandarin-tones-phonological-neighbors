"""End-to-end runs of the shipped configs, checked by an independent verifier."""
from pathlib import Path

import pandas as pd
import pytest

from stimbalance.cli import main
from stimbalance.config import load_config

from .conftest import ROOT, needs_data
from .verify import check_sets


def _run(cfg_name, tmp_path, *extra):
    out = tmp_path / cfg_name
    assert main(["run", str(ROOT / "configs" / cfg_name), "--out", str(out), *extra]) == 0
    cfg = load_config(ROOT / "configs" / cfg_name)
    sets = pd.read_csv(out / "sets.tsv", sep="\t")
    rp = pd.read_csv(out / "real_pool.tsv", sep="\t", keep_default_na=False, na_values=[""])
    npool = pd.read_csv(out / "nonce_pool.tsv", sep="\t", keep_default_na=False, na_values=[""])
    return cfg, sets, rp, npool


@needs_data
def test_replicates_earlier_no_liquids_table(tmp_path):
    cfg, sets, rp, npool = _run("replicate_no_liquids.yaml", tmp_path)
    assert len(sets) == 119
    top = sets.iloc[0]
    assert sorted(top[["real1", "real2", "real3", "real4"]]) == ["bi", "ke", "tong", "xuan"]
    assert sorted(top[["nonce1", "nonce2", "nonce3", "nonce4"]]) == ["bong", "ki", "tüan", "xe"]
    assert check_sets(sets, rp, npool, cfg) == []


@needs_data
@pytest.mark.parametrize("name", ["example.yaml", "paired_n8_voiceless.yaml"])
def test_shipped_configs_produce_valid_sets(tmp_path, name):
    extra = ["--top-k", "20"]
    if name == "paired_n8_voiceless.yaml":
        extra += ["--seed", "1"]
    cfg, sets, rp, npool = _run(name, tmp_path, *extra)
    assert len(sets) > 0
    assert check_sets(sets, rp, npool, cfg) == []
