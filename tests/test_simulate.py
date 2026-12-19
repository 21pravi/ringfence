import json

import numpy as np
import pandas as pd


def test_deterministic(small_world, tmp_path):
    from ringfence.simulate import generate
    generate(str(tmp_path), seed=11, scale=0.12, verbose=False)
    a = pd.read_parquet(f"{small_world}/cdr.parquet")
    b = pd.read_parquet(f"{tmp_path}/cdr.parquet")
    assert a.equals(b)


def test_rings_never_cross_splits(small_world):
    lab = pd.read_parquet(f"{small_world}/labels.parquet")
    scam = lab[lab.label_scam == 1]
    assert (scam.groupby("ring_id").split.nunique() == 1).all()
    assert set(scam[scam.evasive].split) == {"test"}          # evasive rings are test-only
    assert set(lab[lab.split == "calib"].label_scam) == {0}   # calibration set is legit-only


def test_numbers_are_not_real_indian_mobiles(small_world):
    subs = pd.read_parquet(f"{small_world}/subscribers.parquet")
    cdr = pd.read_parquet(f"{small_world}/cdr.parquet", columns=["caller_msisdn", "callee_msisdn"])
    for s in (subs.msisdn, cdr.caller_msisdn, cdr.callee_msisdn):
        first = (s // 10**9)
        assert first.between(1, 5).all()


def test_schema_and_sanity(small_world):
    cdr = pd.read_parquet(f"{small_world}/cdr.parquet")
    assert {"start_time", "caller_msisdn", "callee_msisdn", "duration_s", "answered", "caller_cell",
            "callee_cell", "caller_imei", "callee_imei"} <= set(cdr.columns)
    assert (cdr.duration_s >= 0).all()
    assert (cdr.loc[~cdr.answered, "duration_s"] == 0).all()
    assert (cdr.caller_msisdn != cdr.callee_msisdn).all()
    meta = json.load(open(f"{small_world}/meta.json"))
    assert meta["n_scam_sims"] > 0 and meta["n_calls"] == len(cdr)


def test_truth_not_in_public_tables(small_world):
    for f in ["cdr", "subscribers", "daily_usage", "cells"]:
        cols = set(pd.read_parquet(f"{small_world}/{f}.parquet").columns)
        assert not cols & {"label_scam", "scam_type", "ring_id", "archetype", "evasive", "call_kind", "session_id"}
