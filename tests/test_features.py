import numpy as np
import pandas as pd

from ringfence import features as F


def test_sim_features(small_world):
    cdr, subs, du, cells = F.load(small_world)
    X = F.build_sim_features(cdr, subs, du, cells)
    assert len(X) == len(subs)
    assert list(X.columns) == ["sim_idx"] + F.SIM_FEATURES
    assert np.isfinite(X[F.SIM_FEATURES].values).all()


def test_victim_features(small_world):
    cdr, subs, _, _ = F.load(small_world)
    V = F.build_victim_features(cdr, subs)
    assert set(F.VICTIM_FEATURES) <= set(V.columns)
    assert (V.day >= 7).all()
    assert np.isfinite(V[F.VICTIM_FEATURES].values).all()


def test_features_do_not_read_labels(small_world, monkeypatch):
    """The feature code must work with labels absent from disk."""
    import os
    import shutil
    import tempfile
    d = tempfile.mkdtemp()
    for f in ["cdr", "subscribers", "daily_usage", "cells"]:
        shutil.copy(f"{small_world}/{f}.parquet", d)
    cdr, subs, du, cells = F.load(d)
    F.build_sim_features(cdr, subs, du, cells)
    assert not os.path.exists(f"{d}/labels.parquet")
