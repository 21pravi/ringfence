import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def small_world(tmp_path_factory):
    from ringfence.simulate import generate
    d = tmp_path_factory.mktemp("world")
    generate(str(d), seed=11, scale=0.12, verbose=False)
    return str(d)


@pytest.fixture(scope="session")
def medium_world(tmp_path_factory):
    """Large enough (~5k SIMs) for network-level features to behave like the full dataset."""
    from ringfence.simulate import generate
    d = tmp_path_factory.mktemp("world_medium")
    generate(str(d), seed=11, scale=0.25, verbose=False)
    return str(d)
