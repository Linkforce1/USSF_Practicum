"""Regression tests for frozen block-stability references."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.tension import frozen_tension  # noqa: E402


def test_team_reference_and_league_fallback():
    pairs = pd.DataFrame({
        "def_team": [1.0, 2.0],
        "phase": ["medium_block", "medium_block"],
        "pair": ["0-1", "0-1"],
        "d": [12.0, 12.0],
        "eligible": [True, True],
    })
    reference = pd.DataFrame({
        "reference_level": ["team", "league"],
        "def_team": [1.0, np.nan],
        "phase": ["medium_block", "medium_block"],
        "pair": ["0-1", "0-1"],
        "L": [10.0, 8.0],
        "sigma": [2.0, 2.0],
    })

    scored = frozen_tension(pairs, reference)

    assert scored.reference_level.tolist() == ["team", "league"]
    assert scored["T"].tolist() == [1.0, 2.0]
    assert scored.reference_valid.all()


def test_reference_rejects_duplicate_fallbacks():
    pairs = pd.DataFrame({
        "def_team": [1.0], "phase": ["low_block"], "pair": ["0-1"],
        "d": [10.0], "eligible": [True],
    })
    reference = pd.DataFrame({
        "reference_level": ["league", "league"],
        "def_team": [np.nan, np.nan],
        "phase": ["low_block", "low_block"],
        "pair": ["0-1", "0-1"],
        "L": [10.0, 10.0], "sigma": [2.0, 2.0],
    })

    try:
        frozen_tension(pairs, reference)
    except ValueError as exc:
        assert "duplicate league rows" in str(exc)
    else:
        raise AssertionError("duplicate league fallback rows should fail")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
