"""Synthetic regression tests for press-cover stability."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.press_cover.stability import frame_stability  # noqa: E402


def _config():
    return SimpleNamespace(
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        stability=SimpleNamespace(
            depth_front_m=10.0,
            depth_behind_m=10.0,
            claim_offset_m=2.0,
            claim_max_dist_m=8.0,
            edge_gap_mode="presser_start",
            one_to_one_claims=True,
        ),
    )


def test_outside_gap_attacker_cannot_consume_claimant():
    """A defender remains available for the only attacker stability evaluates."""
    # The evaluated interior gap is -20 < y < 7.  The defender at y=7 is
    # within 8 m of both attackers but closer to the irrelevant attacker at
    # y=10.  Matching all depth-band attackers would therefore expose the
    # attacker at y=0 incorrectly.
    remaining_backline = np.array([[0.0, -20.0], [0.0, 7.0]])
    attackers = np.array([[0.0, 0.0], [0.0, 10.0]])
    claimants = remaining_backline.copy()

    stable, exposures, _, _ = frame_stability(
        remaining_backline, attackers, claimants, _config())

    assert stable
    assert exposures == []


def test_one_claimant_cannot_cover_two_in_gap_attackers():
    """Gap-only matching retains the one-to-one overload behavior."""
    remaining_backline = np.array([[0.0, -20.0], [0.0, 7.0]])
    attackers = np.array([[0.0, 0.0], [0.0, 3.0]])
    claimants = np.array([[0.0, 7.0]])

    stable, exposures, _, _ = frame_stability(
        remaining_backline, attackers, claimants, _config())

    assert not stable
    assert len(exposures) == 1


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
