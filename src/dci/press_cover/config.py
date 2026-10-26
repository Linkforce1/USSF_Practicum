"""Load the press-and-cover configuration file."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

from ..paths import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "press_cover.yaml"


def _namespace(value):
    """Recursively turn mappings into attribute-access namespaces."""
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    return value


def load_config(path=None, **overrides) -> SimpleNamespace:
    """Read the YAML config; top-level keyword overrides replace whole sections."""
    with open(Path(path) if path is not None else DEFAULT_CONFIG) as f:
        raw = yaml.safe_load(f)
    raw.update(overrides)
    cfg = _namespace(raw)
    if not isinstance(cfg.fps, (int, float)) or cfg.fps <= 0:
        raise ValueError("fps must be a positive number")
    smooth = cfg.preprocess.smoothing_window_frames
    if not isinstance(smooth, int) or smooth < 3 or smooth % 2 == 0:
        raise ValueError("preprocess.smoothing_window_frames must be an odd integer >= 3")
    low = cfg.quality_control.low_reliability_max_scored_frames
    reliable = cfg.quality_control.reliable_min_scored_frames
    if (not isinstance(low, int) or not isinstance(reliable, int)
            or low < 0 or reliable <= low):
        raise ValueError(
            "quality-control frame thresholds must be non-negative integers "
            "with reliable_min_scored_frames greater than "
            "low_reliability_max_scored_frames")
    cfg.output_dir = REPO_ROOT / cfg.output_dir
    return cfg
