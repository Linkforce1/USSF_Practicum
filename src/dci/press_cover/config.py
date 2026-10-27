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
    cfg.output_dir = REPO_ROOT / cfg.output_dir
    return cfg
