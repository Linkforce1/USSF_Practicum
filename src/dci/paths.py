"""Resolve the local or configured SkillCorner data directory."""

import os
from pathlib import Path

ENV_VAR = "DCI_DATA_ROOT"
REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """The dataset root: $DCI_DATA_ROOT if set, else <repo>/sporting-refresh."""
    v = os.environ.get(ENV_VAR)
    return Path(v).expanduser() if v else REPO_ROOT / "sporting-refresh"


def match_dirs(root=None) -> list:
    """Every match directory under the data root, sorted by match id."""
    root = Path(root) if root is not None else data_root()
    return sorted(p for p in root.iterdir() if p.is_dir())
