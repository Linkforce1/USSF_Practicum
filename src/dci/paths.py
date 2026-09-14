"""Where the dataset lives -- one place, so the laptop and Databricks differ by a
setting rather than an edit.

    laptop      (default)            <repo>/sporting
    Databricks  DCI_DATA_ROOT=...    /Volumes/workspace/default/sporting

Set the environment variable once at the top of a notebook session:

    import os; os.environ['DCI_DATA_ROOT'] = '/Volumes/workspace/default/sporting'

Nothing else in the codebase should ever spell out a dataset path. Two notebooks
with two different hardcoded roots is how the copies start to diverge.
"""
import os
from pathlib import Path

ENV_VAR = "DCI_DATA_ROOT"
REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """The dataset root: $DCI_DATA_ROOT if set, else <repo>/sporting."""
    v = os.environ.get(ENV_VAR)
    return Path(v).expanduser() if v else REPO_ROOT / "sporting"


def match_dirs(root=None) -> list:
    """Every match directory under the data root, sorted by match id."""
    root = Path(root) if root is not None else data_root()
    return sorted(p for p in root.iterdir() if p.is_dir())
