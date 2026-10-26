"""Version and validate final block-DCI output runs."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .paths import REPO_ROOT


BLOCK_MANIFEST_SCHEMA_VERSION = 1
BLOCK_OUTPUT_VERSION = "block-dci-v1"
BLOCK_FPS = 10.0
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_coordination_rates.py"
DEPENDENCY_FILES = (REPO_ROOT / "environment.yml", REPO_ROOT / "requirements.txt")


def utc_now() -> str:
    """Current UTC timestamp in an unambiguous machine-readable format."""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    """Hash one persisted input or output file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _label(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return f"external:{path}"


def fingerprint_paths(reference_dir: Path | None = None) -> list[Path]:
    """Return every code, dependency, and frozen-reference input to a block run."""
    paths = [*sorted((REPO_ROOT / "src" / "dci").rglob("*.py")),
             BUILD_SCRIPT, *DEPENDENCY_FILES]
    if reference_dir is not None:
        reference_dir = Path(reference_dir)
        paths.append(reference_dir / "calibration_manifest.json")
        paths.extend(sorted(reference_dir.glob("*.parquet")))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"block-run fingerprint inputs are missing: {missing}")
    return sorted({path.resolve() for path in paths}, key=_label)


def run_fingerprint(reference_dir: Path | None = None) -> dict:
    """Hash the complete recipe used to generate final block outputs."""
    combined = hashlib.sha256()
    files = []
    for path in fingerprint_paths(reference_dir):
        label = _label(path)
        digest = sha256_file(path)
        combined.update(label.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\0")
        files.append({"path": label, "sha256": digest})
    return {
        "algorithm": "sha256",
        "combined_sha256": combined.hexdigest(),
        "files": files,
    }


def manifest_path(output_path: Path) -> Path:
    """Place the run manifest beside its primary window-level output."""
    output_path = Path(output_path)
    return output_path.with_name(f"{output_path.stem}_manifest.json")


def write_manifest(path: Path, payload: dict) -> None:
    """Atomically write a run manifest so partial JSON is never accepted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def output_record(path: Path, rows: int, matches: int) -> dict:
    """Describe and hash one completed parquet output."""
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": int(rows),
        "matches": int(matches),
    }


def validate_manifest(path: Path) -> dict:
    """Reject incomplete manifests or block outputs whose hashes have changed."""
    path = Path(path)
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != BLOCK_MANIFEST_SCHEMA_VERSION:
        raise ValueError("block output manifest schema is not current")
    if payload.get("output_version") != BLOCK_OUTPUT_VERSION:
        raise ValueError("block output version is not current")
    if payload.get("status") != "complete":
        raise ValueError(f"block output run is not complete: {payload.get('status')!r}")
    for details in payload.get("outputs", {}).values():
        output = Path(details["path"])
        if not output.is_file() or sha256_file(output) != details.get("sha256"):
            raise ValueError(f"block output hash mismatch: {output}")
    return payload
