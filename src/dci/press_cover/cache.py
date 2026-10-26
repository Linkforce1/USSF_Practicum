"""Fingerprint and validate persisted press-cover caches."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..paths import REPO_ROOT


CACHE_SCHEMA_VERSION = 2
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_press_cover_split.py"
DEPENDENCY_FILES = (
    REPO_ROOT / "environment.yml",
    REPO_ROOT / "requirements.txt",
)


class CacheValidationError(RuntimeError):
    """Raised when cached results cannot be tied to the current pipeline."""


def _label(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return f"external-config:{path}"


def fingerprint_paths(config_path: Path) -> list[Path]:
    """Every code, build, dependency, and config file affecting press outputs."""
    source = sorted((REPO_ROOT / "src" / "dci").rglob("*.py"))
    paths = [*source, BUILD_SCRIPT, *DEPENDENCY_FILES, Path(config_path)]
    unique = {path.resolve(): path.resolve() for path in paths if path.exists()}
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"fingerprint inputs are missing: {missing}")
    return sorted(unique.values(), key=_label)


def cache_fingerprint(config_path: Path) -> dict:
    """Return the combined digest and per-file inventory for one build recipe."""
    combined = hashlib.sha256()
    files = []
    for path in fingerprint_paths(Path(config_path)):
        label = _label(path)
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        combined.update(label.encode("utf-8"))
        combined.update(b"\0")
        combined.update(value.encode("ascii"))
        combined.update(b"\0")
        files.append({"path": label, "sha256": value})
    return {
        "algorithm": "sha256",
        "combined_sha256": combined.hexdigest(),
        "files": files,
    }


def _fingerprint_changes(stored: dict, current: dict) -> list[str]:
    old = {item["path"]: item["sha256"] for item in stored.get("files", [])}
    new = {item["path"]: item["sha256"] for item in current.get("files", [])}
    changed = sorted(path for path in old.keys() & new.keys() if old[path] != new[path])
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    return ([f"changed: {path}" for path in changed]
            + [f"added: {path}" for path in added]
            + [f"removed: {path}" for path in removed])


def validate_cache(output_dir, config_path=None) -> dict:
    """Return a complete, current manifest or reject the cache as stale."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise CacheValidationError(
            f"cache has no manifest: {manifest_path}; rebuild with "
            "scripts/build_press_cover_split.py")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheValidationError(f"cannot read cache manifest: {exc}") from exc

    schema = manifest.get("schema_version")
    if schema != CACHE_SCHEMA_VERSION:
        raise CacheValidationError(
            f"cache schema {schema!r} is not current schema {CACHE_SCHEMA_VERSION}; rebuild required")
    if manifest.get("status") != "complete":
        raise CacheValidationError(
            f"cache status is {manifest.get('status')!r}, not 'complete'; rebuild required")

    chosen_config = Path(config_path).resolve() if config_path else Path(
        manifest.get("config_path", ""))
    if not chosen_config.is_file():
        raise CacheValidationError(
            f"cache configuration is unavailable: {chosen_config}; pass config_path explicitly")
    current = cache_fingerprint(chosen_config)
    stored = manifest.get("fingerprint", {})
    if stored.get("combined_sha256") != current["combined_sha256"]:
        changes = _fingerprint_changes(stored, current)
        detail = "; ".join(changes[:8]) or "fingerprint inventory is missing"
        raise CacheValidationError(f"cache fingerprint is stale ({detail}); rebuild required")

    selected = set(map(str, manifest.get("match_ids", [])))
    unexpected = sorted({path.stem for path in output_dir.glob("*/*.parquet")
                         if path.stem not in selected})
    if unexpected:
        raise CacheValidationError(
            f"cache contains files outside its manifest: {unexpected[:8]}; rebuild required")
    return manifest
