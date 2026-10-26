"""Build the shared tracking context used by every match-level pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .adjacency import defensive_line
from .kinematics import (FPS, SMOOTH_WINDOW, player_velocity, rotate_velocity,
                         velocity_quality)
from .tracking import (attack_direction, defending_team, frame_rotation,
                       goalkeeper_ids, load_tracking, normalise_direction)

VELOCITY_COLUMNS = (
    "match_id", "frame_id", "player_id", "speed", "velocity_valid",
    "velocity_anomaly", "vxn", "vyn",
)


@dataclass(frozen=True)
class PreparedMatch:
    """Reusable outputs from loading, normalising, and differentiating a match."""

    match_dir: Path
    tracking: pd.DataFrame
    goalkeepers: dict
    directions: pd.DataFrame
    defending_frames: pd.DataFrame
    rotation: pd.DataFrame
    normalized_tracking: pd.DataFrame
    velocity: pd.DataFrame
    line: pd.DataFrame
    line_velocity: pd.DataFrame

    def coordination_inputs(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Compatibility tuple used by the window and coordination APIs."""
        return self.tracking, self.line, self.line_velocity

    def player_state(self) -> pd.DataFrame:
        """All tracked players with normalized position and velocity."""
        state = self.normalized_tracking.merge(
            self.defending_frames, on=["frame_id", "period_id"], how="inner")
        state = state.merge(
            self.velocity[list(VELOCITY_COLUMNS)],
            on=["match_id", "frame_id", "player_id"], how="left",
            validate="one_to_one",
        )
        state["velocity_valid"] = (
            state.velocity_valid.astype("boolean").fillna(False).astype(bool)
        )
        return state


def _fixed_defending_frames(tracking: pd.DataFrame, def_team) -> pd.DataFrame:
    """Label every tracked frame as defended by one requested team."""
    teams = tracking.team_id.dropna().unique()
    try:
        requested = float(def_team)
        matches = [team for team in teams if float(team) == requested]
    except (TypeError, ValueError):
        matches = [team for team in teams if str(team) == str(def_team)]
    if not matches:
        raise ValueError(f"Team {def_team} is not present in the match")

    frames = tracking[["frame_id", "period_id"]].drop_duplicates().copy()
    frames["def_team"] = matches[0]
    return frames


def prepare_match(match_dir, n: int = 4, *, def_team=None,
                  tracking: pd.DataFrame | None = None,
                  fps: float = FPS,
                  smooth_window: int = SMOOTH_WINDOW) -> PreparedMatch:
    """Prepare one match once for windows, metrics, threats, and visualization.

    When ``def_team`` is supplied, coordinates and line detection follow that
    team on every frame.  Otherwise the event-reconciled defending-team labels
    used by the research pipeline are applied.
    """
    match_dir = Path(match_dir)
    tr = load_tracking(match_dir) if tracking is None else tracking
    gks = goalkeeper_ids(tr, match_dir)
    directions = attack_direction(tr, gks)
    def_frames = (_fixed_defending_frames(tr, def_team) if def_team is not None
                  else defending_team(tr, match_dir))
    rotation = frame_rotation(directions, def_frames)
    normalized = normalise_direction(tr, rotation)

    line = defensive_line(normalized, def_frames, gks, n=n)
    line["match_id"] = match_dir.name

    velocity = rotate_velocity(
        velocity_quality(
            player_velocity(tr, fps=fps, smooth_window=smooth_window),
            fps=fps, smooth_window=smooth_window),
        rotation.assign(match_id=match_dir.name),
    )
    line_velocity = line.merge(
        velocity[list(VELOCITY_COLUMNS)],
        on=["match_id", "frame_id", "player_id"], how="left",
        validate="one_to_one",
    )
    return PreparedMatch(
        match_dir=match_dir,
        tracking=tr,
        goalkeepers=gks,
        directions=directions,
        defending_frames=def_frames,
        rotation=rotation,
        normalized_tracking=normalized,
        velocity=velocity,
        line=line,
        line_velocity=line_velocity,
    )
