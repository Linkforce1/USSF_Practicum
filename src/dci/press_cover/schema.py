"""Column names confirmed in Phase 0 schema inspection (all 234 match folders).

Notes that shape the pipeline:
- tracking is ``tracking.parquet``; ``ball_state`` is always "alive" because
  dead-ball frames are dropped, so frame-id jumps mark stoppages.
- tracking ``position`` is a fixed per-player label for the whole match.
- player_possessions rows never overlap and cover about half of all frames.
"""

TRACKING = "tracking"
POSSESSIONS = "player_possessions"
OFF_BALL_RUNS = "off_ball_runs"
PASSING_OPTIONS = "passing_options"

TRACKING_POSITION_COLS = ("player_id", "position")

POSSESSION_COLS = ("frame_start", "frame_end", "period", "player_id", "team_id",
                   "phase_index")

RUN_COLS = ("event_id", "frame_start", "frame_end", "period", "player_id",
            "team_id", "event_subtype")

PASSING_OPTION_COLS = ("event_id", "frame_start", "frame_end", "period", "player_id",
                       "player_in_possession_id", "team_id")
