"""Shared thresholds for the contextual split-threat layer.

Every value here was fixed on 2026-09-28, BEFORE any outcome was examined.
Vary them only in the sensitivity analysis, after the primary results exist.
Kept in its own module so threats.py, assignment.py and split.py can all
import it without circular imports.

Coordinates follow the pipeline convention: the defending team attacks toward
+x, so its own goal is at x = -PITCH_HALF_LENGTH.
"""

FPS = 10

# --- Step 1-2: threat detection -------------------------------------------
RUNNER_MAX_DEPTH_FROM_LINE = 10.0   # m, |runner xn - line mean xn|
RUNNER_MIN_GOALWARD_SPEED = 1.0     # m/s toward the defending goal (-x)
CARRIER_MAX_DIST_TO_LINE = 15.0     # m to the nearest line defender

# --- Goal-side target ------------------------------------------------------
PITCH_HALF_LENGTH = 52.5            # m; ASSUMPTION -- pitch size is not in the data
GOAL_Y = 0.0
PROJECTION_HORIZON_S = 0.5          # s, threat position projected forward
GOAL_SIDE_OFFSET = 3.0              # m from projected threat toward goal centre

# --- Step 3: assignment ----------------------------------------------------
REACTION_DELAY_FRAMES = 3           # s = t - 3 for assignment AND scoring
ASSIGN_MAX_COST = 8.0               # m, defender to goal-side target
UNASSIGNED_COST = 1000.0            # cost of leaving a threat unassigned
ASSIGN_PERSIST_FRAMES = 5           # frames before a new assignment is stable

# --- Step 4: split state ---------------------------------------------------
SPLIT_SEPARATION_GROWTH = 1.0       # m growth in threat separation ...
SPLIT_GROWTH_FRAMES = 5             # ... over this many frames (trigger only)

# --- Step 5-6: response ----------------------------------------------------
IN_POSITION_RADIUS = 2.0            # m, R = 1 inside this radius
MIN_RESPONSE_SPEED = 0.5            # m/s, below it (and outside radius) R = 0
RESPONSE_THRESHOLD = 0.7            # R must exceed this (~45 degrees)

# --- Step 7: opening test H ------------------------------------------------
CHANNEL_DEPTH = 5.0                 # m either side of the pair's mean depth
CHANNEL_PROJECTION_FRAMES = 5       # attacker projected this many frames ahead
COVER_RADIUS = 2.0                  # m, defender to attacker's goal-side target

# --- Validation / Day-3 check ---------------------------------------------
SURROGATE_MIN_SHIFT_FRAMES = 51     # > 5 s
SPLIT_MIN_VOLUME = 0.02             # operational materiality, not validity
RATE_WARN_LOW, RATE_WARN_HIGH = 0.10, 0.90
MAX_HANDOFFS_PER_SECOND = 0.5       # < 1 handoff per 2 s inside a split state
