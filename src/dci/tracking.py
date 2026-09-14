"""Loading and direction-normalisation of SkillCorner tracking data.

Phase 1 utilities. Facts these rely on are established in docs/data_dictionary.md:
  * `speed`, `ball_state` and `d` are empty in every match -- never read them.
  * A null `x` means the player is not on the pitch. This is the on-pitch test.
  * `x` is pitch length, `y` is pitch width, both absolute metres from midfield.
  * `ball_owning_team_id` is populated on ~62-73% of frames; null means neither
    team has clear possession.
  * Teams switch ends between periods, so playing direction is per (team, period).
  * `player_position` is complete on event ROWS, which is not the same as being
    complete per player: anyone who never registers a qualifying event carries no
    position at all. Substitute goalkeepers are the case that bites -- see
    goalkeeper_ids.
"""
from pathlib import Path
import numpy as np
import pandas as pd

TRACK_COLS = ["x", "y", "frame_id", "period_id", "player_id",
              "team_id", "ball_owning_team_id"]
EVENT_TABLES = ("player_possessions", "off_ball_runs", "passing_options")


def read_table(match_dir, name: str, columns=None) -> pd.DataFrame:
    """One table of one match, parquet if it exists, CSV otherwise.

    `name` is the stem -- "tracking", "player_possessions" and so on. Parquet
    wins because it is ~15x smaller and several times faster to read, but the CSV
    path stays so a freshly downloaded dataset works without converting first.
    Returns an empty frame when neither exists.
    """
    d = Path(match_dir)
    pq, csv = d / f"{name}.parquet", d / f"{name}.csv"
    if pq.exists():
        df = pd.read_parquet(pq)
        return df[[c for c in columns if c in df.columns]] if columns else df
    if csv.exists():
        keep = (lambda c: c in columns) if columns else None
        return pd.read_csv(csv, usecols=keep, low_memory=False)
    return pd.DataFrame(columns=list(columns) if columns else [])

# Thresholds for the geometric goalkeeper test. Measured, not guessed: over 40
# matches (161 team-periods) every LABELLED keeper has a median margin of at least
# 15.74 m behind their next-deepest team-mate (median 22.7 m), and not one
# outfielder anywhere clears the presence+rate bar at all. The cut below therefore
# sits in an empty band, which is why it is not load-bearing -- but it is set well
# above any plausible striker or sweeper (a few metres) rather than at the edge.
GK_MIN_FRAMES = 100        # 10 s at 10 FPS -- below this a "deepest" rate is noise
GK_MIN_DEEP_RATE = 0.80    # share of their ON-PITCH frames a keeper is deepest
GK_MIN_MARGIN = 10.0       # median metres behind the next-deepest team-mate


def load_tracking(match_dir, drop_offpitch=True) -> pd.DataFrame:
    """Frame-player rows for one match. Ball rows removed; players only.

    Returns columns: frame_id, period_id, player_id, team_id, x, y,
    ball_owning_team_id, match_id.
    """
    match_dir = Path(match_dir)
    tr = read_table(match_dir, "tracking", TRACK_COLS)
    tr["player_id"] = tr.player_id.astype(str)
    tr = tr[tr.player_id != "ball"].copy()
    for c in ("x", "y"):
        tr[c] = pd.to_numeric(tr[c], errors="coerce")
    if drop_offpitch:
        tr = tr.dropna(subset=["x", "y"])
    tr["player_id"] = tr.player_id.astype(str)
    tr["match_id"] = match_dir.name
    return tr


def load_ball(match_dir) -> pd.DataFrame:
    """Ball position per frame."""
    match_dir = Path(match_dir)
    b = read_table(match_dir, "tracking", ("x", "y", "frame_id", "player_id"))
    b = b[b.player_id.astype(str) == "ball"][["frame_id", "x", "y"]]
    return b.rename(columns={"x": "ball_x", "y": "ball_y"}).apply(pd.to_numeric, errors="coerce")


def position_map(match_dir) -> pd.DataFrame:
    """player_id -> modal position, pooled over the event tables.

    tracking.csv carries no position column. This is used to validate adjacency
    detection and to identify labelled goalkeepers for exclusion. It never
    selects line members -- the deep-N membership rule does not depend on labels.

    COVERAGE WARNING: `player_position` is 100% populated on the event rows that
    exist, but a player with no qualifying event in any of the three tables is
    absent from this map entirely. Never treat a missing position as "outfielder".
    """
    match_dir = Path(match_dir)
    frames = []
    for name in EVENT_TABLES:
        df = read_table(match_dir, name, ("player_id", "player_position"))
        if len(df):
            frames.append(df.dropna(subset=["player_id", "player_position"]))
    if not frames:
        return pd.DataFrame(columns=["player_id", "position"])
    ev = pd.concat(frames, ignore_index=True)
    ev["player_id"] = ev.player_id.astype(np.int64).astype(str)
    return (ev.groupby("player_id").player_position
              .agg(lambda s: s.value_counts().idxmax())
              .reset_index().rename(columns={"player_position": "position"}))


def _deepest_stats(g: pd.DataFrame, sign: int) -> pd.DataFrame:
    """Per player: how often they are their team's deepest, and by how far.

    `sign` says which end holds the team's own goal: depth = sign * x, largest is
    deepest. Every frame is treated independently, so substitutions need no
    interval bookkeeping -- a keeper is simply the deepest player in the frames
    they are on the pitch, and `rate` is taken over exactly those frames.

    Columns: n_deep, pres, rate, med_margin (median metres clear of the
    next-deepest teammate, over the frames where this player was deepest).
    """
    d = g[["frame_id", "player_id", "x"]].copy()
    d["s"] = sign * d.x
    # player_id as the secondary sort key keeps exact ties deterministic
    d = d.sort_values(["frame_id", "s", "player_id"], kind="mergesort")
    d = d[d.groupby("frame_id").frame_id.transform("size") >= 2]
    if d.empty:
        return pd.DataFrame(columns=["n_deep", "med_margin", "pres", "rate"])
    last2 = d.groupby("frame_id").tail(2)
    top = last2.groupby("frame_id").tail(1).reset_index(drop=True)
    sec = last2.groupby("frame_id").head(1).reset_index(drop=True)
    top["margin"] = top.s.values - sec.s.values
    out = top.groupby("player_id").agg(n_deep=("frame_id", "size"),
                                       med_margin=("margin", "median"))
    out["pres"] = g.groupby("player_id").frame_id.nunique().reindex(out.index)
    out["rate"] = out.n_deep / out.pres
    return out.sort_index()


def geometric_gk_candidates(g: pd.DataFrame, min_frames: int = GK_MIN_FRAMES,
                            min_rate: float = GK_MIN_DEEP_RATE,
                            min_margin: float = GK_MIN_MARGIN) -> set:
    """Goalkeeper ids for ONE (team, period) block, from geometry alone.

    Which end the team defends is decided from the data, not assumed and not
    taken from any label: the own-goal end is whichever end's most extreme player
    stands furthest clear of the next one. A keeper sits 10-25 m behind the back
    line; the most advanced striker is a couple of metres ahead of the next
    attacker. That asymmetry is what picks the end.
    """
    best = None
    for sign in (1, -1):
        a = _deepest_stats(g, sign)
        score = (float(a.med_margin.iloc[int(a.n_deep.values.argmax())])
                 if len(a) else -np.inf)
        if best is None or score > best[0]:
            best = (score, a)
    a = best[1]
    if not len(a):
        return set()
    ok = a[(a.pres >= min_frames) & (a.rate >= min_rate) & (a.med_margin >= min_margin)]
    return set(ok.index)


def goalkeeper_ids(tr: pd.DataFrame, match_dir=None) -> dict:
    """team_id -> SET of goalkeeper player_ids for the match.

    A set, not a single id: matches in this corpus use two keepers for one team,
    and returning only one leaves the substitute in the outfield pool, where the
    deepest-N rule promptly selects them into the "defensive line".

    Labels AND geometry, always both, unioned -- geometry is not a fallback. An
    earlier version ran geometry only for a team with no labelled keeper, which
    meant a substitute keeper who never registered an event was invisible: in
    match 894227, Nicole Barnhart (149865) has no event-table position and was
    selected into the defensive line in 1,499 frames while her labelled
    team-mate satisfied the has-a-keeper test. Labels catch keepers who played
    the ball; geometry catches keepers who did anything at all.

    Geometry is evaluated per (team, period) because teams change ends, and it
    is deterministic: no set iteration, ties broken on player_id.
    """
    gks = {t: set() for t in pd.unique(tr.team_id.dropna())}

    # 1. position labels from the event tables, where a player has any event
    if match_dir is not None:
        pm = position_map(match_dir)
        if len(pm):
            team_of = (tr[["player_id", "team_id"]].drop_duplicates("player_id")
                         .set_index("player_id").team_id)
            for pid in pm.loc[pm.position == "GK", "player_id"]:
                t = team_of.get(pid)
                if t in gks:
                    gks[t].add(pid)

    # 2. geometry, unconditionally, for every team and period
    for (team, per), g in tr.groupby(["team_id", "period_id"], observed=True):
        gks.setdefault(team, set())
        gks[team] |= geometric_gk_candidates(g)
    return gks


def all_goalkeepers(gks: dict) -> set:
    """Flatten the per-team mapping into one set of ids to exclude."""
    return {pid for ids in gks.values() for pid in ids}


def attack_direction(tr: pd.DataFrame, gks: dict = None, match_dir=None) -> pd.DataFrame:
    """Per (team_id, period_id): +1 if the team attacks toward +x, else -1.

    Taken from the goalkeeper's mean x, which is unambiguous -- team mean x is
    not, since a team defending deep and breaking quickly sits near zero. Where a
    team used two keepers, only one is on the pitch at a time, so pooling their
    positions within a period is safe.
    """
    gks = gks if gks is not None else goalkeeper_ids(tr, match_dir)
    rows = []
    for (team, per), g in tr.groupby(["team_id", "period_id"], observed=True):
        ids = gks.get(team, set())
        gk_x = g.loc[g.player_id.isin(ids), "x"].mean() if ids else np.nan
        if not np.isfinite(gk_x):
            gk_x = g.x.mean()
        rows.append({"team_id": team, "period_id": per,
                     "gk_x": gk_x, "attack_sign": -1 if gk_x > 0 else 1})
    return pd.DataFrame(rows)


def frame_rotation(dirs: pd.DataFrame, def_frames: pd.DataFrame) -> pd.DataFrame:
    """ONE rotation sign per frame -- the defending team's.

    This must be a per-FRAME quantity, not a per-team one. The two teams always
    hold opposite attack signs, so rotating each player by their own team's sign
    mirrors the teams relative to each other and puts the attacking side at the
    wrong end of the pitch. Everything drawn or measured in a frame -- both teams
    and the ball -- has to share a single frame of reference.
    """
    d = def_frames.merge(dirs[["team_id", "period_id", "attack_sign"]],
                         left_on=["def_team", "period_id"],
                         right_on=["team_id", "period_id"], how="left")
    return d[["frame_id", "attack_sign"]]


def normalise_direction(tr: pd.DataFrame, rot: pd.DataFrame) -> pd.DataFrame:
    """Add xn, yn so the DEFENDING team always attacks toward +xn.

    `rot` is the per-frame sign from frame_rotation(). Switching ends is a
    180-degree rotation, so BOTH axes are negated -- flipping x alone would
    mirror left and right and corrupt any ordering.

    After this, for every row in a frame: the defending team's own goal is at
    -xn, so DEEPER MEANS SMALLER xn, and ordering by yn is a consistent sweep
    across the defensive line. Frames with no known possessor carry no defending
    team and therefore no orientation, so they are dropped here.
    """
    out = tr.merge(rot, on="frame_id", how="inner")
    out["xn"] = out.x * out.attack_sign
    out["yn"] = out.y * out.attack_sign
    return out


def defending_team(tr: pd.DataFrame) -> pd.DataFrame:
    """One row per frame with a known possessor: frame_id, period_id, def_team.

    Frames where ball_owning_team_id is null are dropped -- no clear possession
    means no defending team to measure.
    """
    f = (tr[["frame_id", "period_id", "ball_owning_team_id"]]
         .drop_duplicates("frame_id").dropna(subset=["ball_owning_team_id"]))
    teams = pd.unique(tr.team_id.dropna())
    if len(teams) != 2:
        raise ValueError(f"expected 2 teams, found {len(teams)}")
    a, b = teams
    f["def_team"] = np.where(f.ball_owning_team_id == a, b, a)
    return f[["frame_id", "period_id", "def_team"]]
