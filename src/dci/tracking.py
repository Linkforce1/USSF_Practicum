"""Load SkillCorner tracking data and normalize it to the defending team's direction."""

from pathlib import Path
import numpy as np
import pandas as pd

TRACK_COLS = ["x", "y", "frame_id", "period_id", "player_id",
              "team_id", "ball_owning_team_id"]

EVENT_TABLES = ("player_possessions", "off_ball_runs", "passing_options")
DEFENDING_TEAM_METHOD = "event_phase_reconciled_v1"


NUMERIC_ID_COLS = ("team_id", "ball_owning_team_id")


def _csv_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Give a Parquet table the dtypes the same table gets when read from CSV.

    SkillCorner Parquet exports use unsigned/narrow numerics (frame_id is
    uint32, so frame arithmetic can overflow) and string team ids ("ball" on
    ball rows); the pipeline was built against CSV-inferred int64/float64.
    """
    out = df.copy()
    for c in NUMERIC_ID_COLS:
        if c in out and not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in out.columns:
        if pd.api.types.is_bool_dtype(out[c]):
            continue
        if pd.api.types.is_integer_dtype(out[c]):
            out[c] = out[c].astype("int64")
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].astype("float64")
    return out


def read_table(match_dir, name: str, columns=None) -> pd.DataFrame:
    """Read a match table from Parquet or CSV, returning empty if absent."""
    d = Path(match_dir)
    pq, csv = d / f"{name}.parquet", d / f"{name}.csv"
    if pq.exists():
        df = pd.read_parquet(pq)
        return _csv_dtypes(df[[c for c in columns if c in df.columns]] if columns else df)
    if csv.exists():
        keep = (lambda c: c in columns) if columns else None
        return pd.read_csv(csv, usecols=keep, low_memory=False)
    return pd.DataFrame(columns=list(columns) if columns else [])

GK_MIN_FRAMES = 100        # 10 s at 10 FPS -- below this a "deepest" rate is noise
GK_MIN_DEEP_RATE = 0.80    # share of their ON-PITCH frames a keeper is deepest
GK_MIN_MARGIN = 10.0       # median metres behind the next-deepest team-mate


def load_tracking(match_dir, drop_offpitch=True) -> pd.DataFrame:
    """Load player tracking rows, optionally dropping off-pitch coordinates."""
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
    """Map each player to their modal position across available event tables."""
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
    """Calculate each player's deepest-position rate and median depth margin."""
    d = g[["frame_id", "player_id", "x"]].copy()
    d["s"] = sign * d.x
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
    """Identify goalkeeper candidates from persistent depth and separation."""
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
    """Return goalkeeper IDs by team using the union of labels and geometry."""
    gks = {t: set() for t in pd.unique(tr.team_id.dropna())}

    if match_dir is not None:
        pm = position_map(match_dir)
        if len(pm):
            team_of = (tr[["player_id", "team_id"]].drop_duplicates("player_id")
                         .set_index("player_id").team_id)
            for pid in pm.loc[pm.position == "GK", "player_id"]:
                t = team_of.get(pid)
                if t in gks:
                    gks[t].add(pid)

    for (team, per), g in tr.groupby(["team_id", "period_id"], observed=True):
        gks.setdefault(team, set())
        gks[team] |= geometric_gk_candidates(g)
    return gks


def all_goalkeepers(gks: dict) -> set:
    """Flatten the per-team mapping into one set of ids to exclude."""
    return {pid for ids in gks.values() for pid in ids}


def attack_direction(tr: pd.DataFrame, gks: dict = None, match_dir=None) -> pd.DataFrame:
    """Infer each team's attacking sign by period from goalkeeper position."""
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
    """Assign each frame the defending team's rotation sign."""
    d = def_frames.merge(dirs[["team_id", "period_id", "attack_sign"]],
                         left_on=["def_team", "period_id"],
                         right_on=["team_id", "period_id"], how="left")
    return d[["frame_id", "attack_sign"]]


def normalise_direction(tr: pd.DataFrame, rot: pd.DataFrame) -> pd.DataFrame:
    """Add normalized coordinates with the defending team attacking toward +x."""
    out = tr.merge(rot, on="frame_id", how="inner")
    out["xn"] = out.x * out.attack_sign
    out["yn"] = out.y * out.attack_sign
    return out


def event_possession_owners(match_dir) -> pd.DataFrame:
    """Return event-backed attacking-team labels by frame.

    SkillCorner's frame-level ``ball_owning_team_id`` can switch during an
    uninterrupted attacking sequence (for example while a pass or loose ball
    is travelling).  Player-possession ``phase_index`` values describe the
    continuous event possession more reliably.  Fill each event phase from its
    first through last observed frame; frames without event coverage continue
    to use the tracking label in :func:`defending_team`.

    Ambiguous frames covered by event phases for both teams are deliberately
    omitted so that the raw tracking label remains the fallback.
    """
    columns = ("frame_start", "frame_end", "period", "phase_index", "team_id")
    events = read_table(match_dir, "player_possessions", columns)
    required = set(columns)
    if events.empty or not required.issubset(events.columns):
        return pd.DataFrame(columns=["frame_id", "period_id", "event_owner_team_id"])

    events = events.copy()
    for column in ("frame_start", "frame_end", "period"):
        events[column] = pd.to_numeric(events[column], errors="coerce")
    events = events.dropna(subset=list(required))
    if events.empty:
        return pd.DataFrame(columns=["frame_id", "period_id", "event_owner_team_id"])

    spans = (events.groupby(["period", "phase_index", "team_id"], as_index=False)
             .agg(first_frame=("frame_start", "min"),
                  last_frame=("frame_end", "max")))
    spans[["first_frame", "last_frame", "period"]] = spans[
        ["first_frame", "last_frame", "period"]].astype(np.int64)
    spans = spans[spans.last_frame.ge(spans.first_frame)].reset_index(drop=True)
    if spans.empty:
        return pd.DataFrame(columns=["frame_id", "period_id", "event_owner_team_id"])

    lengths = (spans.last_frame - spans.first_frame + 1).to_numpy(np.int64)
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths,
                                                    lengths)
    expanded = pd.DataFrame({
        "frame_id": np.repeat(spans.first_frame.to_numpy(), lengths) + offsets,
        "period_id": np.repeat(spans.period.to_numpy(), lengths),
        "event_owner_team_id": np.repeat(spans.team_id.to_numpy(), lengths),
    })
    keys = ["frame_id", "period_id"]
    unambiguous = expanded.groupby(keys).event_owner_team_id.transform("nunique").eq(1)
    return expanded[unambiguous].drop_duplicates(keys).reset_index(drop=True)


def defending_team(tr: pd.DataFrame, match_dir=None) -> pd.DataFrame:
    """Identify the defending team, reconciling tracking with event possession.

    Event possession phases override ``ball_owning_team_id`` where available;
    the raw tracking owner remains the fallback everywhere else.  Pass
    ``match_dir`` in production pipelines to enable the reconciliation.
    """
    f = (tr[["frame_id", "period_id", "ball_owning_team_id"]]
         .drop_duplicates("frame_id").copy())
    f["att_team"] = f.ball_owning_team_id
    if match_dir is not None:
        event_owner = event_possession_owners(match_dir)
        if not event_owner.empty:
            f = f.merge(event_owner, on=["frame_id", "period_id"], how="left")
            f["att_team"] = f.event_owner_team_id.combine_first(f.att_team)

    teams = pd.unique(tr.team_id.dropna())
    if len(teams) != 2:
        raise ValueError(f"expected 2 teams, found {len(teams)}")
    a, b = teams
    other = {a: b, b: a}
    f["def_team"] = f.att_team.map(other)
    f = f.dropna(subset=["def_team"])
    return f[["frame_id", "period_id", "def_team"]]
