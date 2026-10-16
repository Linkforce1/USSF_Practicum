# USSF Player Cohesion — GT MSA Practicum (Fall 2026)

Georgia Tech MSA practicum project with the US Soccer Federation (USSF)
Data Analytics team, studying player cohesion using SkillCorner tracking
and dynamic-event data.

## Repo structure

```
.
├── environment.yml     # conda env spec (primary — see Setup below)
├── requirements.txt    # pip-only fallback
├── scripts/            # one-off / utility scripts (e.g. API smoke test)
├── src/                # reusable analysis code (data loading, features, models)
├── notebooks/          # exploratory notebooks
├── local/              # personal EDA / scratch notebooks (gitignored)
└── sporting-refresh/   # SkillCorner dataset (local only, NOT in git — see Data)
```

## Setup

```bash
conda env create -f environment.yml
conda activate ussf-practicum
```

### Environment variables

Create a `.env` file in the project root (not tracked in git) with:

```
SKILLCORNER_EMAIL=your_gt_email@gatech.edu
SKILLCORNER_PASSWORD=your_skillcorner_password
```

Then verify API access:

```bash
python3 scripts/skillcorner_api_smoketest.py
```

## Tests

Regression tests pin every defect found in the Phase 1 audits. Run from the repo root:

```bash
python3 -m pytest tests/ -q        # pytest is in environment.yml / requirements.txt
python3 tests/test_adjacency.py    # same tests, no pytest needed
```

The synthetic tests need no data and pin the metric rules. Integration fixtures
must come from the current `sporting-refresh/` snapshot; legacy tests referencing
the earlier `sporting/` match IDs need to be migrated before they can run against
the refreshed data.

## Notebooks

`notebooks/phase1_adjacency.ipynb` is verified top-to-bottom (Restart Kernel and Run All,
~100 s). It contains only the Gate 1 validation tables and a stratified static frame grid;
the earlier animation and clip-diagnostic cells were removed to keep the notebook small
and avoid embedding raw tracking frames. Outputs are deliberately cleared in the saved
notebook. Clear them again after any local run before committing:

```bash
jupyter nbconvert --clear-output --inplace notebooks/phase1_adjacency.ipynb
```

## Coordination metrics

The reusable pipeline follows one shared set of detected line members and
velocities through the Phase 3 windows and the two coordination components:

Phase 3 analysis windows are 50 frames (5 seconds at 10 FPS), advanced with a
10-frame stride. A window must contain the same modal defending team on at
least 80% of frames and a primary defensive phase on at least 80% of frames.

- `SynchronizationRate` scores the three adjacent line pairs on every valid
  frame. Two stationary defenders count as coordinated, a moving/stationary
  mismatch does not, and two moving defenders use direction and speed
  agreement. Joint-movement coverage is retained as a separate diagnostic.
- `StabilityRate` scores how consistently all six line pairs maintain their
  reference spacing. Reference tables can be supplied separately so a
  calibration sample can score held-out matches.
- `DCI_window` is the equal-weight geometric mean of the two window rates,
  the same combination used by every scenario. `DCI_window_smoothed` applies
  (k + 0.5) / (n + 1) to the frame counts first, and the team-match
  `DCI_pooled` is the geometric mean of the pooled rates.

Build both rates and DCI for one or more matches with:

```bash
python3 scripts/build_coordination_rates.py --matches 1728546
python3 scripts/build_coordination_rates.py --all
```

The output is one row per eligible Phase 3 window, plus a team-match table
(`coordination_rates_team_match.parquet`). Synchronization counts use
the `*_sync_*` namespace and stability counts use `*_stab_*`, preventing the
two components from overwriting one another when joined.

### Implementation status

- The rolling-window coordination pipeline and `dci.metrics.all_pairs` are
  active production code.
- `dci.windows.candidate_windows` is legacy code retained only to reproduce
  the original non-overlapping Phase 3 audit; new analyses use rolling windows.
- The other public helpers in `dci.metrics` are an experimental six-pair
  relative-velocity and pooled-spacing substrate. They are tested but are not
  called by current scripts or notebooks.
- Superseded phase-labelling, containment-summary, and phase-aligned window
  helpers have been removed rather than maintained as parallel APIs.

## Data

The `sporting-refresh/` folder holds the refreshed SkillCorner data. Each match
directory contains `tracking.parquet` (~10 FPS, including player positions),
`lineup.csv`, and dynamic-event CSVs for off-ball runs, passing options, and
player possessions. It is **not tracked in git** — per the sponsor data-use
agreement, this dataset must never be uploaded to a public or online code repo
or shared with third parties. Anyone working on this repo needs to obtain the
data separately.

Set `DCI_DATA_ROOT` to override this default for a different local snapshot.
