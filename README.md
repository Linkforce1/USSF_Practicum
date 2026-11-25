# USSF Player Cohesion — GT MSA Practicum (Fall 2026)

Georgia Tech MSA practicum project with the US Soccer Federation (USSF)
Data Analytics team, studying player cohesion using SkillCorner tracking
and dynamic-event data.

## Repo structure

```
.
├── environment.yml     # conda env spec (primary — see Setup below)
├── requirements.txt    # pip-only fallback
├── scripts/            # pipeline builders and analysis utilities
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

The pipeline reads licensed SkillCorner match files from `sporting-refresh/` by
default. Set `DCI_DATA_ROOT` to use a different local data directory.

## Tests

Regression tests cover the core metric rules and defects found during the Phase 1
audits. Run them from the repo root:

```bash
python3 -m pytest tests/ -q
```

The synthetic tests build their inputs in memory and require no match data.

## Run end to end

Each step depends on the previous one.

1. **Environment and data.** Create the conda environment (see Setup). Put the
   SkillCorner match folders in `sporting-refresh/`, or set `DCI_DATA_ROOT`.
2. **Calibration references.** Build the frozen spacing references:
   `python scripts/build_block_stability_reference.py`
   This writes `data/block_stability_calibration/`.
3. **Upload to Databricks.** Copy the data to `<volume>/input/sporting-refresh/`
   and the calibration folder to `<volume>/calibration/block_stability_calibration/`.
   The default volume is `/Volumes/workspace/default/ussf_dci_project`
   (change it with `--volume-root`).
4. **Build the scenario outputs on Databricks.** Run the preflight and smoke
   build, then the full build (see Databricks execution below):
   `python scripts/run_databricks_dci.py --mode all --workers 8`
   This writes `<volume>/runs/<run-id>/`.
5. **Copy the run to the local machine.** Download `<volume>/runs/<run-id>/` to
   `local/databricks_runs/<run-id>/`, keeping its layout (`block/`,
   `press_cover/`, `databricks_run_manifest.json`). Then select the run:
   `export DCI_RUN_ID=<run-id>`
   Every script and notebook below reads `DCI_RUN_ID`. Without it, they use the
   project's original run, `all-20261028T201413Z`.
6. **Window threat.** `python scripts/build_window_threat.py`
7. **Outcome analysis.** Execute
   `notebooks/analysis/block_dci_vs_threat_analysis.ipynb`. It writes the
   `block/phase9/` results used by `league_analysis` in step 9.
8. **Disruption mechanism.** Run
   `python scripts/build_disruption_mechanism.py --all --workers 4`, then execute
   `notebooks/analysis/disruption_mechanism.ipynb`.
9. **Descriptive notebooks**, in any order: `dci_distributions_analysis`,
   `temporal_analysis`, `league_analysis` (all in `notebooks/analysis/`) and
   `notebooks/04_scenario_overlap.ipynb`.
10. **Sensitivity and formations.** Run each builder, then its notebook:
   - `python scripts/sensitivity/build_block_sensitivity.py`, then
     `block_sensitivity_analysis.ipynb`;
   - `python scripts/sensitivity/build_block_sensitivity_xt.py`, then
     `block_sensitivity_xt_analysis.ipynb`;
   - `python scripts/formations/build_block_formations.py`, then
     `block_formation_analysis.ipynb`.

The pipeline audit notebooks (`01_adjacency`, `02_kinematics`, `03_windows`)
and `animation.ipynb` need only the match data, not a run.

## Notebooks

`notebooks/01_adjacency.ipynb` is verified top-to-bottom (Restart Kernel and Run All,
~100 s). It contains only the Gate 1 validation tables and a stratified static frame grid;
the earlier animation and clip-diagnostic cells were removed to keep the notebook small
and avoid embedding raw tracking frames. Outputs are deliberately cleared in the saved
notebook. Clear them again after any local run before committing:

```bash
jupyter nbconvert --clear-output --inplace notebooks/01_adjacency.ipynb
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
- `StabilityRate` scores how consistently the three adjacent line pairs maintain their
  reference spacing. Reference tables can be supplied separately so a
  calibration sample can score held-out matches.
- `DCI_window` is the equal-weight geometric mean of the two window rates,
  the same combination used by every scenario. `DCI_window_smoothed` applies
  (k + 0.5) / (n + 1) to the frame counts first. Block team-match aggregation
  counts every eligible frame-pair only once, pools synchronization and
  stability separately, and reports their geometric mean as `DCI_team_match`.
  The former overlapping-window result is retained only as the diagnostic
  `DCI_rolling_weighted`.

Build both rates and DCI for one or more matches with:

```bash
python scripts/build_block_stability_reference.py
python scripts/build_coordination_rates.py --all
```

The first command creates separate frozen WSL and NWSL spacing references and
records their calibration matches in `data/block_stability_calibration`. The
coordination builder uses those references by default and keeps the calibration
matches out of outcome-ready output. Use `--include-calibration` only for
descriptive scoring, not outcome validation. `--self-calibrate` retains the old
same-match behavior for diagnostics only. The first frozen definition is versioned
as `block-stability-v1`; each scored row also records the exact reference-file hash.

Press-cover split caches use a strict manifest fingerprint covering the complete
`dci` source tree, the split builder, dependency specifications, and the selected
configuration. Cached-table reads reject incomplete, legacy, or stale manifests
and report which fingerprinted files changed. Rebuild the split after any such
change rather than mixing outputs from different pipeline versions.
Press-cover preprocessing takes both tracking FPS and velocity-smoothing window
directly from `configs/press_cover.yaml`; those values are validated and passed
through the shared velocity calculations rather than duplicated downstream.
The same file defines transparent press-window reliability bands. Press builds
retain every score, label windows as ineligible, low, moderate, or reliable from
their shared scored-frame count, and write a `quality_control` table per match.
That table reports carrier and back-line coverage, carrier fallback use, scored
frames, rejection reasons, and the reliability mix for each defending team.

The output is one row per eligible Phase 3 window, plus a unique-frame team-match
table (`coordination_rates_team_match.parquet`). Synchronization counts use
the `*_sync_*` namespace and stability counts use `*_stab_*`, preventing the
two components from overwriting one another when joined.
The block builder also writes `coordination_rates_manifest.json` beside its two
parquet outputs. This versioned run record includes the exact match set, method,
10 FPS assumption, frozen-reference identities, full code/dependency fingerprint,
output row counts and hashes, and either a complete or failed status.

### Window-level threat analysis

Build the open-play xT outcome table against the exact eligible block windows:

```bash
python scripts/build_window_threat.py --run-id <databricks-run-id>
```

The builder scales each match's player-possession coordinates to the DataBallPy
106 x 68 m surface, maps successful open-play passes and shots to spatial xT,
and assigns each opponent action to every DCI window containing its `frame_end`.
It writes `window_threat.parquet` and `window_threat_manifest.json` beneath the
run's gitignored `local/databricks_runs/<run-id>/block/` directory. The parquet
has one row per input DCI window; windows without a qualifying action are
retained with zero summed xT and explicit coverage flags.

Execute the outcome-analysis notebook with:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 notebooks/analysis/block_dci_vs_threat_analysis.ipynb
```

The notebook uses match-cluster bootstrap intervals and five verified
non-overlapping window cohorts. It writes result tables and diagnostic figures
under its configured result directory. The executed notebook contains the
current results and interpretation.

### Databricks execution

The uploaded project data lives outside Git in a Unity Catalog Volume. Run the
cloud preflight and two-match WSL/NWSL smoke test before the all-match build:

```bash
python scripts/run_databricks_dci.py --preflight-only
python scripts/run_databricks_dci.py --mode smoke --workers 8
```

After the smoke outputs agree with local results, launch the final build with
`--mode all`. In this runner, "all" means every held-out analysis match from
the frozen calibration manifest; calibration matches remain separate from both
scenario outputs. Held-out matches missing a required source table are excluded
before compute and listed in the run inventory rather than failing the job late.
The runner sets `DCI_DATA_ROOT` to the Volume input, uses the
frozen Volume calibration files, isolates every run beneath `runs/<run-id>`,
and records a top-level status manifest. The press and block builders both
parallelize independent matches with `--workers`; block output order is sorted
before writing so worker completion order cannot change the persisted result.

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
