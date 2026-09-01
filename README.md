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
└── sporting/           # SkillCorner dataset (local only, NOT in git — see Data)
```

## Setup

```bash
conda env create -f environment.yml
conda activate ussf-practicum
```

(No conda? `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)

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

## Data

The `sporting/` folder holds the SkillCorner tracking data (per-match
`tracking.csv`, ~10 FPS) and dynamic-event CSVs (off-ball runs, passing
options, possessions, etc.), plus `matches.csv`. It is **not tracked in
git** — per the sponsor data-use agreement, this dataset must never be
uploaded to a public or online code repo or shared with third parties.
Anyone working on this repo needs to obtain the data separately.

## Notes

- No LLM/GPT-based analysis of the dataset itself — LLM use is limited to
  peripheral asset creation (e.g. presentation graphics).
