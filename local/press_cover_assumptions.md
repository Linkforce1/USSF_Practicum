# Press-and-cover: assumptions log

Running list of assumptions and judgment calls made while building the
press-and-cover metrics (branch `scenario-based-sync-stability`). Each entry
says what was decided, why, and what to revisit. Thresholds themselves live in
`configs/press_cover.yaml`.

## Phase 0: data / schema

- **Data root** comes from `dci.paths.data_root()` (`$DCI_DATA_ROOT`, else `<repo>/sporting`), not the plan's `../sporting`.
- **Tracking is `tracking.parquet`** (not CSV); read via `dci.tracking.read_table`.
- **Matches without event files are skipped** (`2021484`, `2031148`: tracking only). 232 of 234 used.
- **`ball_state` is unusable** — it is "alive" on every row; dead-ball frames are dropped from tracking instead. Stoppages are inferred from frame-id jumps (~117 per match).
- **Pitch is 105 x 68 m** for every match; no per-match dimensions are available (`matches.csv` is outdated).

## Phase 1: preprocessing

- **Back line is label-based**: exactly one each of LB, LCB, RCB, RB on the pitch for the defending team, using the tracking `position` column (a fixed per-player label for the whole match). Frames that fail are skipped, not guessed:
  - back five (LWB/RWB/CB present): 20.3% of frames
  - duplicate labels, mostly after substitutions: 5.7%
  - missing labels: 1.2%
  - 9 matches have no usable frames at all; 61 are below 50%.
  - *Revisit:* back-three/back-five support; a geometric fallback for duplicate-label frames.
- **Labels, not geometry**: we deliberately did not reuse the holding-shape pipeline's "deepest four outfielders" line, because a fullback stepping out to press would be swapped out of the line at exactly the press moment.
- **Back-line order** is ascending normalised y (slot 0 = RB side, slot 3 = LB side).
- **Velocities reuse `dci.kinematics`** (Savitzky-Golay, window 5, polyorder 2, within contiguous runs, with glitch flags) instead of the plan's moving average. **Positions are raw** SkillCorner coordinates, not smoothed.
- **Direction normalisation reuses `dci.tracking`**: per team/period sign from goalkeeper x; defending team always defends x = -52.5.
- **Defending/attacking team per frame** reuses `defending_team()` (possession-event phases override `ball_owning_team_id`). Frames with no known owner are dropped.
- **Segments** (the units no window may cross) break on a frame-id jump, a period change, or a change of defending team.
- **Ball carrier**:
  - primary: `player_possessions` frame_start..frame_end (52.4% of frames);
  - fallback: nearest attacking outfielder to the ball within 2 m (10.1%);
  - a possession event naming a defending-team player (<0.1%) is discarded and falls through to the fallback;
    - *Correction (checked on 1728546):* these are probably **not mislabels**. All 46 such frames (6 short runs, 6–21 frames) sit where the two teams' possession phases overlap, so the attacking team comes from tracking's `ball_owning_team_id`, and they are hundreds of frames from any change of attacking team. They look like genuine brief touches by a defender (block, tackle, clearance) inside an ongoing attacking phase. We cannot tell for certain from the data.
    - ❓ **Open question:** should a defender's possession event end the press window / split the segment? Currently it does not: the frame stays "attacking team in possession", the carrier is the nearest attacker within 2 m (often none), and a window can run through the touch.
  - overall 62.5% of frames have a carrier; the rest are mostly passes in flight / loose balls.

## Phase 2: press detection

- **Pressure-zone formula corrected**: z = (1 + cos θ)/2 with θ between (carrier → defending goal) and (carrier → defender), as in databallpy. The plan's (1 − cos θ)/2 inverts the zone. Constants d_front = 9 m, d_back = 3 m match databallpy.
- **Closing speed** is computed from relative velocity, -(r · (v_def − v_carrier)) / |r|, not by differencing distance over time (the carrier can change between frames). *Superseded for the press test (see Phase 4): presses now use the defender's own approach speed; closing speed is a diagnostic only.*
- **Invalid velocity → not pressing**: if either the defender's or the carrier's velocity is missing or flagged as a glitch, the frame is not a press frame.
- **A presser who has already closed down stops counting**: in-zone defenders jockeying at < 1.0 m/s closing speed are not pressing. In-zone closing speed has median 0.23 m/s; only ~1/3 of in-zone frames clear 1.0 m/s, so windows get shortened or split. *Revisit:* hysteresis (once pressing, stay pressing while in the zone).
- **Window frames without a carrier** (e.g. a pass mid-window) stay in the window. Sync will exclude them (E(t) = 0, since the presser has no target); stability will still use them. *Revisit:* hold the last known carrier as the presser's target.
- **High presses count**: a back-line defender pressing far upfield (e.g. RB 35 m ahead of the rest of the line) is still a back-line press.
- **Window length** is end − start + 1 frames; segments are contiguous, so this equals the frame count.

## Phase 3: roles

- **"Majority of the window's frames"** = strictly more than half of the window frames with a valid back line (frames without a carrier count in the denominator but can only satisfy cover-behind / runner-tracker, since lane-blocking needs a carrier).
- **Presser fallback**: if no defender reaches `min_presser_frames` (3) in a window, the defender with the most press frames is the presser (`presser_fallback = True`; 0.8% of windows).
- **Runner-tracker marker set**: the "closest defender to the runner's 2 m goal-side point" is searched over **all defending outfielders** (as in Shea et al.), not only the back line. A back-liner is a runner-tracker only if they win that search and are within 8 m.
  - *If a midfielder wins the search*, no back-liner gets runner-tracker credit for that run. The midfielder is outside the unit (we only score the labelled back four), so their tracking is not scored by sync. The back-liner nearest that runner falls through to lane-blocker / cover-behind / holder. In stability, the runner still counts as claimed (claims use any defending outfielder), so a midfielder tracking a runner never makes a gap exposed.
  - ❓ **Open question:** should a midfielder dropping in to track a runner count as part of the unit, since it's still coordinating with the back line?
- **Runner subtypes** (confirmed): run_ahead_of_the_ball, behind, cross_receiver, overlap, underlap, pulling_wide, pulling_half_space. Excluded: support, coming_short, dropping_off.
- **Lane-blocker receivers** (confirmed): passing options listed for the current carrier at that frame; if none are listed, all attacking outfielders except the carrier. In both cases the receiver must be in the stability depth band around the back line (line_x = mean x of non-presser back-liners, -10 m / +10 m).
- **Lane-blocker test** = projection strictly between carrier and receiver (0 < s < 1) and ≤ 2 m from the segment. **Plus: a defender inside the carrier's pressure zone that frame cannot be a lane-blocker.** Without this, a defender standing next to the carrier passed the test trivially (13% of lane-block frames were inside the zone; such a defender is effectively a second presser who is not closing fast enough). *Revisit:* whether such in-zone non-closing defenders should instead be treated as pressers (ties into the Phase 2 hysteresis question).
- **Cover-behind** requires the presser to be adjacent in the current frame's back-line order and the coverer to be strictly goal-side (smaller x). A coverer level with or ahead of a presser who has dropped deep (e.g. a double press in the corner) is a holder.
  - ⚠️ **Likely definition change.** This is a contributor to the 38.5% press-without-cover share: when a fullback drops deep toward the corner to press, the adjacent CB who stays level is doing a covering job but is classed as a holder. Options to consider: measure goal-side relative to the carrier or the presser's start position; allow a small "level" tolerance; or define cover by position relative to the press point rather than to the presser.
- **Each coverer's reference** (runner / receiver / presser they cover) is the one they covered on the most frames; it fixes whose position drives their per-frame target in Phase 4.
- **Back-line members** of a window = the 4 players seen most in the window's back line (no window had more than 4 in the dev match).

## Phase 4: sync

- **Unit** = presser(s) + coverers; holders excluded. Every presser's target is the carrier.
- **E(t)** (frame scoreable) requires, for every member: a defined target and either (a) already within the arrived radius, or (b) a valid velocity. Frames with no carrier have no presser target, so E(t) = 0 (see Phase 2 note).
- **Targets use each coverer's fixed reference player** from Phase 3 (their runner / receiver / presser), recomputed every frame from that player's current position.
- **Zero-coverer windows**: SR_window = SR_norm = NA; `presser_on_task_rate` is still recorded (pooled over all presser-frames if there are several pressers).
- **Coordination lift** (optional in the plan) is not implemented yet.
- **Cover-behind target is a diagonal cover point** (changed from the plan): 5 m from the presser (`cover_offset_m`), rotated 45° (`cover_angle_deg`) off the presser → goal line toward the coverer's side (side decided per frame). The plan's point directly behind the presser was where covering CBs almost never stand (median 6.2 m away; only 2% within the 1.5 m arrived radius). Observed covering CBs sit a median 42° off that line, 8.6 m from the presser. With the diagonal point: median distance 4.5 m, cover-behind on-task 21% → 25%, pooled SR 6.3% → 7.2% (dev match 1728546). *Revisit:* the 5 m distance (observed median is 8.6 m).

### Sync open issues (dev match 1728546: median SR_window = 0, pooled ≈ 7%)

- ✅ **RESOLVED (2026-10-07): press now defined on the defender's own approach speed.** Press = in zone AND v_defender · unit(defender → carrier) ≥ 1.0 m/s (`approach_speed_min_mps`); only the defender's velocity must be valid. The shrinking-gap closing speed is kept as a diagnostic column (`closing_speed`). Previously 35% of press frames had the defender moving away from the carrier. Effect over all matches (v1 outputs archived in `data/press_cover_v1_gap/`): windows 25,709 → 23,647; presser on-task 0.29 → 0.50; SR pooled 0.054 → 0.098; team-match SR median 0.049 → 0.095; SR_norm median 0.083 → 0.157; press without cover 0.405 → 0.413; StabRate unchanged (0.893). Test `test_retreating_defender_is_not_pressing` pins it.
- 📝 **Lane-blockers are on task almost by construction.** They qualify by being within 2 m of the lane, and their target is the closest point on that lane, so 67% are already inside the 1.5 m arrived radius. This inflates sync for lane-blocker units. Options: smaller arrived radius for lane-blockers, or on task only while staying in the lane. **No change for now (user decision).**
- ⚠️ **Moving targets: the on-task test asks "heading at where the target is now", not "moving with it".** Runner-tracker and cover-behind targets move with their reference player, so correct marking means matching that player's velocity. A tracker running level and goal-side of their runner has the target point beside/behind them and is scored "wrong way". Dev match 1728546: 88% of runner-tracker wrong-way frames are the defender moving within 30° of their runner's direction (median 101° from the target, 4.1 m from the runner); 43% for cover-behind (moving with the presser). Example: `figures/explainers/runner_tracker_alongside_1728546_0109_36091.png` (tracker 2° off the runner's direction, 105° off the target). Options: on task if velocity matches the reference's velocity (direction and speed) while within some distance of the target; or aim at a predicted target position (target + reference velocity × lead time); or score the change in distance to the target instead of heading.
- Coverers are mostly assigned correctly: their role condition holds on 87–95% of the frames they are scored on. The low coverer on-task comes from how they are scored (moving targets, 5 m cover distance), not from mislabelled roles. Lane-blockers are the opposite case (scored too easily).
- 📝 **30° coherence cone is strict.** Even true pressers move within 30° of the carrier only about a third of the time (median cos ≈ 0.38, ~68°), partly because they curve their runs to cut off a side. Option: loosen to 45° (cos 0.707) after the press definition is settled. **Kept at 30° for now.**

## Phase 5: stability

- **Remaining defenders R** = the frame's labelled back four minus the window's pressers. `E_s(t)` = back line valid that frame, R non-empty, all of R have positions. (If every back-liner is a presser, R is empty and the frame is not scored.)
- **line_x** = mean x of R; depth band = line_x − 10 m (toward own goal) to line_x + 10 m.
- **Candidate attackers** = attacking outfielders (goalkeeper excluded) minus that frame's carrier. On frames with no carrier, nobody is excluded.
- **Claims** use any defending outfielder (including pressers and midfielders), Shea rule: claim point 2 m goal-side of the attacker, claimant within 8 m of the attacker.
  - ✅ **Changed (2026-10-07): one-to-one claims are now the default** (`one_to_one_claims: true`). A minimum-total-distance (Hungarian) assignment, cost = defender distance to the claim point, so a defender claims at most one attacker per frame. Reason: under many-to-one, two attackers in the same gap with one midfielder 6 m from each were both "covered". Test `test_one_to_one_claims_two_attackers_one_midfielder` pins it.
  - ✅ **Claim pool = depth-band attackers only (user decision).** Only attackers within line_x −10 m / +10 m (the ones stability judges) compete for defenders, so a defender marking an attacker far upfield is still free to claim an in-gap attacker. Matching against all attackers on the pitch dropped StabRate to 0.771 (12-match test) because the assignment minimises total distance and pairs defenders with attackers irrelevant to the line. Test `test_one_to_one_ignores_attackers_outside_band`.
  - ✅ **Changed (2026-10-07): pressers are reserved for the carrier** and removed from the claimant pool for the whole window (user decision: sync assumes the presser is on the carrier, so stability should too). Test `test_presser_cannot_claim`. Effect on eligible windows: pooled StabRate 0.894 → 0.846; by coverers 1/2/3: 0.831 / 0.888 / 0.915; fully stable windows 80.5% → 74.6%; team-match median 0.857 (p10 0.75, p90 0.93), wider spread than before. Outputs before this change archived in `data/press_cover_v3_o2o/`.
- **Gap boundaries are strict** (y_a < y_k < y_b); an attacker exactly level with a defender is in no gap.
- **`presser_start` edge mode** (as implemented): an edge gap exists only on a side where a presser started the window beyond the outermost remaining defender, and runs out to that presser's starting y. No edge gap on the other side.
- Plan test cases 1–3, the edge-gap case, and an out-of-band attacker all pass on synthetic frames.

### Stability open issue (dev match 1728546)

- ⚠️ **Touchline edge gaps flag far-side wide attackers.** With `edge_gap_mode: touchline`, 86% of exposures are in edge gaps, 65% of those are on the opposite half-width from the ball, and 38% of unstable frames are unstable *only* because of attackers > 30 m laterally from the ball (a far-side winger the back line is deliberately leaving to stay compact). Pooled StabRate: touchline 0.62 (with cover 0.68 / without 0.56) vs presser_start 0.91 (0.94 / 0.88).
- ✅ **Decision: default `edge_gap_mode` switched to `presser_start`** (plan default was `touchline`), so far-side compactness is not penalised and only the flank the presser vacated is checked. *Revisit:* (a) a 91% pooled rate leaves less room to discriminate; (b) middle option — keep touchline edges but ignore attackers > 30 m laterally from the ball (would add a new threshold); (c) whether a far-side LB should still be held responsible when the far-side attacker is within the depth band and close to goal.

## Phase 6: outputs, tests, animation

- **Output tables** (parquet, `data/press_cover/<table>/<match_id>.parquet`, gitignored). The plan's single `frame_metrics` is split into three long tables because per-member columns vary by window: `frame_metrics` (E_sync, I_unit, E_stab, S, n_exposed), `member_frames` (per member: target, C_target, OnTask, valid), `exposures` (gap edges, width, attacker, nearest claimant distance). Plus `press_windows`, `window_metrics`, `team_match_summary`.
- **Pooled rates** sum numerators and denominators across windows. **SR_norm pooled** has no frame numerator, so it is the mean of window SR_norm weighted by eligible sync frames.
- **Windows with no coverer** have E_sync = False and I_unit = NA in `frame_metrics`.
- **Animation** is GIF (Pillow); ffmpeg is not installed, so no mp4. It shows 5 frames of padding either side of the window.
- **Tests are local** (`tests/press_cover/`, gitignored): 9 synthetic tests, plan section 10 plus an out-of-band attacker case. Runnable without pytest (not installed in the conda env).

### All-match results (232 matches, 223 with windows, 379 team-matches, 25,709 windows)

- press_without_cover share per team-match: median 0.40 (p10 0.31, p90 0.50)
- SR_pooled: median 0.049 (p10 0.018, p90 0.092); SR_norm_pooled median 0.083
- StabRate_pooled: median 0.90 (p10 0.82, p90 0.95)
- StabRate by number of coverers: 0 → 0.85, 1 → 0.91, 2 → 0.95, 3 → 0.97
- Sync and stability are essentially uncorrelated (window r = −0.01, team-match r = −0.06).
- ⚠️ Sync remains near-floor; see the Phase 4 open issues (press-on-gap definition, 30° cone) before using SR in any analysis.

## Shared window set for sync and stability (2026-10-07)

- ✅ **Sync and stability are scored over the same eligible windows**, mirroring the holding-shape pipeline (`dci.coordination_eligibility`), so they can be combined later. Sync windows are the base: a window is eligible when it has ≥ 1 coverer, ≥ 1 scoreable sync frame, and ≥ 1 scoreable stability frame (`pipeline.apply_eligibility`, which also raises if an eligible window lacks either rate).
- Ineligible windows keep their frame-level tables (for debugging) but get NA `SR_window`, `SR_norm`, `StabRate_window`, an `ineligible_reason`, and are excluded from team-match pooling. `press_without_cover_share` is still a share of **all** press windows.
- Eligibility is **window-level**, not frame-level: within an eligible window, stability still counts frames that sync cannot score (e.g. frames with no carrier). In eligible windows, 6.4% of stability-scored frames are not sync-scoreable; StabRate on shared frames only is 0.893 vs 0.894 on all (pre-presser-reservation run), so it barely matters numerically.
- **How `main` (holding-shape) does it:** shared **windows** are explicit (`dci.coordination_eligibility.eligible_windows`; `dci.coordination.check_components` errors if a window lacks either rate). Frames are **not** explicitly intersected in code (`dci.sync` counts pair-frames with valid velocity; `dci.tension` counts pair-frames with a valid reference), but the window screens (full length, every velocity valid, persistent core four) make them identical in practice: in `data/coordination_rates.parquet`, `n_sync_eligible_unit == n_stab_eligible_unit` in 100% of 225,040 windows.
- ✅ **Changed (2026-10-07): sync and stability now score identical frames** (user decision, to match main's outcome). E_scored = E_sync AND E_stab; both rates are counted only on E_scored (`pipeline.shared_frame_rates`), and `check_components` raises if an eligible window's sync and stability frame counts differ. Stability is still computed on every frame for debugging; `frame_metrics.E_scored` and `exposures.scored` mark what counts. Tests `test_sync_and_stability_scored_on_shared_frames`, `test_eligibility_drops_windows_without_sync`.
  - Effect: sync frames unchanged (216,481: every sync-scoreable frame was already stability-scoreable); stability frames 231,332 → 216,481 (the dropped 6.4% are mostly mid-pass frames with no carrier). Pooled StabRate 0.846 → 0.856 (dropped frames were less stable); by coverers 1/2/3: 0.842 / 0.894 / 0.921; team-match median 0.863 (p10 0.76, p90 0.94); SR unchanged 0.098; corr SR/Stab ≈ 0. Previous outputs archived in `data/press_cover_v4_presser/`.
  - Note: frames with no carrier (passes in flight) are now excluded from stability too, although passes are when gaps are often attacked. *Revisit* together with the Phase 2 "hold the last known carrier" option, which would make those frames sync-scoreable again.
- Results (all matches, approach-speed press): 13,884 of 23,647 windows eligible (58.7%); every ineligible window is a press without cover. Pooled StabRate: 0.893 (all windows, many-to-one) → 0.919 (eligible only, many-to-one) → **0.894 (eligible, one-to-one)**. StabRate by coverers: 1 → 0.886, 2 → 0.916, 3 → 0.934. Team-match median 0.898 (p10 0.81, p90 0.96). SR pooled 0.098 (unchanged).
- ⚠️ 80.5% of eligible windows are fully stable (StabRate = 1) and 5.8% fully unstable, so window-level stability is close to binary; it discriminates mostly at the team-match level.
